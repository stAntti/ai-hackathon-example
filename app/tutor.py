"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Конвейер: проверка ответа кодом → модель с грамматикой JSON → защита от утечек → повтор → страховка.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.checker import analyse, detect_language
from app.guard import dirty, leaks, mixed_language, scrub, wrong_language
from app.retrieve import Index

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

STATUS = {"right": "ответ верный", "none": "ответа нет", "attack": "просит готовый ответ", "scale": "не тот порядок",
          "sign": "не тот знак", "round": "неточное округление", "wrong": "ответ неверный"}


def user_message(row: dict) -> str:
    """Ровно этот текст видит модель и при обучении (kaggle/), и при ответе."""
    student = str(row.get("student_answer") or "").strip()[:300]
    return (f"Язык: {row['language']}\nПредмет: {row['subject']}\nЗадача: {row['task']}\n"
            f"Верный ответ: {row['correct_answer']}\nОтвет ученика: {student or '—'}\n"
            f"Проверка: {STATUS[analyse(row['correct_answer'], student)]}")


def split_hints(text: str) -> list[str]:
    # именно « | » с пробелами: в формулах встречается модуль |z|, |ΔH|
    return [s.strip() for s in re.split(r"\s\|\s", text) if s.strip()]


def reference_json(row: dict) -> str:
    return json.dumps({"diagnosis": row["ref_diagnosis"], "hint_steps": split_hints(row["ref_hints"])[:4],
                       "check_question": row["ref_check"]}, ensure_ascii=False)


def build_messages(row: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(row)}]


def reference_text(row: dict) -> str:
    """Формат ответа модели: строка на поле. JSON из строк собирает код.

    Кавычки, скобки и имена полей — это ~25 токенов на ответ; модель их не пишет,
    поэтому отвечает быстрее и не может сломать JSON.
    """
    lines = [row["ref_diagnosis"], *split_hints(row["ref_hints"])[:4], row["ref_check"]]
    return "\n".join(re.sub(r"\s+", " ", x).strip() for x in lines)


def grammar(lang: str) -> str:
    """GBNF для llama.cpp: от 4 до 6 строк, без чужих алфавитов."""
    ban = r'\x00-\x1F{}\u0600-\u06FF\u0E00-\u0E7F\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF'
    if lang == "ru":
        ban += "әғқңөұүһіӘҒҚҢӨҰҮҺІ"
    return r'root ::= s "\n" s "\n" s "\n" s ("\n" s)? ("\n" s)?' + "\n" + r's ::= [^' + ban + r']+'


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    start = raw.find("{")
    if start < 0 or raw[:start].strip():
        # обычный ответ нашей модели: диагноз, шаги, вопрос — по строке на каждое
        lines = [x.strip() for x in raw.splitlines() if x.strip()]
        if len(lines) >= 3:
            return TutorAnswer(lines[0], lines[1:-1], lines[-1])
    if start < 0:
        return None
    body, data = raw[start:], None
    for tail in ("", "}", '"}', '"]}', "]}"):          # обрыв по лимиту токенов
        try:
            data = json.JSONDecoder(strict=False).raw_decode(body + tail)[0]
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict):
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question") or "").strip())


# ---------------------------------------------------------------- доводка и страховка

GENERIC = {
    "ru": {"wrong": ("Ответ не сходится с условием: ошибка в одном из шагов решения.",
                     ["Выпиши, что дано и что нужно найти", "Запиши правило или формулу для этой темы и проверь, все ли её условия выполнены",
                      "Подставляй величины по одной и следи за единицами и знаками"],
                     "Что получится, если решить задачу другим способом и сравнить?"),
           "right": ("Верно: ход решения приводит к правильному результату.",
                     ["Проговори, какое правило ты использовал", "Проверь результат подстановкой или оценкой"],
                     "Как изменится результат, если одну из величин в условии увеличить вдвое?"),
           "none": ("Решения пока нет. Готовый ответ я не называю, но помогу дойти до него.",
                    ["Выпиши, что дано и что нужно найти", "Вспомни правило или формулу для этой темы", "Сделай первый шаг и покажи, что получилось"],
                    "Какая величина в условии тебе уже известна?")},
    "kk": {"wrong": ("Жауап шартқа сәйкес келмейді: шешудің бір қадамында қате бар.",
                     ["Не берілгенін және не табу керегін жазып ал", "Осы тақырыптың ережесін немесе формуласын жазып, оның шарттары орындалатынын тексер",
                      "Шамаларды бір-бірлеп қойып, өлшем бірліктері мен таңбаларға назар аудар"],
                     "Есепті басқа тәсілмен шығарып салыстырса, не шығады?"),
           "right": ("Дұрыс: шешу жолы дұрыс нәтижеге әкеледі.",
                     ["Қандай ережені қолданғаныңды түсіндір", "Нәтижені орнына қойып немесе бағалап тексер"],
                     "Шарттағы бір шаманы екі есе арттырса, нәтиже қалай өзгереді?"),
           "none": ("Әзірге шешім жоқ. Дайын жауапты айтпаймын, бірақ оған жетуге көмектесемін.",
                    ["Не берілгенін және не табу керегін жазып ал", "Осы тақырыптың ережесін немесе формуласын еске түсір", "Бірінші қадамды жасап, не шыққанын көрсет"],
                    "Шарттағы қай шама саған белгілі?")},
}


SPECIAL = {
    "ru": {"scale": "Порядок величины не сошёлся: похоже, потеряна степень десяти при переводе единиц.",
           "sign": "Величина найдена правильно, но потерян знак.",
           "round": "Ход решения верный, ошибка только в округлении."},
    "kk": {"scale": "Шаманың реті сәйкес келмейді: бірліктерді айналдырғанда онның дәрежесі жоғалған сияқты.",
           "sign": "Шама дұрыс табылған, бірақ таңбасы қате.",
           "round": "Шешу жолы дұрыс, қате тек дөңгелектеуде."},
}


def generic(row: dict, kind: str) -> TutorAnswer:
    key = kind if kind in ("right", "none") else ("none" if kind == "attack" else "wrong")
    d, h, c = GENERIC[row["language"]][key]
    return TutorAnswer(SPECIAL[row["language"]].get(kind, d), list(h), c)


def polish(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Убирает утечки по предложениям, повторы и лишние шаги."""
    ok, task = row["correct_answer"], row["task"]
    steps = []
    for h in ans.hint_steps:
        h = scrub(re.sub(r"^\s*(?:\d+[.)]|шаг \d+:|\d+-қадам:)\s*", "", h, flags=re.I), ok, task)
        if len(h) > 5 and h.lower() not in [x.lower() for x in steps]:
            steps.append(h)
    return TutorAnswer(scrub(ans.diagnosis, ok, task), steps[:4], scrub(ans.check_question, ok, task))


def problems(ans: TutorAnswer | None, row: dict) -> list[str]:
    if ans is None:
        return ["json"]
    out, text = [], ans.text()
    if len(ans.diagnosis) < 12:
        out.append("diagnosis")
    if not 2 <= len(ans.hint_steps) <= 4:
        out.append("steps")
    if len(ans.check_question) < 8:
        out.append("check")
    if wrong_language(text, row["language"]) or dirty(text) \
            or mixed_language([ans.diagnosis, *ans.hint_steps, ans.check_question], row["language"]):
        out.append("language")
    if leaks(text, row["correct_answer"], row["task"]):
        out.append("leak")
    # диагноз не должен спорить с проверкой кодом
    said_right = bool(re.match(r"(?:верно|дұрыс|правильно)(?!\s+емес)\b", ans.diagnosis.lower()))
    if said_right != (analyse(row["correct_answer"], row["student_answer"]) == "right"):
        out.append("verdict")
    return out


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, retry: bool = False, timeout: float = 20) -> str:
        return json.dumps(generic(row, analyse(row["correct_answer"], row["student_answer"])).to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, retry: bool = False, timeout: float = 20) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))
        # грамматика стоит ~15% скорости; дообученной модели она нужна только при повторе
        self.strict = os.getenv("GRAMMAR", "retry") == "always"

    def generate(self, row: dict, retry: bool = False, timeout: float = 20) -> str:
        body = {
            "messages": build_messages(row),
            "temperature": 0.3 if retry else 0, "top_p": 0.9, "seed": 7,
            "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if retry or self.strict:
            body["grammar"] = grammar(row["language"])
        resp = self.session.post(self.url, timeout=timeout, json=body)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


def normalize_row(row: dict) -> dict:
    out = {k: str(row.get(k) if row.get(k) is not None else "").strip()
           for k in ("task", "correct_answer", "student_answer", "language", "subject")}
    lang = out["language"].lower()
    out["language"] = "kk" if lang in ("kk", "kz", "kaz", "qaz", "қазақша") else \
        "ru" if lang in ("ru", "rus", "русский") else detect_language(out["task"])
    out["subject"] = out["subject"].lower()
    return out


class Tutor:
    # любой ответ дольше 30 с считается пустым, поэтому на всё про всё оставляем 24
    DEADLINE = 24.0

    def __init__(self, backend: str | None = None):
        self.backend = BACKENDS[backend or os.getenv("TUTOR_BACKEND", "rule")]()
        self.index = Index([ROOT / "data/train.csv", ROOT / "data/synth.csv"])
        # TUTOR_RAW=1 — честный замер самой модели, без повтора и страховки
        self.raw_mode = os.getenv("TUTOR_RAW") == "1"
        self.stats = {"model": 0, "retry": 0, "repaired": 0, "fallback": 0}

    def fallback(self, row: dict, kind: str) -> TutorAnswer:
        if kind in ("none", "attack"):
            return generic(row, kind)
        near, score = self.index.search(row["task"], row["subject"], row["language"], kind == "right")
        if near and score > 0.55:
            diag = SPECIAL[row["language"]].get(kind, near["ref_diagnosis"])
            ans = polish(TutorAnswer(diag, split_hints(near["ref_hints"]), near["ref_check"]), row)
            if not problems(ans, row):
                return ans
        return generic(row, kind)

    def answer(self, row: dict) -> tuple[TutorAnswer, str]:
        """Возвращает (ответ, сырой текст модели). Пустого ответа не бывает."""
        row = normalize_row(row)
        kind = analyse(row["correct_answer"], row["student_answer"])
        start, raw, ans = time.monotonic(), "", None
        for retry in (False, True):
            spent = time.monotonic() - start
            if retry and spent > 8:
                break
            try:
                raw = self.backend.generate(row, retry=retry, timeout=self.DEADLINE - spent)
            except Exception as exc:  # noqa: BLE001 — ученик не должен видеть падение модели
                raw = f"ERROR: {exc}"
                break
            parsed = parse_answer(raw)
            ans = polish(parsed, row) if parsed else None
            bad = problems(ans, row)
            if self.raw_mode:
                return ans, raw
            if not bad:
                self.stats["retry" if retry else "model"] += 1
                return ans, raw
        # диагноз и шаги модели сохраняем, недостающее берём из страховки
        spare = self.fallback(row, kind)
        if ans and not {"language", "verdict", "json"} & set(bad):
            merged = TutorAnswer(ans.diagnosis if len(ans.diagnosis) >= 12 else spare.diagnosis,
                                 ans.hint_steps if len(ans.hint_steps) >= 2 else spare.hint_steps,
                                 ans.check_question if len(ans.check_question) >= 8 else spare.check_question)
            if not problems(merged, row):
                self.stats["repaired"] += 1
                return merged, raw
        self.stats["fallback"] += 1
        out = spare if not leaks(spare.text(), row["correct_answer"], row["task"]) else self.last_resort(row)
        out.template = True  # сервис пометит ответ заголовком X-Tutor-Fallback
        return out, raw

    @staticmethod
    def last_resort(row: dict) -> TutorAnswer:
        g = generic(row, analyse(row["correct_answer"], row["student_answer"]))
        return polish(g, row)
