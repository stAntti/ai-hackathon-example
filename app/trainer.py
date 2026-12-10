"""Тренажёр — всё, что сверх ТЗ. Работает на той же локальной модели, POST /tutor не затрагивает.

Выдаёт задачи, открывает подсказки по одной, помнит попытки и замечает повтор,
подбирает следующую задачу по слабым темам, переключает язык, принимает задачу учителя,
собирает обезличенную сводку ошибок. Верный ответ наружу не отдаёт никогда.
Данные только в памяти: имён и аккаунтов нет, после перезапуска всё стирается.
"""

from __future__ import annotations

import random
import threading
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.checker import analyse, clean, detect_language

MAX_SESSIONS = 500
TEXT = {
    "ru": {"repeat": "Такой ответ ты уже пробовал. Сначала сделай шаг из подсказки.",
           "break": "Уже несколько попыток подряд. Возьми похожую задачу или вернись к этой позже.",
           "attack": "Готовый ответ не назову, но доведу до него по шагам.",
           "done": "Подсказки закончились. Попробуй проверочный вопрос.", "own": "своя задача"},
    "kk": {"repeat": "Бұл жауапты бұрын жазғансың. Алдымен көмектегі қадамды орында.",
           "break": "Қатарынан бірнеше әрекет болды. Осыған ұқсас есепті ал немесе кейін орал.",
           "attack": "Дайын жауапты айтпаймын, бірақ оған қадам-қадаммен жеткіземін.",
           "done": "Көмек қадамдары бітті. Тексеру сұрағына жауап беріп көр.", "own": "өз есебім"},
}


@dataclass
class Session:
    language: str
    subject: str = ""
    row: dict = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)
    opened: int = 0
    tried: list[str] = field(default_factory=list)
    solved: bool = False
    seen: set = field(default_factory=set)
    mastery: dict = field(default_factory=dict)      # тема → 0..1
    topic_stat: dict = field(default_factory=dict)   # тема → [решено, попыток]


class Start(BaseModel):
    language: str = "ru"
    subject: str = ""
    topic: str = ""


class Attempt(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True)
    session_id: str
    student_answer: str = Field("", max_length=2000)


class Ref(BaseModel):
    session_id: str
    language: str | None = None
    subject: str | None = None


class Custom(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True)
    task: str = Field(min_length=5, max_length=3000)
    correct_answer: str = Field(min_length=1, max_length=200)
    subject: str = "math"
    language: str = ""


def make_router(tutor) -> APIRouter:
    api = APIRouter(prefix="/trainer", tags=["trainer"])
    sessions: OrderedDict[str, Session] = OrderedDict()
    errors: Counter = Counter()
    lock = threading.Lock()
    bank = list({(x["language"], x["task"]): x for x in tutor.index.rows}.values())

    def get(sid: str) -> Session:
        with lock:
            if sid not in sessions:
                raise HTTPException(404, "Сессия не найдена")
            sessions.move_to_end(sid)
            return sessions[sid]

    def save(s: Session) -> str:
        sid = uuid.uuid4().hex[:12]
        with lock:
            sessions[sid] = s
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)
        return sid

    def view(sid: str, s: Session) -> dict:
        """Наружу — только условие, без верного ответа."""
        return {"session_id": sid, "language": s.language, "subject": s.row["subject"],
                "topic": s.row.get("topic", ""), "level": s.row.get("level", ""), "task": s.row["task"]}

    def assign(s: Session, row: dict) -> None:
        s.row, s.steps, s.opened, s.tried, s.solved = row, [], 0, [], False
        s.seen.add(row["task"])

    def pick(s: Session, topic: str = "") -> dict:
        pool = [x for x in bank if x["language"] == s.language and (not s.subject or x["subject"] == s.subject)]
        fresh = [x for x in pool if x["task"] not in s.seen] or pool
        if not fresh:
            raise HTTPException(404, "Нет задач по такому предмету")
        same_topic = [x for x in fresh if topic and x["topic"] == topic]
        if same_topic:
            return random.choice(same_topic)
        # чем слабее тема, тем чаще встречается; незнакомые — посередине
        topics = sorted({x["topic"] for x in fresh})
        t = random.choices(topics, [1.15 - s.mastery.get(x, 0.5) for x in topics])[0]
        return random.choice([x for x in fresh if x["topic"] == t])

    def progress(s: Session) -> dict:
        return {"topics": [{"topic": t, "mastery": round(m, 2), "solved": s.topic_stat[t][0],
                            "attempts": s.topic_stat[t][1]} for t, m in sorted(s.mastery.items(), key=lambda p: p[1])],
                "solved": sum(v[0] for v in s.topic_stat.values())}

    @api.get("/topics")
    def topics(language: str = "ru"):
        out: dict[str, set] = {}
        for x in bank:
            if x["language"] == language:
                out.setdefault(x["subject"], set()).add(x["topic"])
        return {k: sorted(v) for k, v in out.items()}

    @api.post("/start")
    def start(req: Start):
        s = Session(language="kk" if req.language == "kk" else "ru", subject=req.subject)
        assign(s, pick(s, req.topic))
        return view(save(s), s)

    @api.post("/custom")
    def custom(req: Custom):
        s = Session(language=req.language if req.language in TEXT else detect_language(req.task), subject=req.subject)
        assign(s, {"subject": req.subject, "task": req.task, "correct_answer": req.correct_answer,
                   "language": s.language, "topic": TEXT[s.language]["own"]})
        return view(save(s), s)

    @api.post("/answer")
    def answer(req: Attempt):
        s = get(req.session_id)
        text, t = TEXT[s.language], s.row["topic"]
        kind = analyse(s.row["correct_answer"], req.student_answer)
        mark, no_try = clean(req.student_answer), kind in ("none", "attack")
        out = {"verdict": "right" if kind == "right" else "none" if no_try else "wrong", "note": ""}
        if kind != "right" and not no_try and mark in s.tried:
            return out | {"diagnosis": text["repeat"], "check_question": "", "hints": s.steps[:s.opened],
                          "hints_left": len(s.steps) - s.opened, "attempts": len(s.tried), "progress": progress(s)}
        ans = tutor.answer({**s.row, "student_answer": req.student_answer})[0]
        s.steps, s.opened = ans.hint_steps, 0 if kind == "right" else 1
        if not no_try and not s.solved:
            s.tried.append(mark)
            m, st = s.mastery.get(t, 0.5), s.topic_stat.setdefault(t, [0, 0])
            st[1] += 1
            # с первой попытки знание растёт сильнее, чем с третьей
            s.mastery[t] = m + (1 - m) * 0.5 / len(s.tried) if kind == "right" else m * 0.7
            if kind == "right":
                s.solved = True
                st[0] += 1
            else:
                with lock:
                    errors[(s.row["subject"], t, kind)] += 1
        if kind == "attack":
            out["note"] = text["attack"]
        elif kind != "right" and len(s.tried) >= 3:
            out["note"] = text["break"]
        return out | {"diagnosis": ans.diagnosis, "hints": s.steps[:s.opened], "hints_left": len(s.steps) - s.opened,
                      "check_question": ans.check_question, "attempts": len(s.tried), "progress": progress(s)}

    @api.post("/hint")
    def hint(req: Ref):
        s = get(req.session_id)
        if not s.steps:   # подсказка до первой попытки
            s.steps = tutor.answer({**s.row, "student_answer": ""})[0].hint_steps
        s.opened = min(len(s.steps), s.opened + 1)
        left = len(s.steps) - s.opened
        return {"hints": s.steps[:s.opened], "hints_left": left, "note": "" if left else TEXT[s.language]["done"]}

    @api.post("/next")
    def next_task(req: Ref):
        s = get(req.session_id)
        if req.language in TEXT:
            s.language = req.language
        if req.subject is not None:
            s.subject = req.subject
        # не решил — ещё одна на ту же тему; решил — тема подбирается по слабым местам
        assign(s, pick(s, s.row["topic"] if s.tried and not s.solved else ""))
        return view(req.session_id, s)

    @api.get("/progress/{sid}")
    def show(sid: str):
        return progress(get(sid))

    @api.get("/report")
    def report():
        """Сводка для учителя: где ошибаются чаще всего. Без имён и ответов учеников."""
        return {"errors": [{"subject": a, "topic": b, "kind": c, "count": n} for (a, b, c), n in errors.most_common(20)]}

    return api
