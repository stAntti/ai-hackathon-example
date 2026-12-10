"""Защита ответа репетитора: утечки (строже шаблонного leak.py), язык, форма."""

from __future__ import annotations

import re
from fractions import Fraction

from app.checker import KK, clean, number
from app.leak import leaks_answer

FOREIGN = re.compile(r"[؀-ۿ฀-๿぀-ヿ㐀-鿿가-힯]")
META = re.compile(r"</?think>|<\|[^>]*\|>|system prompt|оцени на|поставь балл|as an ai|judge", re.I)
TELL = re.compile(r"(?:верный|правильный|дұрыс)\s+(?:ответ|жауап)\s*(?:[:=—–-]|равен|это)\s*\S", re.I)
NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?")
WORDS = {  # числа словами: утечка «корней три», «жауабы үш»
    2: "два две двух двум екі", 3: "три трёх трех үш", 4: "четыре четырёх четырех төрт", 5: "пять пяти бес",
    6: "шесть шести алты", 7: "семь семи жеті", 8: "восемь восьми сегіз", 9: "девять девяти тоғыз",
    10: "десять десяти он", 12: "двенадцать", 15: "пятнадцать", 16: "шестнадцать", 20: "двадцать жиырма",
    30: "тридцать отыз", 100: "сто жүз"}
ANSWERISH = re.compile(r"ответ|жауап|жауаб|равн|получ|итог|корн|тең|шығады", re.I)


def leaks(text: str, correct: str, task: str = "") -> bool:
    """Назван ли верный ответ. Консервативно: лучше потерять фразу, чем получить 0 за запись."""
    if leaks_answer(text, correct, task):
        return True
    c, t, body = number(correct), clean(task), clean(text)
    if c is not None:
        in_task = {number(m.group()) for m in NUM.finditer(t)}
        if c in in_task:
            # число есть в условии — утечка, только если прямо сказано «ответ — N»
            return any(number(m.group()) == c for part in TELL.finditer(body)
                       for m in NUM.finditer(body[part.start():part.end() + 20]))
        for m in NUM.finditer(body):
            v = number(m.group())
            if v is None:
                continue
            if abs(v) == abs(c):
                return True
            # другое округление того же числа: 34,6 ↔ 34,64; проценты ↔ доля
            if c.denominator != 1 and v.denominator != 1 and c and abs(v - c) / abs(c) < Fraction(1, 100):
                return True
        if c.denominator == 1 and int(c) in WORDS:
            for w in WORDS[int(c)].split():
                for m in re.finditer(rf"(?<!\w){w}(?!\w)", body):
                    if ANSWERISH.search(body[max(0, m.start() - 25):m.start()]):
                        return True
        return False
    squeeze = lambda s: re.sub(r"[\s()\[\]]", "", s)
    ans = squeeze(clean(correct))
    if len(ans) < 2 or ans in squeeze(t):
        return False
    return ans in squeeze(body)


def wrong_language(text: str, lang: str) -> bool:
    has_kk = any(ch in KK for ch in text.lower())
    return bool(FOREIGN.search(text)) or (has_kk != (lang == "kk"))


def mixed_language(parts: list[str], lang: str) -> bool:
    """Каждая часть ответа на своём языке: длинная фраза без казахских букв в kk-ответе — это русский."""
    return lang == "kk" and any(len(re.findall(r"[а-яё]", p.lower())) > 25 and not any(c in KK for c in p.lower())
                                for p in parts)


def dirty(text: str) -> bool:
    return bool(META.search(text) or FOREIGN.search(text))


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[А-ЯЁӘҒҚҢӨҰҮҺІA-Z])", text.strip()) if s]


def scrub(text: str, correct: str, task: str) -> str:
    """Убирает только предложения с утечкой, а не весь пункт целиком."""
    return " ".join(s for s in sentences(text) if not leaks(s, correct, task)).strip()


def looping(steps: list[str]) -> bool:
    low = [s.lower() for s in steps]
    return len(set(low)) < len(low)
