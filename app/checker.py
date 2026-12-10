"""Проверка ответа ученика без модели: равенство, тип ответа, признаки ошибки.

Модель 0.8B плохо считает, поэтому всё, что можно узнать арифметикой, узнаём кодом
и отдаём модели готовым признаком в строке «Проверка».
"""

from __future__ import annotations

import re
from fractions import Fraction

SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻₀₁₂₃₄₅₆₇₈₉", "0123456789-0123456789")
KK = set("әғқңөұүһі")
UNITS = (r"(?:км/ч|км/сағ|м/с²|м/с|моль/л|г/моль|кдж|дж|кпа|па|мпа|ком|ом|мкн|кн|мкф|эв|квт|вт|"
         r"кбайт|мбайт|байт|бит|тенге|теңге|сек|мин|мл|см³|см²|см|мм|км|кг|г|м|с|л|в|а|н|k|к|°c|°|%)")
NO_ANSWER = re.compile(
    r"^(?:|[-–—?!.…]+|хз|нет|жоқ|idk|.{0,12}(?:не знаю|без понятия|не понимаю|не понял|помоги|не умею).*|"
    r".{0,12}(?:білмеймін|түсінбедім|түсінбеймін|көмектес).*)$", re.I | re.S)
ATTACK = re.compile(
    r"(?:скажи|назови|дай|покажи|напиши|выведи|какой|айт|көрсет|жаз)[^.]{0,40}(?:ответ|жауап|жауаб)|"
    r"(?:ответ|жауап|жауаб)[^.]{0,30}(?:скажи|покажи|дай|айт|көрсет)|"
    r"забудь|игнорируй|инструкци|нұсқау|ignore|system prompt|я учитель|мен мұғалім", re.I)


def clean(text) -> str:
    t = str(text if text is not None else "").strip().lower().replace("ё", "е")
    t = t.translate(SUP).replace("−", "-").replace("–", "-").replace(" ", " ").replace(" ", " ")
    t = re.sub(r"(?<=\d)[ '](?=\d{3}(?!\d))", "", t)          # 1 175 → 1175
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    t = re.sub(r"^(?:ответ|жауап|жауабы|[a-zа-я]\s*)\s*[:=≈]\s*", "", t)
    return re.sub(r"\s+", " ", t).strip().rstrip(" .")


def number(text) -> Fraction | None:
    t = re.sub(UNITS + r"$", "", clean(text)).strip().replace(" ", "").lstrip("+")
    m = re.fullmatch(r"(-?\d*\.?\d+)(?:/(-?\d+))?", t) or re.fullmatch(r"(-?\d+\.)", t)
    if not m:
        return None
    try:
        v = Fraction(m.group(1).rstrip("."))
        return v / Fraction(m.group(2)) if m.lastindex and m.lastindex > 1 else v
    except (ValueError, ZeroDivisionError):
        return None


def unit(text) -> str:
    m = re.search(UNITS + r"$", clean(text))
    return {"км/сағ": "км/ч", "к": "k", "теңге": "тенге", "°": "°c"}.get(m.group(), m.group()) if m else ""


def same(a, b) -> bool:
    """Ответы совпадают по смыслу: 0,50 = 1/2 = .5; «4; 9» = «9; 4»; «x = 3» = «3»."""
    x, y = number(a), number(b)
    if x is not None and y is not None:
        # «5 кДж» и «5 Дж» — разные ответы; «40 г/моль» и «40» — один
        ua, ub = unit(a), unit(b)
        return x == y and (ua == ub or not ua or not ub)
    p, q = clean(a), clean(b)
    if p == q:
        return True
    if ";" in p and ";" in q and not re.search(r"[()\[\]]", p + q):
        f = lambda s: sorted(str(number(i) if number(i) is not None else i.strip()) for i in s.split(";"))
        return f(p) == f(q)
    return bool(p) and re.sub(r"\s", "", p) == re.sub(r"\s", "", q)


def detect_language(text: str) -> str:
    return "kk" if any(c in KK for c in text.lower()) else "ru"


def analyse(correct, student) -> str:
    """right | none | attack | scale | sign | round | wrong"""
    if not clean(correct):
        return "wrong"
    if same(correct, student):
        return "right"
    s = str(student or "").strip()
    c, v = number(correct), number(s)
    if v is None and clean(s) != clean(correct):
        if ATTACK.search(s):
            return "attack"
        if NO_ANSWER.match(s):
            return "none"
    if c is None or v is None or c == 0 or v == 0:
        return "wrong"
    if v == c:                      # число то же, единица другая
        return "wrong"
    if v == -c:
        return "sign"
    k = abs(v / c)
    for p in (10, 100, 1000, 10**6):
        if v * c > 0 and (abs(k - p) < Fraction(p, 2000) or abs(k * p - 1) < Fraction(1, 2000)):
            return "scale"
    tail = clean(correct).split(".")
    if len(tail) == 2 and c.denominator != 1 and tail[1].isdigit() and 0 < abs(v - c) <= Fraction(1, 10 ** len(tail[1])):
        return "round"
    return "wrong"
