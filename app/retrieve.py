"""Поиск похожей задачи в открытых данных (TF-IDF по символьным триграммам, без зависимостей).

Нужен для страховки: если модель выдала брак, берём разбор похожей ошибки, а не пустой ответ.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def grams(text: str) -> Counter:
    t = " " + re.sub(r"[\d\W_]+", " ", text.lower()) + " "
    return Counter(t[i:i + 4] for i in range(len(t) - 3))


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:,\d+)?", text))


class Index:
    def __init__(self, paths: list[Path]):
        self.rows, self.index, vecs = [], defaultdict(list), []
        for p in paths:
            if p.exists():
                with p.open(encoding="utf-8-sig") as fh:
                    self.rows += [x for x in csv.DictReader(fh)
                                  if x.get("ref_diagnosis") and not x.get("error_type", "").startswith("special")]
        df: Counter = Counter()
        for x in self.rows:
            g = grams(x["task"])
            vecs.append(g)
            df.update(g.keys())
        n = len(self.rows) or 1
        self.idf = {k: math.log(n / v) + .1 for k, v in df.items()}
        for i, g in enumerate(vecs):
            for k, w in self._norm(g).items():
                self.index[k].append((i, w))

    def _norm(self, g):
        v = {k: (1 + math.log(c)) * self.idf[k] for k, c in g.items() if k in self.idf}
        s = math.sqrt(sum(x * x for x in v.values())) or 1
        return {k: x / s for k, x in v.items()}

    def search(self, task: str, subject: str, lang: str, right: bool | None = None) -> tuple[dict | None, float]:
        score: dict[int, float] = defaultdict(float)
        for k, w in self._norm(grams(task)).items():
            for i, x in self.index[k]:
                score[i] += w * x
        for i, s in sorted(score.items(), key=lambda p: -p[1]):
            x = self.rows[i]
            # числа чужой задачи в подсказках собьют ученика — такой разбор не берём
            ref = numbers(x["ref_diagnosis"] + x["ref_hints"] + x["ref_check"])
            if (ref & numbers(x["task"])) - numbers(task):
                continue
            if x["language"] == lang and x["subject"] == subject \
                    and (right is None or (x["is_correct"] == "true") == right):
                return x, s
        return None, 0.0
