"""Сравнение вариантов запуска по формуле жюри: токены ответа / полное время, медиана.

Каждый вариант — отдельный контейнер в лимитах ТЗ (4 CPU, 8 ГБ), одни и те же 100 задач подряд.
Отдельно смотрим первые 30 и последние 30 задач: не замедляется ли сервис под нагрузкой.

  python -m bench.speed --image tutor --models q4=dist/model-Q4_K_M.gguf,q8=dist/model-Q8_0.gguf
"""

import argparse
import csv
import json
import statistics
import subprocess
import time
from difflib import SequenceMatcher
from pathlib import Path

import requests
from tokenizers import Tokenizer

from app.tutor import TutorAnswer, problems, split_hints

NGRAM = "--spec-type ngram-mod --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 24"
# имя: (LLAMA_EXTRA, GRAMMAR)
VARIANTS = {"plain": ("", "retry"), "ngram": (NGRAM, "retry"), "grammar": ("", "always"),
            "nockpt": ("--ctx-checkpoints 0", "retry"), "tb4": ("-b 512 -ub 512", "retry")}


def run(image, model, extra, grammar, rows, tok):
    subprocess.run("docker rm -f speed", shell=True, capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", "speed", "-p", "8000:8000", "--cpus=4", "--memory=8g", "--memory-swap=8g",
                    "--read-only", "--tmpfs", "/tmp:size=512m", "-v", f"{Path(model).resolve()}:/srv/tutor/models/model.gguf:ro",
                    "-e", f"LLAMA_EXTRA={extra}", "-e", f"GRAMMAR={grammar}", image], check=True, capture_output=True)
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            if requests.get("http://127.0.0.1:8000/health", timeout=2).ok:
                break
        except requests.RequestException:
            time.sleep(0.5)
    load, out = time.time() - t0, []
    for x in rows:
        t = time.perf_counter()
        r = requests.post("http://127.0.0.1:8000/tutor", json={k: x[k] for k in
                          ("id", "subject", "language", "task", "correct_answer", "student_answer")}, timeout=60)
        sec = time.perf_counter() - t
        n = len(tok.encode(json.dumps(r.json(), ensure_ascii=False)).ids)
        a = TutorAnswer(**r.json())
        ref = " ".join([x["ref_diagnosis"], *split_hints(x["ref_hints"]), x["ref_check"]])
        out.append({"id": x["id"], "sec": sec, "tps": n / sec, "bad": problems(a, x),
                    "like": SequenceMatcher(None, a.text(), ref).ratio(), "answer": r.json()})
    stats = requests.get("http://127.0.0.1:8000/health").json()
    mem = subprocess.run("docker stats --no-stream --format '{{.MemUsage}}' speed", shell=True, capture_output=True, text=True).stdout.strip()
    return load, out, stats, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="tutor")
    ap.add_argument("--models", required=True)
    ap.add_argument("--variants", default="plain")
    ap.add_argument("--csv", default="data/check.csv")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="speed.json")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))[:a.limit]
    tok = Tokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    table, full = [], {}
    for pair in a.models.split(","):
        name, path = pair.split("=")
        for v in a.variants.split(","):
            load, res, stats, mem = run(a.image, path, *VARIANTS[v], rows, tok)
            med = statistics.median
            line = (f"| {name} {v} | {med(r['tps'] for r in res):.1f} | {med(r['tps'] for r in res[:30]):.1f} | "
                    f"{med(r['tps'] for r in res[-30:]):.1f} | {statistics.mean(r['sec'] for r in res):.2f} | "
                    f"{max(r['sec'] for r in res):.1f} | {load:.0f} | {sum(bool(r['bad']) for r in res)} | "
                    f"{statistics.mean(r['like'] for r in res):.3f} | {mem} | {stats.get('stats', stats)} |")
            print(line, flush=True)
            table.append(line)
            full[f"{name}-{v}"] = res
    head = ("| Вариант | Токенов/с | первые 30 | последние 30 | Среднее, с | Макс, с | Загрузка, с | Брак | Похожесть на эталон | Память | Ответы |\n"
            + "| --- " * 11 + "|\n")
    Path("SPEED.md").write_text(head + "\n".join(table) + "\n", encoding="utf-8")
    Path(a.out).write_text(json.dumps(full, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
