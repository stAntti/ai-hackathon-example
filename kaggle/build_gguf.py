"""Сборка GGUF, замер вариантов квантования на CPU (4 потока, как в ТЗ) и выбор model.gguf."""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
TAG = "b13075"
ap = argparse.ArgumentParser()
ap.add_argument("--merged", default="/kaggle/working/merged")
ap.add_argument("--out", default="/kaggle/working")
ap.add_argument("--quant", default="Q4_K_M", help="какой вариант станет model.gguf")
ap.add_argument("--try-quants", default="Q4_0,Q4_K_M,Q8_0")
ap.add_argument("--limit", type=int, default=30)
a = ap.parse_args()
out, work = Path(a.out), Path("/kaggle/tmp")
work.mkdir(parents=True, exist_ok=True)


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


src = work / "llama-src"
if not src.exists():
    sh(f"git clone -q --depth 1 --branch {TAG} https://github.com/ggml-org/llama.cpp {src}")
    sh(f"{sys.executable} -m pip install -q --no-deps {src}/gguf-py")
    sh(f"mkdir -p {work}/llama && curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/llama-{TAG}-bin-ubuntu-x64.tar.gz | tar xz -C {work}/llama")
bindir = next(work.glob("llama/**/llama-server")).parent
os.environ["LD_LIBRARY_PATH"] = f"{bindir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
sh(f"{sys.executable} {src}/convert_hf_to_gguf.py {a.merged} --outtype f16 --outfile {work}/f16.gguf")

table = []
for q in a.try_quants.split(","):
    gguf = out / f"model-{q}.gguf"
    sh(f"{bindir}/llama-quantize {work}/f16.gguf {gguf} {q} > {work}/quant.log 2>&1")
    srv = subprocess.Popen([str(bindir / "llama-server"), "-m", str(gguf), "--port", "8081", "-t", "4", "-c", "4096",
                            "--parallel", "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(90):
            try:
                if requests.get("http://127.0.0.1:8081/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        sh(f"cd {ROOT} && TUTOR_RAW=1 TUTOR_BACKEND=llamacpp {sys.executable} -m bench.run_bench --limit {a.limit} --examples 4 --out {work}/res.json && cp BENCH_REPORT.md {out}/BENCH_{q}.md")
        res = json.loads((work / "res.json").read_text(encoding="utf-8"))
        lat = [x["latency"] for x in res["answers"]]
        table.append((q, gguf.stat().st_size / 1e6, res["metrics"]["json_ok"], res["metrics"]["leak"],
                      res["metrics"]["lang_ok"], statistics.median(lat)))
    except Exception as e:  # замер не должен губить уже собранную модель
        print("замер не удался:", q, e, flush=True)
    finally:
        srv.terminate()
        srv.wait()
shutil.copy(out / f"model-{a.quant}.gguf", out / "model.gguf")
print("\n| Квантование | МБ | JSON | Утечки | Язык | Медиана, с |\n| --- | --- | --- | --- | --- | --- |")
for t in table:
    print(f"| {t[0]} | {t[1]:.0f} | {t[2]:.0%} | {t[3]:.0%} | {t[4]:.0%} | {t[5]:.2f} |")
print("\nmodel.gguf =", a.quant)
