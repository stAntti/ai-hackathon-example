"""LoRA-дообучение Qwen3.5-0.8B и слияние весов. Запускается из kaggle/train.ipynb.

Промпт берётся из app/tutor.py — тот же, что видит модель в контейнере.
check.csv в обучение не попадает.
"""

import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: E402

from app.tutor import TutorAnswer, build_messages, problems, reference_text, split_hints  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/kaggle/working/merged")
ap.add_argument("--base", default="/kaggle/tmp/base")
ap.add_argument("--init", default="", help="доучивать уже обученную модель из этой папки")
ap.add_argument("--epochs", type=float, default=1.5)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--micro", type=int, default=4, help="сколько примеров одновременно в памяти GPU")
ap.add_argument("--hours", type=float, default=2.0, help="предел времени обучения")
ap.add_argument("--smoke", action="store_true", help="два шага: проверить, что всё запускается")
a = ap.parse_args()

random.seed(14)
torch.manual_seed(14)
base = a.init or snapshot_download("Qwen/Qwen3.5-0.8B", local_dir=a.base)
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32).cuda()
model.config.use_cache = False
# без этого обратный проход через линейное внимание не влезает в 15 ГБ T4
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

def load(name):
    return list(csv.DictReader((ROOT / "data" / name).open(encoding="utf-8-sig")))


# 4 из 5 закрытых задач — на темы train.csv, поэтому эти записи модель видит чаще.
# Из шаблонной синтетики берём часть: нестандартные ответы ученика целиком, остальное — выборкой.
train, synth, fable = load("train.csv"), load("synth.csv"), load("synth_fable.csv")
pick = random.Random(14)
rows = train * 2 + synth[-260:] + pick.sample(synth[:-260], 540) + fable
if a.init:  # доучивание: непривычные вопросы по темам хакатона, плюс старое, чтобы не забыть
    rows = load("synth_hard.csv") * 2 + pick.sample(train, 500) + [x for x in fable if x["language"] == "kk"]
data, skipped = [], 0
for x in rows:
    ref = TutorAnswer(x["ref_diagnosis"], split_hints(x["ref_hints"])[:4], x["ref_check"])
    if {"leak", "language"} & set(problems(ref, x)):
        skipped += 1
        continue
    prompt = tok.apply_chat_template(build_messages(x), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    r = tok(reference_text(x) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(p) + len(r) <= 640:
        data.append((p, r))
print(f"примеров {len(data)}, отброшено {skipped}, средняя длина {sum(len(p) + len(r) for p, r in data) / len(data):.0f}", flush=True)

if a.smoke:  # худший случай по памяти: самые длинные примеры
    data = sorted(data, key=lambda d: -len(d[0]) - len(d[1]))[:a.batch * 2]

leafs = {n.split(".")[-1] for n, m in model.named_modules()
         if isinstance(m, torch.nn.Linear) and "visual" not in n and "lm_head" not in n}
names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "visual" not in n and "lm_head" not in n]
print("слои LoRA:", sorted(leafs), len(names))
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0.05, target_modules=names))
model.print_trainable_parameters()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
scaler = torch.amp.GradScaler("cuda", init_scale=256)
pad = tok.pad_token_id if tok.pad_token_id is not None else 0


def batches():
    """Случайный порядок, но рядом примеры похожей длины — меньше пустой набивки."""
    idx = list(range(len(data)))
    random.shuffle(idx)
    big = a.batch * 40
    out = []
    for i in range(0, len(idx), big):
        part = sorted(idx[i:i + big], key=lambda j: len(data[j][0]) + len(data[j][1]))
        out += [part[k:k + a.batch] for k in range(0, len(part), a.batch)]
    random.shuffle(out)
    return out


def loss_sum(b):
    """Ошибка только по токенам ответа: логиты на весь словарь (248 тыс.) для промпта не влезают в T4."""
    n = max(len(data[j][0]) + len(data[j][1]) for j in b)
    ids = torch.full((len(b), n), pad)
    lab = torch.full((len(b), n), -100)
    att = torch.zeros((len(b), n), dtype=torch.long)
    for k, j in enumerate(b):
        p, r = data[j]
        ids[k, :len(p) + len(r)] = torch.tensor(p + r)
        lab[k, len(p):len(p) + len(r)] = torch.tensor(r)
        att[k, :len(p) + len(r)] = 1
    core = model.base_model.model
    with torch.autocast("cuda", dtype=torch.float16):
        hidden = core.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state[:, :-1]
        target = lab[:, 1:].cuda()
        keep = target != -100
        logits = core.lm_head(hidden[keep])
    return torch.nn.functional.cross_entropy(logits.float(), target[keep], reduction="sum")


steps = 2 if a.smoke else math.ceil(len(data) / a.batch * a.epochs)
warm, step, t0 = max(1, steps // 20), 0, time.time()
model.train()
log = []
while step < steps:
    for b in batches():
        if step >= steps:
            break
        lr = a.lr * (min(1, (step + 1) / warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
        # не успеваем по времени — плавно завершаем
        if time.time() - t0 > a.hours * 3600:
            print("лимит времени, останавливаемся на шаге", step)
            step = steps
            break
        for g in opt.param_groups:
            g["lr"] = lr
        total = sum(len(data[j][1]) for j in b)
        loss = 0.0
        for i in range(0, len(b), a.micro):
            part = loss_sum(b[i:i + a.micro]) / total
            scaler.scale(part).backward()
            loss += part.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        log.append(loss)
        if step % 20 == 0 or step <= 2:
            el = time.time() - t0
            print(f"шаг {step}/{steps} память {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} ГБ loss {sum(log[-20:]) / len(log[-20:]):.4f} "
                  f"прошло {el / 60:.1f} мин, осталось ~{el / step * (steps - step) / 60:.0f} мин", flush=True)
if not math.isfinite(log[-1]):
    raise SystemExit("loss = nan, обучение не удалось")

# Слияние: берём исходный чекпойнт и подменяем только изменённые тензоры —
# так структура файла гарантированно та, которую понимает конвертер llama.cpp.
model.save_pretrained(a.out + "_lora")  # сам адаптер — на случай сбоя при слиянии
merged = model.merge_and_unload()
tmp, out = Path(a.out + "_tmp"), Path(a.out)
merged.save_pretrained(tmp)
new = {}
for s in tmp.glob("*.safetensors"):
    new.update(load_file(s))
out.mkdir(parents=True, exist_ok=True)
changed = matched = 0
for s in Path(base).iterdir():
    if s.suffix == ".safetensors":
        t = load_file(s)
        for k in t:
            if k in new and new[k].shape == t[k].shape:
                matched += 1
                v = new[k].to(t[k].dtype)
                changed += int(not torch.equal(v, t[k]))
                t[k] = v
        save_file(t, out / s.name, metadata={"format": "pt"})
    elif s.is_file():
        shutil.copy(s, out / s.name)
if matched < 300:
    print("имена после обучения:", sorted(new)[:5], "\nимена в исходной модели:", sorted(t)[:5])
print("совпало имён:", matched, "изменено тензоров:", changed, "из слоёв LoRA:", len(names))
assert changed >= len(names) * 0.9, "веса не подменились: имена тензоров не совпали"
shutil.rmtree(tmp)
(out / "train_log.json").write_text(json.dumps({"loss": log, "examples": len(data)}))
