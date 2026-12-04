"""Fine-tune a multilingual transformer (default XLM-R base) on the ROMAN-ROBUST seed-17 split (v0.3).

Same de-duplicated data and the same seed-17 train/test split as the v0.2 study. 10% of the training split
(stratified, fixed seed) is held out to choose the epoch; the test split is used only once per seed.
Every test comment is scored clean and under each perturbation, and every prediction is written to
<out>/<tag>_preds.csv, so flips and paired intervals can be computed against the v0.2 models.

    python3 scripts/train_transformer.py --data data/raw/roman_urdu.csv --seeds 1 2 3
Needs torch and transformers (a GPU strongly advised).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roman_robust.core import load_csv, split_rows  # noqa: E402
from roman_robust.study import apply, deduplicate  # noqa: E402

LABELS = ["negative", "neutral", "positive"]
CONDITIONS = ["clean", "variant_swap", "swap_adjacent", "drop_vowels"]


def macro_f1(y, p):
    f = []
    for c in LABELS:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f) / 3


def train_val(train, frac=0.1, seed=1234):
    by = defaultdict(list)
    for row in train:
        by[row[1]].append(row)
    rng = random.Random(seed)
    tr, va = [], []
    for lab in sorted(by):
        items = list(by[lab])
        rng.shuffle(items)
        k = int(round(len(items) * frac))
        va += items[:k]
        tr += items[k:]
    rng.shuffle(tr)
    return tr, va


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/roman_urdu.csv")
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--tag", default="xlmr")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--out", default="results/v0.3")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many training comments")
    a = ap.parse_args(argv)

    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    rows, stats = deduplicate(load_csv(a.data))
    train_all, test = split_rows(rows, seed=17)
    tr, va = train_val(train_all)
    if a.limit:
        tr = tr[: a.limit]
    print(f"{len(rows)} comments; train {len(tr)}, validation {len(va)}, test {len(test)}")
    lab2id = {l: i for i, l in enumerate(LABELS)}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)

    def batches(texts, bs):
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
            yield {k: v.to(dev) for k, v in enc.items()}

    @torch.no_grad()
    def predict(model, texts):
        model.eval()
        out = []
        for b in batches(texts, 128):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                out.append(model(**b).logits.float().argmax(-1).cpu().numpy())
        return [LABELS[i] for i in np.concatenate(out)]

    test_text = {c: [apply(c, t) for t, _ in test] for c in CONDITIONS}
    y_test = [l for _, l in test]
    changed = sum(s != t for s, t in zip(test_text["clean"], test_text["variant_swap"]))
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"{a.tag}_preds.csv"
    summary = []
    with open(pred_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "test_index", "label", "condition", "pred"])
        for seed in a.seeds:
            t0 = time.time()
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
            steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
            sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
            scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
            best, best_state, best_epoch = -1.0, None, 0
            for epoch in range(1, a.epochs + 1):
                model.train()
                order = list(range(len(tr)))
                random.Random(seed * 100 + epoch).shuffle(order)
                for i in range(0, len(order), a.batch):
                    idx = order[i:i + a.batch]
                    enc = tok([tr[j][0] for j in idx], truncation=True, max_length=a.max_len, padding=True,
                              return_tensors="pt").to(dev)
                    labels = torch.tensor([lab2id[tr[j][1]] for j in idx], device=dev)
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                        loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), labels)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                f1 = macro_f1([l for _, l in va], predict(model, [t for t, _ in va]))
                print(f"seed {seed} epoch {epoch} validation macro-F1 {f1:.4f} ({(time.time() - t0) / 60:.1f} min)")
                if f1 > best:
                    best, best_epoch = f1, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_state)
            preds = {c: predict(model, test_text[c]) for c in CONDITIONS}
            for c in CONDITIONS:
                for i, (lab, p) in enumerate(zip(y_test, preds[c])):
                    w.writerow([seed, i, lab, c, p])
            row = {"model": a.tag, "seed": seed, "best_epoch": best_epoch, "val_macro_f1": round(best, 4)}
            for c in CONDITIONS:
                row[f"{c}_macro_f1"] = round(macro_f1(y_test, preds[c]), 4)
                if c != "clean":
                    row[f"{c}_flips"] = round(sum(u != v for u, v in zip(preds["clean"], preds[c])) / len(y_test), 4)
            row["minutes"] = round((time.time() - t0) / 60, 1)
            print(json.dumps(row))
            summary.append(row)
            del model, opt, best_state
            if dev == "cuda":
                torch.cuda.empty_cache()
    with open(out_dir / f"{a.tag}_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    meta = {"model": a.model, "epochs": a.epochs, "lr": a.lr, "batch": a.batch, "max_len": a.max_len,
            "seeds": a.seeds, "split": "v0.2 seed-17 split; 10% of train held out for epoch choice",
            "dedup": stats, "train": len(tr), "validation": len(va), "test": len(test),
            "test_changed_by_variant_swap": changed, "torch": torch.__version__}
    (out_dir / f"{a.tag}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
