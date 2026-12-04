"""Zero-shot LLM baseline through a local Ollama server (v0.2).

Uses the same de-duplicated data and the same seed-17 test split as the study,
takes a stratified sample of test comments (default 1,000), and asks each model
for one label under three conditions: clean, variant_swap and drop_vowels.
Every answer is appended to results/v0.2/llm_runs.jsonl, so the script can be
stopped and restarted. Standard library only.

    python scripts/llm_baseline.py --data data/raw/roman_urdu.csv --models qwen2.5:7b llama3.1:8b
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roman_robust.core import load_csv, metrics, split_rows  # noqa: E402
from roman_robust.study import apply, deduplicate  # noqa: E402

CONDITIONS = ("clean", "variant_swap", "drop_vowels")
LABELS = ("positive", "negative", "neutral")
PROMPT = ("Classify the sentiment of this Roman Urdu comment as positive, negative or neutral.\n"
          "Reply with exactly one word: positive, negative or neutral.\n\nComment: {text}")


def sample_test(csv_path: str, n: int, seed: int = 17):
    rows, _ = deduplicate(load_csv(csv_path))
    _, test = split_rows(rows, seed=seed)
    by = defaultdict(list)
    for i, (x, y) in enumerate(test):
        by[y].append((i, x, y))
    rng = random.Random(seed)
    out = []
    for y in sorted(by):
        k = round(n * len(by[y]) / len(test))
        out += rng.sample(by[y], min(k, len(by[y])))
    return sorted(out)


def parse_label(reply: str) -> str:
    text = reply.strip().lower()
    for lab in LABELS:
        if text.startswith(lab):
            return lab
    hits = [lab for lab in LABELS if lab in text]
    return hits[0] if len(hits) == 1 else "unparsed"


def ollama(model: str, prompt: str, host: str) -> str:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                       "options": {"temperature": 0, "seed": 42, "num_predict": 8}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as f:
        return json.load(f)["message"]["content"]


def summarise(path: Path) -> list:
    groups = defaultdict(lambda: ([], []))
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        y, p = groups[(r["model"], r["condition"])]
        y.append(r["label"])
        p.append(r["pred"])
    rows = []
    for (model, cond), (y, p) in sorted(groups.items()):
        m = metrics(y, p)
        rows.append({"model": model, "condition": cond, "n": len(y), "accuracy": round(m["accuracy"], 4),
                     "macro_f1": round(sum(m["per_class_f1"].get(c, 0) for c in LABELS) / 3, 4),
                     "unparsed": sum(x == "unparsed" for x in p)})
    return rows


def main(argv=None, chat=ollama):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/roman_urdu.csv")
    ap.add_argument("--models", nargs="+", default=["qwen2.5:7b", "llama3.1:8b"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results/v0.2")
    ap.add_argument("--host", default="http://localhost:11434")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = out / "llm_runs.jsonl"
    done = set()
    if runs.exists():
        for line in runs.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["model"], r["condition"], r["test_index"]))
    items = sample_test(a.data, a.n)
    total = len(a.models) * len(CONDITIONS) * len(items)
    print(f"{len(items)} test comments x {len(CONDITIONS)} conditions x {len(a.models)} models = {total} calls; {len(done)} already done")
    t0, k = time.time(), 0
    with runs.open("a", encoding="utf-8") as fh:
        for model in a.models:
            for cond in CONDITIONS:
                for idx, text, label in items:
                    if (model, cond, idx) in done:
                        continue
                    reply = chat(model, PROMPT.format(text=apply(cond, text)), a.host)
                    fh.write(json.dumps({"model": model, "condition": cond, "test_index": idx, "label": label,
                                         "pred": parse_label(reply), "reply": reply[:40]}, ensure_ascii=False) + "\n")
                    fh.flush()
                    k += 1
                    if k % 100 == 0:
                        rate = (time.time() - t0) / k
                        print(f"[{len(done) + k}/{total}] {model} {cond}  ~{rate * (total - len(done) - k) / 60:.0f} min left", flush=True)
    summary = summarise(runs)
    import csv
    with (out / "llm_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
