"""Paired analysis of the v0.2 results on the 1,000 test comments the LLMs saw.

For the two Naive Bayes models (trained on the seed-17 training split) and the two LLMs:
- macro-F1 on clean text, and the paired drop under variant_swap and drop_vowels with 95% bootstrap intervals;
- prediction flips: the share of comments whose predicted label changes when only the spelling changes;
- the paired difference in clean macro-F1 between each LLM and word Naive Bayes.
Also reports how many of the 1,000 comments variant_swap actually changes.

    python3 scripts/analyse_v02.py --data data/raw/roman_urdu.csv
Writes results/v0.2/paired_1000.csv and results/v0.2/paired_1000.md. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from llm_baseline import sample_test  # noqa: E402
from roman_robust.core import load_csv, split_rows  # noqa: E402
from roman_robust.study import MODELS, apply, deduplicate  # noqa: E402

LABELS = ("negative", "neutral", "positive")
CONDS = ("variant_swap", "drop_vowels")


def macro_f1(y, p):
    """Macro-F1 over the three true classes; an unparsed answer counts as wrong."""
    f = []
    for c in LABELS:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f) / 3


def boot(y, a, b, idx_sets):
    """95% interval of macro_f1(y, a) - macro_f1(y, b) over the same resamples."""
    d = sorted(macro_f1([y[i] for i in s], [a[i] for i in s]) - macro_f1([y[i] for i in s], [b[i] for i in s])
               for s in idx_sets)
    return d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/roman_urdu.csv")
    ap.add_argument("--runs", default="results/v0.2/llm_runs.jsonl")
    ap.add_argument("--out", default="results/v0.2")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--extra", nargs="*", default=[], help="prediction CSVs from train_transformer.py (one model per seed)")
    ap.add_argument("--name", default="paired_1000", help="output file stem")
    a = ap.parse_args(argv)

    items = sample_test(a.data, 1000)               # (test_index, text, label), the LLM sample
    rows, _ = deduplicate(load_csv(a.data))
    train, _ = split_rows(rows, seed=17)
    ids = [i for i, _, _ in items]
    y = [lab for _, _, lab in items]
    texts = {c: [apply(c, t) for _, t, _ in items] for c in ("clean",) + CONDS}
    changed = sum(s != t for s, t in zip(texts["clean"], texts["variant_swap"]))

    preds = {}
    for name, make in MODELS.items():
        m = make()
        m.fit(train)
        preds[name] = {c: m.predict(texts[c]) for c in texts}
    llm = {}
    for line in Path(a.runs).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        llm.setdefault(r["model"], {}).setdefault(r["condition"], {})[r["test_index"]] = (r["label"], r["pred"])
    for model, conds in llm.items():
        for c, d in conds.items():
            if [d[i][0] for i in ids] != y:
                raise SystemExit(f"{model} {c}: test sample or labels differ from this data file")
        preds[model] = {c: [conds[c][i][1] for i in ids] for c in conds}

    for path in a.extra:
        tag = Path(path).name.replace("_preds.csv", "")
        by = {}
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                by.setdefault(f"{tag}-seed{r['seed']}", {}).setdefault(r["condition"], {})[int(r["test_index"])] = (r["label"], r["pred"])
        for model, conds in by.items():
            if [conds["clean"][i][0] for i in ids] != y:
                raise SystemExit(f"{model}: labels differ from this data file")
            preds[model] = {c: [conds[c][i][1] for i in ids] for c in ("clean",) + CONDS}

    rng = random.Random(17)
    sets = [[rng.randrange(len(y)) for _ in y] for _ in range(a.boot)]
    out = []
    for model, p in preds.items():
        row = {"model": model, "n": len(y), "clean_macro_f1": round(macro_f1(y, p["clean"]), 4)}
        for c in CONDS:
            lo, hi = boot(y, p["clean"], p[c], sets)
            row[f"{c}_drop"] = round(macro_f1(y, p["clean"]) - macro_f1(y, p[c]), 4)
            row[f"{c}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
            row[f"{c}_flips"] = round(sum(u != v for u, v in zip(p["clean"], p[c])) / len(y), 4)
        if model not in MODELS:
            lo, hi = boot(y, p["clean"], preds["word_nb"]["clean"], sets)
            row["minus_word_nb_clean"] = round(macro_f1(y, p["clean"]) - macro_f1(y, preds["word_nb"]["clean"]), 4)
            row["minus_word_nb_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        out.append(row)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in out for k in r))
    with open(Path(a.out) / f"{a.name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    md = [f"Same {len(y)} seed-17 test comments for every model; variant_swap changes {changed} of them.", "",
          "| Model | Clean macro-F1 | Drop, variant_swap [95% CI] | Labels flipped | Drop, drop_vowels [95% CI] | Labels flipped |",
          "|---|---|---|---|---|---|"]
    for r in out:
        md.append(f"| {r['model']} | {r['clean_macro_f1']:.3f} | {r['variant_swap_drop']:+.3f} {r['variant_swap_ci']} "
                  f"| {100 * r['variant_swap_flips']:.1f}% | {r['drop_vowels_drop']:+.3f} {r['drop_vowels_ci']} "
                  f"| {100 * r['drop_vowels_flips']:.1f}% |")
    md += ["", "Minus word Naive Bayes, clean text (same comments):", ""]
    md += [f"- {r['model']}: {r['minus_word_nb_clean']:+.3f} {r['minus_word_nb_ci']}" for r in out if "minus_word_nb_clean" in r]
    (Path(a.out) / f"{a.name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
