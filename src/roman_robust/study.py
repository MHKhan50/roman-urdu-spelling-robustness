"""v0.2 study: spelling robustness on the full UCI Roman Urdu data set.

Design
- Data: exact-duplicate comments are merged; comments that appear with
  different labels are dropped (they cannot be scored fairly).
- Models: character 3-gram Naive Bayes (v0.1 baseline) and word unigram Naive Bayes.
- Test conditions: clean text, five synthetic typing perturbations from v0.1,
  and ``variant_swap`` (every known word replaced by another common spelling).
- Mitigation: the same models trained and tested on normalised text.
- Repeats: five stratified 75/25 splits (seeds 17..21); mean and SD over seeds.
- Uncertainty: for seed 17, paired bootstrap 95% intervals for the macro-F1
  drop from clean to each condition (resampling test comments).
Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .core import CharNgramNB, load_csv, metrics, perturb, split_rows, tokens
from .variants import coverage, normalise, swap_variants

CONDITIONS = ("clean", "repeat", "drop_vowels", "spacing", "case", "swap_adjacent", "variant_swap")
SEEDS = (17, 18, 19, 20, 21)


class WordNB(CharNgramNB):
    """Multinomial Naive Bayes over lower-cased word unigrams."""

    def features(self, text):
        return Counter(tokens(text))


MODELS = {"char3_nb": lambda: CharNgramNB(n=3), "word_nb": lambda: WordNB(n=1)}


def apply(condition: str, text: str) -> str:
    if condition == "clean":
        return text
    if condition == "variant_swap":
        return swap_variants(text)
    return perturb(text, condition)


def deduplicate(rows: Sequence[Tuple[str, str]]) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    by_text: Dict[str, Counter] = defaultdict(Counter)
    first: Dict[str, str] = {}
    for text, label in rows:
        key = " ".join(text.lower().split())
        by_text[key][label] += 1
        first.setdefault(key, text)
    kept, conflicting = [], 0
    for key, labels in by_text.items():
        if len(labels) > 1:
            conflicting += 1
            continue
        kept.append((first[key], next(iter(labels))))
    stats = {"rows_in": len(rows), "unique_texts": len(by_text), "conflicting_label_texts_dropped": conflicting,
             "rows_kept": len(kept)}
    return kept, stats


def macro_f1_from(pairs: Sequence[Tuple[str, str]]) -> float:
    return metrics([a for a, _ in pairs], [b for _, b in pairs])["macro_f1"]


def bootstrap_drop(y: List[str], clean: List[str], other: List[str], n_boot: int = 500, seed: int = 0) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(y)
    drops = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yy = [y[i] for i in idx]
        drops.append(metrics(yy, [clean[i] for i in idx])["macro_f1"] - metrics(yy, [other[i] for i in idx])["macro_f1"])
    drops.sort()
    return drops[int(0.025 * n_boot)], drops[int(0.975 * n_boot) - 1]


def run_study(csv_path: str, out_dir: str, seeds: Sequence[int] = SEEDS, n_boot: int = 500, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(csv_path).read_bytes()
    rows, dedup = deduplicate(load_csv(csv_path))
    labels = Counter(y for _, y in rows)
    log(f"rows kept {len(rows):,} {dict(labels)}")
    results = []  # one row per model x normalised x condition x seed
    boot = []
    for seed in seeds:
        train, test = split_rows(rows, seed=seed)
        y = [lab for _, lab in test]
        for norm in (False, True):
            prep = normalise if norm else (lambda s: s)
            tr = [(prep(x), lab) for x, lab in train]
            for name, make in MODELS.items():
                model = make().fit(tr)
                preds = {}
                for cond in CONDITIONS:
                    preds[cond] = model.predict([prep(apply(cond, x)) for x, _ in test])
                    m = metrics(y, preds[cond])
                    results.append({"seed": seed, "model": name, "normalised": norm, "condition": cond,
                                    "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
                                    **{f"f1_{k}": round(v, 4) for k, v in m["per_class_f1"].items()}})
                log(f"seed {seed} {name:8s} normalised={norm!s:5s} clean F1 {results[-len(CONDITIONS)]['macro_f1']:.3f} "
                    f"variant_swap F1 {results[-1]['macro_f1']:.3f}")
                if seed == seeds[0]:
                    for cond in CONDITIONS[1:]:
                        lo, hi = bootstrap_drop(y, preds["clean"], preds[cond], n_boot=n_boot, seed=seed)
                        boot.append({"model": name, "normalised": norm, "condition": cond,
                                     "drop": round(macro_f1_from(list(zip(y, preds["clean"]))) - macro_f1_from(list(zip(y, preds[cond]))), 4),
                                     "ci_low": round(lo, 4), "ci_high": round(hi, 4)})

    # mean and SD over seeds
    groups = defaultdict(list)
    for r in results:
        groups[(r["model"], r["normalised"], r["condition"])].append(r["macro_f1"])
    summary = []
    for (model, norm, cond), vals in groups.items():
        clean = groups[(model, norm, "clean")]
        drops = [c - v for c, v in zip(clean, vals)]
        summary.append({"model": model, "normalised": norm, "condition": cond, "macro_f1_mean": round(statistics.mean(vals), 4),
                        "macro_f1_sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                        "drop_mean": round(statistics.mean(drops), 4)})

    meta = {"project": "ROMAN-ROBUST", "version": "0.2.0", "data_file": Path(csv_path).name,
            "data_sha256": hashlib.sha256(raw).hexdigest(), "dedup": dedup, "label_counts": dict(labels),
            "variant_coverage_of_tokens": round(coverage(x for x, _ in rows), 4), "seeds": list(seeds),
            "split": "stratified 75/25 per seed", "bootstrap": {"seed": seeds[0], "resamples": n_boot, "unit": "test comment"},
            "models": list(MODELS), "conditions": list(CONDITIONS)}
    _write_csv(out / "runs.csv", results)
    _write_csv(out / "summary.csv", summary)
    _write_csv(out / "bootstrap_drops.csv", boot)
    (out / "study.json").write_text(json.dumps({"meta": meta, "summary": summary, "bootstrap": boot}, indent=2), encoding="utf-8")
    log(f"wrote {out}/summary.csv, runs.csv, bootstrap_drops.csv, study.json")
    return {"meta": meta, "summary": summary, "bootstrap": boot}


def _write_csv(path: Path, rows: List[dict]) -> None:
    import csv
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
