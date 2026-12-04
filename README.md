# ROMAN-ROBUST: Roman Urdu Spelling Robustness

Version `0.1.0`

**A reproducible benchmark for spelling robustness in Roman Urdu sentiment classification.**

## Research question
How much does a lightweight character n-gram sentiment classifier degrade under deterministic Roman Urdu orthographic perturbations, and which transformations cause the largest performance loss?

## Why this is distinct
This is not a hate-speech classifier, medical evidence system, or generic agent orchestration benchmark. It studies robustness of Roman Urdu sentiment classification under controlled spelling transformations. The proposed contribution is a reproducible stress-test protocol; novelty is a hypothesis, not an established claim.

## Architecture
A small, transparent agentic workflow coordinates four auditable roles:
1. DatasetAuditAgent: class counts, duplicate-text groups and basic integrity checks.
2. ExperimentAgent: deterministic stratified split, character 3-gram Naive Bayes baseline, clean and perturbed evaluation.
3. QualityAgent: validates metric ranges and reports the worst stress condition.
4. CLI coordinator: runs the workflow and writes a JSON report.

These are deterministic software agents, not autonomous LLM agents. The baseline uses only Python's standard library. No cloud service or API key is required.

## Quick start
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
pytest -q
roman-robust --data data/sample/sample.csv --output results/sample-report.json
```

The bundled sample is tiny and illustrative only. **Do not cite its scores as research results.**

## Obtain the research dataset
The UCI Roman Urdu Data Set contains 20,000 sentiment-labelled records and is licensed CC BY 4.0. Dataset DOI: https://doi.org/10.24432/C58325. Review the UCI record and download its CSV manually from https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set . Save the file as `data/raw/roman_urdu.csv`, then run:
```bash
roman-robust --data data/raw/roman_urdu.csv --output results/uci-report.json --seed 17
```
The loader accepts text/comment/review and sentiment/label columns. Verify the downloaded file's schema before running. The project does not redistribute UCI data.

## Experimental protocol
- Baseline: multinomial Naive Bayes over character 3-gram counts, Laplace smoothing 0.5.
- Split: stratified per-label random split, 75/25, seed 17. For publication-grade work, add repeated seeds and confidence intervals.
- Metrics: accuracy, macro-F1 and per-class F1.
- Stress suites: repeated-letter reduction, internal-vowel deletion, spacing changes, uppercase conversion and adjacent-character transposition.
- Report: clean-vs-stress performance and maximum macro-F1 drop.
- No calibration score is emitted: the baseline exposes hard labels, not probabilities. Do not interpret this as calibrated confidence.

## Data dictionary
| Field | Meaning |
|---|---|
| comment / review / text | Roman Urdu or code-mixed input sentence |
| sentiment / label | positive, negative or neutral class |

## Limitations and next experiments
- UCI source record describes 20,000 examples; inspect exact downloaded snapshot and class distribution.
- Random split does not establish cross-platform, temporal or author-independent generalisation.
- Perturbations are controlled stress transformations, not a validated model of all human spelling variation.
- The benchmark currently uses one classical baseline; add word-level TF-IDF, word+character models and a pretrained multilingual baseline only after recording versions and compute costs.
- Run multiple seeds, paired bootstrap confidence intervals, class-wise error analysis and a human-reviewed perturbation set before making publication claims.
- This is a research benchmark, not a production sentiment or content-moderation system.

## Ethics
The upstream corpus originates from user-generated review/comment text. Follow UCI terms and attribution; avoid republishing raw examples unnecessarily. Do not infer protected traits or use sentiment outputs for consequential decisions.

## Sources
- Sharf, Z. (2017). Roman Urdu Data Set. UCI Machine Learning Repository. https://doi.org/10.24432/C58325 (CC BY 4.0; 20,000 records).
- UCI dataset record: https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set
- Dataset background and metadata are provided by UCI; the stress-test design in this repository is an independently authored experimental protocol.

## Reproducibility
Python >=3.9, standard-library runtime, fixed default seed 17. Save the exact source CSV snapshot and its SHA-256 alongside results before reporting experiments. Do not claim external validation from a single random split.
