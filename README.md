# ROMAN-ROBUST: Roman Urdu Spelling Robustness

[![tests](https://github.com/MHKhan50/roman-urdu-spelling-robustness/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/roman-urdu-spelling-robustness/actions/workflows/tests.yml)

Version `0.2.0`

**A reproducible benchmark for spelling robustness in Roman Urdu sentiment classification.**

## Research question
Roman Urdu has no standard spelling ("nahi", "nai", "nhi"; "bohat", "bahut", "bht"). Do sentiment models, from simple
Naive Bayes to 7–8B instruction-tuned LLMs, give the same answer when only the spelling of a comment changes?

## v0.2 results (December 2026)

**Data.** UCI Roman Urdu Data Set (Sharf, 2017; CC BY 4.0), 20,116 rows. Exact duplicate comments merged and 28 comments
with conflicting labels dropped: 19,490 comments (positive 5,810, neutral 8,446, negative 5,234). Archive SHA-256 in
[`results/v0.2/SOURCE.json`](results/v0.2/SOURCE.json).

**Spelling variants.** 35 hand-written groups of common spellings of the same word
([`variants.py`](src/roman_robust/variants.py)); they cover 18.1% of all tokens. `variant_swap` replaces every listed
word by another spelling from its group, the closest thing here to a different person typing the same comment.
The five typing perturbations of v0.1 are kept as synthetic stress tests.

### 1. Classical models, five splits

Macro-F1, mean ± SD over five stratified 75/25 splits (seeds 17–21); drop from clean text in brackets
([`summary.csv`](results/v0.2/summary.csv)); 95% paired bootstrap intervals for seed 17 in
[`bootstrap_drops.csv`](results/v0.2/bootstrap_drops.csv).

| Model | Clean | variant_swap | swap_adjacent | drop_vowels |
|---|---|---|---|---|
| Character 3-gram Naive Bayes | 0.571 ± 0.009 | 0.564 (0.007) | 0.513 (0.058) | 0.430 (0.141) |
| Word Naive Bayes | 0.620 ± 0.003 | 0.621 (−0.000) | 0.562 (0.058) | 0.423 (0.197) |
| Word Naive Bayes, normalised text | 0.627 ± 0.003 | 0.627 (0.000)* | 0.560 (0.067) | 0.432 (0.195) |

![Accuracy under spelling noise](figures/accuracy_under_noise.png)

\* Zero by construction: the normaliser maps every spelling in a group to the same form, so it undoes `variant_swap`
exactly. Upper-casing and extra spaces also change nothing (drop 0.000), because both models lower-case and split on
whitespace; these conditions test the pre-processing, not the model.

### 2. Same 1,000 test comments: Naive Bayes against zero-shot LLMs

A stratified sample of 1,000 comments from the seed-17 test split; `variant_swap` changes the text of 733 of them.
LLMs run locally through Ollama at temperature 0 with a one-word answer
([`llm_baseline.py`](scripts/llm_baseline.py)); 4 of 6,000 answers were refusals and count as wrong.
Paired 95% bootstrap intervals, 2,000 resamples ([`paired_1000.md`](results/v0.2/paired_1000.md)).

| Model | Clean macro-F1 | Drop, variant_swap | Labels flipped by variant_swap | Drop, drop_vowels | Labels flipped by drop_vowels |
|---|---|---|---|---|---|
| Character 3-gram NB | 0.576 | 0.006 [−0.011, 0.025] | 10.4% | 0.118 [0.080, 0.154] | 45.2% |
| Word NB | 0.633 | 0.001 [−0.018, 0.019] | 9.5% | 0.212 [0.174, 0.250] | 48.8% |
| qwen2.5:7b (zero-shot) | 0.589 | 0.015 [−0.003, 0.032] | 6.9% | 0.156 [0.118, 0.194] | 31.8% |
| llama3.1:8b (zero-shot) | 0.594 | 0.016 [−0.002, 0.034] | 10.0% | 0.158 [0.123, 0.194] | 41.2% |

On clean text both LLMs are below word Naive Bayes trained on this data: qwen2.5:7b −0.044 [−0.088, −0.003],
llama3.1:8b −0.040 [−0.080, −0.000].

### What v0.2 shows
1. **Realistic spelling variation does not lower average scores** for any of the four models: every macro-F1 drop
   under `variant_swap` is below 0.02 and every interval includes zero.
2. **But it changes individual answers.** Swapping spellings alone flips the predicted label for 7–10% of comments,
   for every model. Gains and losses cancel in the average, so macro-F1 hides this instability; robustness should be
   reported as consistency (label flips), not only as a score drop.
3. **Synthetic noise is far harsher than real variation.** Deleting inner vowels costs 0.12–0.21 macro-F1 and
   flips 32–49% of labels; adjacent-letter swaps cost about 0.06. Results from such stress tests should not be read as
   the cost of real Roman Urdu spelling.
4. **The normaliser helps a little** (word NB 0.620 → 0.627 on clean text) and makes the model fully consistent on the
   listed variants, but only for the words it lists.
5. **Zero-shot 7–8B LLMs do not beat a word-count model trained on the same data** on this task.

### Limitations
- One data set, one task (three-class sentiment), random splits; the corpus contains identical comments with conflicting labels (28 dropped), so label noise limits every model.
- `variant_swap` uses the author's 35-group list. A few groups contain spellings that are also other words
  ("main" = "I" and also a spelling of "mein" = "in"; "or", "he" and "me" are also English words in code-mixed text),
  so a small part of each swap can change meaning. Variants outside the list are not tested.
- The training data already contain many of these spellings, which helps the Naive Bayes models stay stable; a
  model trained on one spelling style and tested on another is not studied here.
- LLMs were tested zero-shot with one prompt; a fine-tuned multilingual transformer is not yet included.

### Reproduce
```bash
python3 scripts/fetch_uci.py                                   # UCI archive, checks SHA-256
PYTHONPATH=src python3 -m roman_robust.cli --data data/raw/roman_urdu.csv --study results/v0.2
python3 scripts/llm_baseline.py --data data/raw/roman_urdu.csv --models qwen2.5:7b llama3.1:8b --n 1000   # Ollama
python3 scripts/analyse_v02.py --data data/raw/roman_urdu.csv
```
Standard library only (Python ≥ 3.9); the LLM step needs a local Ollama server.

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

## v0.1 protocol (single baseline, kept for comparison)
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

## Ethics
The upstream corpus originates from user-generated review/comment text. Follow UCI terms and attribution; avoid republishing raw examples unnecessarily. Do not infer protected traits or use sentiment outputs for consequential decisions.

## Sources
- Sharf, Z. (2017). Roman Urdu Data Set. UCI Machine Learning Repository. https://doi.org/10.24432/C58325 (CC BY 4.0; 20,000 records).
- UCI dataset record: https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set
- Dataset background and metadata are provided by UCI; the stress-test design in this repository is an independently authored experimental protocol.

## Reproducibility
Python >=3.9, standard-library runtime, fixed default seed 17. Save the exact source CSV snapshot and its SHA-256 alongside results before reporting experiments. Do not claim external validation from random splits of one corpus.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
