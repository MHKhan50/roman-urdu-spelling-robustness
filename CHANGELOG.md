# Changelog

## 0.2.0 (December 2026)
- Study on the full UCI Roman Urdu Data Set: de-duplication, five seeds, word and character Naive Bayes, paired
  bootstrap intervals (`roman_robust.study`, `--study`).
- 35 groups of common Roman Urdu spellings, `variant_swap` condition and a normaliser (`roman_robust.variants`).
- Zero-shot LLM baseline through local Ollama (`scripts/llm_baseline.py`).
- Paired comparison of all models on the same 1,000 test comments, with label-flip rates (`scripts/analyse_v02.py`).
- Results in `results/v0.2/`.

## 0.1.0
- Character 3-gram Naive Bayes baseline and five synthetic typing perturbations.
