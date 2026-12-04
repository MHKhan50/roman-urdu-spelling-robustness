# Methodology and preregistered protocol (v0.1.0)

## Hypothesis
H1: Roman Urdu sentiment classification performance will vary by orthographic perturbation type, with character-level features potentially reducing (but not eliminating) sensitivity to spelling changes.

## Primary outcome
Macro-F1 on the clean held-out test set and each transformed counterpart. Primary robustness summary: clean macro-F1 minus the lowest perturbation macro-F1. This is a descriptive benchmark statistic, not a causal estimate.

## Leakage controls
Deduplicate exact normalized texts before splitting in a future confirmatory version; group near-duplicates and any available author/source IDs before splitting. The current baseline reports duplicate groups but does not remove them or perform group splitting. Therefore results may be optimistic if duplicates cross splits.

## Statistical plan for v0.2
Use at least 5 fixed seeds; paired bootstrap over test examples for clean-vs-stress differences; report 95% intervals and class-wise confusion matrices. Keep a frozen test set for model selection. Human-review a sample of transformed strings for label preservation.

## Agent trace
Each deterministic agent emits a defined artifact: dataset audit, experiment metrics, quality audit. The JSON report is the trace. There is no hidden model reasoning or external action.
