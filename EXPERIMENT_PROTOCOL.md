# Experiment protocol

1. Download the UCI Roman Urdu Data Set from the official UCI landing page and preserve the downloaded file unchanged in `data/raw/` (the raw directory is git-ignored).
2. Record SHA-256, download date, exact filename, and dataset metadata in your experiment log.
3. Run `roman-robust --data data/raw/roman_urdu.csv --output results/uci-seed17.json --seed 17`.
4. Repeat with seeds 17, 29, 43, 71, and 101. Keep all outputs and report mean and standard deviation across seeds.
5. Before publication, implement duplicate-aware grouping and paired bootstrap intervals as specified in `METHODOLOGY.md`; the v0.1.0 CLI does not yet provide those analyses.
6. Manually inspect at least 100 perturbed examples, stratified by transformation and sentiment, to estimate label-preservation errors.

Do not use the tiny bundled fixture for scientific claims. Do not compare against results copied from papers unless dataset, split, preprocessing, and metric are demonstrably comparable.
