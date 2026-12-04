Same 1000 seed-17 test comments for every model; variant_swap changes 733 of them.

| Model | Clean macro-F1 | Drop, variant_swap [95% CI] | Labels flipped | Drop, drop_vowels [95% CI] | Labels flipped |
|---|---|---|---|---|---|
| char3_nb | 0.576 | +0.006 [-0.0112, 0.0246] | 10.4% | +0.118 [0.0804, 0.1541] | 45.2% |
| word_nb | 0.633 | +0.001 [-0.0177, 0.0192] | 9.5% | +0.212 [0.1736, 0.2502] | 48.8% |
| qwen2.5:7b | 0.589 | +0.015 [-0.0028, 0.0322] | 6.9% | +0.156 [0.1184, 0.1935] | 31.8% |
| llama3.1:8b | 0.594 | +0.016 [-0.0023, 0.0344] | 10.0% | +0.158 [0.1227, 0.1935] | 41.2% |

LLM minus word Naive Bayes, clean text (same comments):

- qwen2.5:7b: -0.044 [-0.0884, -0.0027]
- llama3.1:8b: -0.040 [-0.0801, -0.0003]
