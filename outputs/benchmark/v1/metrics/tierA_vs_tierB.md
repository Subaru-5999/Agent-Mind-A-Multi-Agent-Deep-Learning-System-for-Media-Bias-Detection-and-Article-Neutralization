# Run comparison — TierA vs TierB

- Predictions A: `outputs\benchmark\v1\predictions\mapbd_v5_tierA.jsonl`
- Predictions B: `outputs\benchmark\v1\predictions\mapbd_v5.jsonl`
- Common articles: **200**, flips: **72**

## Aggregate confusion

| metric | TierA | TierB | delta |
|---|---:|---:|---:|
| accuracy | 0.5806 | 0.5948 | +0.0142 |
| precision | 0.5857 | 0.5714 | -0.0143 |
| recall | 0.5325 | 0.7368 | +0.2043 |
| f1 | 0.5578 | 0.6437 | +0.0859 |

## Per-bias-type buckets

Columns: A→correct, B→wrong / both wrong / A→wrong, B→correct / both correct.

| Bias type | N | A✓ B✗ | both ✗ | A✗ B✓ | both ✓ |
|---|---:|---:|---:|---:|---:|
| linguistic-bias | 38 | 3 | 17 | 4 | 14 |
| hate-speech | 34 | 5 | 11 | 5 | 13 |
| racial-bias | 24 | 0 | 13 | 2 | 9 |
| gender-bias | 24 | 0 | 12 | 5 | 7 |
| fake-news | 24 | 7 | 9 | 5 | 3 |
| political-bias | 24 | 4 | 7 | 3 | 10 |
| cognitive-bias | 16 | 3 | 7 | 1 | 5 |
| text-level-bias | 16 | 2 | 9 | 0 | 5 |

## First 20 flips

| article_id | bias_type | gold | TierA | TierB | score_TierA | score_TierB | outcome |
|---|---|---:|---:|---:|---:|---:|---|
| mbib_test_11389 | linguistic-bias | 1 | 0 | 1 | 0.30 | 0.77 | TierA->wrong, TierB->correct |
| mbib_test_12565 | racial-bias | 1 | 0 | None | 0.09 | 0.39 | both_wrong |
| mbib_test_13510 | hate-speech | 0 | 0 | None | 0.09 | 0.32 | TierA->correct, TierB->wrong |
| mbib_test_13742 | gender-bias | 1 | None | 1 | 0.54 | 0.59 | TierA->wrong, TierB->correct |
| mbib_test_14096 | fake-news | 0 | 0 | None | 0.09 | 0.32 | TierA->correct, TierB->wrong |
| mbib_test_15124 | fake-news | 1 | None | 1 | 0.41 | 0.67 | TierA->wrong, TierB->correct |
| mbib_test_16281 | cognitive-bias | 0 | None | 1 | 0.33 | 0.65 | both_wrong |
| mbib_test_1745 | linguistic-bias | 1 | 0 | 1 | 0.08 | 0.89 | TierA->wrong, TierB->correct |
| mbib_test_18071 | linguistic-bias | 1 | 0 | None | 0.09 | 0.53 | both_wrong |
| mbib_test_19767 | racial-bias | 0 | None | 1 | 0.52 | 0.67 | both_wrong |
| mbib_test_20 | hate-speech | 0 | 0 | 1 | 0.26 | 0.62 | TierA->correct, TierB->wrong |
| mbib_test_20319 | political-bias | 0 | 0 | 1 | 0.69 | 0.76 | TierA->correct, TierB->wrong |
| mbib_test_23125 | political-bias | 0 | 0 | None | 0.09 | 0.49 | TierA->correct, TierB->wrong |
| mbib_test_23551 | linguistic-bias | 0 | 1 | None | 0.81 | 0.52 | both_wrong |
| mbib_test_24268 | hate-speech | 1 | 0 | 1 | 0.62 | 0.77 | TierA->wrong, TierB->correct |
| mbib_test_24314 | political-bias | 1 | None | 1 | 0.36 | 0.63 | TierA->wrong, TierB->correct |
| mbib_test_2496 | gender-bias | 1 | None | 1 | 0.46 | 0.69 | TierA->wrong, TierB->correct |
| mbib_test_27432 | hate-speech | 0 | 0 | None | 0.09 | 0.32 | TierA->correct, TierB->wrong |
| mbib_test_27601 | gender-bias | 1 | None | 1 | 0.47 | 0.83 | TierA->wrong, TierB->correct |
| mbib_test_28157 | political-bias | 0 | None | 1 | 0.34 | 0.71 | both_wrong |