# MAPBD Paper Artifacts (v2)

## Table 1 — Main results on MBIB N=200 benchmark split

| System | N | Accuracy [95% CI] | Precision | Recall | F1 [95% CI] |
|---|---:|---|---:|---:|---|
| **mapbd_v5_learned_loo** | 200 | 0.575 [0.510, 0.645] | 0.554 | 0.770 | 0.644 [0.573, 0.712] |
| majority | 200 | 0.500 [0.430, 0.570] | 0.500 | 1.000 | 0.667 [0.601, 0.726] |
| mapbd_v5_bt30 | 200 | 0.585 [0.515, 0.655] | 0.569 | 0.700 | 0.628 [0.551, 0.697] |
| mapbd_v5_combined35 | 200 | 0.590 [0.520, 0.655] | 0.575 | 0.690 | 0.627 [0.548, 0.696] |
| mapbd_v5_lex40 | 200 | 0.580 [0.510, 0.650] | 0.573 | 0.630 | 0.600 [0.516, 0.673] |
| random | 200 | 0.525 [0.455, 0.595] | 0.529 | 0.460 | 0.492 [0.398, 0.576] |
| mapbd_v5 | 200 | 0.560 [0.495, 0.625] | 0.586 | 0.410 | 0.482 [0.382, 0.571] |

## Table 1b — Skill metrics (resistant to majority-class baselines)

| System | Acc | Macro-F1 | Bal. Acc | MCC | F1 (biased) | F1 (neutral) |
|---|---:|---:|---:|---:|---:|---:|
| mapbd_v5_combined35 | 0.590 | 0.586 | 0.590 | 0.184 | 0.627 | 0.544 |
| mapbd_v5_bt30 | 0.585 | 0.579 | 0.585 | 0.175 | 0.628 | 0.531 |
| mapbd_v5_lex40 | 0.580 | 0.579 | 0.580 | 0.161 | 0.600 | 0.558 |
| **mapbd_v5_learned_loo** | 0.575 | 0.558 | 0.575 | 0.163 | 0.644 | 0.472 |
| mapbd_v5 | 0.560 | 0.550 | 0.560 | 0.126 | 0.482 | 0.617 |
| random | 0.525 | 0.523 | 0.525 | 0.050 | 0.492 | 0.554 |
| majority | 0.500 | 0.333 | 0.500 | — | 0.667 | 0.000 |

_Note: A trivial 'always-biased' baseline scores F1 ≈ 0.667 on a 50/50 split, but macro-F1 ≈ 0.333, balanced accuracy = 0.500, MCC = 0._

## Table 2 — Per-bias-type performance for `mapbd_v5_learned_loo`

| Bias type | N | Acc | P | R | F1 | F1 95% CI |
|---|---:|---:|---:|---:|---:|---|
| hate-speech | 34 | 0.588 | 0.548 | 1.000 | 0.708 | [0.537, 0.840] |
| racial-bias | 24 | 0.542 | 0.522 | 1.000 | 0.686 | [0.467, 0.829] |
| fake-news | 24 | 0.583 | 0.562 | 0.750 | 0.643 | [0.414, 0.821] |
| political-bias | 24 | 0.667 | 0.700 | 0.583 | 0.636 | [0.364, 0.833] |
| linguistic-bias | 38 | 0.632 | 0.647 | 0.579 | 0.611 | [0.400, 0.783] |
| gender-bias | 24 | 0.458 | 0.474 | 0.750 | 0.581 | [0.333, 0.757] |
| cognitive-bias | 16 | _below_min_n (20)_ | | | | |
| text-level-bias | 16 | _below_min_n (20)_ | | | | |
