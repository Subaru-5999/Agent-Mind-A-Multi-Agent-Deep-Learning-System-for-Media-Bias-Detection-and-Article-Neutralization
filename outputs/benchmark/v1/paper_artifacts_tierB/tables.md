# MAPBD Paper Artifacts (v2)

## Table 1 — Main results on MBIB N=200 benchmark split

| System | N | Accuracy [95% CI] | Precision | Recall | F1 [95% CI] |
|---|---:|---|---:|---:|---|
| **mapbd_v5_bt40** | 200 | 0.630 [0.560, 0.695] | 0.593 | 0.830 | 0.692 [0.615, 0.754] |
| mapbd_v5_lex40 | 200 | 0.630 [0.560, 0.695] | 0.593 | 0.830 | 0.692 [0.615, 0.754] |
| mapbd_v5_combined40 | 200 | 0.615 [0.545, 0.680] | 0.580 | 0.830 | 0.683 [0.611, 0.747] |
| majority | 200 | 0.500 [0.430, 0.570] | 0.500 | 1.000 | 0.667 [0.601, 0.726] |
| mapbd_v5_learned_loo_tierA | 200 | 0.575 [0.510, 0.645] | 0.554 | 0.770 | 0.644 [0.573, 0.712] |
| mapbd_v5_learned_loo | 200 | 0.575 [0.505, 0.645] | 0.555 | 0.760 | 0.641 [0.565, 0.710] |
| mapbd_v5_combined35_tierA | 200 | 0.590 [0.520, 0.655] | 0.575 | 0.690 | 0.627 [0.548, 0.696] |
| mapbd_v5 | 200 | 0.570 [0.500, 0.635] | 0.571 | 0.560 | 0.566 [0.479, 0.644] |
| random | 200 | 0.525 [0.455, 0.595] | 0.529 | 0.460 | 0.492 [0.398, 0.576] |

## Table 1b — Skill metrics (resistant to majority-class baselines)

| System | Acc | Macro-F1 | Bal. Acc | MCC | F1 (biased) | F1 (neutral) |
|---|---:|---:|---:|---:|---:|---:|
| **mapbd_v5_bt40** | 0.630 | 0.615 | 0.630 | 0.284 | 0.692 | 0.537 |
| mapbd_v5_lex40 | 0.630 | 0.615 | 0.630 | 0.284 | 0.692 | 0.537 |
| mapbd_v5_combined40 | 0.615 | 0.596 | 0.615 | 0.255 | 0.683 | 0.510 |
| mapbd_v5_combined35_tierA | 0.590 | 0.586 | 0.590 | 0.184 | 0.627 | 0.544 |
| mapbd_v5 | 0.570 | 0.570 | 0.570 | 0.140 | 0.566 | 0.574 |
| mapbd_v5_learned_loo | 0.575 | 0.560 | 0.575 | 0.162 | 0.641 | 0.478 |
| mapbd_v5_learned_loo_tierA | 0.575 | 0.558 | 0.575 | 0.163 | 0.644 | 0.472 |
| random | 0.525 | 0.523 | 0.525 | 0.050 | 0.492 | 0.554 |
| majority | 0.500 | 0.333 | 0.500 | — | 0.667 | 0.000 |

_Note: A trivial 'always-biased' baseline scores F1 ≈ 0.667 on a 50/50 split, but macro-F1 ≈ 0.333, balanced accuracy = 0.500, MCC = 0._

## Table 2 — Per-bias-type performance for `mapbd_v5_bt40`

| Bias type | N | Acc | P | R | F1 | F1 95% CI |
|---|---:|---:|---:|---:|---:|---|
| hate-speech | 34 | 0.676 | 0.607 | 1.000 | 0.756 | [0.585, 0.880] |
| linguistic-bias | 38 | 0.737 | 0.765 | 0.684 | 0.722 | [0.529, 0.867] |
| gender-bias | 24 | 0.625 | 0.579 | 0.917 | 0.710 | [0.500, 0.865] |
| political-bias | 24 | 0.625 | 0.579 | 0.917 | 0.710 | [0.500, 0.865] |
| fake-news | 24 | 0.625 | 0.600 | 0.750 | 0.667 | [0.417, 0.839] |
| racial-bias | 24 | 0.458 | 0.476 | 0.833 | 0.606 | [0.400, 0.769] |
| cognitive-bias | 16 | _below_min_n (20)_ | | | | |
| text-level-bias | 16 | _below_min_n (20)_ | | | | |
