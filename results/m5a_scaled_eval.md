# Milestone 5A — Scaled 184-Instance Evaluation with Standalone Certificates

- Benchmark: TEST d=3 (60), TEST d=4 (60), ALIEN (64); total 184 instances.
- Fast Downward 26.6 (`downward.exe`, native C++ search; translator run inprocess). FD rows: 2 s wall-clock per episode including all translator and search calls across replans.
- MinFeat_L6: device `cuda` = **NVIDIA GeForce RTX 3050 Ti Laptop GPU**; seeds 42, 101, 202. Cells for MinFeat show the mean over seeds; ALL % shows mean ± std over seeds and a pooled Wilson 95% CI.
- Host CPU: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD; Python 3.10.11.
- Budgets: `2 s` = 2 s wall-clock, 500k nodes; `5k nodes` = 5,000 expanded nodes, 10 s. Pass = the outcome matches ground truth AND `verify_closed_loop_trace` accepts it against the hidden world (SOLVED: goal reached by a legal trace; UNSOLVABLE: the instance is unsolvable in that world).
- Excess Oracles: oracle queries beyond the instance's minimum, averaged over passed Tier-2 solvable episodes. Wall: mean closed-loop wall-clock per episode (certificate extraction excluded). Certified: UNSOLVABLE claims with a standalone certificate that passes `verify_certificate` (rooted at the final state).

## TEST d=3 (60)

| Solver [budget] | Tier-1 | Tier-2 Solv | Tier-2 Unsolv | ALL % (95% CI) | Excess Oracles | Wall ms (mean / median) | Timeouts | Unsolv claims (on solvable) | Certified claims | Avg cert size | Avg cert verify ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FD-K0 (LAMA-first) [2 s] | 20/20 | 28/28 | 12/12 | 100.0 [94.0, 100.0] | 3.00 | 335 / 284 | 0 | 12 (0) | 12 — FactClosure:12 | 170 | 2.00 |
| FD-K0 (GBFS-FF) [2 s] | 20/20 | 28/28 | 12/12 | 100.0 [94.0, 100.0] | 3.00 | 396 / 343 | 0 | 12 (0) | 12 — FactClosure:12 | 170 | 1.86 |
| EpistemicAStar(h_max) [2 s] | 20/20 | 28/28 | 12/12 | 100.0 [94.0, 100.0] | 2.79 | 614 / 532 | 0 | 12 (0) | 12 — FactClosure:12 | 166 | 5.88 |
| EpistemicGBFS(h_add) [2 s] | 20/20 | 14/28 | 10/12 | 73.3 [61.0, 82.9] | 2.00 | 803 / 545 | 16 | 10 (0) | 10 — FactClosure:10 | 153 | 2.25 |
| MinFeat_L6 Rollout+Fallback [2 s] | 20.0/20 | 28.0/28 | 10.0/12 | 96.7 ± 3.3 [92.9, 98.5] | 0.10 | 530 / 421 | 2 | 10 (0) | 10 — FactClosure:10 | 156 | 1.66 |
| MinFeat_L6 AdaptiveSearch(cert_only) [2 s] | 20.0/20 | 28.0/28 | 10.0/12 | 96.7 ± 3.3 [92.9, 98.5] | 0.10 | 580 / 474 | 2 | 10 (0) | 10 — FactClosure:10 | 156 | 1.68 |
| EpistemicAStar(h_max) [5k nodes] | 20/20 | 14/28 | 12/12 | 76.7 [64.6, 85.6] | 3.00 | 790 / 764 | 14 | 12 (0) | 12 — FactClosure:12 | 166 | 2.07 |
| EpistemicGBFS(h_add) [5k nodes] | 20/20 | 6/28 | 10/12 | 60.0 [47.4, 71.4] | 2.00 | 655 / 556 | 24 | 10 (0) | 10 — FactClosure:10 | 153 | 1.94 |
| MinFeat_L6 Rollout+Fallback [5k nodes] | 20.0/20 | 28.0/28 | 10.7/12 | 97.8 ± 3.8 [94.4, 99.1] | 0.10 | 761 / 456 | 1.3 | 10.7 (0) | 10.7 — FactClosure:10.7 | 160 | 1.71 |
| MinFeat_L6 AdaptiveSearch(cert_only) [5k nodes] | 20.0/20 | 28.0/28 | 10.7/12 | 97.8 ± 3.8 [94.4, 99.1] | 0.10 | 791 / 488 | 1.3 | 10.7 (0) | 10.7 — FactClosure:10.7 | 160 | 1.75 |

## TEST d=4 (60)

| Solver [budget] | Tier-1 | Tier-2 Solv | Tier-2 Unsolv | ALL % (95% CI) | Excess Oracles | Wall ms (mean / median) | Timeouts | Unsolv claims (on solvable) | Certified claims | Avg cert size | Avg cert verify ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FD-K0 (LAMA-first) [2 s] | 20/20 | 28/28 | 12/12 | 100.0 [94.0, 100.0] | 3.96 | 419 / 296 | 0 | 12 (0) | 12 — FactClosure:12 | 222 | 2.63 |
| FD-K0 (GBFS-FF) [2 s] | 20/20 | 28/28 | 12/12 | 100.0 [94.0, 100.0] | 4.00 | 509 / 383 | 0 | 12 (0) | 12 — FactClosure:12 | 222 | 2.43 |
| EpistemicAStar(h_max) [2 s] | 20/20 | 0/28 | 12/12 | 53.3 [40.9, 65.4] | — | 1081 / 1298 | 28 | 12 (0) | 12 — FactClosure:12 | 217 | 2.20 |
| EpistemicGBFS(h_add) [2 s] | 20/20 | 14/28 | 10/12 | 73.3 [61.0, 82.9] | 2.00 | 919 / 856 | 16 | 10 (0) | 10 — FactClosure:10 | 200 | 2.62 |
| MinFeat_L6 Rollout+Fallback [2 s] | 20.0/20 | 23.3/28 | 8.7/12 | 86.7 ± 17.3 [80.9, 90.9] | 0.39 | 912 / 765 | 8 | 8.7 (0) | 8.7 — FactClosure:8.7 | 191 | 2.03 |
| MinFeat_L6 AdaptiveSearch(cert_only) [2 s] | 20.0/20 | 23.3/28 | 8.0/12 | 85.6 ± 16.4 [79.7, 89.9] | 0.39 | 997 / 902 | 8.7 | 8 (0) | 8 — FactClosure:8 | 194 | 2.21 |
| EpistemicAStar(h_max) [5k nodes] | 20/20 | 5/28 | 10/12 | 58.3 [45.7, 69.9] | 4.00 | 1246 / 1376 | 25 | 10 (0) | 10 — FactClosure:10 | 230 | 2.39 |
| EpistemicGBFS(h_add) [5k nodes] | 20/20 | 5/28 | 10/12 | 58.3 [45.7, 69.9] | 2.00 | 870 / 730 | 25 | 10 (0) | 10 — FactClosure:10 | 200 | 2.44 |
| MinFeat_L6 Rollout+Fallback [5k nodes] | 20.0/20 | 28.0/28 | 10.7/12 | 97.8 ± 3.8 [94.4, 99.1] | 0.32 | 1341 / 777 | 1.3 | 10.7 (0) | 10.7 — FactClosure:10.7 | 209 | 5.58 |
| MinFeat_L6 AdaptiveSearch(cert_only) [5k nodes] | 20.0/20 | 28.0/28 | 10.7/12 | 97.8 ± 3.8 [94.4, 99.1] | 0.32 | 1409 / 918 | 1.3 | 10.7 (0) | 10.7 — FactClosure:10.7 | 209 | 2.20 |

## ALIEN (64)

| Solver [budget] | Tier-1 | Tier-2 Solv | Tier-2 Unsolv | ALL % (95% CI) | Excess Oracles | Wall ms (mean / median) | Timeouts | Unsolv claims (on solvable) | Certified claims | Avg cert size | Avg cert verify ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FD-K0 (LAMA-first) [2 s] | 16/16 | 29/32 | 16/16 | 95.3 [87.1, 98.4] | 0.97 | 236 / 196 | 0 | 19 (3) | 15 — FactClosure:4, WeakInductiveSet:11 | 10062 | 776.27 |
| FD-K0 (GBFS-FF) [2 s] | 16/16 | 29/32 | 16/16 | 95.3 [87.1, 98.4] | 1.17 | 256 / 258 | 0 | 19 (3) | 17 — FactClosure:6, WeakInductiveSet:11 | 8887 | 870.93 |
| EpistemicAStar(h_max) [2 s] | 16/16 | 8/32 | 4/16 | 43.8 [32.3, 55.9] | 1.50 | 1189 / 2005 | 36 | 4 (0) | 4 — WeakInductiveSet:4 | 2890 | 225.75 |
| EpistemicGBFS(h_add) [2 s] | 16/16 | 30/32 | 11/16 | 89.1 [79.1, 94.6] | 0.83 | 285 / 43 | 5 | 13 (2) | 13 — FactClosure:5, WeakInductiveSet:8 | 1806 | 198.20 |
| MinFeat_L6 Rollout+Fallback [2 s] | 16.0/16 | 23.3/32 | 8.0/16 | 74.0 ± 6.3 [67.3, 79.7] | 2.20 | 874 / 450 | 16.7 | 8 (0) | 8 — FactClosure:3.3, WeakInductiveSet:4.7 | 157 | 8.62 |
| MinFeat_L6 AdaptiveSearch(cert_only) [2 s] | 16.0/16 | 22.0/32 | 7.3/16 | 70.8 ± 3.9 [64.0, 76.8] | 2.17 | 940 / 679 | 18.7 | 7.3 (0) | 7.3 — FactClosure:2.7, WeakInductiveSet:4.7 | 164 | 10.41 |
| EpistemicAStar(h_max) [5k nodes] | 16/16 | 8/32 | 4/16 | 43.8 [32.3, 55.9] | 1.50 | 3112 / 3747 | 36 | 4 (0) | 4 — WeakInductiveSet:4 | 2890 | 246.93 |
| EpistemicGBFS(h_add) [5k nodes] | 16/16 | 30/32 | 12/16 | 90.6 [81.0, 95.6] | 0.83 | 268 / 41 | 4 | 14 (2) | 14 — FactClosure:5, WeakInductiveSet:9 | 2555 | 236.64 |
| MinFeat_L6 Rollout+Fallback [5k nodes] | 16.0/16 | 29.3/32 | 11.3/16 | 88.5 ± 4.8 [83.3, 92.3] | 2.18 | 2054 / 501 | 7.3 | 11.3 (0) | 11.3 — FactClosure:4, WeakInductiveSet:7.3 | 940 | 63.53 |
| MinFeat_L6 AdaptiveSearch(cert_only) [5k nodes] | 16.0/16 | 29.3/32 | 11.3/16 | 88.5 ± 4.8 [83.3, 92.3] | 2.19 | 2189 / 670 | 7.3 | 11.3 (0) | 11.3 — FactClosure:4, WeakInductiveSet:7.3 | 930 | 68.59 |

## Overall (184)

| Solver [budget] | Tier-1 | Tier-2 Solv | Tier-2 Unsolv | ALL % (95% CI) | Excess Oracles | Wall ms (mean / median) | Timeouts | Unsolv claims (on solvable) | Certified claims | Avg cert size | Avg cert verify ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FD-K0 (LAMA-first) [2 s] | 56/56 | 85/88 | 40/40 | 98.4 [95.3, 99.4] | 2.62 | 328 / 217 | 0 | 43 (3) | 39 — FactClosure:28, WeakInductiveSet:11 | 3990 | 299.99 |
| FD-K0 (GBFS-FF) [2 s] | 56/56 | 85/88 | 40/40 | 98.4 [95.3, 99.4] | 2.71 | 384 / 274 | 0 | 43 (3) | 41 — FactClosure:30, WeakInductiveSet:11 | 3799 | 362.37 |
| EpistemicAStar(h_max) [2 s] | 56/56 | 36/88 | 28/40 | 65.2 [58.1, 71.7] | 2.50 | 966 / 1013 | 64 | 28 (0) | 28 — FactClosure:24, WeakInductiveSet:4 | 577 | 35.71 |
| EpistemicGBFS(h_add) [2 s] | 56/56 | 58/88 | 31/40 | 78.8 [72.3, 84.1] | 1.40 | 660 / 123 | 37 | 33 (2) | 33 — FactClosure:25, WeakInductiveSet:8 | 819 | 79.55 |
| MinFeat_L6 Rollout+Fallback [2 s] | 56.0/56 | 74.7/88 | 26.7/40 | 85.5 ± 5.2 [82.3, 88.2] | 0.84 | 774 / 535 | 26.7 | 26.7 (0) | 26.7 — FactClosure:22, WeakInductiveSet:4.7 | 167 | 3.87 |
| MinFeat_L6 AdaptiveSearch(cert_only) [2 s] | 56.0/56 | 73.3/88 | 25.3/40 | 84.1 ± 6.6 [80.8, 86.9] | 0.81 | 841 / 626 | 29.3 | 25.3 (0) | 25.3 — FactClosure:20.7, WeakInductiveSet:4.7 | 170 | 4.37 |
| EpistemicAStar(h_max) [5k nodes] | 56/56 | 27/88 | 26/40 | 59.2 [52.0, 66.1] | 2.74 | 1746 / 1256 | 75 | 26 (0) | 26 — FactClosure:22, WeakInductiveSet:4 | 610 | 39.86 |
| EpistemicGBFS(h_add) [5k nodes] | 56/56 | 41/88 | 32/40 | 70.1 [63.1, 76.3] | 1.15 | 591 / 120 | 53 | 34 (2) | 34 — FactClosure:25, WeakInductiveSet:9 | 1156 | 98.73 |
| MinFeat_L6 Rollout+Fallback [5k nodes] | 56.0/56 | 85.3/88 | 32.7/40 | 94.6 ± 3.3 [92.3, 96.2] | 0.89 | 1400 / 579 | 10 | 32.7 (0) | 32.7 — FactClosure:25.3, WeakInductiveSet:7.3 | 446 | 24.43 |
| MinFeat_L6 AdaptiveSearch(cert_only) [5k nodes] | 56.0/56 | 85.3/88 | 32.7/40 | 94.6 ± 3.3 [92.3, 96.2] | 0.89 | 1479 / 642 | 10 | 32.7 (0) | 32.7 — FactClosure:25.3, WeakInductiveSet:7.3 | 443 | 25.08 |

## Fast Downward time split (overall, per episode)

| Solver | FD calls / episode | Translator ms | C++ search ms | Wall ms |
|---|---|---|---|---|
| FD-K0 (LAMA-first) | 3.29 | 146.9 | 159.0 | 328.0 |
| FD-K0 (GBFS-FF) | 3.29 | 158.7 | 201.4 | 384.2 |

Translator benchmark on 6 K0 tasks: in-process 31.4 ms vs. `python -m fast_downward.translate` subprocess 240.9 ms per call (identical SAS output: True).

## Standalone unsolvability certificates (all solvers, all budgets)

- UNSOLVABLE claims: 559 (549 on truly unsolvable instances). Valid standalone certificates: 553 (98.9% of claims; 98.9% of claims on unsolvable instances).
- Mean size 946.2; independent verification mean 72.46 ms, median 1.98 ms. Certificates that also prove the whole instance unsolvable (sensing-only prefix, weak kind): 16.

| Kind | Count | Size mean (max) | Verify ms mean / median / max | Emit ms mean | JSON bytes mean |
|---|---|---|---|---|---|
| FactClosure | 434 | 167.1 (294) literals | 2.22 / 1.82 / 110.28 | 2.4 | 2502 |
| WeakInductiveSet | 119 | 3787.7 (61440) states | 328.63 / 17.66 / 5818.38 | 401.4 | 400239 |
