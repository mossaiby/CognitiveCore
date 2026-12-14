# Milestone 5C — The 6 uncertified FD-K0 UNSOLVABLE claims on ALIEN

Source: `results/m5a_scaled_eval.json`. Each episode was re-run (same instance, seed, 2 s budget), and the extractor was called again at its final knowledge state under the M5A budget (200,000 states, 30 s per pass). An instrumented breadth-first walk (cap 3,000,000 states) measured the reachable knowledge-state graph.

| Solver | ALIEN idx | Domain | Category | Instance solvable? | Steps before claim | Unknown atoms at root | Weak pass | Contingent pass | Reachable knowledge states | 200k crossed at |
|---|---|---|---|---|---|---|---|---|---|---|
| FD-K0 (LAMA-first) | 7 | D_ALIEN_10751 | Tier2-Unsolvable | no (truly unsolvable) | 3 | 9 | no: state budget (no goal state, but graph > 200,000 knowledge states) (10.3 s) | no: state budget (graph > 200,000 knowledge states) (10.1 s) | 214,407 | 3.6 s |
| FD-K0 (LAMA-first) | 23 | D_ALIEN_30951 | Tier2-Unsolvable | no (truly unsolvable) | 0 | 10 | no: state budget (no goal state, but graph > 200,000 knowledge states) (4.4 s) | no: state budget (graph > 200,000 knowledge states) (4.2 s) | 2,310,129 | 1.4 s |
| FD-K0 (LAMA-first) | 39 | D_ALIEN_10753 | Tier2-Unsolvable | no (truly unsolvable) | 3 | 9 | no: state budget (no goal state, but graph > 200,000 knowledge states) (8.9 s) | no: state budget (graph > 200,000 knowledge states) (9.7 s) | 234,657 | 3.4 s |
| FD-K0 (LAMA-first) | 55 | D_ALIEN_30953 | Tier2-Unsolvable | no (truly unsolvable) | 0 | 10 | no: state budget (no goal state, but graph > 200,000 knowledge states) (4.0 s) | no: state budget (graph > 200,000 knowledge states) (3.8 s) | 2,310,129 | 1.4 s |
| FD-K0 (GBFS-FF) | 23 | D_ALIEN_30951 | Tier2-Unsolvable | no (truly unsolvable) | 0 | 10 | no: state budget (no goal state, but graph > 200,000 knowledge states) (4.6 s) | no: state budget (graph > 200,000 knowledge states) (4.1 s) | 2,310,129 | 1.4 s |
| FD-K0 (GBFS-FF) | 55 | D_ALIEN_30953 | Tier2-Unsolvable | no (truly unsolvable) | 0 | 10 | no: state budget (no goal state, but graph > 200,000 knowledge states) (3.9 s) | no: state budget (graph > 200,000 knowledge states) (4.0 s) | 2,310,129 | 1.4 s |

Reading: every uncertified claim is CORRECT (truly unsolvable instance, no trap-death on a solvable one) and no
goal knowledge state is reachable from its root, so a WeakInductiveSet certificate exists. Both extractor passes
returned None only because the reachable graph exceeds the 200,000-state cap; the 30 s clock
was never the binding limit. The delete-relaxation FactClosure does reach the goal here (the dead end needs delete
effects to see), which is why these fall through to the exhaustive pass.
