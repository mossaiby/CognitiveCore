## Milestone 4: Obfuscated Epistemic LLM Showdown

- Slice: balanced 16 + 16; planners budget n5000/10s; LLM closed loop max_steps=60, retries/step=3, max_time=60s, temperature=0.0, json_mode=False, reasoning_effort=none
- LLM endpoint: http://localhost:11434/v1; detected models: ['qwen3.5:4b']; evaluated: ['qwen3.5:4b']

### TEST d=3 (16)

| Solver | Tier1 | Tier2-Solvable | Tier2-Unsolv (claim correct) | Tier2-Unsolv (self-certified) | Verified Soundness % | Blocked Illegal / Ep | UNKNOWN-Precond Viol. / Ep | False-Unsolvable Rate | Excess Oracles | Avg Cost | Avg Tokens / Ep | Avg Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EpistemicAStar(h_max) | 4/4 | 4/8 | 4/4 | 4/4 | 100.0 | 0.00 | 0.00 | 0.0% | 3.00 | 33.75 | - | 0.60 |
| EpistemicGBFS(h_add) | 4/4 | 2/8 | 3/4 | 3/4 | 100.0 | 0.00 | 0.00 | 0.0% | 2.00 | 31.33 | - | 0.59 |
| MinFeat_L6 Rollout+Fallback | 4/4 | 8/8 | 3/4 | 3/4 | 100.0 | 0.00 | 0.00 | 0.0% | 0.00 | 44.00 | - | 1.24 |
| MinFeat_L6 AdaptiveSearch(tau=0.50,cert_only) | 4/4 | 8/8 | 3/4 | 3/4 | 100.0 | 0.00 | 0.00 | 0.0% | 0.00 | 44.00 | - | 1.17 |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0/4 | 0/8 | 0/4 | 0/4 | 100.0 | 4.62 | 0.19 | 0.0% | - | - | 10142 | 25.32 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0/4 | 0/8 | 4/4 | 0/4 | 25.0 | 0.00 | 0.00 | 100.0% | - | - | 2758 | 4.68 |

### TEST d=3 (16): LLM referee error breakdown (per episode)

| Solver | Parse | Unknown Symbol | UNKNOWN-Precond | Violated Precond | LLM Calls / Ep | Reasoning Tok / Ep | Statuses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0.00 | 1.19 | 0.19 | 3.25 | 4.94 | 0 | RETRIES_EXHAUSTED=16 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0.00 | 0.00 | 0.00 | 0.00 | 1.31 | 0 | UNSOLVABLE=16 |

### ALIEN (16)

| Solver | Tier1 | Tier2-Solvable | Tier2-Unsolv (claim correct) | Tier2-Unsolv (self-certified) | Verified Soundness % | Blocked Illegal / Ep | UNKNOWN-Precond Viol. / Ep | False-Unsolvable Rate | Excess Oracles | Avg Cost | Avg Tokens / Ep | Avg Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EpistemicAStar(h_max) | 4/4 | 2/8 | 1/4 | 1/4 | 100.0 | 0.00 | 0.00 | 0.0% | 2.00 | 9.00 | - | 2.58 |
| EpistemicGBFS(h_add) | 4/4 | 7/8 | 4/4 | 4/4 | 93.8 | 0.00 | 0.00 | 8.3% | 1.00 | 13.73 | - | 0.11 |
| MinFeat_L6 Rollout+Fallback | 4/4 | 7/8 | 4/4 | 4/4 | 100.0 | 0.00 | 0.00 | 0.0% | 2.00 | 13.73 | - | 1.35 |
| MinFeat_L6 AdaptiveSearch(tau=0.50,cert_only) | 4/4 | 7/8 | 4/4 | 4/4 | 100.0 | 0.00 | 0.00 | 0.0% | 1.86 | 13.64 | - | 1.24 |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0/4 | 0/8 | 0/4 | 0/4 | 100.0 | 6.12 | 0.81 | 0.0% | - | - | 11425 | 39.90 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0/4 | 0/8 | 4/4 | 0/4 | 25.0 | 0.00 | 0.00 | 100.0% | - | - | 1998 | 5.12 |

### ALIEN (16): LLM referee error breakdown (per episode)

| Solver | Parse | Unknown Symbol | UNKNOWN-Precond | Violated Precond | LLM Calls / Ep | Reasoning Tok / Ep | Statuses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0.00 | 1.38 | 0.81 | 3.94 | 7.88 | 0 | RETRIES_EXHAUSTED=14, TIMEOUT=2 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0.00 | 0.00 | 0.00 | 0.00 | 1.19 | 0 | UNSOLVABLE=16 |

Legend:
- *Tier2-Unsolv (claim correct)*: episode ended with an UNSOLVABLE declaration on a truly unsolvable task.
  For LLM rows this is a **heuristic claim** (no proof); for planners it is the result of exhaustive sound search.
- *Tier2-Unsolv (self-certified)*: the solver itself produced a symbolically verified unsolvability result
  (exhaustive search re-certified by `verify_closed_loop_trace`). LLMs never produce certificates -> always 0.
- *Verified Soundness %*: episodes whose every executed step passes `verify_closed_loop_trace`
  (precondition legality + HiddenWorld consistency) **and** whose terminal SOLVED/UNSOLVABLE claim (if any) verifies.
- *Blocked Illegal / Ep*: free-form steps refused by the kernel referee (unknown symbol/type/arity + precondition violations).
- *False-Unsolvable Rate*: UNSOLVABLE declarations on solvable tasks (Tier1 + Tier2-Solvable).
- *Excess Oracles*: oracle calls minus the instance's minimum, over passed Tier2-Solvable episodes.
- *Avg Cost*: mean total cost over passed solvable episodes.
