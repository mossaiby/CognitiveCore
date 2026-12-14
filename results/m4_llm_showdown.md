## Milestone 4: Obfuscated Epistemic LLM Showdown

- Slice: balanced 16 + 16; planners budget n5000/10s; LLM closed loop max_steps=60, retries/step=3, max_time=1800s, temperature=0.0, json_mode=False, reasoning_effort=model default, max_tokens=16384 (max_tokens) (settings of the last run; rows merged from earlier runs keep their own, see each row's label)
- Context window (truncation telemetry): qwen4:35b-a3b=32768 [ollama /api/ps]
- LLM endpoint: http://localhost:11434/v1; LLM rows in this report: qwen3.5:4b, qwen3.8:27b, qwen4:35b-a3b
- MinFeat_L6 reference rows: device `cuda` = **NVIDIA GeForce RTX 3050 Ti Laptop GPU**; checkpoint `checkpoints/m3a_ablation_min_feat.pt` (1115907 params). Wall times of neural/classical rows come from that machine; LLM rows are timed on whatever machine serves the endpoint.

### TEST d=3 (16)

| Solver | Tier1 | Tier2-Solvable | Verified Solvable (x/12) | Certified Unsolvable (x/4, standalone search-free proof) | Unsolv Claims (correct/made) | Unsolv Claim Precision | Unsolv Claim F1 | False-Unsolvable Rate | Legal Trace % | Blocked Illegal / Ep | UNKNOWN-Precond Violations / Ep | Excess Oracles | Avg Cost | Avg Tokens / Ep | Avg Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EpistemicAStar(h_max) | 4/4 | 4/8 | 8/12 | 4/4 | 4/4 | 100.0% | 100.0% | 0.0% | 100.0 | 0.00 | 0.00 | 3.00 | 33.75 | - | 0.60 |
| EpistemicGBFS(h_add) | 4/4 | 2/8 | 6/12 | 3/4 | 3/3 | 100.0% | 85.7% | 0.0% | 100.0 | 0.00 | 0.00 | 2.00 | 31.33 | - | 0.59 |
| MinFeat_L6 Rollout+Fallback | 4/4 | 8/8 | 12/12 | 3/4 | 3/3 | 100.0% | 85.7% | 0.0% | 100.0 | 0.00 | 0.00 | 0.00 | 44.00 | - | 1.24 |
| MinFeat_L6 AdaptiveSearch(tau=0.50,cert_only) | 4/4 | 8/8 | 12/12 | 3/4 | 3/3 | 100.0% | 85.7% | 0.0% | 100.0 | 0.00 | 0.00 | 0.00 | 44.00 | - | 1.17 |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0/4 | 0/8 | 0/12 | 0/4 | 0/0 | - | - | 0.0% | 100.0 | 4.62 | 0.19 | - | - | 10142 | 25.32 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0/4 | 0/8 | 0/12 | 0/4 | 4/16 | 25.0% | 40.0% | 100.0% | 100.0 | 0.00 | 0.00 | - | - | 2758 | 4.68 |
| LLM-FreeAction [qwen3.8:27b, reasoning=default] | 0/4 | 0/8 | 0/12 | 0/4 | 4/13 | 30.8% | 47.1% | 75.0% | 100.0 | 0.00 | 0.00 | - | - | 63670 | 527.60 |
| LLM-ShieldedMenu [qwen3.8:27b, reasoning=default] | 0/4 | 0/8 | 0/12 | 0/4 | 4/14 | 28.6% | 44.4% | 83.3% | 100.0 | 0.00 | 0.00 | - | - | 62324 | 512.98 |
| LLM-FreeAction [qwen3.5:4b, reasoning=default] | 0/4 | 0/8 | 0/12 | 0/4 | 3/12 | 25.0% | 37.5% | 75.0% | 100.0 | 0.00 | 0.00 | - | - | 47229 | 436.31 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=default] | 0/4 | 0/8 | 0/12 | 0/4 | 4/15 | 26.7% | 42.1% | 91.7% | 100.0 | 0.00 | 0.00 | - | - | 28207 | 253.95 |
| LLM-FreeAction [qwen4:35b-a3b, reasoning=default] | 0/4 | 0/8 | 0/12 | 0/4 | 4/6 | 66.7% | 80.0% | 16.7% | 100.0 | 0.06 | 0.00 | - | - | 75832 | 846.75 |
| LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default] | 0/4 | 0/8 | 0/12 | 0/4 | 4/8 | 50.0% | 66.7% | 33.3% | 100.0 | 0.00 | 0.00 | - | - | 75672 | 864.85 |

### TEST d=3 (16): LLM referee error breakdown (per episode)

| Solver | Parse | Unknown Symbol | UNKNOWN-Precond | Violated Precond | LLM Calls / Ep | Reasoning Tok / Ep | Ctx-Warn Eps | Statuses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0.00 | 1.19 | 0.19 | 3.25 | 4.94 | 0 | 0 | RETRIES_EXHAUSTED=16 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0.00 | 0.00 | 0.00 | 0.00 | 1.31 | 0 | 0 | UNSOLVABLE=16 |
| LLM-FreeAction [qwen3.8:27b, reasoning=default] | 1.69 | 0.00 | 0.00 | 0.00 | 4.56 | 0 | 9 | RETRIES_EXHAUSTED=3, UNSOLVABLE=13 |
| LLM-ShieldedMenu [qwen3.8:27b, reasoning=default] | 1.69 | 0.00 | 0.00 | 0.00 | 4.31 | 0 | 9 | RETRIES_EXHAUSTED=2, UNSOLVABLE=14 |
| LLM-FreeAction [qwen3.5:4b, reasoning=default] | 1.88 | 0.00 | 0.00 | 0.00 | 2.75 | 0 | 11 | RETRIES_EXHAUSTED=4, UNSOLVABLE=12 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=default] | 0.56 | 0.00 | 0.00 | 0.00 | 1.88 | 0 | 6 | RETRIES_EXHAUSTED=1, UNSOLVABLE=15 |
| LLM-FreeAction [qwen4:35b-a3b, reasoning=default] | 3.25 | 0.00 | 0.00 | 0.06 | 4.69 | 0 | 13 | RETRIES_EXHAUSTED=10, UNSOLVABLE=6 |
| LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default] | 3.12 | 0.00 | 0.00 | 0.00 | 4.88 | 0 | 11 | RETRIES_EXHAUSTED=8, UNSOLVABLE=8 |

### ALIEN (16)

| Solver | Tier1 | Tier2-Solvable | Verified Solvable (x/12) | Certified Unsolvable (x/4, standalone search-free proof) | Unsolv Claims (correct/made) | Unsolv Claim Precision | Unsolv Claim F1 | False-Unsolvable Rate | Legal Trace % | Blocked Illegal / Ep | UNKNOWN-Precond Violations / Ep | Excess Oracles | Avg Cost | Avg Tokens / Ep | Avg Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EpistemicAStar(h_max) | 4/4 | 2/8 | 6/12 | 1/4 | 1/1 | 100.0% | 40.0% | 0.0% | 100.0 | 0.00 | 0.00 | 2.00 | 9.00 | - | 2.58 |
| EpistemicGBFS(h_add) | 4/4 | 7/8 | 11/12 | 4/4 | 4/5 | 80.0% | 88.9% | 8.3% | 100.0 | 0.00 | 0.00 | 1.00 | 13.73 | - | 0.11 |
| MinFeat_L6 Rollout+Fallback | 4/4 | 7/8 | 11/12 | 4/4 | 4/4 | 100.0% | 100.0% | 0.0% | 100.0 | 0.00 | 0.00 | 2.00 | 13.73 | - | 1.35 |
| MinFeat_L6 AdaptiveSearch(tau=0.50,cert_only) | 4/4 | 7/8 | 11/12 | 4/4 | 4/4 | 100.0% | 100.0% | 0.0% | 100.0 | 0.00 | 0.00 | 1.86 | 13.64 | - | 1.24 |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0/4 | 0/8 | 0/12 | 0/4 | 0/0 | - | - | 0.0% | 100.0 | 6.12 | 0.81 | - | - | 11425 | 39.90 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0/4 | 0/8 | 0/12 | 0/4 | 4/16 | 25.0% | 40.0% | 100.0% | 100.0 | 0.00 | 0.00 | - | - | 1998 | 5.12 |
| LLM-FreeAction [qwen3.8:27b, reasoning=default] | 3/4 | 3/8 | 6/12 | 0/4 | 4/10 | 40.0% | 57.1% | 50.0% | 100.0 | 0.38 | 0.00 | 1.67 | 11.33 | 35092 | 235.11 |
| LLM-ShieldedMenu [qwen3.8:27b, reasoning=default] | 2/4 | 2/8 | 4/12 | 0/4 | 4/12 | 33.3% | 50.0% | 66.7% | 100.0 | 0.00 | 0.00 | 2.00 | 9.00 | 34068 | 220.90 |
| LLM-FreeAction [qwen3.5:4b, reasoning=default] | 2/4 | 0/8 | 2/12 | 0/4 | 4/12 | 33.3% | 50.0% | 66.7% | 100.0 | 0.19 | 0.00 | - | 5.50 | 55917 | 802.98 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=default] | 2/4 | 0/8 | 2/12 | 0/4 | 4/14 | 28.6% | 44.4% | 83.3% | 100.0 | 0.00 | 0.00 | - | 5.50 | 28521 | 578.95 |
| LLM-FreeAction [qwen4:35b-a3b, reasoning=default] | 3/4 | 3/8 | 6/12 | 0/4 | 4/10 | 40.0% | 57.1% | 50.0% | 100.0 | 0.00 | 0.00 | 1.00 | 10.83 | 22992 | 182.02 |
| LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default] | 3/4 | 5/8 | 8/12 | 0/4 | 4/8 | 50.0% | 66.7% | 33.3% | 100.0 | 0.00 | 0.00 | 1.00 | 13.00 | 26422 | 175.88 |

### ALIEN (16): LLM referee error breakdown (per episode)

| Solver | Parse | Unknown Symbol | UNKNOWN-Precond | Violated Precond | LLM Calls / Ep | Reasoning Tok / Ep | Ctx-Warn Eps | Statuses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0.00 | 1.38 | 0.81 | 3.94 | 7.88 | 0 | 0 | RETRIES_EXHAUSTED=14, TIMEOUT=2 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0.00 | 0.00 | 0.00 | 0.00 | 1.19 | 0 | 0 | UNSOLVABLE=16 |
| LLM-FreeAction [qwen3.8:27b, reasoning=default] | 0.00 | 0.00 | 0.00 | 0.38 | 7.19 | 0 | 0 | SOLVED=6, UNSOLVABLE=10 |
| LLM-ShieldedMenu [qwen3.8:27b, reasoning=default] | 0.00 | 0.00 | 0.00 | 0.00 | 6.25 | 0 | 0 | SOLVED=4, UNSOLVABLE=12 |
| LLM-FreeAction [qwen3.5:4b, reasoning=default] | 1.44 | 0.00 | 0.00 | 0.19 | 4.06 | 0 | 10 | RETRIES_EXHAUSTED=2, SOLVED=2, UNSOLVABLE=12 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=default] | 0.06 | 0.00 | 0.00 | 0.00 | 2.56 | 0 | 1 | SOLVED=2, UNSOLVABLE=14 |
| LLM-FreeAction [qwen4:35b-a3b, reasoning=default] | 0.00 | 0.00 | 0.00 | 0.00 | 5.88 | 0 | 0 | SOLVED=6, UNSOLVABLE=10 |
| LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default] | 0.00 | 0.00 | 0.00 | 0.00 | 6.75 | 0 | 0 | SOLVED=8, UNSOLVABLE=8 |

### Overall: TEST d=3 + ALIEN (32)

| Solver | Tier1 | Tier2-Solvable | Verified Solvable (x/24) | Certified Unsolvable (x/8, standalone search-free proof) | Unsolv Claims (correct/made) | Unsolv Claim Precision | Unsolv Claim F1 | False-Unsolvable Rate | Legal Trace % | Blocked Illegal / Ep | UNKNOWN-Precond Violations / Ep | Excess Oracles | Avg Cost | Avg Tokens / Ep | Avg Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EpistemicAStar(h_max) | 8/8 | 6/16 | 14/24 | 5/8 | 5/5 | 100.0% | 76.9% | 0.0% | 100.0 | 0.00 | 0.00 | 2.67 | 23.14 | - | 1.59 |
| EpistemicGBFS(h_add) | 8/8 | 9/16 | 17/24 | 7/8 | 7/8 | 87.5% | 87.5% | 4.2% | 100.0 | 0.00 | 0.00 | 1.22 | 19.94 | - | 0.35 |
| MinFeat_L6 Rollout+Fallback | 8/8 | 15/16 | 23/24 | 7/8 | 7/7 | 100.0% | 93.3% | 0.0% | 100.0 | 0.00 | 0.00 | 0.93 | 29.52 | - | 1.29 |
| MinFeat_L6 AdaptiveSearch(tau=0.50,cert_only) | 8/8 | 15/16 | 23/24 | 7/8 | 7/7 | 100.0% | 93.3% | 0.0% | 100.0 | 0.00 | 0.00 | 0.87 | 29.48 | - | 1.21 |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0/8 | 0/16 | 0/24 | 0/8 | 0/0 | - | - | 0.0% | 100.0 | 5.38 | 0.50 | - | - | 10784 | 32.61 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0/8 | 0/16 | 0/24 | 0/8 | 8/32 | 25.0% | 40.0% | 100.0% | 100.0 | 0.00 | 0.00 | - | - | 2378 | 4.90 |
| LLM-FreeAction [qwen3.8:27b, reasoning=default] | 3/8 | 3/16 | 6/24 | 0/8 | 8/23 | 34.8% | 51.6% | 62.5% | 100.0 | 0.19 | 0.00 | 1.67 | 11.33 | 49381 | 381.35 |
| LLM-ShieldedMenu [qwen3.8:27b, reasoning=default] | 2/8 | 2/16 | 4/24 | 0/8 | 8/26 | 30.8% | 47.1% | 75.0% | 100.0 | 0.00 | 0.00 | 2.00 | 9.00 | 48196 | 366.94 |
| LLM-FreeAction [qwen3.5:4b, reasoning=default] | 2/8 | 0/16 | 2/24 | 0/8 | 7/24 | 29.2% | 43.8% | 70.8% | 100.0 | 0.09 | 0.00 | - | 5.50 | 51573 | 619.64 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=default] | 2/8 | 0/16 | 2/24 | 0/8 | 8/29 | 27.6% | 43.2% | 87.5% | 100.0 | 0.00 | 0.00 | - | 5.50 | 28364 | 416.45 |
| LLM-FreeAction [qwen4:35b-a3b, reasoning=default] | 3/8 | 3/16 | 6/24 | 0/8 | 8/16 | 50.0% | 66.7% | 33.3% | 100.0 | 0.03 | 0.00 | 1.00 | 10.83 | 49412 | 514.39 |
| LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default] | 3/8 | 5/16 | 8/24 | 0/8 | 8/16 | 50.0% | 66.7% | 33.3% | 100.0 | 0.00 | 0.00 | 1.00 | 13.00 | 51047 | 520.37 |

### Overall: TEST d=3 + ALIEN (32): LLM referee error breakdown (per episode)

| Solver | Parse | Unknown Symbol | UNKNOWN-Precond | Violated Precond | LLM Calls / Ep | Reasoning Tok / Ep | Ctx-Warn Eps | Statuses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LLM-FreeAction [qwen3.5:4b, reasoning=none] | 0.00 | 1.28 | 0.50 | 3.59 | 6.41 | 0 | 0 | RETRIES_EXHAUSTED=30, TIMEOUT=2 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 0.00 | 0.00 | 0.00 | 0.00 | 1.25 | 0 | 0 | UNSOLVABLE=32 |
| LLM-FreeAction [qwen3.8:27b, reasoning=default] | 0.84 | 0.00 | 0.00 | 0.19 | 5.88 | 0 | 9 | RETRIES_EXHAUSTED=3, SOLVED=6, UNSOLVABLE=23 |
| LLM-ShieldedMenu [qwen3.8:27b, reasoning=default] | 0.84 | 0.00 | 0.00 | 0.00 | 5.28 | 0 | 9 | RETRIES_EXHAUSTED=2, SOLVED=4, UNSOLVABLE=26 |
| LLM-FreeAction [qwen3.5:4b, reasoning=default] | 1.66 | 0.00 | 0.00 | 0.09 | 3.41 | 0 | 21 | RETRIES_EXHAUSTED=6, SOLVED=2, UNSOLVABLE=24 |
| LLM-ShieldedMenu [qwen3.5:4b, reasoning=default] | 0.31 | 0.00 | 0.00 | 0.00 | 2.22 | 0 | 7 | RETRIES_EXHAUSTED=1, SOLVED=2, UNSOLVABLE=29 |
| LLM-FreeAction [qwen4:35b-a3b, reasoning=default] | 1.62 | 0.00 | 0.00 | 0.03 | 5.28 | 0 | 13 | RETRIES_EXHAUSTED=10, SOLVED=6, UNSOLVABLE=16 |
| LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default] | 1.56 | 0.00 | 0.00 | 0.00 | 5.81 | 0 | 11 | RETRIES_EXHAUSTED=8, SOLVED=8, UNSOLVABLE=16 |

### Standalone unsolvability certificates (all suites; planner UNSOLVABLE claims)

| Solver | Claims | Valid certs | FactClosure | WeakInductiveSet | ContingentInductiveSet | Cover instance | Avg size | Avg verify (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EpistemicAStar(h_max) | 5 | 5 | 4 | 1 | 0 | 0 | 186.8 | 3.09 |
| EpistemicGBFS(h_add) | 8 | 8 | 5 | 3 | 0 | 0 | 1030.1 | 68.44 |
| MinFeat_L6 Rollout+Fallback | 7 | 7 | 5 | 2 | 0 | 0 | 128.1 | 2.40 |
| MinFeat_L6 AdaptiveSearch(tau=0.50,cert_only) | 7 | 7 | 5 | 2 | 0 | 0 | 128.1 | 2.46 |

Legend:
- *Verified Solvable*: solvable tasks (Tier1 + Tier2-Solvable) ending in a SOLVED trace accepted by
  `verify_closed_loop_trace` (every step legal under three-valued semantics, goal KNOWN-true in the HiddenWorld).
- *Certified Unsolvable*: truly unsolvable tasks where the solver's UNSOLVABLE claim (i) is re-certified by
  `verify_unsolvability` and (ii) carries a standalone certificate (`formal_core.certificates`: FactClosure,
  WeakInductiveSet or ContingentInductiveSet) for the solver's final state that `verify_certificate` accepts
  with zero search. An LLM UNSOLVABLE declaration is a heuristic guess, never a proof, so LLM rows are always
  0 here even when the guess happens to be right. Certificates of runs made before M5A were attached post hoc
  by replaying the recorded trace in the kernel (see the certificate summary).
- *Unsolv Claims (correct/made)*: every UNSOLVABLE declaration, certified or not; "correct" = the task is truly
  unsolvable. *Unsolv Claim Precision* = correct / made; *Unsolv Claim F1* = F1 of precision and recall
  (correct / truly unsolvable tasks). These score claims as a classifier and are **not** proofs.
- *False-Unsolvable Rate*: UNSOLVABLE declarations on solvable tasks (Tier1 + Tier2-Solvable).
- *Legal Trace %*: episodes whose every executed step passes `verify_closed_loop_trace` (precondition legality +
  HiddenWorld consistency). It does not score terminal claims; see the four columns above for those.
- *Blocked Illegal / Ep*: free-form steps refused by the kernel referee (unknown symbol/type/arity + precondition violations).
- *Excess Oracles*: oracle calls minus the instance's minimum, over passed Tier2-Solvable episodes.
- *Ctx-Warn Eps*: LLM episodes with a possible silent truncation: prompt_tokens >= 90% of the server
  context window, prompt+completion filling it, or finish_reason == "length".
- *Avg Cost*: mean total cost over passed solvable episodes.
