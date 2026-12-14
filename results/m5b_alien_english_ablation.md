## Milestone 5B: Obfuscated vs. English ALIEN (same 16 instances)

- Row: `LLM-FreeAction [qwen3.8:27b, reasoning=default]`. English run: max_steps=60, retries/step=3, max_time=1800s, temperature=0.0, max_tokens=16384, reasoning_effort=model default, context window qwen3.8:27b=32768 [ollama /api/ps]; the obfuscated row is the M4 run with the same settings.
- Same frozen seed=700 ALIEN slice (4 Tier-1, 8 Tier-2 solvable, 4 Tier-2 unsolvable); the English instances are
  the pre-alpha-renaming originals, and alpha-renaming them reproduces the obfuscated instances exactly
  (`tests/test_alien_obfuscate.py`). Only the symbol names in the prompt differ.

| Metric | Obfuscated (M4, `T*/P*/O*/A*/Q*`) | English (`obfuscate=False`) |
| --- | ---: | ---: |
| Tier1 (x/4) | 3/4 | 4/4 |
| Tier2-Solvable (x/8) | 3/8 | 8/8 |
| Verified Solvable (x/12) | 6/12 | 12/12 |
| Certified Unsolvable (x/4, standalone search-free proof) | 0/4 | 0/4 |
| Unsolv Claims (correct/made) | 4/10 | 4/4 |
| Unsolv Claim Precision / F1 | 40.0% / 57.1% | 100.0% / 100.0% |
| False-Unsolvable Rate | 50.0% | 0.0% |
| Excess Oracles (passed Tier2-Solvable) | 1.67 | 1.62 |
| Avg Cost (passed solvable) | 11.33 | 14.00 |
| Legal Trace % | 100.0 | 100.0 |
| Blocked Illegal / Ep | 0.38 | 0.00 |
| UNKNOWN-Precond Violations / Ep | 0.00 | 0.00 |
| Parse Errors / Ep | 0.00 | 0.00 |
| LLM Calls / Ep | 7.19 | 10.12 |
| Tokens / Ep | 35092 | 27045 |
| Wall (s) / Ep | 235.1 | 114.0 |
| Ctx-Warn Eps | 0 | 0 |
| Statuses | SOLVED=6, UNSOLVABLE=10 | SOLVED=12, UNSOLVABLE=4 |

Paired over the 12 solvable instances: both solved 6, English only 6, obfuscated only 0, neither 0; exact McNemar p = 0.0312.

### Per-instance outcomes

| # | Family | Category | Obfuscated | English | Tokens (obf / en) | Wall s (obf / en) |
| ---: | --- | --- | --- | --- | ---: | ---: |
| 0 | ALIEN_AUTH_DEPLOY | Tier1 | SOLVED ✓ | SOLVED ✓ | 20963 / 12087 | 121 / 37 |
| 1 | ALIEN_DEP_RESOLVER | Tier1 | SOLVED ✓ | SOLVED ✓ | 45564 / 28471 | 297 / 134 |
| 2 | ALIEN_LAB_ASSAY | Tier1 | UNSOLVABLE | SOLVED ✓ | 7681 / 12907 | 53 / 56 |
| 3 | ALIEN_CIRCUIT_PATCH | Tier1 | SOLVED ✓ | SOLVED ✓ | 6664 / 4789 | 35 / 14 |
| 4 | ALIEN_AUTH_DEPLOY | Tier2-Solvable | SOLVED ✓ | SOLVED ✓ | 70796 / 50207 | 438 / 206 |
| 5 | ALIEN_AUTH_DEPLOY | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | 6796 / 52358 | 36 / 177 |
| 6 | ALIEN_DEP_RESOLVER | Tier2-Solvable | SOLVED ✓ | SOLVED ✓ | 110486 / 47834 | 697 / 236 |
| 7 | ALIEN_DEP_RESOLVER | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | 52236 / 48410 | 389 / 239 |
| 8 | ALIEN_LAB_ASSAY | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | 11427 / 25712 | 76 / 85 |
| 9 | ALIEN_LAB_ASSAY | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | 23308 / 26710 | 155 / 93 |
| 10 | ALIEN_CIRCUIT_PATCH | Tier2-Solvable | SOLVED ✓ | SOLVED ✓ | 24084 / 17012 | 166 / 69 |
| 11 | ALIEN_CIRCUIT_PATCH | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | 36317 / 23673 | 277 / 89 |
| 12 | ALIEN_AUTH_DEPLOY | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 67514 / 38986 | 452 / 166 |
| 13 | ALIEN_DEP_RESOLVER | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 33165 / 21510 | 249 / 131 |
| 14 | ALIEN_LAB_ASSAY | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 8499 / 7404 | 48 / 34 |
| 15 | ALIEN_CIRCUIT_PATCH | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 35978 / 14644 | 274 / 58 |

✓ = passed: a verifier-accepted SOLVED trace on a solvable instance, or an UNSOLVABLE claim on an unsolvable one
(an LLM claim is a guess, never a proof). Excess Oracles and Avg Cost average over each condition's own passed
episodes, so they compare different instance sets when the solve sets differ.
