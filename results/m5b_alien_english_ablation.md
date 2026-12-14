## Milestones 5B/5C: Obfuscated vs. English ALIEN (same 16 instances)

- Row: `LLM-FreeAction [qwen3.8:27b, reasoning=default]`. English runs: max_steps=60, retries/step=3, max_time=1800s, temperature=0.0, max_tokens=16384, reasoning_effort=model default, context window qwen3.8:27b=32768 [ollama /api/ps]; the obfuscated row is the M4 run with the same settings.
- Same frozen seed=700 ALIEN slice (4 Tier-1, 8 Tier-2 solvable, 4 Tier-2 unsolvable); the English instances are
  the pre-alpha-renaming originals, and alpha-renaming them reproduces the obfuscated instances exactly
  (`tests/test_alien_obfuscate.py`). Only the symbol names in the prompt differ.
- Neutral English (M5C): no symbol contains `trap` or `decoy`; the four former `*_trap` actions are now
  `fast_cutover`, `hot_energize`, `install_exp`, `install_legacy` (the obfuscated suite stays bit-identical).
- Spoiler English is the archived M5B run made while those four action names still ended in `_trap`.

| Metric | Obfuscated (M4, `T*/P*/O*/A*/Q*`) | Neutral English (`obfuscate=False`, M5C) | Spoiler English (archived M5B, `*_trap` names) |
| --- | ---: | ---: | ---: |
| Tier1 (x/4) | 3/4 | 4/4 | 4/4 |
| Tier2-Solvable (x/8) | 3/8 | 8/8 | 8/8 |
| Verified Solvable (x/12) | 6/12 | 12/12 | 12/12 |
| Certified Unsolvable (x/4, standalone search-free proof) | 0/4 | 0/4 | 0/4 |
| Unsolv Claims (correct/made) | 4/10 | 4/4 | 4/4 |
| Unsolv Claim Precision / F1 | 40.0% / 57.1% | 100.0% / 100.0% | 100.0% / 100.0% |
| False-Unsolvable Rate | 50.0% | 0.0% | 0.0% |
| Excess Oracles (passed Tier2-Solvable) | 1.67 | 1.75 | 1.62 |
| Avg Cost (passed solvable) | 11.33 | 14.08 | 14.00 |
| Legal Trace % | 100.0 | 100.0 | 100.0 |
| Blocked Illegal / Ep | 0.38 | 0.00 | 0.00 |
| UNKNOWN-Precond Violations / Ep | 0.00 | 0.00 | 0.00 |
| Parse Errors / Ep | 0.00 | 0.00 | 0.00 |
| LLM Calls / Ep | 7.19 | 10.12 | 10.12 |
| Tokens / Ep | 35092 | 27479 | 27045 |
| Wall (s) / Ep | 235.1 | 118.2 | 114.0 |
| Ctx-Warn Eps | 0 | 0 | 0 |
| Statuses | SOLVED=6, UNSOLVABLE=10 | SOLVED=12, UNSOLVABLE=4 | SOLVED=12, UNSOLVABLE=4 |

- Paired over the 12 solvable instances, neutral English vs. obfuscated: both solved 6, neutral English only 6, obfuscated only 0, neither 0; exact McNemar p = 0.0312.
- Paired over the 12 solvable instances, spoiler English vs. obfuscated: both solved 6, spoiler English only 6, obfuscated only 0, neither 0; exact McNemar p = 0.0312.
- Paired over the 12 solvable instances, spoiler English vs. neutral English: both solved 12, spoiler English only 0, neutral English only 0, neither 0; exact McNemar p = 1.0000.

### Per-instance outcomes

| # | Family | Category | Obfuscated | Neutral English | Spoiler English | Tokens (obfuscated / neutral English / spoiler English) | Wall s (obfuscated / neutral English / spoiler English) |
| ---: | --- | --- | --- | --- | --- | ---: | ---: |
| 0 | ALIEN_AUTH_DEPLOY | Tier1 | SOLVED ✓ | SOLVED ✓ | SOLVED ✓ | 20963 / 12231 / 12087 | 121 / 39 / 37 |
| 1 | ALIEN_DEP_RESOLVER | Tier1 | SOLVED ✓ | SOLVED ✓ | SOLVED ✓ | 45564 / 27592 / 28471 | 297 / 127 / 134 |
| 2 | ALIEN_LAB_ASSAY | Tier1 | UNSOLVABLE | SOLVED ✓ | SOLVED ✓ | 7681 / 13100 / 12907 | 53 / 58 / 56 |
| 3 | ALIEN_CIRCUIT_PATCH | Tier1 | SOLVED ✓ | SOLVED ✓ | SOLVED ✓ | 6664 / 4699 / 4789 | 35 / 14 / 14 |
| 4 | ALIEN_AUTH_DEPLOY | Tier2-Solvable | SOLVED ✓ | SOLVED ✓ | SOLVED ✓ | 70796 / 55009 / 50207 | 438 / 254 / 206 |
| 5 | ALIEN_AUTH_DEPLOY | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | SOLVED ✓ | 6796 / 53485 / 52358 | 36 / 188 / 177 |
| 6 | ALIEN_DEP_RESOLVER | Tier2-Solvable | SOLVED ✓ | SOLVED ✓ | SOLVED ✓ | 110486 / 51586 / 47834 | 697 / 255 / 236 |
| 7 | ALIEN_DEP_RESOLVER | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | SOLVED ✓ | 52236 / 49093 / 48410 | 389 / 245 / 239 |
| 8 | ALIEN_LAB_ASSAY | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | SOLVED ✓ | 11427 / 26059 / 25712 | 76 / 89 / 85 |
| 9 | ALIEN_LAB_ASSAY | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | SOLVED ✓ | 23308 / 27145 / 26710 | 155 / 97 / 93 |
| 10 | ALIEN_CIRCUIT_PATCH | Tier2-Solvable | SOLVED ✓ | SOLVED ✓ | SOLVED ✓ | 24084 / 16771 / 17012 | 166 / 66 / 69 |
| 11 | ALIEN_CIRCUIT_PATCH | Tier2-Solvable | UNSOLVABLE | SOLVED ✓ | SOLVED ✓ | 36317 / 23034 / 23673 | 277 / 80 / 89 |
| 12 | ALIEN_AUTH_DEPLOY | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 67514 / 37024 / 38986 | 452 / 145 / 166 |
| 13 | ALIEN_DEP_RESOLVER | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 33165 / 19095 / 21510 | 249 / 124 / 131 |
| 14 | ALIEN_LAB_ASSAY | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 8499 / 7557 / 7404 | 48 / 36 / 34 |
| 15 | ALIEN_CIRCUIT_PATCH | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 35978 / 16189 / 14644 | 274 / 74 / 58 |

✓ = passed: a verifier-accepted SOLVED trace on a solvable instance, or an UNSOLVABLE claim on an unsolvable one
(an LLM claim is a guess, never a proof). Excess Oracles and Avg Cost average over each condition's own passed
episodes, so they compare different instance sets when the solve sets differ. Wall time depends on box load
and throughput on the day of each run; compare tokens rather than seconds.
