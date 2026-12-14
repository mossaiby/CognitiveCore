## Milestone 5C: chat vs. markovian history, TEST d=3 (same 16 instances)

- Row: `LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default]` (chat, M4) vs. `LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default, history=markovian]`. Settings (both runs): max_steps=60, retries/step=3, max_time=1800s, temperature=0.0, max_tokens=16384, reasoning_effort=model default, 32768-token context.
- Both modes send a fresh two-message request per decision (system: rules, output schema, domain, goal).
  Chat: verbose history of the last 16 steps + state + unmet goal literals + menu + feedback.
  Markovian: one compact line per executed step for the whole episode + state once + menu + current-step feedback.

| Metric | Chat (M4 prompt) | Markovian (M5C) |
| --- | ---: | ---: |
| Tier1 (x/4) | 0/4 | 0/4 |
| Tier2-Solvable (x/8) | 0/8 | 0/8 |
| Verified Solvable (x/12) | 0/12 | 0/12 |
| Certified Unsolvable (x/4, standalone search-free proof) | 0/4 | 0/4 |
| Unsolv Claims (correct/made) | 4/8 | 4/9 |
| Unsolv Claim Precision / F1 | 50.0% / 66.7% | 44.4% / 61.5% |
| False-Unsolvable Rate | 33.3% | 41.7% |
| Blocked Illegal / Ep | 0.00 | 0.00 |
| Parse Errors / Ep | 3.12 | 2.38 |
| LLM Calls / Ep | 4.88 | 3.62 |
| Prompt tokens / call | 2172 | 2101 |
| Completion tokens / call | 13351 | 13041 |
| Episodes with a max_tokens stop | 11/16 | 10/16 |
| Calls with a context/length warning | 50 | 38 |
| Tokens / Ep | 75672 | 54893 |
| Wall (s) / Ep | 864.9 | 484.0 |
| Statuses | RETRIES_EXHAUSTED=8, UNSOLVABLE=8 | RETRIES_EXHAUSTED=7, UNSOLVABLE=9 |

Reading: the prompt is about 2172 (chat) vs. 2101 (markovian) tokens per call, far below the 32k window, while 11/16 vs. 10/16 episodes had a call end at the max_tokens completion cap with no answer. Prompt history was not the binding limit; the completion budget is.

Paired over the 12 solvable instances: both solved 0, markovian only 0, chat only 0, neither 12; exact McNemar p = 1.0000.

### Per-instance outcomes

| # | Category | Chat | Markovian | Calls (chat / markov) | Prompt tok (chat / markov) | Completion tok (chat / markov) | max_tokens stop (chat / markov) |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 0 | Tier1 | UNSOLVABLE | RETRIES_EXHAUSTED | 1 / 4 | 1950 / 7906 | 1038 / 65536 | no / yes |
| 1 | Tier1 | RETRIES_EXHAUSTED | UNSOLVABLE | 4 / 4 | 7810 / 7650 | 65536 / 50368 | yes / yes |
| 2 | Tier1 | RETRIES_EXHAUSTED | UNSOLVABLE | 4 / 2 | 8262 / 3962 | 65536 / 18159 | yes / no |
| 3 | Tier1 | RETRIES_EXHAUSTED | UNSOLVABLE | 4 / 1 | 7934 / 1897 | 65536 / 2588 | yes / no |
| 4 | Tier2-Solvable | UNSOLVABLE | RETRIES_EXHAUSTED | 5 / 4 | 11534 / 9030 | 66018 / 65536 | yes / yes |
| 5 | Tier2-Solvable | RETRIES_EXHAUSTED | UNSOLVABLE | 5 / 2 | 10913 / 4282 | 73958 / 9289 | yes / no |
| 6 | Tier2-Solvable | UNSOLVABLE | RETRIES_EXHAUSTED | 9 / 4 | 20614 / 8994 | 119862 / 65536 | yes / yes |
| 7 | Tier2-Solvable | RETRIES_EXHAUSTED | UNSOLVABLE | 4 / 4 | 8890 / 8810 | 65536 / 50224 | yes / yes |
| 8 | Tier2-Solvable | RETRIES_EXHAUSTED | RETRIES_EXHAUSTED | 6 / 4 | 13138 / 8266 | 85194 / 65536 | yes / yes |
| 9 | Tier2-Solvable | UNSOLVABLE | RETRIES_EXHAUSTED | 2 / 8 | 4069 / 16642 | 16559 / 122748 | no / yes |
| 10 | Tier2-Solvable | RETRIES_EXHAUSTED | RETRIES_EXHAUSTED | 9 / 5 | 20562 / 11131 | 129989 / 72290 | yes / yes |
| 11 | Tier2-Solvable | RETRIES_EXHAUSTED | RETRIES_EXHAUSTED | 9 / 4 | 19740 / 8270 | 131879 / 65536 | yes / yes |
| 12 | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 2 / 2 | 4393 / 4346 | 8118 / 11023 | no / no |
| 13 | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 3 / 1 | 6404 / 2013 | 30936 / 4780 | no / no |
| 14 | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 8 / 6 | 16739 / 12377 | 99745 / 62366 | yes / yes |
| 15 | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 3 / 3 | 6438 / 6307 | 15930 / 24890 | no / no |

✓ = passed: a verifier-accepted SOLVED trace on a solvable instance, or an UNSOLVABLE claim on an unsolvable one
(an LLM claim is a guess, never a proof). A max_tokens stop means at least one call ended with
finish_reason=length: the hidden reasoning used the whole completion budget before any JSON was emitted.
