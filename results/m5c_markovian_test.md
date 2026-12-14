## Milestone 5C: chat vs. markovian history vs. larger completion budget, TEST d=3 (same 16 instances)

- Row: `LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default]` (chat, M4) vs. `LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default, history=markovian]` vs. the chat row rerun with a 28,000-token completion budget. All runs: temperature=0.0, retries/step=3, max_steps=60, reasoning_effort=model default, 32768-token context.
- Every mode sends a fresh two-message request per decision (system: rules, output schema, domain, goal).
  Chat: verbose history of the last 16 steps + state + unmet goal literals + menu + feedback.
  Markovian: one compact line per executed step for the whole episode + state once + menu + current-step feedback.

| Metric | Chat (M4 prompt) | Markovian (M5C) | Chat, max_tokens 28000 (M5C) |
| --- | ---: | ---: | ---: |
| Settings | max_tokens=16384, max_time=1800s | max_tokens=16384, max_time=1800s | max_tokens=28000, max_time=3600s |
| Tier1 (x/4) | 0/4 | 0/4 | 0/4 |
| Tier2-Solvable (x/8) | 0/8 | 0/8 | 0/8 |
| Verified Solvable (x/12) | 0/12 | 0/12 | 0/12 |
| Certified Unsolvable (x/4, standalone search-free proof) | 0/4 | 0/4 | 0/4 |
| Unsolv Claims (correct/made) | 4/8 | 4/9 | 4/9 |
| Unsolv Claim Precision / F1 | 50.0% / 66.7% | 44.4% / 61.5% | 44.4% / 61.5% |
| False-Unsolvable Rate | 33.3% | 41.7% | 41.7% |
| Blocked Illegal / Ep | 0.00 | 0.00 | 0.00 |
| Parse Errors / Ep | 3.12 | 2.38 | 3.00 |
| LLM Calls / Ep | 4.88 | 3.62 | 5.56 |
| Prompt tokens / call | 2172 | 2101 | 2177 |
| Completion tokens / call | 13351 | 13041 | 21184 |
| Episodes with a max_tokens stop | 11/16 | 10/16 | 11/16 |
| Calls with a context/length warning | 50 | 38 | 48 |
| Episodes ended by the per-episode clock | 0/16 | 0/16 | 1/16 |
| Tokens / Ep | 75672 | 54893 | 129946 |
| Wall (s) / Ep | 864.9 | 484.0 | 1254.2 |
| Statuses | RETRIES_EXHAUSTED=8, UNSOLVABLE=8 | RETRIES_EXHAUSTED=7, UNSOLVABLE=9 | RETRIES_EXHAUSTED=6, TIMEOUT=1, UNSOLVABLE=9 |

Reading: the prompt is about 2172 (chat) vs. 2101 (markovian) tokens per call, far below the 32k window, while 11/16 vs. 10/16 episodes had a call end at the max_tokens completion cap with no answer. Prompt history was not the binding limit; the completion budget is.
With a 28,000-token completion budget, 11/16 episodes still hit the cap and 0/12 solvable instances are verified-solved (vs. 0/12 at 16,384).

### Context headroom per call (32,768-token window)

Each decision is a fresh two-message request, so the prompt never accumulates earlier completions; a retry only
appends that step's referee feedback (a few dozen tokens). A call stopped by `max_tokens` ends with
completion == max_tokens exactly; a call truncated by the context window would end with prompt + completion
== the window instead.

| Run | Calls logged | Prompt tokens (min-max) | Max prompt+completion | Min headroom | Length stops (at max_tokens exactly) | Calls reaching the window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat (M4 prompt) (max_tokens=16384) | 78 | 1,906-2,362 | 18,727 | 14,041 | 50 (50) | 0 |
| Markovian (M5C) (max_tokens=16384) | 58 | 1,866-2,296 | 18,680 | 14,088 | 38 (38) | 0 |
| Chat, max_tokens 28000 (M5C) (max_tokens=28000) | 89 | 1,891-2,393 | 30,372 | 2,396 | 48 (48) | 0 |

#### Per-call tokens, Chat, max_tokens 28000 (M5C), instances #06, #07

| # | Step | Attempt | Prompt | Completion | Prompt+completion | Headroom | Finish | Verdict |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 6 | 0 | 0 | 2,223 | 28,000 | 30,223 | 2,545 | length | parse_errors |
| 6 | 0 | 1 | 2,264 | 28,000 | 30,264 | 2,504 | length | parse_errors |
| 6 | 0 | 2 | 2,285 | 15,439 | 17,724 | 15,044 | stop | ACCEPTED |
| 6 | 1 | 0 | 2,268 | 28,000 | 30,268 | 2,500 | length | parse_errors |
| 6 | 1 | 1 | 2,309 | 7,730 | 10,039 | 22,729 | stop | ACCEPTED |
| 6 | 2 | 0 | 2,283 | 28,000 | 30,283 | 2,485 | length | parse_errors |
| 6 | 2 | 1 | 2,324 | 17,019 | 19,343 | 13,425 | stop | ACCEPTED |
| 6 | 3 | 0 | 2,298 | 28,000 | 30,298 | 2,470 | length | parse_errors |
| 6 | 3 | 1 | 2,339 | 20,039 | 22,378 | 10,390 | stop | ACCEPTED |
| 6 | 4 | 0 | 2,331 | 28,000 | 30,331 | 2,437 | length | parse_errors |
| 6 | 4 | 1 | 2,372 | 28,000 | 30,372 | 2,396 | length | parse_errors |
| 6 | 4 | 2 | 2,393 | 5,746 | 8,139 | 24,629 | stop | ACCEPTED |
| 6 | 5 | 0 | 2,326 | 3,402 | 5,728 | 27,040 | stop | ACCEPTED |
| 6 | 6 | 0 | 2,292 | 1,718 | 4,010 | 28,758 | stop | ACCEPTED |
| 7 | 0 | 0 | 2,176 | 28,000 | 30,176 | 2,592 | length | parse_errors |
| 7 | 0 | 1 | 2,217 | 28,000 | 30,217 | 2,551 | length | parse_errors |
| 7 | 0 | 2 | 2,238 | 27,426 | 29,664 | 3,104 | stop | ACCEPTED |
| 7 | 1 | 0 | 2,118 | 28,000 | 30,118 | 2,650 | length | parse_errors |
| 7 | 1 | 1 | 2,159 | 28,000 | 30,159 | 2,609 | length | parse_errors |
| 7 | 1 | 2 | 2,180 | 12,289 | 14,469 | 18,299 | stop | ACCEPTED |
| 7 | 2 | 0 | 2,134 | 23,651 | 25,785 | 6,983 | stop | ACCEPTED |
| 7 | 3 | 0 | 2,184 | 12,114 | 14,298 | 18,470 | stop | ACCEPTED |
| 7 | 4 | 0 | 2,206 | 17,860 | 20,066 | 12,702 | stop | ACCEPTED |
| 7 | 5 | 0 | 2,223 | 8,349 | 10,572 | 22,196 | stop | ACCEPTED |
| 7 | 6 | 0 | 2,215 | 28,000 | 30,215 | 2,553 | length | parse_errors |
| 7 | 6 | 1 | 2,256 | 28,000 | 30,256 | 2,512 | length | parse_errors |
| 7 | 6 | 2 | 2,277 | 28,000 | 30,277 | 2,491 | length | parse_errors |
| 7 | 6 | 3 | 2,298 | 12,403 | 14,701 | 18,067 | stop | ACCEPTED |
| 7 | 7 | 0 | 2,232 | 28,000 | 30,232 | 2,536 | length | parse_errors |

- Paired over the 12 solvable instances, markov vs. chat: both solved 0, markov only 0, chat only 0, neither 12; exact McNemar p = 1.0000.
- Paired over the 12 solvable instances, chat 28k vs. chat: both solved 0, chat 28k only 0, chat only 0, neither 12; exact McNemar p = 1.0000.

### Per-instance outcomes

| # | Category | Chat | Markovian | Chat, max_tokens 28000 | Calls (chat / markov / chat 28k) | Prompt tok (chat / markov / chat 28k) | Completion tok (chat / markov / chat 28k) | max_tokens stop (chat / markov / chat 28k) |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| 0 | Tier1 | UNSOLVABLE | RETRIES_EXHAUSTED | UNSOLVABLE | 1 / 4 / 2 | 1950 / 7906 / 3841 | 1038 / 65536 / 23285 | no / yes / no |
| 1 | Tier1 | RETRIES_EXHAUSTED | UNSOLVABLE | RETRIES_EXHAUSTED | 4 / 4 / 4 | 7810 / 7650 / 7810 | 65536 / 50368 / 112000 | yes / yes / yes |
| 2 | Tier1 | RETRIES_EXHAUSTED | UNSOLVABLE | RETRIES_EXHAUSTED | 4 / 2 / 4 | 8262 / 3962 / 8262 | 65536 / 18159 / 112000 | yes / no / yes |
| 3 | Tier1 | RETRIES_EXHAUSTED | UNSOLVABLE | UNSOLVABLE | 4 / 1 / 3 | 7934 / 1897 / 5914 | 65536 / 2588 / 63669 | yes / no / yes |
| 4 | Tier2-Solvable | UNSOLVABLE | RETRIES_EXHAUSTED | RETRIES_EXHAUSTED | 5 / 4 / 5 | 11534 / 9030 / 11534 | 66018 / 65536 / 134173 | yes / yes / yes |
| 5 | Tier2-Solvable | RETRIES_EXHAUSTED | UNSOLVABLE | RETRIES_EXHAUSTED | 5 / 2 / 4 | 10913 / 4282 / 8950 | 73958 / 9289 / 112000 | yes / no / yes |
| 6 | Tier2-Solvable | UNSOLVABLE | RETRIES_EXHAUSTED | UNSOLVABLE | 9 / 4 / 14 | 20614 / 8994 / 32307 | 119862 / 65536 / 267093 | yes / yes / yes |
| 7 | Tier2-Solvable | RETRIES_EXHAUSTED | UNSOLVABLE | TIMEOUT | 4 / 4 / 15 | 8890 / 8810 / 33113 | 65536 / 50224 / 338092 | yes / yes / yes |
| 8 | Tier2-Solvable | RETRIES_EXHAUSTED | RETRIES_EXHAUSTED | UNSOLVABLE | 6 / 4 / 7 | 13138 / 8266 / 14755 | 85194 / 65536 / 165367 | yes / yes / yes |
| 9 | Tier2-Solvable | UNSOLVABLE | RETRIES_EXHAUSTED | UNSOLVABLE | 2 / 8 / 9 | 4069 / 16642 / 19790 | 16559 / 122748 / 178390 | no / yes / yes |
| 10 | Tier2-Solvable | RETRIES_EXHAUSTED | RETRIES_EXHAUSTED | RETRIES_EXHAUSTED | 9 / 5 / 6 | 20562 / 11131 / 13507 | 129989 / 72290 / 160672 | yes / yes / yes |
| 11 | Tier2-Solvable | RETRIES_EXHAUSTED | RETRIES_EXHAUSTED | RETRIES_EXHAUSTED | 9 / 4 / 4 | 19740 / 8270 / 8418 | 131879 / 65536 / 112000 | yes / yes / yes |
| 12 | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 2 / 2 / 2 | 4393 / 4346 / 4393 | 8118 / 11023 / 7445 | no / no / no |
| 13 | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 3 / 1 / 3 | 6404 / 2013 / 6404 | 30936 / 4780 / 29175 | no / no / no |
| 14 | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 8 / 6 / 4 | 16739 / 12377 / 8328 | 99745 / 62366 / 47746 | yes / yes / no |
| 15 | Tier2-Unsolvable | UNSOLVABLE ✓ | UNSOLVABLE ✓ | UNSOLVABLE ✓ | 3 / 3 / 3 | 6438 / 6307 / 6438 | 15930 / 24890 / 22257 | no / no / no |

✓ = passed: a verifier-accepted SOLVED trace on a solvable instance, or an UNSOLVABLE claim on an unsolvable one
(an LLM claim is a guess, never a proof). A max_tokens stop means at least one call ended with
finish_reason=length: the hidden reasoning used the whole completion budget before any JSON was emitted.
