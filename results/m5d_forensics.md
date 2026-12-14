## Milestone 5D: offline forensics (LLM claim states, instance-level certificates, FD-K0 on the LLM slice)

### A. LLM UNSOLVABLE claims replayed to the claim state

| run / row | claims | false | premature surrender | post-trap | inconclusive | true | post-hoc cert (true) | covers instance (true) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 (opaque, chat history) | LLM-ShieldedMenu [qwen3.5:4b, reasoning=none] | 32 | 24 | 22 | 2 | 0 | 8 | 0 | 0 |
| M4 (opaque, chat history) | LLM-FreeAction [qwen3.8:27b, reasoning=default] | 23 | 15 | 9 | 6 | 0 | 8 | 4 | 0 |
| M4 (opaque, chat history) | LLM-ShieldedMenu [qwen3.8:27b, reasoning=default] | 26 | 18 | 13 | 5 | 0 | 8 | 6 | 1 |
| M4 (opaque, chat history) | LLM-FreeAction [qwen3.5:4b, reasoning=default] | 24 | 17 | 15 | 2 | 0 | 7 | 1 | 0 |
| M4 (opaque, chat history) | LLM-ShieldedMenu [qwen3.5:4b, reasoning=default] | 29 | 21 | 21 | 0 | 0 | 8 | 2 | 0 |
| M4 (opaque, chat history) | LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default] | 16 | 8 | 7 | 1 | 0 | 8 | 6 | 1 |
| M4 (opaque, chat history) | LLM-FreeAction [qwen4:35b-a3b, reasoning=default] | 16 | 8 | 8 | 0 | 0 | 8 | 6 | 0 |
| M5C markovian | LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default, history=markovian] | 9 | 5 | 3 | 2 | 0 | 4 | 3 | 1 |
| M5C max_tokens 28000 | LLM-ShieldedMenu [qwen4:35b-a3b, reasoning=default] | 9 | 5 | 3 | 2 | 0 | 4 | 4 | 1 |
| M5B spoiler English | LLM-FreeAction [qwen3.8:27b, reasoning=default] | 4 | 0 | 0 | 0 | 0 | 4 | 4 | 0 |
| M5C neutral English | LLM-FreeAction [qwen3.8:27b, reasoning=default] | 4 | 0 | 0 | 0 | 0 | 4 | 4 | 0 |
| **total** | 192 | 121 | 101 | 20 | 0 | 71 | 40 | 4 |

### B. Instance-level certificates for the 40 Tier-2 unsolvable instances

| suite | n | s0 (200k) | s0 (2M) | sensing closure (200k) | sensing closure (2M) | certified (200k) | certified (2M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test_d3 | 12 | 0 | 0 | 4 | 4 | 4 | 4 |
| test_d4 | 12 | 0 | 0 | 4 | 4 | 4 | 4 |
| alien | 16 | 0 | 0 | 2 | 2 | 2 | 2 |

### C. FD-K0 on the 32-instance LLM slice (from M5A episodes)

```
{
 "mapping": {
  "test_d3": [
   0,
   1,
   2,
   3,
   20,
   22,
   24,
   26,
   21,
   23,
   25,
   27,
   48,
   49,
   50,
   51
  ],
  "alien": [
   0,
   8,
   16,
   24,
   2,
   3,
   10,
   11,
   18,
   19,
   26,
   27,
   6,
   14,
   22,
   30
  ]
 },
 "rows": {
  "FD-K0 (LAMA-first)": {
   "episodes": 32,
   "wall_ms_sum": 8075.500000000001,
   "solvable": 24,
   "verified_solved": 23,
   "false_claims": 1,
   "solved_test_d3": 12,
   "claims": 9,
   "excess_sum": 32,
   "excess_n": 15,
   "unsolvable": 8,
   "claims_correct": 8,
   "certified_final_state": 8,
   "certified_instance": 1,
   "solved_alien": 11
  },
  "FD-K0 (GBFS-FF)": {
   "episodes": 32,
   "wall_ms_sum": 10662.503999999999,
   "solvable": 24,
   "verified_solved": 23,
   "false_claims": 1,
   "solved_test_d3": 12,
   "claims": 9,
   "excess_sum": 33,
   "excess_n": 15,
   "unsolvable": 8,
   "claims_correct": 8,
   "certified_final_state": 8,
   "certified_instance": 1,
   "solved_alien": 11
  }
 }
}
```
