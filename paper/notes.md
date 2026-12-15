# Argument sheet (EAAI manuscript)

Target: Engineering Applications of Artificial Intelligence (Elsevier, `elsarticle` 3p).
Storyline: the user's four-beat EAAI plan (2026-12-14), with claims kept to what the
committed results support (see "Corrections to the storyline" below).

## Problem
Supervisory planning in engineering plants (commissioning, fault isolation, cutover) with
incomplete state knowledge. Three requirements: hard safety (act only on KNOWN preconditions),
sensing economy (tests cost), auditable infeasibility (checkable proof of "no plan").

## Gap
- Contingent planners are sound but give no independently checkable unsolvability proof.
- Certified unsolvability exists for classical planning only (Eriksson et al. 2017/2018).
- LLM planning studies are fully observable, with no sensing and no proofs; recent work shows
  missed detection of unsolvable tasks (under 10% recognized, arXiv 2610.22469).
- Learned planners transfer poorly to unseen domains.

## Contribution
1. Stdlib-only three-valued kernel and closed-loop referee with an independent trace verifier.
2. Three search-free certificate kinds (FactClosure, WeakInductiveSet, ContingentInductiveSet).
3. Replicable benchmark: 7 procedural archetypes + 4 hand-written ALIEN case studies, opaque renaming.
4. Controlled comparison FD-K0 vs MinFeat_L6 vs open-weight reasoning LLMs, with ablations of
   names, history format and completion budget; deployment guide.

## Claims and evidence
| Claim | Evidence (results/) |
|---|---|
| Certificates confirm 553/559 claims, median check 1.98 ms | m5a_scaled_eval.json (summary.certificates) |
| 6 uncertified claims are correct; cap of 200k states is the cause | m5c_uncertified_fd.md |
| FD-K0 highest coverage (98.4%), 217 ms median | m5a_scaled_eval.json, overall rows |
| FD-K0 2.62-2.71 excess oracles vs MinFeat 0.84-0.89; reversed on ALIEN (0.97-1.17 vs 2.18) | m5a overall and alien rows |
| FD-K0 enters avoidable dead ends on 3 solvable circuit instances; MinFeat never | m5a episodes (alien 27, 59, 61) |
| MinFeat ALIEN Tier-2 solvable 91.7 +- 7.2 vs Full_L6 58.3 +- 23.7 vs Shallow 12.5 | m3a_audit.json summary_comparison, m3b part1 summary |
| Best LLM 8/24 vs MinFeat 23/24; 0/12 on TEST d=3; 0/8 certified | m4_llm_showdown.json overall |
| Thinking LLMs false-unsolvable 33-88% (overall rows) | m4_llm_showdown.json overall |
| English names: 6/12 -> 12/12, McNemar p = 0.031; neutral = spoiler | m5b_alien_english_ablation.json |
| TEST d=3 failures are completion-bound, not context-bound; 28k cap still 0/12 | m5c_markovian_test.json |
| Macros shorten search, never faster; MinFeat ALIEN 28 -> 24 | m3b_lockin_macros.json part3 |
| Latent dead-end jump 1.57-1.64 (MinFeat) / 1.81 (Full) on ALIEN only; AUROC 0.65-0.73 | m3b part2 |

## Corrections to the storyline (numbers that did not match the JSON)
- "1.62 excess tests, 114 s" is the spoiler-English run; neutral English is 1.75 and 118 s.
- "502 B" FactClosure certificates: the JSON mean is about 2,500 bytes.
- "33%-92% false surrender": 91.7% is one per-suite cell; the overall thinking rows span 33.3-87.5%.
- "4-21 minute latencies": per-episode means are about 3-14 min (M4) and 21 min (28k run).
- ContingentInductiveSet certificates are implemented but none was emitted in the evaluation.
- "8.9% unsolvable detection" (arXiv 2610.22469) is not in the abstract; the abstract says
  "under 10% of episodes", which is what the paper cites.
- "~400x slower (520 s vs 1.2 s)" holds (520.4 / 1.29 = 403).
- The "3x fewer excess tests" holds overall but reverses on ALIEN; the paper says so.
- Macros: depth falls, but they are slower everywhere and cost MinFeat 4 ALIEN instances.

## Limitations to state
0-approximation (no disjunctive knowledge); no CLG/PO-PRP baseline; self-made domains;
explicit 200k-state certificate cap; grounded network; small LLM slices, one run, temperature 0,
local models up to 35B only.

## Adversarial review (2026-12-14) and M5D forensics
Results: results/m5d_forensics.{json,md}, results/m5d_uncertifiable_roots.json,
results/m5d_heldout_full.{json,md}; scripts benchmarks/diag_m5d_forensics.py and
benchmarks/diag_m5d_heldout_full.py.
- Certificates: 553/559 claims carry a valid certificate of a dead end at the final state; only 16
  cover the instance (FD-K0, TEST, sensing-only prefix). Search and neural planners: 0.
- Instance level, referee-side: 0/40 at s0 (2M cap); 10/40 at the sensing closure (8 TEST
  contingency-gate, ALIEN 23 and 55). For the other 30 a goal state is reachable in some consistent
  world from the sensing closure, so no FactClosure/WeakInductiveSet can exist before acting.
- LLM false claims (M4, 111): 95 premature surrender (claim state still solvable in the hidden
  world), 16 post-trap, 0 inconclusive. qwen3.8:27b has 11/33 post-trap.
- LLM true claims (M4, 55): 25 certifiable post hoc as dead ends, 2 at instance level.
- FD-K0 on the LLM slice: 23/24 solved, 8/9 claims correct, 8/8 certified, about 0.3 s per episode.
- Held-out ALIEN 32-63: identical per-domain results for all variants and seeds; same domains and
  structure, only new hidden worlds. Shows stability, not freedom from selection on ALIEN.
- Capped LLM calls stored no text: repetition loops under greedy decoding cannot be checked.
- n_min: TEST min(d,4) active unknowns (plus as many decoys); ALIEN hand-set lower bounds; no
  passed episode went below it.
- Ollama 0.40.21, Q4_K_M; qwen3.5:4b model file was replaced after the runs (digest TODO).

## Adversarial review 2 (2026-12-14): what was checked and changed

- Abstract claimed English names fail on procedural tasks: never tested (TEST has opaque names only). Rewritten.
- Table 7 used model-emitted certificates (always 0). Now referee certificates: opaque 3/4, neutral 4/4, spoiler 4/4 (m5d_forensics.json).
- MinFeat timeouts: 100 failed solvable episodes; 88 sensing-only (world unchanged); 12 rerun x3 on the laptop GPU and replayed: all final states still solvable (results/m5e_timeouts.*). Claim upgraded: never left a solvable plant in a dead end.
- FD-K0/GBFS trap instances (ALIEN 27, 59, 61): A*(h_max) solved all three; MinFeat solved them with 2/3 seeds at 5k nodes.
- Added Table Stats (benchmarks/diag_benchmark_stats.py -> paper/tables/stats.tex) and training details (from results/m3*_train_*.json and neural_core/train.py).
- ContingentInductiveSet demoted to "supported, not evaluated". Certificate root renamed s_r.
- Section 7.1/7.2 moved to Appendix C. FONDANT (arXiv 2609.35160) cited. Bib: 9 preprints -> published versions, Bryant initials, TODO notes removed.
- Not done: sampled-decoding rerun (box busy). Miro-Lopez-Feliu "duplicate author" is not an error: arXiv lists Oriol and Oscar as two authors.
- Reviewer misreadings: "action a" (paper uses alpha); Fig 1 clipping (not clipped in current PDF); macro 2,755 ms is over all 26 instances (3,763 ms is the Tier-2 solvable subset).

## Adversarial review 3 (2026-12-15)

- Fixed: Gilmer (ICML 2017, PMLR 70) and Schlichtkrull (ESWC 2018, LNCS 10843) now cite published versions (key renamed schlichtkrull2018modeling); Fig. 1 border widened to 6 pt (was not clipped; text extraction only).
- Added Table ScaledSuites (per-suite rates; exported by export_results.py). It shows MinFeat_L6 [2 s] at 74.0% on ALIEN, below GBFS on ALIEN Tier-2 solvable; stated in RQ2.
- RQ2: reruns explained (scaled eval logged counts, not traces). RQ3: instance-level certificate gap explained (A* acts once before the revealing test; checked locally on test_d3 #48, #52, #54).
- RQ5: noted that keeping the "opaque identifiers" rule could only work against the English runs.
- Already in place: Table 8 dagger; lm_factory/lm_rhw spelling; 2,755 ms matches m3b_lockin_macros.json; highlights.tex.
- Declined: renaming alpha (distinct from a in STIX); Proposition environments (house rule; soundness argued in prose); Miro-Lopez-Feliu duplicate (arXiv lists both authors).
- Open: sampled-decoding control (needs the box); make the GitHub repo public.

## Adversarial review 4 (2026-12-15)

- Fixed: LLM rows of the RQ4 table ordered by model size (export_results.py); Fig. 1 last label rewrapped.
- Fixed: the dead-end claim for MinFeat_L6 is now scoped to the episodes we could check (88 sensing-only + 36 reruns); the final states of the 12 stored action-executing episodes are unknown. Abstract, introduction, RQ2, deployment table and text, conclusions.
- Already in place: Table 9 dagger is on the row label; "pro problem" is a PDF hyphenation artifact, not in the source.
- Kept: Miro-Lopez-Feliu entry (arXiv 2610.22469 lists Oriol Miro-Lopez-Feliu and Oscar Miró López-Feliu as separate authors).
