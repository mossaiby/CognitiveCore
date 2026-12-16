# CognitiveCore

Code, benchmark and results for the paper

> **Contingent planning with diagnostic tests under a sound referee: checkable dead-end
> certificates and a comparison of classical, neural and LLM planners**
> Farshid Mossaiby, submitted to *Engineering Applications of Artificial Intelligence* (2026).

The paper studies supervisory planning for commissioning, fault isolation and recovery when
part of the plant state is unknown. Every fact is known true, known false or unknown, and
diagnostic tests (oracles) reveal facts of a hidden plant state. A small referee executes the
plans and never runs an action whose precondition is not known to hold. Dead-end claims can be
backed by search-free certificates that anyone can check without planning. On this kernel the
paper compares a classical planner (Fast Downward), a small relational graph neural network
and open-weight reasoning LLMs.

## Repository layout

| folder | contents |
|---|---|
| `formal_core/` | Planning kernel, referee/verifier, certificates, symbolic planners, instance generator and the hand-written ALIEN case studies. Python standard library only. |
| `benchmarks/` | Fast Downward baseline (`fd_k0_baseline.py`), the 184-instance scaled evaluation (`eval_m5_scaled.py`) and offline diagnostics on stored logs (`diag_*.py`). |
| `neural_core/` | Graph encoding, the relational GNN, training, neural search, and the LLM agent and its evaluations. Needs PyTorch. |
| `tests/` | `pytest` suite. |
| `data/`, `checkpoints/` | Training data and the trained network checkpoints used in the paper. |
| `results/` | Every result file reported in the paper (`.json`, with `.md` summaries). |
| `paper/` | LaTeX source of the manuscript, tables, figures and their gnuplot scripts. `paper/submissions/` holds frozen copies of submitted versions. |

The file names follow the internal milestones of the project (M2 to M5E). The table below maps
them to the paper.

## From result files to the paper

The numbers in the paper's tables come from the committed JSON files through one script:

```
python paper/scripts/export_results.py
```

It writes `paper/tables/*.tex` and the CSV data of the figures in `paper/Figures/`. The
benchmark statistics table is written by `python -m benchmarks.diag_benchmark_stats`. Some
result files are quoted only in the text of the paper.

| paper | result file(s) |
|---|---|
| benchmark statistics | `results/benchmark_stats.json` |
| out-of-distribution transfer of the network, macros | `results/m3a_audit.json`, `results/m3b_lockin_macros.json` |
| scaled evaluation, per-suite results, certificates | `results/m5a_scaled_eval.json` |
| LLM agents and reference planners | `results/m4_llm_showdown.json`, `results/m5d_forensics.json` |
| English vs. opaque names | `results/m5b_alien_english_ablation.json`, `results/m5c_alien_neutral_27b.json` |
| completion budget and history mode | `results/m5c_markovian_test.json`, `results/m5c_maxtok28k_35b.json` |
| uncertified FD claims, timeouts, held-out ALIEN | `results/m5c_uncertified_fd.json`, `results/m5e_timeouts.json`, `results/m5d_heldout_full.json` |

To rebuild the PDF, run `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` on `paper/main.tex`.
Figures are built with `gnuplot <name>.plt` from `paper/Figures/` (cairo terminals, STIX Two
Text font).

## Installation

Python 3.10 or later. The kernel and certificates need nothing beyond the standard library:

```
pip install -e .[dev]
pytest
```

Further dependencies by part:

- **Neural planner:** PyTorch (the results used PyTorch 2.6).
- **Fast Downward baseline:** `pip install up-fast-downward`, or set `FAST_DOWNWARD_ROOT` to a
  Fast Downward build. The wheel ships a native Windows executable, so WSL is not needed.
- **LLM agents:** any OpenAI-compatible chat endpoint. The paper used Qwen models served by
  Ollama on a single 24 GB GPU.

## Reproducing the experiments

Each script prints its options with `--help`. The main entry points are:

```
# symbolic planners on the generated benchmark
python -m formal_core.benchmark --split test --tier all --output-json out.json

# scaled evaluation: FD-K0, symbolic and neural planners, with certificates
python -m benchmarks.eval_m5_scaled --groups fd,symbolic,neural --out results/m5a_scaled_eval.json

# train the network (writes a checkpoint and a summary JSON)
python -m neural_core.train --feature-mode minimal --seed 101

# LLM agents (free and menu protocols) against an OpenAI-compatible server
python -m neural_core.eval_m4_llm --base-url http://localhost:11434/v1 --model qwen3.8:27b
```

Use `--limit N` on the evaluation scripts for a quick smoke run. The full runs take hours, and
the LLM runs much longer. The scaled and LLM evaluations write results incrementally and continue an interrupted run
with `--resume`.

The benchmark instances are generated deterministically from fixed seeds: `seed=42` for the
procedural TEST suites and `seed=700` for the obfuscated ALIEN case studies. The `diag_*.py`
scripts and `export_results.py` work only on stored logs and need no planner or GPU.

## Notes on the claims

- A run counts as SOLVED only if the referee verifies its trace against the hidden plant state.
- An UNSOLVABLE claim is credited as certified only when a certificate checks at the claim
  state. The LLMs emit no certificates; for them, the referee extracts certificates after the
  run, and the paper marks these with a dagger.
- UNKNOWN (a timeout or budget limit) is never counted as UNSOLVABLE.

## Citation

If you use this code or benchmark, please cite the paper (reference to be updated after
publication):

```
@article{mossaiby2026contingent,
  title   = {Contingent planning with diagnostic tests under a sound referee: checkable
             dead-end certificates and a comparison of classical, neural and {LLM} planners},
  author  = {Mossaiby, Farshid},
  journal = {Engineering Applications of Artificial Intelligence},
  note    = {Submitted},
  year    = {2026}
}
```
