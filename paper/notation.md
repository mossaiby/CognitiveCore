# Terms and symbols

## Symbols
| Symbol | Meaning | Macro |
|---|---|---|
| $\mathscr{A}$ | finite set of ground atoms | |
| $s$ | knowledge state, $s:\mathscr{A}\to\{\TT,\FF,\UU\}$ | |
| $\TT, \FF, \UU$ | known true, known false, unknown | `\TT`, `\FF`, `\UU` |
| $\ell=(a,v)$ | literal: atom $a$ with value $v\in\{\TT,\FF\}$ | |
| $\alpha$ | action | |
| $o$ | oracle (diagnostic test) | |
| $\pre(\cdot)$, $\eff(\cdot)$, $\obs(o)$ | preconditions, effects, observed atoms | `\pre`, `\eff`, `\obs` |
| $\mathrm{add}(x)$ | literals an operator can add (FactClosure) | |
| $w$ | hidden world, $w:\mathscr{A}\to\{\TT,\FF\}$ | |
| $G$ | goal literals | |
| $S_G$ | knowledge states satisfying the goal | |
| $s_0$ | root state of a certificate (the planner's final state) | |
| $R$ | literal set of a FactClosure certificate | |
| $D$ | state set of an inductive certificate | |
| $\mathrm{succ}(s)$ | successors under all applicable actions and all oracle outcomes | |
| $n_{\mathrm{o}}$, $n_{\mathrm{o}}^{\min}$, $n_{\mathrm{ex}}$ | oracle calls, minimum oracle calls, excess oracle calls | |
| $d$ | generator difficulty | |

## Terms (use consistently)
- knowledge-level contingent planning (not "epistemic planning")
- oracle = diagnostic test = sensing action
- Tier-1 (fully observable), Tier-2 solvable, Tier-2 unsolvable
- ALIEN domains / case studies; TEST archetypes
- FD-K0; MinFeat_L6, Full_L6, Shallow_L1; rollout planner, adaptive planner
- free protocol, menu protocol; chat history, Markovian history; completion limit
- trap entry = UNSOLVABLE on a solvable instance after an avoidable dead end
- false-unsolvable rate; excess oracle calls; certified UNSOLVABLE
