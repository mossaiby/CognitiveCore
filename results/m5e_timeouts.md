## M5E: MinFeat_L6 timeouts on solvable instances, and avoidability of FD-K0 traps

Failures on solvable instances: 100 episodes; 88 after a sensing-only prefix (world unchanged, instance still solvable); 12 after at least one action.

| episode | stored status | stored actions | rerun: status / actions / final state |
| --- | --- | ---: | --- |
| alien|27|MinFeat_L6 Rollout+Fallback|42|t2s | TIMEOUT | 1 | TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable |
| alien|59|MinFeat_L6 Rollout+Fallback|42|t2s | TIMEOUT | 1 | TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable |
| alien|61|MinFeat_L6 Rollout+Fallback|42|t2s | TIMEOUT | 1 | SOLVED / 5 / solvable; TIMEOUT / 1 / solvable; SOLVED / 5 / solvable |
| alien|27|MinFeat_L6 AdaptiveSearch(cert_only)|42|t2s | TIMEOUT | 1 | TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable |
| alien|59|MinFeat_L6 AdaptiveSearch(cert_only)|42|t2s | TIMEOUT | 1 | TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable |
| alien|61|MinFeat_L6 AdaptiveSearch(cert_only)|42|t2s | TIMEOUT | 1 | SOLVED / 5 / solvable; TIMEOUT / 1 / solvable; SOLVED / 5 / solvable |
| alien|11|MinFeat_L6 Rollout+Fallback|101|t2s | TIMEOUT | 2 | TIMEOUT / 2 / solvable; TIMEOUT / 2 / solvable; TIMEOUT / 2 / solvable |
| alien|12|MinFeat_L6 Rollout+Fallback|101|t2s | TIMEOUT | 1 | TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable |
| alien|42|MinFeat_L6 Rollout+Fallback|101|t2s | TIMEOUT | 1 | TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable |
| alien|11|MinFeat_L6 AdaptiveSearch(cert_only)|101|t2s | TIMEOUT | 2 | TIMEOUT / 2 / solvable; TIMEOUT / 2 / solvable; TIMEOUT / 2 / solvable |
| alien|12|MinFeat_L6 AdaptiveSearch(cert_only)|101|t2s | TIMEOUT | 1 | TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable |
| alien|42|MinFeat_L6 AdaptiveSearch(cert_only)|101|t2s | TIMEOUT | 1 | TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable; TIMEOUT / 1 / solvable |

### FD-K0 / GBFS trap instances: who solved them

- alien #27: trapped = EpistemicGBFS(h_add) [n5000], EpistemicGBFS(h_add) [t2s], FD-K0 (GBFS-FF) [t2s], FD-K0 (LAMA-first) [t2s]
  - EpistemicAStar(h_max) [n5000]: 1/1
  - EpistemicAStar(h_max) [t2s]: 1/1
  - EpistemicGBFS(h_add) [n5000]: 0/1
  - EpistemicGBFS(h_add) [t2s]: 0/1
  - FD-K0 (GBFS-FF) [t2s]: 0/1
  - FD-K0 (LAMA-first) [t2s]: 0/1
  - MinFeat_L6 AdaptiveSearch(cert_only) [n5000]: 2/3
  - MinFeat_L6 AdaptiveSearch(cert_only) [t2s]: 1/3
  - MinFeat_L6 Rollout+Fallback [n5000]: 2/3
  - MinFeat_L6 Rollout+Fallback [t2s]: 1/3
- alien #59: trapped = EpistemicGBFS(h_add) [n5000], EpistemicGBFS(h_add) [t2s], FD-K0 (GBFS-FF) [t2s], FD-K0 (LAMA-first) [t2s]
  - EpistemicAStar(h_max) [n5000]: 1/1
  - EpistemicAStar(h_max) [t2s]: 1/1
  - EpistemicGBFS(h_add) [n5000]: 0/1
  - EpistemicGBFS(h_add) [t2s]: 0/1
  - FD-K0 (GBFS-FF) [t2s]: 0/1
  - FD-K0 (LAMA-first) [t2s]: 0/1
  - MinFeat_L6 AdaptiveSearch(cert_only) [n5000]: 2/3
  - MinFeat_L6 AdaptiveSearch(cert_only) [t2s]: 1/3
  - MinFeat_L6 Rollout+Fallback [n5000]: 2/3
  - MinFeat_L6 Rollout+Fallback [t2s]: 1/3
- alien #61: trapped = FD-K0 (GBFS-FF) [t2s], FD-K0 (LAMA-first) [t2s]
  - EpistemicAStar(h_max) [n5000]: 1/1
  - EpistemicAStar(h_max) [t2s]: 1/1
  - EpistemicGBFS(h_add) [n5000]: 1/1
  - EpistemicGBFS(h_add) [t2s]: 1/1
  - FD-K0 (GBFS-FF) [t2s]: 0/1
  - FD-K0 (LAMA-first) [t2s]: 0/1
  - MinFeat_L6 AdaptiveSearch(cert_only) [n5000]: 2/3
  - MinFeat_L6 AdaptiveSearch(cert_only) [t2s]: 1/3
  - MinFeat_L6 Rollout+Fallback [n5000]: 2/3
  - MinFeat_L6 Rollout+Fallback [t2s]: 1/3
