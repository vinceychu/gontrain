# Browser nets (GTNN v1, load with `loadNet(bytes)` from `web/gontrain.js`)

| file | net | size | notes |
|---|---|---|---|
| `gontrain-9x9-b6c64.gtnn` | run3 net5 (6 blocks x 64), 9x9 | 1.9 MB | ~30 visits/s in WASM (scalar): use 32-64 visits per move. Beat GNU Go 3.8 level 1 6-4 at 64 visits (10 games, CPU). |

Trained only on Gontrain's own self-play. Updated as stronger nets are promoted; check `docs/ELO.md` for measured strength.
