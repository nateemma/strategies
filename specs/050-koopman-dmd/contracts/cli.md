# CLI: research/koopman_dmd

`PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.koopman_dmd.<module>` from `user_data/strategies`.

| module | does | refuses unless |
|---|---|---|
| params | 2021 scales → params.json | — |
| series | full-K, AR-K and baselines per pair → results/series/ | params.json |
| stoprule / projection / quantities / gates / verdict | screens | prereg committed, no freqtrade job running |
| report | report.md | verdict.json |
| unitcircle `--pair P --days N` | eigenvalue page html | params.json |

**Plot**: `zsh user_data/strategies/scripts/plot_strat.sh -c user_data/strategies/config/config_wf.json -n 14 StateFilters KD_KoopmanPlot SOL/USDT` (venv active).
