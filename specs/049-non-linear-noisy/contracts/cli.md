# CLI: research/nonlinear_noisy

Run from `user_data/strategies`:
`PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonlinear_noisy.<module>`

| module | does | refuses unless |
|---|---|---|
| params | 2021 fits → results/params.json | — (no P&L) |
| series | every filter, every pair → results/filters/*.feather | params.json exists |
| frontier | screen (a) → frontier.json, frontier.html | prereg committed |
| projection | screen (b) → projection.json | prereg; 047 results present |
| quantities | screen (c) → quantities.json | prereg |
| gates | screen (d) → gates.json | prereg |
| verdict, report | → verdict.json, report.md | prereg |

Every screen also refuses while a freqtrade backtest, lookahead-analysis or hyperopt runs.

**Plot:** `zsh user_data/strategies/scripts/plot_strat.sh -c user_data/strategies/config/config_wf.json -n 14 StateFilters SF_FilterPlot SOL/USDT`
