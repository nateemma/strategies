# Quickstart: 049

```bash
cd user_data/strategies; P="PYTHONPATH=.:evaluation ../../.venv/bin/python"
$P -m pytest -q research/nonlinear_noisy/tests
$P -m research.nonlinear_noisy.params && $P -m research.nonlinear_noisy.series
# commit research/nonlinear_noisy/preregistration.json before any screen
for m in frontier projection quantities gates verdict report; do $P -m research.nonlinear_noisy.$m; done
zsh scripts/plot_strat.sh -c config/config_wf.json -n 14 StateFilters SF_FilterPlot SOL/USDT   # from repo root paths
```

**Expected:** the library tests pass; params fitted with fallbacks recorded; each screen writes its JSON; the
verdict answers claims 1–3; the plot shows the overlay and panels for a 14-day range in under a minute.
