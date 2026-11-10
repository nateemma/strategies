# Quickstart: 050
```bash
cd user_data/strategies; P="PYTHONPATH=.:evaluation ../../.venv/bin/python"
$P -m pytest -q research/koopman_dmd/tests
$P -m research.koopman_dmd.params && $P -m research.koopman_dmd.series
# commit research/koopman_dmd/preregistration.json
for m in stoprule projection quantities gates verdict report; do $P -m research.koopman_dmd.$m; done
$P -m research.koopman_dmd.unitcircle --pair SOL --days 14
```
