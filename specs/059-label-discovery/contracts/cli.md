# CLI contract: `python -m research.fld <command>`

Run from `user_data/strategies` with `PYTHONPATH=.:evaluation`. Output formats and the verdict status values are
defined once in [data-model.md](../data-model.md). Every command is CPU-only, `nice`d, 2 threads,
cached and resumable. Exit codes: 0 ok, 1 check failed, 2 refused (prerequisite missing: pre-registration not
committed, early verdict not committed before `late`, memory floor), 5 incomplete.

| command | does | writes |
|---|---|---|
| `build --sets <names|all>` | future statistics + input tables; leak and causality checks; coverage | cache/, results/checks.json |
| `controls` | CCA positive / null controls; oracle calibration (AUC of degraded score vs target) | results/controls.json |
| `propose --set <name|all>` | CCA raw + volatility-partialled; proposed labels | results/propose/<set>.json |
| `skill --era early [--sets] [--labels]` | linear + tree per cell, early folds | cache/cells/, results/skill_early.parquet |
| `oracle [--labels]` | degraded-oracle curves and break-even per label | results/oracle/ |
| `verdict --era early` | Holm + early rule; refuses unless skill and oracle complete | results/verdict_early.json |
| `skill --era late` / `verdict --era late` | late confirmation; refuses unless verdict_early.json is committed | results/skill_late.parquet, results/verdict.json |
| `report` | ranked map + summary | results/summary.md |
| `status` | cells done / todo, coverage, ETA | stdout |

Registration API (strategy-agnostic, FR-004 / SC-007):

```python
from research.fld.registry import register_input_set, register_label_kind
register_input_set("my_set", builder=lambda pair: frame_with_date_and_columns, summary=dict(windows=(16, 64, 256)))
register_label_kind("my_kind", fn=lambda F, h, **p: labels_from_future_stats, type="direction")
```
