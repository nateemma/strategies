"""057 model check: the four steps behind the CLI (contracts/cli.md): predict -> inputs -> score -> card.

predict is the only heavy step (one strict inference pass per fold; never trains); the rest re-read stored tables.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from research.model_check.core import frames as FR
from research.model_check.core import instrument as INS
from research.model_check.core.busy import require_heavy_ok
from research.model_check.core.card import render
from research.model_check.core.evaluate import evaluate
from research.model_check.core.folds import Fold, folds_for, load_plan
from research.model_check.core.spec import Refused, get_adapter
from research.model_check.core.store import Run, plan_sha, repo_commit

HERE = Path(__file__).resolve().parent
PREREG = HERE / "preregistration.json"


class Context:
    def __init__(self, adapter: str, plan: str, extra_plans: list[str], fold_ids: list[str] | None,
                 prereg: Path = PREREG, out: Path | None = None):
        if not prereg.exists():
            raise Refused(f"{prereg} missing: the pass bar must be pre-registered and committed first")
        self.prereg_path = prereg
        self.prereg = json.loads(prereg.read_text())
        self.adapter = get_adapter(adapter)
        self.plans = [load_plan(plan), *[load_plan(p) for p in extra_plans]]
        self.by_name = {p["run_id"]: p for p in self.plans}
        self.spec = self.adapter.spec(self.plans[0])
        eras = self.prereg.get("eras", {}).get(self.spec.model_id)
        if eras is None:                  # 058: a prereg may declare one era map (by fold id) for every model it covers
            eras = self.prereg.get("default_eras")
        if eras is None:
            raise Refused(f"no eras declared for {self.spec.model_id} in {prereg.name}")
        self.folds = [f for f in folds_for(self.plans, eras) if fold_ids is None or f.fold_id in fold_ids]
        if not self.folds:
            raise Refused("no folds selected")
        self.run = Run(self.spec.model_id, out) if out else Run(self.spec.model_id)

    def scored(self) -> list[Fold]:
        return [f for f in self.folds if f.era != "excluded"]

    def identity(self) -> dict:
        return {"adapter": f"{self.adapter.name}@{self.adapter.version}",
                "plans": {n: plan_sha(p) for n, p in self.by_name.items()},
                "model_keys": {f.key: self.adapter.model_key(self.by_name[f.plan], f.raw) for f in self.scored()},
                "folds": [f.key for f in self.scored()]}


def predict(cx: Context, replay_bars: int) -> None:
    require_heavy_ok(cx.prereg_path)
    for p in cx.plans:
        cx.adapter.ensure_fold_classes(p)
    tol = cx.prereg["replay"]["tol"]
    replay = {}
    for f in cx.scored():
        plan = cx.by_name[f.plan]
        print(f"== predict {f.key}", flush=True)
        pr = cx.adapter.fold_predictions(plan, f.raw).assign(fold_key=f.key)
        pr = pr[f.test_mask(pd.to_datetime(pr["date"], utc=True))]   # test_start <= date < test_end (folds.py)
        cx.run.write_table(f"predictions/{f.plan}__{f.fold_id}.parquet", pr)
        replay[f.key] = _replay_one(cx, f, pr, replay_bars)
        print(f"   replay {replay[f.key]}", flush=True)
    cx.run.write_json("replay.json", replay)
    cx.run.advance("predictions_written", cx.identity())


def _replay_one(cx: Context, f: Fold, stored: pd.DataFrame, replay_bars: int) -> dict:
    """re-predict the first days of the fold (same load start) and compare EVERY bar the replay window covers (every
    pair present there); >= replay_bars compared bars required (amendment 1, preregistration.json)."""
    rp = cx.adapter.fold_replay(cx.by_name[f.plan], f.raw, replay_bars)
    rp = rp[f.test_mask(pd.to_datetime(rp["date"], utc=True))]
    return INS.replay_agreement(stored, rp, f"pred__{cx.spec.heads[0]}", replay_bars, cx.prereg["replay"]["tol"])


def replay_only(cx: Context, replay_bars: int) -> None:
    """re-run only the replay check against the stored predictions (no full inference pass)."""
    require_heavy_ok(cx.prereg_path)
    ident = cx.identity()
    cx.run.require("predictions_written", ident)
    out = {}
    for f in cx.scored():
        pr = cx.run.read_table(f"predictions/{f.plan}__{f.fold_id}.parquet")
        pr["date"] = pd.to_datetime(pr["date"], utc=True)
        out[f.key] = _replay_one(cx, f, pr[f.test_mask(pr["date"])], replay_bars)
        print(f"   replay {f.key} {out[f.key]}", flush=True)
    cx.run.write_json("replay.json", out)


def inputs(cx: Context) -> None:
    ident = cx.identity()
    cx.run.require("predictions_written", ident)
    parts = []
    for f in cx.scored():
        pr = cx.run.read_table(f"predictions/{f.plan}__{f.fold_id}.parquet")
        pr["date"] = pd.to_datetime(pr["date"], utc=True)
        parts.append(pr[f.test_mask(pr["date"])])           # freqtrade's timerange includes the end bar
    preds = pd.concat(parts, ignore_index=True)
    pairs = cx.adapter.pairs(cx.plans[0])
    train = FR.training_frame(cx.adapter, cx.spec, pairs, cx.prereg.get("states", {}))
    warm = {f.key: cx.adapter.warmup(cx.by_name[f.plan], f.raw) for f in cx.scored()}
    table = FR.scored_table(preds, train, cx.scored(), warm, cx.spec.timeframe_minutes)
    cx.run.write_table("train.parquet", train)
    cx.run.write_table("table.parquet", table)
    prov = {f.key: cx.adapter.scaler_provenance(cx.by_name[f.plan], f.raw) for f in cx.scored()}
    cx.run.write_json("provenance.json", prov)
    cx.run.write_json("labels.json", {"label_agreement": cx.adapter.trained_label_agreement(cx.plans[0], cx.scored())})
    cx.run.write_json("warmup.json", warm)
    cx.run.advance("baselines_fitted", ident)


def score(cx: Context) -> dict:
    t0 = time.time()
    ident = cx.identity()
    cx.run.require("baselines_fitted", ident)
    table = cx.run.read_table("table.parquet")
    train = cx.run.read_table("train.parquet")
    for d in (table, train):
        d["date"] = pd.to_datetime(d["date"], utc=True)
    rd = lambda n: json.loads(cx.run.path(n).read_text())  # noqa: E731
    rep = evaluate(table, train, cx.scored(), cx.spec, cx.prereg, provenance=rd("provenance.json"),
                   replay=rd("replay.json"), label_agreement=rd("labels.json")["label_agreement"],
                   training_records={f.key: cx.adapter.training_records(cx.by_name[f.plan], f.raw)
                                     for f in cx.scored()},
                   draws=cx.prereg.get("draws", 2000), seed=cx.prereg.get("seed", 1))
    rep["provenance"] = {"adapter": ident["adapter"], "plan_sha": ident["plans"][cx.plans[0]["run_id"]],
                         "extra_plans": [p["run_id"] for p in cx.plans[1:]], "model_keys": ident["model_keys"],
                         "commit": repo_commit(), "pass_bar": cx.prereg["pass_bar"]["version"],
                         "seed": cx.prereg.get("seed", 1), "cost_bp": cx.prereg.get("cost_bp", 10.0),
                         "eras": {f.key: f.era for f in cx.folds}, "warmup": rd("warmup.json")}
    rep["spec"] = {**rep["spec"], "extra": cx.spec.extra}
    cx.run.write_json("report.json", rep)
    cx.run.advance("scored", ident)
    cx.run.write_json("timing.json", {"score_seconds": round(time.time() - t0, 1)})
    return rep


def card(cx: Context) -> Path:
    t0 = time.time()
    ident = cx.identity()
    cx.run.require("scored", ident)
    rep = json.loads(cx.run.path("report.json").read_text())
    p = cx.run.path("card.md")
    p.write_text(render(rep))
    tim = json.loads(cx.run.path("timing.json").read_text())
    tim["card_seconds"] = round(time.time() - t0, 1)
    tim["rescore_seconds"] = round(tim["score_seconds"] + tim["card_seconds"], 1)
    cx.run.write_json("timing.json", tim)
    cx.run.advance("judged", ident)
    return p
