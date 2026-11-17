"""057 model check: the human-readable model card (contracts/report.md section order). Every CI shown; missing
fields say 'unavailable'."""
from __future__ import annotations

import math

from research.model_check.core.folds import JUDGED


def _n(v, d=4) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "unavailable"
    return f"{v:+.{d}f}" if isinstance(v, float) else str(v)


def _ci(r: dict, d=4) -> str:
    if not isinstance(r, dict) or r.get("status", "ok") != "ok":
        return "unavailable"
    lo, hi = r["ci"]
    return f"{_n(r['value'], d)} [{_n(lo, d)}, {_n(hi, d)}]"


def render(report: dict) -> str:
    sp = report["spec"]
    L = [f"# Model card: {sp['family']} / {sp['model_class']} / plan {sp['plan']}", ""]
    pv = report["provenance"]
    for head, r in report["heads"].items():
        v = r["verdict"]
        m = r["primary_metric"]
        L += [f"## Verdict ({head}): **{v['verdict']}**", "", v["meaning"], ""]
        if v["instrument_failures"]:
            L += [f"Failed instrument checks: {', '.join(v['instrument_failures'])}", ""]
        L += ["| condition | holds |", "|---|---|"] + [f"| {k} | {'yes' if ok else 'no'} |"
                                                     for k, ok in v["conditions"].items()] + [""]
        ins = r["instrument"]
        L += ["### Instrument checks", "",
              f"- null at chance (two-sided 0.001): {ins['null_at_chance']}",
              f"- positive control above chance: {ins['positive_control_above_chance']}",
              f"- label agreement: {_n(ins['label_agreement'], 6)} (minimum {ins['label_agreement_min']})",
              "- replay agreement: " + (", ".join(f"{k} {'pass' if x['pass'] else 'FAIL'} ({x['bars']} bars, "
                                                  f"max diff {_n(x['max_abs_diff'], 8)})"
                                                  for k, x in sorted(ins["replay_agreement"].items())) or "unavailable"),
              f"- collapsed folds: {ins['collapsed_folds'] or 'none'}",
              f"- void folds (Constitution XI 1.2.0): {report['void_folds'] or 'none'}",
              f"- short-history folds (shared fixed input scaler shift > threshold): "
              f"{report['short_history_folds'] or 'none'}",
              "- warm-up parity (share of test bars with incomplete causal-input history): "
              + ", ".join(f"{k} {w['short_warmup_share']:.3f}" for k, w in sorted(ins["warmup"].items())), ""]
        sk = r["skill"]["eras"]
        for oc in ("fwd_ret", "own_target"):
            L += [f"### Skill vs {'realised forward return' if oc == 'fwd_ret' else 'own target'} ({m}, 95% CI)", "",
                  "| scorer | " + " | ".join(sorted(sk)) + " |", "|---|" + "---|" * len(sk)]
            names = ["model", "persistence", "linear", "tree", "null", "positive_control",
                     "model_minus_persistence", "model_minus_linear", "model_minus_tree"]
            for nm in names:
                cells = []
                for era in sorted(sk):
                    x = sk[era][oc].get(nm)
                    cells.append(_ci(x if nm.startswith("model_minus") else (x or {}).get(m)))
                L.append(f"| {nm} | " + " | ".join(cells) + " |")
            L.append("")
        L += ["### Economic shape (mean realised forward return per prediction decile, bp)", ""]
        for era, e in sorted(r["economic"].items()):
            L += [f"**{era}**: monotonicity {_n(e['monotonicity'], 3)}; top-decile net "
                  f"{_ci(e['top_decile_net_bp'] | {'status': 'ok'}, 2)}", "",
                  "| decile | n | gross | net |", "|---|---|---|---|"]
            L += [f"| {d['k']} | {d['n']} | {_n(d['gross_bp'], 2)} | {_n(d['net_bp'], 2)} |" for d in e["deciles"]]
            L.append("")
        L += [f"### Skill by view ({m} vs realised forward return)", ""]
        for name, res in r["views"].items():
            if res == "unavailable":
                L.append(f"- {name}: unavailable")
                continue
            L += [f"**{name}**", "", "| value | " + " | ".join(sorted(res)) + " |", "|---|" + "---|" * len(res)]
            keys = sorted({k for era in res.values() for k in era})
            for k in keys:
                L.append(f"| {k} | " + " | ".join(_ci(res[era].get(k)) for era in sorted(res)) + " |")
            L.append("")
        L += ["### Training health", "", "| fold | pred sd | collapsed | calibration slope | loss gap | stop epoch |",
              "|---|---|---|---|---|---|"]
        for k, hth in sorted(r["training_health"].items()):
            L.append(f"| {k} | {_n(hth['pred_sd'], 6)} | {hth['collapsed']} | {_n(hth['calib_slope'], 6)} | "
                     f"{hth.get('loss_gap', 'unavailable')} | {hth.get('stop_epoch', 'unavailable')} |")
        L.append("")
    L += ["## Provenance", "", f"- judged eras: {', '.join(JUDGED)}; bars per era: {report['n_bars']}",
          f"- pass bar {pv['pass_bar']}; seed {pv['seed']}; cost {pv['cost_bp']} bp; adapter {pv['adapter']}",
          f"- plan sha {pv['plan_sha']}; commit {pv['commit']}; extra plans {pv.get('extra_plans') or 'none'}",
          "- re-score wall time: recorded in timing.json beside this card (kept out of the card so reruns are "
          "byte-identical, SC-003)", ""]
    return "\n".join(L) + "\n"
