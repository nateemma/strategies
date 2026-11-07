"""Screen one rule on fixed scores (feature 042, contract C6). A screen is never a verdict: every output says SCREEN.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.screen --rule volreg_gate [--book cs_aro] [--seeds 1,2]
    ... screen --mark-near-miss <log line id>       send a near-miss to confirmation by hand
    ... screen --rules-tried                        how many rules were screened on the same folds

Exit codes: 0 pass, 1 fail, 2 refused, 3 inert, 4 cannot pass (fewer than 2 seeds), 5 inconclusive or missing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from research.rules_sandbox import books as B
from research.rules_sandbox import cache as C
from research.rules_sandbox import records as REC
from research.rules_sandbox import rules as RU
from research.rules_sandbox.evaluate import sandbox_root
from research.rules_sandbox.snapshot import SEEDS

HERE = Path(__file__).resolve().parent
LOG = HERE / "screening_log.jsonl"
RULE_FILE = HERE / "screen_rule.json"
VERIFICATION = HERE / "verification.json"
MIN_SEEDS = 2
#: FR-024: gates, sizers and exits on cs_aro (model-free entries); score caps need a model-entry book
DEFAULT_BOOK = {"gate": "cs_aro", "sizer": "cs_aro", "exit": "cs_aro", "cap": "wf_aro_g24", "null": "cs_aro"}
EXIT = {"PASS": 0, "FAIL": 1, "REFUSED": 2, "INERT": 3, "CANNOT_PASS_SEEDS": 4, "INCONCLUSIVE": 5, "MISSING": 5}


def log_lines(path: Path = LOG) -> list:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []


def append_log(entry: dict, path: Path = LOG) -> dict:
    """Append-only (FR-016): a later decision is a new line, never an edit."""
    entry = {"id": len(log_lines(path)) + 1, **entry}
    with open(path, "a") as f:
        f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
    return entry


def rules_tried(path: Path = LOG) -> int:
    return sum(1 for x in log_lines(path) if x.get("outcome") and not x.get("near_miss_of") and x.get("rule") != "null")


def rating(kind: str, path: Path = VERIFICATION) -> tuple:
    """(rating, gain error). No rating = UNVERIFIED with an unknown error, which cannot pass (contract C7)."""
    if kind == "null":
        return "n/a", 0.0
    if path.is_file():
        c = json.loads(path.read_text()).get("classes", {}).get(kind)
        if c:
            return c["rating"], float(c["gain_error_pp"])
    return "UNVERIFIED", None


def seeds_of(book_name: str) -> dict:
    """seed -> (book name, seed override) for every seed whose tables exist on all folds."""
    b = B.load(book_name)
    named = SEEDS.get(book_name)
    out = {}
    for s in (named or sorted(C.SOURCES[b["source"]]["plans"])):
        if all(C.path_for(b["source"], f, s).is_file() for f in b["folds"]):
            out[s] = (named[s], None) if named else (book_name, s)
    return out


def replay_arm(root: Path, tag: str, book: dict, specs, seed, seed_override) -> dict:
    live_all, hashes = {}, {}
    for fold in book["folds"]:
        res, live = B.replay_fold(book, fold, specs, seed_override)
        p = REC.write(root, tag, fold, res, seed=seed, rule=specs, liveness=live)
        live_all[fold] = live
        r = json.loads(p.read_text())
        hashes[fold] = (r["trades_hash"], r.get("stakes_hash"))  # a stake-only change counts (screen_rule.json amendments)
    REC.write_plan(root, tag, book["folds"])
    return {"liveness": live_all, "hashes": hashes}


def decide(verdicts: dict, n_seeds: int, class_rating: str, gain_error, gains: dict, inert: bool) -> tuple:
    """FR-031. Returns (outcome, reason)."""
    if inert:
        return "INERT", "the rule changed no trade on any seed"
    if n_seeds < MIN_SEEDS:
        return "CANNOT_PASS_SEEDS", f"{n_seeds} seed(s) cached; a pass needs at least {MIN_SEEDS}"
    vals = list(verdicts.values())
    if "MISSING" in vals:
        return "MISSING", "a seed has missing records"
    if "FAIL" in vals:
        return "FAIL", "judge_one FAIL on a seed"
    if "INCONCLUSIVE" in vals:
        return "INCONCLUSIVE", "judge_one INCONCLUSIVE on a seed"
    if class_rating == "UNVERIFIED":
        if gain_error is None:
            return "FAIL", "class has no verification rating"
        small = [s for s, g in gains.items() if not (g["early"] > gain_error and g["late"] > gain_error)]
        if small:
            return "FAIL", f"UNVERIFIED class: half gains do not exceed its gain error {gain_error:.2f} pp on seeds {small}"
    return "PASS", "judge_one PASS on every seed"


def screen(rule_name: str, params: dict, book_name: str | None, seeds: list | None, root: Path | None = None) -> dict:
    from research.nnnc_switches import judge

    rule = RU.get(rule_name, **params)
    book_name = book_name or DEFAULT_BOOK[rule.kind]
    avail = seeds_of(book_name)
    chosen = {s: avail[s] for s in seeds if s in avail} if seeds else avail
    pr = json.loads(RULE_FILE.read_text())
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S_%f")
    root = Path(root) if root else REC.RUNS / f"{stamp}_{rule_name}"
    spec = [{"name": rule_name, "params": params}]
    # the lookahead check comes first (FR-033), on the first seed's folds
    if not chosen:
        raise RU.RuleRefused(f"{book_name}: no seed has tables on all folds")
    first = B.load(next(iter(chosen.values()))[0])
    for fold in first["folds"]:
        specs = B._book_rules(first) + spec
        ctx, _ = B.apply_rules(B.context(first, fold, next(iter(chosen.values()))[1], B._average_seeds(specs)), B._book_rules(first))
        RU.check_lookahead(rule, ctx)
    verdicts, gains, live, inert = {}, {}, {}, True
    for seed, (name, override) in chosen.items():
        book = B.load(name)
        ctl, arm = f"sbx_{name}_s{seed}_ctl", f"sbx_{name}_s{seed}_{rule_name}"
        c = replay_arm(root, ctl, book, [], seed, override)
        a = replay_arm(root, arm, book, spec, seed, override)
        inert = inert and a["hashes"] == c["hashes"]
        live[seed] = {k: sum(v.get(k, 0) for v in a["liveness"].values()) for k in
                      ("signals_base", "signals_rule", "signals_removed", "signals_added", "stakes_resized", "entries")}
        with sandbox_root(root):
            v = judge.judge_one(pr, arm, ctl)
        verdicts[seed] = v["verdict"]
        gains[seed] = {"early": v.get("early_gain_pp"), "late": v.get("late_gain_pp"), "failed": v.get("failed"),
                       "paired": (v.get("paired") or {}).get("verdict")}
    class_rating, gain_error = rating(rule.kind)
    outcome, reason = decide(verdicts, len(chosen), class_rating, gain_error, gains, inert)
    entry = append_log({"date": dt.date.today().isoformat(), "rule": rule_name, "params": params, "book": book_name,
                        "seeds": sorted(chosen), "class": rule.kind, "class_rating": class_rating, "gain_error": gain_error,
                        "verdict_per_seed": verdicts, "gains": gains, "liveness": live, "outcome": outcome,
                        "reason": reason, "near_miss_sent": False, "run_root": str(root)})
    return entry


def mark_near_miss(line_id: int, path: Path = LOG) -> dict:
    src = next((x for x in log_lines(path) if x["id"] == line_id), None)
    if src is None:
        raise RU.RuleRefused(f"no log line {line_id}")
    return append_log({"date": dt.date.today().isoformat(), "rule": src["rule"], "params": src["params"], "book": src["book"],
                       "near_miss_of": line_id, "near_miss_sent": True}, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--book")
    ap.add_argument("--seeds")
    ap.add_argument("--mark-near-miss", type=int)
    ap.add_argument("--rules-tried", action="store_true")
    a = ap.parse_args(argv)
    if a.rules_tried:
        print(rules_tried())
        return 0
    if a.mark_near_miss is not None:
        print(json.dumps(mark_near_miss(a.mark_near_miss)))
        return 0
    if not a.rule:
        ap.error("--rule is required")
    try:
        e = screen(a.rule, json.loads(a.params), a.book, [int(x) for x in a.seeds.split(",")] if a.seeds else None)
    except (RU.RuleRefused, C.CacheRefused) as err:
        print("SCREEN REFUSED:", err)
        return EXIT["REFUSED"]
    print("SCREEN (never a verdict):", json.dumps({k: e[k] for k in ("id", "rule", "book", "seeds", "class_rating", "gain_error", "verdict_per_seed", "gains", "liveness", "outcome", "reason")}, indent=1, default=str))
    return EXIT[e["outcome"]]


if __name__ == "__main__":
    sys.exit(main())
