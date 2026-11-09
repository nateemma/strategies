"""044 T014/T015: the candidate census and k, and the instrument checks that need run records.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.width_oracle.census          # census.json, k.json
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.width_oracle.census --check  # instrument.json

The census arm (mode census, K = 1) blocks nothing, so its sinks hold every width-book candidate with
value = log(bw[t+24]/bw[t]); k = exp(median value). Each window's candidates come from that window's own
fold class sink (one fold class per window).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from research.width_oracle import common as C
from research.width_oracle.generate import classes


def fold_class(tag: str, window: str) -> str:
    e0 = window.startswith("y22_")
    return f"{classes(tag)[int(e0)]}_{window[4:] if e0 else window}"


def window_sink(tag: str, window: str) -> pd.DataFrame:
    """Candidates of `window` from its fold class's sink (one file per pair)."""
    a, b = C.windows()[window]
    parts = []
    for p in sorted((C.SINK / fold_class(tag, window)).glob("*.feather")):
        d = pd.read_feather(p)
        d["date"] = pd.to_datetime(d["date"], utc=True)
        d = d[(d["date"] >= a) & (d["date"] < b)]
        d["pair"] = p.stem.split("__")[0].replace("_", "/")
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["window"], out["era"] = window, C.era_of(window)
    return out


def load(tag: str = "census") -> tuple[pd.DataFrame, list[str]]:
    parts, missing = [], []
    for w in C.windows():
        d = window_sink(tag, w)
        (parts.append(d) if len(d) else missing.append(w))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return (df.sort_values(["date", "pair"]).reset_index(drop=True) if len(df) else df), missing


def sha() -> str:
    h = hashlib.sha256()
    for w in C.windows():
        for p in sorted((C.SINK / fold_class("census", w)).glob("*.feather")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def summary(df: pd.DataFrame, k: float) -> dict:
    out = {}
    for era in ("all",) + C.ERAS:
        d = df if era == "all" else df[df["era"] == era]
        fin = d[np.isfinite(d["r"])]
        out[era] = {"n_candidates": int(len(d)), "n_finite": int(len(fin)), "pairs": int(d["pair"].nunique()),
                    "perfect_pass_share": round(float((fin["r"] > np.log(k)).mean()), 4) if len(fin) else None,
                    "median_ratio": round(float(np.exp(fin["r"].median())), 4) if len(fin) else None}
    return out


def record(tag: str, window: str) -> dict | None:
    e0 = window.startswith("y22_")
    fid = window[4:] if e0 else window
    p = C.ARMS_DIR / f"wx_{tag}{'_e0' if e0 else ''}_{fid}_{fid.upper()}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ref_record(window: str) -> dict | None:
    e0 = window.startswith("y22_")
    fid = window[4:] if e0 else window
    p = C.ARMS_DIR / f"{C.E0_REF if e0 else C.WF_REF}_{fid}_{fid.upper()}.json"
    return json.loads(p.read_text()) if p.exists() else None


def census_main() -> int:
    rc = C.refuse_unless_registered()
    if rc:
        return rc
    df, missing = load("census")
    if missing:
        print(f"REFUSED: census sinks missing for {missing}")
        return 5
    fin = df[np.isfinite(df["r"])]
    k = float(np.exp(fin["r"].median()))
    s = summary(df, k)
    C.write_json(C.RESULTS / "census.json", {"census_sha": sha(), "per_era": s})
    C.write_json(C.K_FILE, {"k": k, "n": int(len(fin)), "census_sha": sha(),
                            "procedure": C.prereg()["k"]["procedure"],
                            "perfect_pass_share": {e: s[e]["perfect_pass_share"] for e in s}})
    print(f"k = {k:.5f} from {len(fin)} candidates")
    for e, v in s.items():
        print(f"  {e:6s} {v}")
    small = [e for e in C.ERAS if s[e]["n_candidates"] < C.MIN_CANDIDATES]
    if small:
        print(f"NOTE: eras below {C.MIN_CANDIDATES} candidates: {small}")
    return 0


def check_main() -> int:
    out = {"windows": {}, "ok": True}
    k = C.k_value()
    for w in C.windows():
        cen, off, perf, ref = record("census", w), record("off", w), record("perfect", w), ref_record(w)
        e = {}
        if not (cen and off and perf):
            e["missing"] = [t for t, r in (("census", cen), ("off", off), ("perfect", perf)) if not r]
            out["windows"][w] = e
            out["ok"] = False
            continue
        e["census_equals_off"] = cen.get("trades_hash") == off.get("trades_hash")
        e["perfect_differs_from_off"] = perf.get("trades_hash") != off.get("trades_hash")
        hashes = {t: (r.get("model_key") or {}).get("hash") for t, r in (("census", cen), ("off", off), ("perfect", perf))}
        e["model_key"] = hashes["off"]
        e["model_keys_equal"] = len(set(hashes.values())) == 1
        if ref:
            e["ref_model_key"] = (ref.get("model_key") or {}).get("hash")
            e["model_key_equals_ref"] = e["model_key"] == e["ref_model_key"]
            if not w.startswith("y22_"):
                e["off_equals_w_free"] = off.get("trades_hash") == ref.get("trades_hash")
        s = window_sink("perfect", w)
        ent = s[s["entered"] == 1] if len(s) else s
        e["perfect_entries_bit1"] = f"{int((ent['bit'] == 1).sum())}/{len(ent)}" if len(s) else "no sink"
        e["perfect_entries_all_bit1"] = bool(len(s)) and bool((ent["bit"] == 1).all())
        e["n_trades"] = {t: r.get("n_trades") for t, r in (("census", cen), ("off", off), ("perfect", perf))}
        must = ("census_equals_off", "model_keys_equal", "perfect_entries_all_bit1")
        e["ok"] = all(e[m] for m in must) and e.get("model_key_equals_ref", True)
        out["ok"] &= e["ok"]
        out["windows"][w] = e
    out["perfect_differs_from_off_any_window"] = any(v.get("perfect_differs_from_off") for v in out["windows"].values())
    out["ok"] &= out["perfect_differs_from_off_any_window"]
    out["off_equals_w_free_all_folds"] = all(v.get("off_equals_w_free", False) for w_, v in out["windows"].items()
                                              if not w_.startswith("y22_"))
    out["k"] = k
    doc = json.loads(C.INSTRUMENT.read_text()) if C.INSTRUMENT.exists() else {}
    doc["liveness"] = out
    C.write_json(C.INSTRUMENT, doc)
    print(json.dumps({w: {x: v.get(x) for x in ("ok", "census_equals_off", "off_equals_w_free", "model_key_equals_ref",
                                                 "perfect_entries_bit1", "n_trades")} for w, v in out["windows"].items()}, indent=1))
    print("INSTRUMENT", "OK" if out["ok"] else "FAILED", "| off == w_free on all folds:", out["off_equals_w_free_all_folds"])
    return 0 if out["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    return check_main() if a.check else census_main()


if __name__ == "__main__":
    sys.exit(main())
