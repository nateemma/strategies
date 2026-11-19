"""058 comparison table + capacity / window readout (US4, FR-019, SC-006). Read-only over finished cells' 057 reports."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def _v(d):
    d = d or {}
    d = d.get("auc", d)
    return d.get("value"), (d.get("ci") or [None, None])


def cell_row(c, h: str, matrix: str) -> dict | None:
    from research.model_check.core.store import RUNS

    p = RUNS / f"flh__{h}__{matrix}" / "report.json"
    if not p.exists():
        return None
    head = json.loads(p.read_text())["heads"]["buy"]
    row = {"hash": h, "label": c.label, "inputs": c.inputs, "window": c.window, "arch": c.arch, "size": c.size,
           "seed": c.seed, "verdict": head["verdict"]["verdict"]}
    for era in ("early", "late"):
        s = head["skill"]["eras"].get(era) or {}
        fr, ot = s.get("fwd_ret", {}), s.get("own_target", {})
        ec = (head.get("economic") or {}).get(era) or {}
        row[era] = {"ret": _v(fr.get("model")), "lin": _v(fr.get("linear")), "tree": _v(fr.get("tree")),
                    "m_lin": _v(fr.get("model_minus_linear")), "m_tree": _v(fr.get("model_minus_tree")),
                    "own": _v(ot.get("model")), "own_tree": _v(ot.get("tree")), "own_lin": _v(ot.get("linear")),
                    "top10": (ec.get("top_decile_net_bp") or {}).get("value")}
    return row


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def table(matrix_path: str, out: str | None = None) -> str:
    from research.flh.cells import load_matrix

    m = load_matrix(matrix_path)
    rows = [r for c in m.cells if (r := cell_row(c, c.hash(), m.name))]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["inputs"])].append(r)
    lines = [f"# 058 matrix {m.name}: {len(rows)} / {len(m.cells)} cells carded", ""]
    for (lab, inp), rs in sorted(groups.items()):
        lines += [f"## {lab} × {inp}", "",
                  "| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: (r["window"], r["arch"], r["size"], r["seed"])):
            e, l = r["early"], r["late"]
            ci = lambda d: ("+" if d[1][0] is not None and d[1][0] > 0 else "-" if d[1][1] is not None and d[1][1] < 0
                            else "")
            lines.append(
                f"| {r['window']} | {r['arch']}/{r['size']} | {r['seed']} | {_f(e['own'][0])}/{_f(l['own'][0])} "
                f"({_f(e['own_tree'][0])}/{_f(l['own_tree'][0])}) | {_f(e['ret'][0])}/{_f(l['ret'][0])} | "
                f"{_f(e['m_lin'][0])}{ci(e['m_lin'])}/{_f(l['m_lin'][0])}{ci(l['m_lin'])} | "
                f"{_f(e['m_tree'][0])}{ci(e['m_tree'])}/{_f(l['m_tree'][0])}{ci(l['m_tree'])} | "
                f"{_f(e['top10'], 0)}/{_f(l['top10'], 0)} | {r['verdict']} |")
        lines.append("")
        lines += _readout(rs)
    txt = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(txt)
    return txt


def _readout(rs: list[dict]) -> list[str]:
    """per group: learnable? any arch beating the tree in both eras (point / CI)? skill vs size and vs window; seeds"""
    out = []
    learn = [r for r in rs if all((r[e]["own"][1][0] or 0) > 0.5 or (r[e]["own_tree"][1][0] or 0) > 0.5
                                  for e in ("early", "late"))]
    if not learn:
        out.append("- **unlearnable on these inputs**: no model or tree has own-label skill above chance in both eras")
    beat_pt = [r for r in rs if all(r[e]["m_tree"][0] is not None and r[e]["m_tree"][0] > 0 for e in ("early", "late"))]
    beat_ci = [r for r in beat_pt if all((r[e]["m_tree"][1][0] or -1) > 0 for e in ("early", "late"))]
    out.append(f"- beats the same-window tree on return AUC in both eras: {len(beat_pt)} cell(s) by point estimate, "
               f"{len(beat_ci)} with CI > 0 ({', '.join(r['arch'] + '/' + r['size'] + ' W' + str(r['window']) for r in beat_ci) or '-'})")
    by = defaultdict(list)
    for r in rs:
        by[(r["arch"], r["window"])].append(r)
    for (a, w), g in sorted(by.items()):
        if len({r["size"] for r in g}) > 1:
            s = sorted(g, key=lambda r: r["size"])
            out.append(f"- size ladder {a} W{w}: " + ", ".join(
                f"{r['size']} ret {_f(r['early']['ret'][0])}/{_f(r['late']['ret'][0])}" for r in s))
    byw = defaultdict(list)
    for r in rs:
        byw[(r["arch"], r["size"])].append(r)
    for (a, sz), g in sorted(byw.items()):
        if len({r["window"] for r in g}) > 1:
            out.append(f"- window ladder {a}/{sz}: " + ", ".join(
                f"W{r['window']} ret {_f(r['early']['ret'][0])}/{_f(r['late']['ret'][0])}"
                for r in sorted(g, key=lambda r: r["window"])))
    seeds = defaultdict(list)
    for r in rs:
        seeds[(r["arch"], r["size"], r["window"])].append(r)
    for k, g in sorted(seeds.items()):
        if len(g) > 1:
            vals = [r["late"]["ret"][0] for r in g if r["late"]["ret"][0] is not None]
            if vals:
                out.append(f"- seed spread {k[0]}/{k[1]} W{k[2]}: late ret AUC {min(vals):.3f}–{max(vals):.3f} "
                           f"over {len(vals)} seeds")
    return out + [""]
