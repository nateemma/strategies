"""Render docs/BACKLOG.md as a status page (HTML) for publishing. Usage: python scripts/backlog_page.py OUT.html

Reads only the backlog file. Colours are Paul Tol's high-contrast / bright schemes, and every state is also
written as text, so nothing depends on colour alone.
"""
import html
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "docs" / "BACKLOG.md"
ORDER = ["needs-you", "running", "ready", "proposed", "blocked", "done"]
LABEL = {"needs-you": "Needs you", "running": "Running", "ready": "Ready", "proposed": "Proposed",
         "blocked": "Blocked", "done": "Done"}


def inline(t: str) -> str:
    t = html.escape(t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)
    return t


def section(md: str, name: str) -> str:
    m = re.search(rf"^## {re.escape(name)}\n(.*?)(?=^## |\Z)", md, re.S | re.M)
    return m.group(1).strip() if m else ""


def bullets(body: str) -> list[str]:
    out = []
    for line in body.splitlines():
        if line.startswith("- "):
            out.append(line[2:].strip())
        elif line.startswith("  ") and out:
            out[-1] += " " + line.strip()
    return out


def items(md: str) -> list[dict]:
    rows = []
    for line in section(md, "Items").splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) < 7 or not re.fullmatch(r"B\d+", c[0]):
            continue
        state = c[2].split(" ")[0]
        claimed = re.search(r"claimed ([^)]*)", c[2])
        rows.append(dict(id=c[0], p=c[1], state=state if state in LABEL else "ready",
                         claimed=claimed.group(1) if claimed else "", title=c[3], blocked=c[4], res=c[5],
                         next=" | ".join(c[6:])))
    return rows


def main(out: str) -> None:
    md = SRC.read_text()
    rows = items(md)
    qs = [q for q in bullets(section(md, "Questions for the owner"))]
    digest = bullets(section(md, "Digest"))
    count = re.search(r"multiple-testing count\): (\d+)", md)
    counts = {s: sum(r["state"] == s for r in rows) for s in ORDER}
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")

    chips = "".join(f'<li class="chip s-{s}"><span class="dot" aria-hidden="true"></span>{LABEL[s]}'
                    f' <b>{counts[s]}</b></li>' for s in ORDER if counts[s])
    q_html = ("".join(f"<li>{inline(q)}</li>" for q in qs) if qs
              else "<li class=\"none\">Nothing is waiting on you.</li>")
    groups = []
    for s in ORDER:
        rs = sorted([r for r in rows if r["state"] == s], key=lambda r: (r["p"], r["id"]))
        if not rs:
            continue
        cards = []
        for r in rs:
            meta = [f"P{html.escape(r['p'])}", html.escape(r["res"])]
            if r["claimed"]:
                meta.append("since " + html.escape(r["claimed"]))
            if r["blocked"] not in ("—", "-", ""):
                meta.append("waits on " + inline(r["blocked"]))
            cards.append(f'<article class="item s-{s}"><header><span class="id">{r["id"]}</span>'
                         f'<h3>{inline(r["title"])}</h3><span class="tag">{LABEL[s]}</span></header>'
                         f'<p class="meta">{" · ".join(meta)}</p><p class="next">{inline(r["next"])}</p></article>')
        groups.append(f'<section class="group"><h2>{LABEL[s]} <span class="n">{len(rs)}</span></h2>'
                      f'<div class="cards">{"".join(cards)}</div></section>')
    dig = "".join(f"<li>{inline(d)}</li>" for d in digest[:15])

    page = f"""<title>Strategy Backlog</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: questions first, then state chips, then items grouped by state, then the dated digest. */
:root {{
  --bg: #f6f7f9; --panel: #ffffff; --fg: #1d2330; --muted: #5a6273; --line: #d9dde5;
  --ask: #DDAA33; --ask-ink: #3a2c00; --run: #004488; --ready: #66CCEE; --done: #228833; --blocked: #8a909c;
  --proposed: #CCBB44; --code-bg: #eef0f4;
  --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #14171d; --panel: #1c2028; --fg: #e6e8ec; --muted: #a3a9b6; --line: #313744;
  --ask: #DDAA33; --ask-ink: #1a1400; --run: #6699CC; --ready: #66CCEE; --done: #44AA66; --blocked: #8a909c;
  --proposed: #CCBB44; --code-bg: #262b35; color-scheme: dark }} }}
:root[data-theme="dark"] {{
  --bg: #14171d; --panel: #1c2028; --fg: #e6e8ec; --muted: #a3a9b6; --line: #313744;
  --ask: #DDAA33; --ask-ink: #1a1400; --run: #6699CC; --ready: #66CCEE; --done: #44AA66; --blocked: #8a909c;
  --proposed: #CCBB44; --code-bg: #262b35; color-scheme: dark }}
body {{ background: var(--bg); color: var(--fg); font: 15px/1.5 var(--sans); }}
.wrap {{ max-width: 1040px; margin: 0 auto; padding-block: 28px 48px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 28px; }}
.top {{ display: flex; flex-wrap: wrap; gap: 8px 24px; align-items: baseline; justify-content: space-between; }}
h1 {{ margin: 0; font-size: 1.6rem; font-weight: 600; letter-spacing: -0.01em; }}
.stamp {{ color: var(--muted); font: 13px var(--mono); }}
.ask {{ background: var(--panel); border: 1px solid var(--line); border-left: 6px solid var(--ask); border-radius: 6px;
  padding: 14px 18px; }}
.ask h2 {{ margin: 0 0 6px; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }}
.ask ul {{ margin: 0; padding-left: 1.1em; display: grid; gap: 6px; }} .ask .none {{ list-style: none; margin-left: -1.1em; color: var(--muted); }}
.chips {{ list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 8px; }}
.chip {{ display: inline-flex; align-items: center; gap: 7px; padding: 4px 12px; border: 1px solid var(--line);
  border-radius: 999px; background: var(--panel); font-size: .9rem; }}
.chip b {{ font-variant-numeric: tabular-nums; }}
.dot {{ width: 10px; height: 10px; border-radius: 50%; background: var(--c); }}
.s-needs-you {{ --c: var(--ask); }} .s-running {{ --c: var(--run); }} .s-ready {{ --c: var(--ready); }}
.s-done {{ --c: var(--done); }} .s-blocked {{ --c: var(--blocked); }} .s-proposed {{ --c: var(--proposed); }}
.count {{ color: var(--muted); font-size: .9rem; margin: 0; }}
.group h2 {{ font-size: 1rem; margin: 0 0 10px; display: flex; gap: 8px; align-items: baseline; }}
.group .n {{ color: var(--muted); font: 13px var(--mono); }}
.cards {{ display: grid; gap: 10px; }}
.item {{ background: var(--panel); border: 1px solid var(--line); border-left: 5px solid var(--c); border-radius: 6px;
  padding: 12px 16px; min-width: 0; }}
.item header {{ display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }}
.item h3 {{ margin: 0; font-size: 1rem; font-weight: 600; flex: 1 1 260px; min-width: 0; text-wrap: balance; }}
.id {{ font: 500 13px var(--mono); color: var(--muted); }}
.tag {{ font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }}
.s-needs-you .tag {{ background: var(--ask); color: var(--ask-ink); padding: 1px 8px; border-radius: 4px; font-weight: 600; }}
.meta {{ margin: 4px 0 6px; color: var(--muted); font-size: .85rem; }}
.next {{ margin: 0; overflow-wrap: anywhere; }}
.s-done .next, .s-blocked .next {{ color: var(--muted); }}
code {{ font: .85em var(--mono); background: var(--code-bg); padding: 1px 4px; border-radius: 3px; overflow-wrap: anywhere; }}
.digest h2 {{ font-size: 1rem; margin: 0 0 8px; }}
.digest ul {{ margin: 0; padding-left: 1.1em; display: grid; gap: 6px; color: var(--fg); max-width: 75ch; }}
@media (prefers-reduced-motion: no-preference) {{ .item {{ transition: border-color .2s; }} }}
</style>
<div class="wrap">
  <div class="top"><h1>Strategy Backlog</h1><span class="stamp">updated {stamp}</span></div>
  <section class="ask" aria-label="Questions for you"><h2>Questions for you</h2><ul>{q_html}</ul></section>
  <div><ul class="chips">{chips}</ul></div>
  <p class="count">Studies judged on folds f00–f14 since the backlog started: <b>{count.group(1) if count else "?"}</b>.
  Every KEPT stays provisional until a blind fold.</p>
  {"".join(groups)}
  <section class="digest"><h2>Digest</h2><ul>{dig}</ul></section>
</div>
"""
    Path(out).write_text(page)


if __name__ == "__main__":
    main(sys.argv[1])
