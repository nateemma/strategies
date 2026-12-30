---
name: record-result
description: Record a finished study result or verdict in the shared research log (docs/RESEARCH_LOG.md) and in project memory (topic file + one-line index entry under the size limit) and confirm the outputs are committed. Use after every verdict, instrument failure, screen result, or status change of a queued job — and when MEMORY.md warns it is over its size limit.
user-invocable: true
---

# Record a result

Memory dir: your Claude Code project memory (`~/.claude/projects/<project-slug>/memory/`, named in the session's memory instructions). If you keep no memory, record the result in the study folder's README/notes instead.

## 1. Outputs committed
In `user_data/strategies`: `git status --short <study>` — the verdict/instrument/result files must be committed (path-limited commit, explicit staging, never `git add -A`, never the user's modified files). Note the commit hash.

## 2. Research log (shared, in git)
`docs/RESEARCH_LOG.md` is the record other people read; memory is your working notes.
- New study: add a row at the top of "Closed" (or "Open / waiting" while it runs): `| <#> | <study> | <verdict> | <folders> |`.
- Study changes state: move or edit its existing row; don't add a second one.
- Verdict cell: the verdict word or tier, both halves in %/yr (or pp) with their basis, the placebo rank, what stays the candidate.
- **Cash floor (spec 077, every verdict of a book):** cash %/yr of the same days, the excess (book - cash) per half and
  FLOOR MET / NOT MET (excess >= 3 points in EACH half). Take it from the verdict's `cash_floor` block or compute it with
  `research.cash_hurdle.cash.add_floor({'early': x, 'late': y}, basis=...)` (blind fold: `periods={'f16': (start, end)}`).
  The floor judges books, not changes: report it next to the tier, never instead of it. Add a lesson only if it's a trap someone else would fall into. Plain words; no pids, no personal or account details.
- Where cell: the study folder (pre-registration + verdict JSON), plus `specs/NNN-*` or `docs/*.md` if any; check each path exists.
- Commit it with the outputs (path-limited), or on its own: `git commit -m "research log: <study> <verdict>" -- docs/RESEARCH_LOG.md`.

## 3. Topic file
Update the study's `project_<...>.md` (find it with `grep -l` on the study name; don't create a duplicate). Add a dated entry:
- what ran (tags, pre-registration + amendment, commit hash)
- the numbers: both halves, the basis (%/yr at wallet X / own-peak), placebo rank, trades
- the tier / verdict word, and what stays the candidate
- instrument problems and how they were diagnosed (these are the lessons)
- what's pending next
Keep the frontmatter (`name`, `description`, `metadata.type`); update `description` if the headline changed. Convert relative dates to absolute.

## 4. Index line
- MEMORY.md "Current state" holds only OPEN / waiting / reference-bar items, one line each, **≤ ~150 chars**: `- [Short title — STATE](file.md) — the one fact needed to decide relevance.`
- When a study closes, move its line (full text is fine) into the matching topic-hub file (e.g. `index_studies_<period>.md`) and delete it from MEMORY.md; bump the hub's count in MEMORY.md.
- New every-session rules (feedback) go in "Always apply", short.
- Check size: `wc -c MEMORY.md` must stay well under 24.4 KB (target < 12 KB). If over, shorten lines / move closed items to hubs.

## 5. Lessons
If the result taught something portable (an instrument trap, a placebo design flaw), save it as a feedback memory or add it to the relevant one, linking `[[...]]`. Cross-project principles go in a global lessons file (e.g. `~/.claude/quant-research-lessons.md`) only if the user agrees.

## 6. Plan page (public)
`docs/plan-page.html` is the project's high-level plan; its JSON data block is the single source, and `docs/PLAN.md`
(linked from the README, rendered on GitHub) is generated from it. After a verdict or status change:
- edit the data block: `asOf`, the `phases` / `candidates` / `tracks` / `goals` entries the result touches, `needsYou` /
  `claude` items done or added, one new `recent` line at the top (keep about 10; older history lives in the research
  log and the `eras`);
- `python3 scripts/plan_md.py`, then commit both files: `git commit -m "plan: <study> <verdict>" -- docs/plan-page.html docs/PLAN.md`;
- republish the artifact from `docs/plan-page.html` (the same artifact URL as in `scripts/plan_md.py` PAGE_URL).
The repo is public: plain words, no pids, account or personal details, the same rules as the research log.

## 7. README and agent guide check
The README and `AGENT_GUIDE.md` are not generated, so their claims go stale. After every verdict:
- search both for the study's book, family and topic (`grep -n`), and correct any claim, figure, "best book", or "is running" note
  that the result overtakes. Quote numbers from the verdict file and keep the word provisional where it applies;
- README: "Highlights" (it repeats figures from below), "How good are the strategies?", "What actually affects performance", "Outside
  the US: Binance global", "Which US venue?" and the family table. A new family also goes in that table and in
  `docs/ARCHITECTURE.md` (class hierarchy, and the status notes of the neural families). Keep the README short: how-to goes in
  `docs/USAGE.md`, detail in `docs/ARCHITECTURE.md` or the family's own README;
- `AGENT_GUIDE.md`: "Current state" and its date: candidates, blind-test dates, bots, and what not to repeat;
- check that links and `#anchors` still resolve. Commit both by path: `git commit -m "README: <study>" -- README.md AGENT_GUIDE.md docs/USAGE.md docs/ARCHITECTURE.md`.
If nothing in either file is affected, change nothing and say so in the report.

## 8. Push (owner's standing approval, 2026-12-16)
After the research log, plan page and outputs are committed: check `git log --oneline origin/master..master` lists
only what you expect, scan the outgoing diff for secrets (`git diff origin/master master | grep -iE "secret|api[_-]?key|password|PRIVATE KEY|@gmail"`;
empty `jwt_secret_key` fields are fine), then `git push origin master`. Do not push if the scan finds anything or the
outgoing commits include something unexpected; tell the owner instead. The repo is public.

## 9. Report
Tell the user the result in plain terms (both halves, tier, the cash floor per half, what's next), the commit hash and that it was pushed.
