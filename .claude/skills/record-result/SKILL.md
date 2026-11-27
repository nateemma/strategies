---
name: record-result
description: Record a finished study result or verdict in project memory (topic file + one-line index entry under the size limit) and confirm the outputs are committed. Use after every verdict, instrument failure, screen result, or status change of a queued job — and when MEMORY.md warns it is over its size limit.
user-invocable: true
---

# Record a result

Memory dir: your Claude Code project memory (`~/.claude/projects/<project-slug>/memory/`, named in the session's memory instructions). If you keep no memory, record the result in the study folder's README/notes instead.

## 1. Outputs committed
In `user_data/strategies`: `git status --short <study>` — the verdict/instrument/result files must be committed (path-limited commit, explicit staging, never `git add -A`, never the user's modified files). Note the commit hash.

## 2. Topic file
Update the study's `project_<...>.md` (find it with `grep -l` on the study name; don't create a duplicate). Add a dated entry:
- what ran (tags, pre-registration + amendment, commit hash)
- the numbers: both halves, the basis (%/yr at wallet X / own-peak), placebo rank, trades
- the tier / verdict word, and what stays the candidate
- instrument problems and how they were diagnosed (these are the lessons)
- what's pending next
Keep the frontmatter (`name`, `description`, `metadata.type`); update `description` if the headline changed. Convert relative dates to absolute.

## 3. Index line
- MEMORY.md "Current state" holds only OPEN / waiting / reference-bar items, one line each, **≤ ~150 chars**: `- [Short title — STATE](file.md) — the one fact needed to decide relevance.`
- When a study closes, move its line (full text is fine) into the matching topic-hub file (e.g. `index_studies_<period>.md`) and delete it from MEMORY.md; bump the hub's count in MEMORY.md.
- New every-session rules (feedback) go in "Always apply", short.
- Check size: `wc -c MEMORY.md` must stay well under 24.4 KB (target < 12 KB). If over, shorten lines / move closed items to hubs.

## 4. Lessons
If the result taught something portable (an instrument trap, a placebo design flaw), save it as a feedback memory or add it to the relevant one, linking `[[...]]`. Cross-project principles go in a global lessons file (e.g. `~/.claude/quant-research-lessons.md`) only if the user agrees.

## 5. Report
Tell the user the result in plain terms (both halves, tier, what's next) and the commit hash.
