---
name: backlog
description: Work the repo backlog (docs/BACKLOG.md) without the owner — record what finished, re-check blockers, take the next unblocked item, park questions and keep going. Use when the user says "work the backlog", "keep going", on a /loop or scheduled wake-up, or when the current task is blocked and another item could run.
---

# Work the backlog

Work from `user_data/strategies`. The backlog is `docs/BACKLOG.md`; it is the only state that survives between
sessions, so keep it current. The repo is public: plain words, no pids, no personal details, no home paths.

## Each wake-up

1. **Read** `docs/BACKLOG.md` (items, questions, digest) and `git log --oneline -5`. Check what is running:
   `ps -axo pid,etime,command | grep -E "run_|research[.]|freqtrade" | grep -v grep`.
2. **Finish what completed.** For each `running` item whose job has ended: read its log, then follow
   `prereg-arm` (instrument first) and `record-result`. Set the item `done` (or its follow-up state), add a digest
   line, bump the study count if a verdict was judged on f00–f14.
3. **Re-check blockers.** A passed date, an ended job, an opened gate or a finished item → `ready`.
4. **Answers.** If the owner answered a question (in chat or in the file), apply it and move the item on.
5. **Pick.** The highest-priority `ready` item that fits the free resources:
   - GPU items only when no trainer is running (the Bash hook enforces one heavy job; CPU-only backtests beside it
     need `AGENT_ALLOW_PARALLEL=1`).
   - No daily cap on runs: accepted items may run back to back. If the same item fails twice, stop it and report
     instead of trying again.
   - Mark it `running`, `claimed: <date time>` before starting, so a second session leaves it alone.
6. **Do it** to the next natural stop (a launched job, a written spec, a verdict). Long jobs run under `nohup`
   with a watcher; never wait in the foreground.
7. **Write back** before stopping: item state + `next` (one action a cold session can take), a digest line.
   Commit `docs/BACKLOG.md` with the work (path-limited, explicit staging).
   Then refresh the owner's status page: `python3 scripts/backlog_page.py <scratchpad>/backlog_status.html` and
   publish that file with the Artifact tool to the existing page (pass its `url`, kept in the project memory note
   `project_backlog_workflow`, when this session did not publish it; never create a second page).
8. **Stop rule.** If nothing is `ready` (all blocked, running or needs-you), add one digest line saying so and
   stop. Don't spin, don't invent work.

## When to park instead of act (→ `needs-you`)

Write one question with a recommended default under "Questions for the owner", set the item `needs-you`, and
take another item. Park for:
- any change to the f16 pre-registration beyond what an accepted item already says;
- anything that would touch a running bot or recorder (protected processes in project memory) — never do it;
- paid, private or account-bound data (public downloads are a standing OK);
- a design choice the owner has shown a preference on before (placebo size, tiers, comparators);
- a new study idea → add it as `proposed`, don't start it.

## Notify (PushNotification) only for

- a verdict (one line: item, tier, both halves %/yr);
- a failure that stops an item (instrument fail, crashed run);
- nothing left `ready` and at least one `needs-you`.

## Discipline that does not change

Pre-register before any run; instrument check before P&L; both halves; placebos; amend before reading P&L after
an instrument failure; commit only in `user_data/strategies`; never `git add -A`; push only after a recorded
result and a secret scan. Many studies on the same folds will pass some by chance: keep the count in the file
current and treat every KEPT as provisional until a blind fold. Shorts and hedges only on Binance global.
