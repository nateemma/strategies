---
name: after-queue
description: Queue a job (screen, backtest chain, training) to start automatically after the current GPU/research queue finishes, then commit its outputs. Use when the user says "run X after the current studies", "queue it", "set it up to run after the queue", or when a new job would otherwise compete with a running trainer.
argument-hint: "The command to run, its output files, and what it must wait for"
user-invocable: true
---

# Run after the queue

Template: `research/queue/run_stack_nets_after_queue.sh` (paths below are relative to `user_data/strategies`).

## Rules
- **One trainer / one heavy GPU job at a time** (parallel trainers caused OOM and Metal faults on Apple Silicon). CPU-only backtests (`FT_MLX_DEVICE=cpu`, existing models) may run beside the queue; anything that trains waits.
- Watcher scripts live in `research/queue/` (or the study folder) — **never under `research/flh/`**.
- **Never edit a running zsh chain in place** (zsh reads scripts incrementally). Add a new watcher instead.
- Never touch running trade/dry-run bots or data recorders; the wait pattern must not match them.

## Steps
1. See what is running: `ps -axo pid,etime,command | grep -E "run_|research[.]|freqtrade" | grep -v grep`. Name every chain the job must wait for — including ones queued behind the current one (the last link of the chain is what matters).
2. Write `research/queue/run_<job>_after_queue.sh`:
   ```zsh
   #!/bin/zsh
   # <what>, <pre-registration path>. Waits for <chains>, then runs, then commits. Lives outside research/flh/.
   #   nohup zsh research/queue/run_<job>_after_queue.sh >> <study>/run.log 2>&1 &
   R=${0:A:h:h:h}                 # user_data/strategies (script lives in research/queue/)
   PY=$R/../../.venv/bin/python   # the freqtrade venv
   cd $R
   echo "=== waiting for the queue $(date)"
   while pgrep -f "<pattern1>[.]sh|<pattern2>" > /dev/null; do sleep 600; done
   echo "=== queue done; <job> $(date)"
   <command> || { echo "*** <job> failed $(date)"; exit 1; }
   git add <outputs>
   git commit -q -m "<study>: <what>

   <attribution line>" -- <outputs>
   echo "=== done $(date)"; sysctl vm.swapusage
   ```
   Use `[.]` in patterns so pgrep doesn't match its own command line or this script. If the job needs freqtrade: `set -a; . $HOME/.freqtrade_env; set +a`.
3. Test the wait pattern now: `pgrep -fl "<pattern>"` must list exactly the chains you meant (and not the live bots).
4. Smoke-test the command on a tiny input if it has never run (discard output; disclose it in the pre-registration).
5. Launch with `nohup ... &` via run_in_background; record the pid.
6. Note the watcher in the project's reboot/restart notes (nothing auto-restarts except cron) and in the study's memory (via `record-result` when it lands).
7. Tell the user: what waits for what, the pid, the log path, and roughly when it should start.
