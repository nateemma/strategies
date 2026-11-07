# Contracts: Post-Model Rules Sandbox

Run from `user_data/strategies` with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m ...`.

## C1. Cache

```python
cache.load_table(book, fold, seed, window="test") -> pd.DataFrame
cache.load_bars(pair) -> tuple[paths.Bars, np.ndarray, pd.DatetimeIndex]   # bars, volume, dates
```

Raises `CacheRefused` for: no manifest entry, content hash mismatch, null or differing model key, a window past the last fold's `test_end` when `window="test"`. Never trains, and never substitutes another fold's table.

```text
python -m research.rules_sandbox.cache build-bars
python -m research.rules_sandbox.cache score --source ARO --seed 2 --one      # one fold per process; exit 3 while more remain
python -m research.rules_sandbox.cache score --source MT2B --seed 1 --startup --one
python -m research.rules_sandbox.cache tail  --source ARO --seed 1 --one
python -m research.rules_sandbox.manifest build|check
```

## C2. Rules

```python
rules.get(name, **params) -> Rule
Rule.apply(ctx) -> RuleEffect   # ctx: table, fold, seed, book; effect: mask, weights, exit Rules
```

Rules MUST be pure, take no pair-specific parameter, and only read columns named in `needs`.

```python
rules.check_lookahead(rule, ctx) -> None   # raises LookaheadRefused, naming the first differing bar (FR-033)
```

## C3. Replay

```python
replay.run(book, fold, seed, rule) -> ReplayResult   # trades, wallet_profit_pct, liveness
```

MUST NOT import freqtrade (tested by blocking the module). Order follows research R1, and stake follows R2. A trade open at the last bar is force-exited through `paths.replay`, and a zero-trade fold returns no return value.

## C4. Records

```python
records.write(run_root, tag, fold, result) -> Path
```

Refuses a root inside the strategies repository. Tags start with `sbx_`.

## C5. Evaluators

```python
with evaluate.sandbox_root(run_root):
    judge.judge_one(pr, arm_tag, ctl_tag)
```

Restores `judge.STRAT`, `pool.ARMS` and `bootstrap.BT_RESULTS` on exit, including on exceptions.

## C6. Screen

```text
python -m research.rules_sandbox.screen --rule volreg_gate --params '{...}' [--book cs_aro] [--seeds 1,2]
```

`--book` defaults by rule kind (FR-024): `cs_aro` for gates, sizers and exits, and `wf_aro_g24` for caps. Output: per-seed verdict, half gains, liveness, class rating and gain error, labelled `SCREEN`. Appends one line to `screening_log.jsonl`. Passing follows FR-031. Exit codes: 0 pass, 1 fail, 2 refused (including lookahead), 3 inert, 4 cannot pass (fewer than 2 seeds), 5 inconclusive or missing.

```text
python -m research.rules_sandbox.screen --mark-near-miss <log line id>
```

## C7. Verification

```text
python -m research.rules_sandbox.verify [--arm cs_aro]
```

Refuses if the pre-registration is uncommitted or changed. Writes `verification.json` and `verification.md`; `screen.py` reads the class ratings from there, and a missing rating counts as UNVERIFIED with unknown error, which cannot pass.

## C8. Entry-score declaration

```python
class EntryFrameworkMixin:
    ENTRY_SCORE: str | None = None   # a score-table column
```

Off by default, listed in `MODEL_KEY_IGNORED`, and read by no runtime path. Existing arms stay byte-identical.

## C9. Manifest

As [data-model.md](../data-model.md). `manifest.py check` exits non-zero and lists any table with no entry, or any changed table.
