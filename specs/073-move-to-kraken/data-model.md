# 073 Data model

- **Kraken candle set** `user_data/data/kraken_priced/<SYM>_USDT-15m.feather` (+ `manifest.json`: bars, filled, first,
  last, sha256). Wider universe: `user_data/data/kraken_universe/<SYM>_USD-15m.feather`. Forward: `_fwd` source tagged in
  the manifest with the overlap check result.
- **Kraken depth record** `user_data/data/depth_recorder/kraken1/depth-YYYY-MM-DD.jsonl.gz`: run_id, pair, time,
  trigger, bids[20], asks[20], mid, depth_missing, fetched_at, error?
- **Fee schedule** `research/venue_kraken/fees_20261122.json`: tiers [{min_usd, maker, taker}], source, retrieved.
- **Arm record** (existing harness): plan_<tag>.json, results_<tag>_seed1.json, regime/arms/<tag>_fNN_FNN.json, fold log
  with the data directory line.
- **Reading** `research/venue_kraken/verdict_*.json`: per book x half x fee basis: trades, gross/trade, net, %/yr,
  stake ratio, overlap, void, datadir_verified.
- **Findings register** `research/venue_kraken/findings_register.json`: id, finding, original rule, binance.us result,
  Kraken result, status (RE-ESTABLISHED | CHANGED | RETIRED | PENDING).
- **GPU queue** `research/venue_kraken/run_phase_b.sh` log: waits for the active chains, then trains.
