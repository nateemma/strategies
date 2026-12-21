# Free on-chain daily sources (backlog B09; checked 2026-12-21 by calling each endpoint)

| Source | Use here | Why / caveat |
|---|---|---|
| DefiLlama stablecoins (`stablecoins.llama.fi/stablecoincharts/all`) | **Yes** — total stablecoin supply (peggedUSD), 7 / 30-day change, USDT + USDC share | No key; history from 2017; dead coins kept (no survivorship gap). Today's row is partial: drop it, lag 1 day. Jumps can be newly tracked coins or chains, not flows. Past values can change when coverage changes: snapshot going forward. |
| CoinMetrics Community (`community-api.coinmetrics.io/v4`) activity / supply / miner | **Yes** — AdrActCnt, TxTfrCnt, SplyCur, HashRate, IssTotNtv, FeeTotNtv (coin units; the USD versions are not free) for BTC, ETH and XRP, LINK, AAVE, LTC, BCH, DOT, ZEC | No key; T+1; CC BY-NC 4.0 (non-commercial research). SOL, AVAX, NEAR have no on-chain metrics. Revision status of these metrics not verified. |
| CoinMetrics exchange flows (FlowInExNtv, FlowOutExNtv, SplyExNtv; BTC, ETH) | **Only with a lookahead guard** | History is restated when exchange addresses are relabelled: 2022 values carry a recompute time of 2026-04-11. A backtest on them is optimistic; archive daily snapshots for a point-in-time forward test. |
| blockchain.com charts | Cross-check only | BTC only; about 13 days behind. |
| mempool.space | Optional (miner) | BTC hashrate / fees from blocks; low revision risk. |
| Blockchair, Dune | No | Need a key or an account (contact details). |
| Glassnode, CryptoQuant | No | API needs a paid plan; flows also restated. |

No free source gives exchange flows for the 10 traded altcoins.
