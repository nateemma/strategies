# 051 Non-price regime gate: literature and pre-registered signs

Date: 2026-11-10. Written BEFORE any result is seen. Classifier/regime study only; no P&L discussion.

Tags: [P] peer-reviewed, [W] working paper or preprint, [S] secondary/blog/vendor.
Verification: items marked (V) were located by search this session. Items marked (M) are cited from
memory and MUST be link-checked before they are used in a pre-registration. No effect sizes are quoted
unless a source was seen.

## 0. Framing and honest bottom line

- The book buys 15m lower-Bollinger-band touches and exits at the middle band. Economically this is
  short-horizon liquidity provision. Nagel (2012) [P] says expected liquidity-provision (reversal)
  returns RISE with VIX, i.e. in turmoil. That is the opposite of the naive "avoid crashes" gate.
- The only observation to explain is: loses in 2022 (credit and deleveraging cascades: Luna, 3AC, FTX),
  profits in the Oct 2025 to Jul 2026 BTC -54% drawdown. A good gate must therefore separate
  "forced-seller / counterparty-failure" regimes from "orderly bear" regimes. Price-only gates cannot,
  by the user's own results.
- Evidence quality for almost every variable below is thin (mostly [W]/[S], short samples, BTC-centred,
  few tests on alt mean reversion). The signs are hypotheses from mechanism, not from direct evidence
  about dip-buying. Expect weak or null outcomes and do not tune thresholds on this sample.
- Crypto-wide mean reversion specifically: Liu, Tsyvinski and Wu (2022 JF) (M) [P] report that the
  crypto factor set is dominated by size, momentum and volume-type attention factors; short-term reversal
  is not a robust crypto factor in their sample. So no paper directly links these variables to
  intraday band-reversion profitability. Item (4) below is therefore by analogy for every variable.

## 1. Perp funding rate (level and z-score)

(1) Evidence. Funding is the perpetual-futures anchor to spot. Christin, Routledge, Soska and
Zetlin-Jones, "The Crypto Carry Trade" (V) [W]: carry (funding plus basis) is large, with in-sample
Sharpe ratios reported at 7 to 10, and part of it is compensation for equity volatility risk (that
attribution came via a secondary summary, so (S)-grade until the paper is read).
https://www.andrew.cmu.edu/user/azj/files/CarryTrade.v1.0.pdf
Schmeling, Schrimpf and Todorov, "Crypto carry", BIS WP 1087 (V) [W]: futures basis/carry in crypto and
its predictive power for returns and crash risk (I only saw the title and abstract-level description).
https://www.bis.org/publ/work1087.htm
Ackerer, Hugonnier and Jermann, "Perpetual futures pricing" (M) [W]: funding as a no-arbitrage anchor;
useful for interpreting funding as a spot-perp gap rather than a sentiment gauge.
Prior in this repo: funding as a per-trade model feature was weak. That does not exclude a market-wide
slow state.
(2) Sign and horizon. High and persistent positive funding = crowded longs paying to hold, fragile to
a liquidation flush. Hypothesis: high funding z-score is followed by lower or more negative returns over
days (mechanism: leverage unwind), not over 15m. Hostile direction for dip-buying: HIGH (crowded long
market-wide, first dip is a liquidation trigger, "dips" keep going).
Counter-direction to keep in mind: very NEGATIVE funding means shorts are paying and a squeeze is likely;
that is dip-buying-friendly (mean reversion bounce), though it can also mark late capitulation.
(3) Credit/deleveraging vs ordinary. Weakly yes by mechanism: the pre-crash state in May 2022 and
Nov 2022 was not obviously high funding (Luna was a stablecoin-collateral event; FTX was counterparty).
So funding likely distinguishes leverage-flush crashes (e.g. Oct 2025, which the book SURVIVED) rather
than credit crashes. This is a risk to the pre-registration: high-funding states preceded Oct 2025 and
the book profited. Evidence for 2022 specificity: none found.
(4) Reversal dependence. No direct paper found. By Nagel analogy, reversal returns are high when
liquidity providers are scarce, which co-moves with stress; crowded-long funding may then be a
precondition for the stress rather than a hostile state per se. Genuinely ambiguous sign.
(5) Thresholds. Binance baseline is 0.01% per 8h (about 10.95% annualised) (S, exchange convention,
the interest-rate component). Practitioner flags: funding well above baseline for multiple days as
"hot". Use a rolling z-score (for example 90-day) with a cutoff declared in advance, not a level.

## 2. Perp premium / basis

(1) Evidence. Same carry literature as above (Christin et al. [W]; Schmeling et al. BIS 1087 [W]). The
BIS paper's point (as described to me) is that high basis predicts negative returns and crash risk in
crypto, consistent with leverage-demand pricing. An Amberdata practitioner piece on basis compression
triggering a cascade is the only event-style evidence seen (S):
https://blog.amberdata.io/the-carry-trade-that-broke-how-basis-compression-triggered-the-cascade
(2) Sign. High premium: longs crowded, same as funding; hostile = HIGH premium (days to weeks). A sharp
premium COLLAPSE or negative basis = spot-led selling / forced deleveraging in progress; hostile in the
short run (hours to days) because carry unwinds are in motion.
(3) Credit vs ordinary. Basis collapse during stress is event-agnostic; no evidence it separates credit
from non-credit events.
(4) Reversal. No direct evidence.
(5) Threshold. None canonical. Use a z-score on the premium index; basis annualised above roughly the
risk-free rate is "positive carry" (S). Highly collinear with funding: treat as ONE factor family when
counting independent variables.

## 3. Open-interest change (7-day)

(1) Evidence is mostly descriptive and event-based. arXiv 2607.27070 (V) [W], "Where does the criticality
live? Early-warning signals are event-heterogeneous across seven crypto-perpetual liquidation cascades",
uses 5-minute BTCUSDT open interest, long/short ratio and taker flow around May 2022 (Luna), Nov 2022
(FTX), Aug 2024 and others; the title says early-warning signals differ by event, which is itself the
main finding to respect: no single OI signature identifies all cascades.
https://arxiv.org/pdf/2607.27070
Measurement warning: a paper in the Ledger journal (V) [P] finds BTC perp open interest is systematically
misquoted by some large exchanges: https://ledger.pitt.edu/ojs/ledger/article/download/325/265?inline=1
Dollar OI also moves mechanically with price; use coin-denominated OI or OI/market-cap if possible.
The Giagkiozis and Said OI paper named in the brief could not be located in this session (not verified);
do not cite until found.
Oct 2025 deleveraging descriptions (OI roughly 1/3 lower in a day, liquidations in the tens of $bn) are
(S) from Amberdata and Coinglass-derived pieces, not a basis for a threshold.
(2) Sign and horizon. Hypothesis: rising 7-day OI together with rising price = leverage build-up
(hostile later, days). A sharp OI COLLAPSE (deleveraging) = forced selling in progress; hostile within
hours to days, followed by flushed positioning (post-flush bounce friendly). So the gate must use
OI-change interacted with price direction, or two-sided; one-sided "high OI change" is not supported.
(3) Credit vs ordinary. The cascade paper supports heterogeneity; no clean separation. Plausibly Luna
and FTX show OI falling slowly with persistent spot selling (counterparty withdrawal), while Oct 2025
shows an abrupt one-day OI cliff then rebuild. This is speculation.
(4) Reversal. None directly.
(5) Threshold. Practitioner heuristic only: liquidations above ~5% of OI marks a self-reinforcing cascade
(Amberdata, S, not validated). Requires liquidation data, which is not free long-history. Do not use.

## 4. Top-trader and account long/short ratios

(1) Evidence. Essentially no peer-reviewed predictive evidence found. The cascade preprint above (arXiv
2607.27070) includes long/short ratios among its 5m features but only at event scale. Binance publishes
top-trader position and account ratios only for a limited recent window (about 30 days of history via the
public endpoint as I recall, M), so a multi-year back-test is likely impossible; this is a data-feasibility
flag, not a literature one.
(2) Sign. Contrarian crowding: extreme long skew = hostile (crowded long). Retail account ratio vs
top-trader position ratio divergence is a popular but unvalidated (S) signal.
(3) No evidence on credit vs ordinary. (4) None. (5) None canonical; use percentile rank.
Evidence strength: very weak. Likely not testable on 2022.

## 5. Taker buy/sell volume imbalance (perp and spot)

(1) Evidence. The cascade preprint (V, [W]) uses taker flow as an early-warning feature at 5m.
Order-flow imbalance predicting short-horizon returns is established in equities and has crypto analogues
(M, not verified here). It is a short-horizon variable; its slow market-wide average (for example 7-day mean
imbalance) has no direct evidence.
(2) Sign and horizon. Persistent net taker SELLING over days = aggressive liquidation / capitulation or
informed distribution; hostile for knife-catching when imbalance is persistent and one-sided (momentum of
flow over hours to days). Spot-perp divergence (perp taker-sell with spot taker-buy) is an alternative
read: spot is absorbing, favourable to dip-buying. Net: persistent same-sign selling in BOTH spot and perp
is the hostile state.
(3) Credit vs ordinary: untested. (4) By Nagel logic, liquidity providers are paid when order flow is
one-sided, which argues the opposite sign (sell imbalance friendly to reversal). Flag as conflicting.
(5) None canonical.

## 6. Crypto Fear and Greed (alternative.me)

(1) Evidence (all low-tier, short samples, BTC/ETH only):
- Cavalheiro, Vieira and Thue (2024), Review of Behavioral Finance (V) [P]: Granger-type evidence that the
  index predicts BTC and ETH returns at weekly frequency, mid-2022 to mid-2023, with feedback from returns
  to the index. https://econpapers.repec.org/RePEc:eme:rbfpps:rbf-08-2023-0224
- Huang et al. (2024), Corporate Ownership and Control (V) [P], monthly 2016 to 2021 ARDL: positive
  relationship between sentiment and BTC returns (contemporaneous, so largely a price-driven index).
- Albrecht (2025), Czech Journal of Economics and Finance (V) [P]: wavelet/VAR; predictive value over roughly
  one week to one month. https://journal.fsv.cuni.cz/storage/1548_attachment.pdf (the link returned in search
  is a Charles University attachment; verify it is this paper).
Important caveat: the index is built from volatility, momentum/volume, social media, surveys (historically),
dominance and trends, so it is substantially a function of recent price and volatility. This conflicts with
the "non-price" brief. Expect high correlation with the price-based gates that already failed.
(2) Sign. Extreme GREED followed by weaker forward returns, extreme FEAR followed by stronger forward returns
is the standard contrarian reading, but the papers above report positive index-return association
(momentum-like) in several samples. Conflicting. For a dip-buyer: hostile = high greed (complacent, dips are
sold into by crowded longs)? Or hostile = persistent extreme fear (trend)? Pre-registered choice: hostile =
persistent extreme FEAR is NOT chosen; hostile = HIGH greed, on contrarian grounds, with low confidence.
Record both tails in the analysis and test the pre-declared one as primary.
(3) Credit vs ordinary: no evidence.
(4) Sentiment and short-term reversal: in equities, Baker-Wurgler-type work (M, [P]) says sentiment affects
cross-section; no crypto reversal-by-sentiment paper located.
(5) Thresholds: the provider's own bands: 0 to 24 extreme fear, 25 to 49 fear, 50 to 74 greed, 75 to 100
extreme greed. Use >=75 and <=25 as the natural cut points.
Data issues: history is daily from Feb 2018; the value is published for the UTC day and methodology
has changed over time (survey component was discontinued; weights are not versioned), so the series
is NOT a point-in-time record. Use value of day t-1 only, since the day-t value is not final until the
day closes (publication lag). Treat as revised-methodology data.

## 7. Stablecoin total supply growth (DefiLlama)

(1) Evidence. Griffin and Shams (2020), "Is Bitcoin really untethered?", Journal of Finance (M) [P]: Tether
issuance associated with BTC price run-ups, attributed in part to price manipulation; this is the
canonical academic link, and it is about one issuer and 2017-18. No peer-reviewed paper found this
session that tests aggregate stablecoin supply growth predicting crypto returns. Vendor/industry:
Artemis factor analysis reports its L1 factor strategy did better in weeks with expanding aggregate
stablecoin supply than in contracting weeks (V) [S]:
https://research.artemisanalytics.com/p/crypto-factor-model-analysis-launching-ae0 ; CryptoQuant commentary
(V) [S] says stablecoin supply tracks BTC more closely than global M2. BIS WP 1270 (V) [W] is about
stablecoin flows and Treasury yields, not crypto returns: https://www.bis.org/publ/work1270.pdf
(2) Sign and horizon. Weeks to months. Growth in supply = fresh dollar liquidity entering the crypto
system = dips get bought (friendly). Contraction (net redemptions, for example May to Nov 2022 after UST
and FTX) = capital leaving the system and credit contagion (hostile). Hostile = NEGATIVE 30-day growth.
This is the only variable on the list for which 2022 is mechanically a positive example: aggregate supply
peaked around spring 2022 and fell for roughly a year (my recollection, M; confirm from the DefiLlama series
before treating as fact).
(3) Credit vs ordinary: of all variables, the best a priori candidate, because it is a direct measure of
system-wide capital outflow and counterparty stress. Evidence is anecdotal, not academic.
(4) Reversal dependence: none found.
(5) Threshold: sign of 30-day (or 7-day) growth; zero is the natural boundary. Note Oct 2025 to Jul 2026:
whether supply kept growing during the BTC drawdown is a data question to check; if it did, the
hypothesis predicts profit, which matches observation.
Data issues: DefiLlama aggregates are retroactively restated as new stablecoins and chains are added;
history is not point-in-time. Use only a small lag (at least 1 day) and a fixed asset set (USDT plus USDC,
which dominates supply) to limit survivorship in the series.

## 8. Macro: DXY, S&P 500 trend, VIX

(1) Evidence on coupling. BTC-equity correlation rose after 2020 and is regime dependent (Conlon and McGee,
2020, Finance Research Letters, safe haven or hazard during Covid (M) [P]; the BIS carry paper above links
carry to equity volatility risk (V via secondary summary)). A broad dollar index inversely related to BTC is
a market folk result with weak academic support (M, [S]).
The key theoretical anchor is Nagel (2012) (V) [P], NBER w17653: expected liquidity-provision returns
(measured by short-term reversal payoffs) are strongly time-varying and increase with VIX, with the
largest returns and Sharpe ratios in turmoil.
https://www.nber.org/papers/w17653 (published Review of Financial Studies, 2012; DOI 10.1093/rfs/hhs066).
(2) Signs.
- VIX: Nagel implies HIGH VIX = high reversal payoff (FRIENDLY to dip-buying), opposite to a "risk-off
  is hostile" intuition. For crypto this transfers only if the liquidity-provider capital-constraint
  channel applies, which is untested. Pre-registered hostile direction: LOW VIX is not hostile per se;
  state this as a hypothesis that VIX does NOT help as a hostile gate. If tested, test "VIX high is
  friendly" (equity-liquidity-providers analogue).
- S&P 500 trend: crypto beta to equities positive in risk-off; hostile = S&P below its 200-day MA or
  drawdown, at the multi-week horizon. Evidence thin; Oct 2025 to Jul 2026 conditions (equity state)
  need checking against the book's profit there.
- DXY: hostile = rising dollar (tighter global liquidity), multi-week; weakest evidence, effect on alts is
  second-hand via BTC.
(3) Credit vs ordinary: none of these separates 2022 (equities also fell, dollar strongest in two decades,
VIX elevated) from Oct 2025; but 2022 combined a strong-dollar, falling-equity, high-VIX regime with
crypto-specific credit events, so macro variables are collinear with the 2022 label. High overfit risk
(one regime episode explains everything). Treat macro as context, not as a primary hypothesis.
(4) Reversal vs VIX: the Nagel result is the one direct citation; it implies that gating off high-VIX
periods would remove the best reversal periods in equities.
(5) Thresholds: VIX 20 and 30 are conventional (S); S&P 200-day MA; DXY 12-month change. None specific to
crypto.
Data issues: VIX and S&P are market-hours only; align with last close before the crypto bar (no
same-day lookahead for 15m bars). FRED/Yahoo series are revised only trivially.

## 9. Cross-cutting issues for the pre-registration

1. Number of independent variables is smaller than the list: funding, basis and (partly) OI are one
   leverage-positioning family; F&G is a price-derived composite; macro is one risk-appetite family. Count
   about four independent families: leverage, sentiment/price composite, stablecoin liquidity, macro.
2. Data availability bounds the testable window: long/short ratios and taker imbalance are available only
   for short recent history on free endpoints (user spec says positioning/order-flow data exists locally
   from 2021-12; funding pre-2024 requires a fetch). A variable that cannot cover 2022 cannot explain the
   2022 loss and must be excluded from the primary test.
3. With one loss regime (2022) and one profit drawdown (2025-26), the design cannot support more than a
   handful of confirmatory hypotheses; apply a Bonferroni-type or ordering rule. Strongest a priori:
   stablecoin supply growth (liquidity/credit, hostile when negative). Next: funding/basis z (leverage).
4. Honest expectation: for a reversal book, several of these variables have a literature-implied sign that
   is FRIENDLY in stress (Nagel), so a naive "hostile in stress" gate may be the wrong direction. Record
   that both directions are tested but only the pre-declared sign counts as confirmatory.

## 10. Summary table

| variable | hypothesised hostile direction | evidence strength | natural threshold | notes |
|---|---|---|---|---|
| Funding level / z-score | High positive (crowded long); days to weeks | Weak-moderate for returns/carry [W]; none for dip-buying | 0.01%/8h baseline; rolling z (e.g. 90d) | May be friendly when very negative. Oct 2025 had a flush yet book profited. Repo: per-trade funding feature weak. |
| Perp premium / basis | High premium; also abrupt collapse | Weak-moderate [W] (BIS 1087, Christin et al.) | z-score; no canonical level | Collinear with funding; count as one family. |
| OI change (7d) | Two-sided: build-up with rising price (later), collapse (immediate) | Weak, event-heterogeneous [W] | None validated (5% liquidation/OI is a blog heuristic) | OI misquoted by some exchanges [P]; dollar OI mixes price. Use coin-denominated. |
| Top-trader / account L/S ratios | Extreme long skew | Very weak, none peer-reviewed | Percentile rank | Free history is short; likely cannot cover 2022. |
| Taker buy/sell imbalance (perp, spot) | Persistent net selling in both spot and perp | Very weak (feature in [W] cascade study) | None | Nagel logic implies sell imbalance may favour liquidity provision (conflict). |
| Fear and Greed | High greed (contrarian, low confidence); record fear tail too | Weak, conflicting [P] low-tier, short samples | >=75 greed, <=25 fear | Price-derived, so overlaps failed price gates; methodology changes; use t-1. |
| Stablecoin supply growth | Negative 30d (or 7d) growth | Weak-moderate in practice [S]; Griffin and Shams [P] is about Tether only | Sign (zero) | Best a priori for credit/contagion 2022; DefiLlama history is restated. |
| VIX | Not hostile when high (Nagel: reversal pays more); test "high VIX friendly" | Strong in equities [P], untested in crypto | 20 / 30 | Gating on high VIX may remove best reversal periods. |
| S&P 500 trend | Below 200d MA / drawdown | Weak [P] on BTC-equity coupling | 200-day MA | Collinear with the 2022 label; overfit risk. |
| DXY / broad dollar | Rising (12m change) | Very weak [S] | 12m change sign | Indirect via BTC; lowest priority. |

## Sources (V = seen this session)

- (V) Christin, Routledge, Soska, Zetlin-Jones, The Crypto Carry Trade: https://www.andrew.cmu.edu/user/azj/files/CarryTrade.v1.0.pdf
- (V) BIS WP 1087, Crypto carry: https://www.bis.org/publ/work1087.htm
- (V) Nagel, Evaporating Liquidity (NBER w17653 / RFS 2012): https://www.nber.org/papers/w17653
- (V) Early-warning signals across seven liquidation cascades: https://arxiv.org/pdf/2607.27070
- (V) Ledger journal, OI misquotation: https://ledger.pitt.edu/ojs/ledger/article/download/325/265?inline=1
- (V) Cavalheiro et al. 2024 F&G: https://econpapers.repec.org/RePEc:eme:rbfpps:rbf-08-2023-0224
- (V) Albrecht 2025 F&G (verify link): https://journal.fsv.cuni.cz/storage/1548_attachment.pdf
- (V) Artemis stablecoin factor: https://research.artemisanalytics.com/p/crypto-factor-model-analysis-launching-ae0
- (V) BIS WP 1270 (stablecoins and Treasury yields, context only): https://www.bis.org/publ/work1270.pdf
- (V) Amberdata basis compression: https://blog.amberdata.io/the-carry-trade-that-broke-how-basis-compression-triggered-the-cascade
- (M, check before citing) Griffin and Shams 2020 JF; Liu, Tsyvinski, Wu 2022 JF; Ackerer, Hugonnier, Jermann; Conlon and McGee 2020; Giagkiozis and Said (not located).
