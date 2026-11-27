# Long-context check: card baselines on raw8 summaries over W bars

rows 541647; instrument liveness (day-permuted W256 tree within 0.5 +/- 0.01): FAIL

| label | model | era | AUC W16 | W64 | W256 | W1024 | W256 - W64 | W64 - W16 | W1024 - W256 |
|---|---|---|---|---|---|---|---|---|---|
| multi_horizon_vote | linear | early | 0.5086 | 0.5100 | 0.5072 | 0.5044 | -0.0028 [-0.0246, +0.0203] | +0.0014 [-0.0178, +0.0209] | -0.0028 [-0.0302, +0.0215] |
| multi_horizon_vote | linear | late | 0.5077 | 0.4960 | 0.5073 | 0.4961 | +0.0114 [-0.0118, +0.0358] | -0.0117 [-0.0315, +0.0080] | -0.0112 [-0.0411, +0.0177] |
| multi_horizon_vote | tree | early | 0.5210 | 0.5181 | 0.5185 | 0.5207 | +0.0004 [-0.0176, +0.0167] | -0.0029 [-0.0185, +0.0132] | +0.0022 [-0.0168, +0.0223] |
| multi_horizon_vote | tree | late | 0.5000 | 0.4947 | 0.4995 | 0.4953 | +0.0048 [-0.0154, +0.0255] | -0.0052 [-0.0230, +0.0124] | -0.0043 [-0.0244, +0.0158] |
| triple_barrier_atr | linear | early | 0.5016 | 0.5005 | 0.4981 | 0.4978 | -0.0024 [-0.0237, +0.0196] | -0.0011 [-0.0141, +0.0118] | -0.0003 [-0.0192, +0.0184] |
| triple_barrier_atr | linear | late | 0.5034 | 0.4946 | 0.5068 | 0.4965 | +0.0122 [-0.0060, +0.0308] | -0.0088 [-0.0234, +0.0052] | -0.0103 [-0.0300, +0.0100] |
| triple_barrier_atr | tree | early | 0.5057 | 0.5026 | 0.5031 | 0.5065 | +0.0005 [-0.0135, +0.0130] | -0.0031 [-0.0137, +0.0079] | +0.0035 [-0.0121, +0.0180] |
| triple_barrier_atr | tree | late | 0.5066 | 0.5044 | 0.5056 | 0.5047 | +0.0011 [-0.0099, +0.0132] | -0.0022 [-0.0121, +0.0080] | -0.0009 [-0.0143, +0.0113] |
| future_sharpe_nomask | linear | early | 0.5174 | 0.5180 | 0.5149 | 0.5144 | -0.0031 [-0.0203, +0.0150] | +0.0006 [-0.0132, +0.0138] | -0.0005 [-0.0219, +0.0200] |
| future_sharpe_nomask | linear | late | 0.5097 | 0.5037 | 0.5151 | 0.5016 | +0.0114 [-0.0076, +0.0304] | -0.0060 [-0.0197, +0.0076] | -0.0135 [-0.0393, +0.0130] |
| future_sharpe_nomask | tree | early | 0.5287 | 0.5271 | 0.5262 | 0.5225 | -0.0009 [-0.0169, +0.0149] | -0.0016 [-0.0148, +0.0110] | -0.0037 [-0.0232, +0.0161] |
| future_sharpe_nomask | tree | late | 0.5062 | 0.5035 | 0.5065 | 0.5013 | +0.0030 [-0.0145, +0.0212] | -0.0027 [-0.0141, +0.0094] | -0.0052 [-0.0221, +0.0125] |
| ret_sign_h48 | linear | early | 0.5224 | 0.5171 | 0.5137 | 0.5265 | -0.0034 [-0.0212, +0.0153] | -0.0053 [-0.0169, +0.0065] | +0.0128 [-0.0098, +0.0355] |
| ret_sign_h48 | linear | late | 0.5099 | 0.5076 | 0.5268 | 0.5222 | +0.0192 [-0.0047, +0.0436] | -0.0023 [-0.0166, +0.0131] | -0.0046 [-0.0333, +0.0245] |
| ret_sign_h48 | tree | early | 0.5269 | 0.5240 | 0.5170 | 0.5358 | -0.0071 [-0.0284, +0.0139] | -0.0029 [-0.0149, +0.0093] | +0.0188 [-0.0091, +0.0504] |
| ret_sign_h48 | tree | late | 0.5091 | 0.5149 | 0.5255 | 0.5277 | +0.0106 [-0.0150, +0.0361] | +0.0058 [-0.0123, +0.0230] | +0.0022 [-0.0324, +0.0362] |

Verdict (pre-registered, judged labels): multi_horizon_vote INCONCLUSIVE, triple_barrier_atr INCONCLUSIVE, future_sharpe_nomask INCONCLUSIVE

## Post-run note (2026-11-27, after reading the result; not a rule change)
The pre-registered liveness tolerance (|null AUC - 0.5| <= 0.01) was mis-specified: one day-permutation draw is itself
a chance draw with bootstrap SE ~0.01-0.03 here, so 0.01 is tighter than its own noise. The null's AUCs are
0.484-0.524 and every 95% CI contains 0.5, which passes the 057 card's own null rule (|v - 0.5| < 3.29 SE). The
verdict stays INCONCLUSIVE as registered, and the gate stays closed under either reading: no W256 - W64 difference
has a CI lower bound > 0 in any era for any label or model, and the early-era point estimates for the three judged
labels are <= +0.0005 (STAYS_GATED by the rule if the instrument were judged by the card's rule).
