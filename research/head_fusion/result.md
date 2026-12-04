# 074 head fusion: return AUC on the card test rows (fit on each fold's validation tail)

## mt2drs

| scorer | early AUC | late AUC | minus a (early) | minus a (late) | top decile bp early / late |
|---|---|---|---|---|---|
| a linear on head probs (comparator) | +0.5105 [+0.4774, +0.5453] | +0.5139 [+0.4901, +0.5362] |  |  | +37.8 / +0.7 |
| b linear on summaries | +0.5077 [+0.4872, +0.5283] | +0.5121 [+0.4974, +0.5276] | -0.0027 [-0.0225, +0.0171] | -0.0018 [-0.0213, +0.0181] | +31.5 / +8.6 |
| c tree on summaries | +0.5116 [+0.4849, +0.5381] | +0.5119 [+0.4948, +0.5303] | +0.0011 [-0.0150, +0.0178] | -0.0020 [-0.0194, +0.0164] | +37.5 / +5.3 |
| d attention over heads | +0.5169 [+0.4946, +0.5403] | +0.5128 [+0.4922, +0.5345] | +0.0065 [-0.0201, +0.0323] | -0.0011 [-0.0214, +0.0194] | +28.0 / +7.9 |
| e attention across pairs | +0.5125 [+0.4816, +0.5440] | +0.5158 [+0.4844, +0.5452] | +0.0020 [-0.0228, +0.0273] | +0.0019 [-0.0254, +0.0272] | +49.9 / +12.0 |
| f linear on 32 inputs (ref) | +0.5127 [+0.4849, +0.5404] | +0.5025 [+0.4817, +0.5244] |  |  | +31.0 / +1.9 |
| trained signal head (card model) | +0.5220 [+0.4968, +0.5465] | +0.5195 [+0.4991, +0.5393] | +0.0115 [-0.0120, +0.0347] | +0.0056 [-0.0068, +0.0186] | +34.3 / +15.1 |

Verdict: b NOT_THERE, c NOT_THERE, d NOT_THERE, e NOT_THERE
Arm d mean attention weight per head: trading 0.140, vx8 0.126, vx16 0.158, vx48 0.142, vx96 0.159, vx192 0.146, signal 0.130

## mt2d

| scorer | early AUC | late AUC | minus a (early) | minus a (late) | top decile bp early / late |
|---|---|---|---|---|---|
| a linear on head probs (comparator) | +0.5018 [+0.4665, +0.5371] | +0.5077 [+0.4824, +0.5317] |  |  | +53.2 / -9.8 |
| b linear on summaries | +0.5060 [+0.4857, +0.5268] | +0.5139 [+0.4995, +0.5291] | +0.0043 [-0.0189, +0.0276] | +0.0062 [-0.0165, +0.0307] | +27.9 / +6.9 |
| c tree on summaries | +0.5112 [+0.4853, +0.5380] | +0.5100 [+0.4936, +0.5276] | +0.0094 [-0.0114, +0.0312] | +0.0023 [-0.0200, +0.0250] | +35.5 / +5.0 |
| d attention over heads | +0.5163 [+0.4930, +0.5404] | +0.5056 [+0.4870, +0.5246] | +0.0146 [-0.0168, +0.0468] | -0.0022 [-0.0264, +0.0203] | +37.6 / +3.1 |
| e attention across pairs | +0.5119 [+0.4797, +0.5454] | +0.5197 [+0.4916, +0.5467] | +0.0101 [-0.0159, +0.0367] | +0.0120 [-0.0170, +0.0413] | +43.2 / +14.1 |
| f linear on 32 inputs (ref) | +0.5127 [+0.4849, +0.5404] | +0.5025 [+0.4817, +0.5244] |  |  | +31.0 / +1.9 |
| trained signal head (card model) | +0.5146 [+0.5000, +0.5294] | +0.5224 [+0.5094, +0.5345] | +0.0128 [-0.0154, +0.0412] | +0.0147 [-0.0085, +0.0377] | +31.1 / +30.1 |

Verdict: b NOT_THERE, c NOT_THERE, d NOT_THERE, e NOT_THERE
Arm d mean attention weight per head: trading 0.141, vx8 0.132, vx16 0.146, vx48 0.139, vx96 0.153, vx192 0.152, signal 0.137

Pre-registered verdict (mt2drs): b NOT_THERE, c NOT_THERE, d NOT_THERE, e NOT_THERE
Step 2 eligible: none
