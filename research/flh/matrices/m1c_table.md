# 058 matrix m1c: 5 / 5 cells carded

## ret_sign_h48 × raw8_xa

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 64 | CARVE_FAM/loop4 | 1 | 0.519/0.494 (0.532/0.522) | 0.519/0.494 | -0.007/-0.026 | -0.012/-0.028 | 32/-28 | MODEL_FAIL |
| 64 | CARVE_FAM/loop4c | 1 | 0.511/0.509 (0.532/0.522) | 0.511/0.509 | -0.015/-0.012 | -0.020/-0.013 | 8/-14 | MODEL_FAIL |
| 64 | L0_FAM/l0s | 1 | 0.503/0.514 (0.532/0.522) | 0.503/0.514 | -0.023/-0.007 | -0.028/-0.008 | -0/-21 | MODEL_FAIL |
| 64 | L0_FAM/l0w | 1 | 0.493/0.497 (0.532/0.522) | 0.494/0.497 | -0.032/-0.024 | -0.037/-0.025 | -20/-18 | MODEL_FAIL |
| 64 | TRANSFORMER_FAM/v2 | 1 | 0.518/0.520 (0.532/0.522) | 0.520/0.519 | -0.006/-0.001 | -0.011/-0.003 | 4/-15 | MODEL_FAIL |

- **unlearnable on these inputs**: no model or tree has own-label skill above chance in both eras
- beats the same-window tree on return AUC in both eras: 0 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder CARVE_FAM W64: loop4 ret 0.519/0.494, loop4c ret 0.511/0.509
- size ladder L0_FAM W64: l0s ret 0.503/0.514, l0w ret 0.494/0.497

