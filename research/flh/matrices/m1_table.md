# 058 matrix m1: 103 / 103 cells carded

## future_sharpe_nomask × aro24

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 16 | LSTM_RAW/l | 1 | 0.640/0.597 (0.627/0.595) | 0.529/0.506 | 0.007/-0.001 | 0.001/0.000 | 38/38 | MODEL_FAIL |
| 16 | LSTM_RAW/m | 1 | 0.638/0.600 (0.627/0.595) | 0.528/0.503 | 0.007/-0.004 | 0.001/-0.002 | 42/39 | MODEL_FAIL |
| 16 | MLP/m | 1 | 0.636/0.599 (0.627/0.595) | 0.525/0.503 | 0.004/-0.003 | -0.002/-0.002 | 35/38 | MODEL_FAIL |
| 16 | TCN_FAM/m | 1 | 0.629/0.594 (0.627/0.595) | 0.524/0.503 | 0.003/-0.004 | -0.003/-0.003 | 33/33 | MODEL_FAIL |
| 16 | Transformer/m | 1 | 0.635/0.601 (0.627/0.595) | 0.528/0.506 | 0.006/-0.001 | -0.000/0.000 | 33/46 | MODEL_FAIL |
| 16 | XLSTM/m | 1 | 0.633/0.598 (0.627/0.595) | 0.525/0.506 | 0.003/-0.001 | -0.003/0.000 | 37/39 | MODEL_FAIL |

- beats the same-window tree on return AUC in both eras: 1 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W16: l ret 0.529/0.506, m ret 0.528/0.503

## future_sharpe_nomask × raw8

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 16 | LSTM_RAW/l | 1 | 0.641/0.605 (0.629/0.596) | 0.533/0.509 | 0.014/0.003 | 0.004/0.003 | 45/40 | MODEL_FAIL |
| 16 | LSTM_RAW/m | 1 | 0.642/0.607 (0.629/0.596) | 0.531/0.510 | 0.012/0.004 | 0.002/0.004 | 39/32 | MODEL_FAIL |
| 16 | MLP/m | 1 | 0.636/0.601 (0.629/0.596) | 0.532/0.507 | 0.013/0.002 | 0.002/0.002 | 38/36 | MODEL_FAIL |
| 16 | TCN_FAM/m | 1 | 0.633/0.596 (0.629/0.596) | 0.529/0.504 | 0.010/-0.002 | -0.000/-0.002 | 30/37 | MODEL_FAIL |
| 16 | Transformer/m | 1 | 0.637/0.601 (0.629/0.596) | 0.531/0.508 | 0.012/0.002 | 0.002/0.002 | 33/44 | MODEL_FAIL |
| 16 | XLSTM/m | 1 | 0.635/0.602 (0.629/0.596) | 0.530/0.509 | 0.011/0.003 | 0.001/0.003 | 36/34 | MODEL_FAIL |
| 64 | LSTM_RAW/l | 1 | 0.649/0.607 (0.638/0.597) | 0.529/0.506 | 0.013/0.004 | 0.005/0.003 | 39/36 | MODEL_FAIL |
| 64 | LSTM_RAW/m | 1 | 0.650/0.605 (0.638/0.597) | 0.530/0.505 | 0.015/0.003 | 0.007/0.002 | 34/47 | MODEL_FAIL |
| 64 | MLP/m | 1 | 0.639/0.600 (0.638/0.597) | 0.530/0.503 | 0.014/0.001 | 0.006/0.000 | 42/38 | MODEL_FAIL |
| 64 | TCN_FAM/m | 1 | 0.636/0.596 (0.638/0.597) | 0.524/0.503 | 0.009/0.001 | 0.001/0.000 | 39/37 | MODEL_FAIL |
| 64 | Transformer/m | 1 | 0.641/0.599 (0.638/0.597) | 0.528/0.505 | 0.012/0.003 | 0.004/0.002 | 36/39 | MODEL_FAIL |
| 64 | XLSTM/m | 1 | 0.645/0.606 (0.638/0.597) | 0.530/0.506 | 0.014/0.004 | 0.006/0.003 | 40/44 | MODEL_FAIL |

- beats the same-window tree on return AUC in both eras: 11 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W16: l ret 0.533/0.509, m ret 0.531/0.510
- size ladder LSTM_RAW W64: l ret 0.529/0.506, m ret 0.530/0.505
- window ladder LSTM_RAW/l: W16 ret 0.533/0.509, W64 ret 0.529/0.506
- window ladder LSTM_RAW/m: W16 ret 0.531/0.510, W64 ret 0.530/0.505
- window ladder MLP/m: W16 ret 0.532/0.507, W64 ret 0.530/0.503
- window ladder TCN_FAM/m: W16 ret 0.529/0.504, W64 ret 0.524/0.503
- window ladder Transformer/m: W16 ret 0.531/0.508, W64 ret 0.528/0.505
- window ladder XLSTM/m: W16 ret 0.530/0.509, W64 ret 0.530/0.506

## future_sharpe_nomask × raw8_xa

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 64 | LSTM_RAW/l | 1 | 0.638/0.613 (0.624/0.592) | 0.526/0.516 | -0.005/0.002 | 0.006/0.013 | 25/47 | MODEL_FAIL |
| 64 | LSTM_RAW/m | 1 | 0.641/0.612 (0.624/0.592) | 0.526/0.519 | -0.006/0.005 | 0.005/0.016 | 35/43 | MODEL_FAIL |
| 64 | MLP/m | 1 | 0.608/0.596 (0.624/0.592) | 0.525/0.511 | -0.006/-0.003 | 0.005/0.008 | 32/36 | MODEL_FAIL |
| 64 | TCN_FAM/m | 1 | 0.632/0.597 (0.624/0.592) | 0.523/0.503 | -0.009/-0.011 | 0.002/0.000 | 53/47 | MODEL_FAIL |
| 64 | Transformer/m | 1 | 0.640/0.591 (0.624/0.592) | 0.528/0.503 | -0.003/-0.011 | 0.008/0.000 | 50/33 | MODEL_FAIL |
| 64 | XLSTM/m | 1 | 0.632/0.605 (0.624/0.592) | 0.526/0.510 | -0.006/-0.004 | 0.005/0.007 | 32/28 | MODEL_FAIL |

- beats the same-window tree on return AUC in both eras: 6 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W64: l ret 0.526/0.516, m ret 0.526/0.519

## multi_horizon_vote × aro24

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 16 | LSTM_RAW/l | 1 | 0.609/0.581 (0.598/0.571) | 0.512/0.501 | 0.001/0.000 | -0.005/0.004 | 2/-3 | MODEL_FAIL |
| 16 | LSTM_RAW/m | 1 | 0.611/0.581 (0.598/0.571) | 0.512/0.503 | 0.001/0.003 | -0.005/0.006 | 2/6 | MODEL_FAIL |
| 16 | MLP/m | 1 | 0.607/0.577 (0.598/0.571) | 0.511/0.498 | -0.000/-0.002 | -0.006/0.001 | 0/4 | MODEL_FAIL |
| 16 | TCN_FAM/m | 1 | 0.598/0.570 (0.598/0.571) | 0.511/0.499 | -0.000/-0.001 | -0.006/0.002 | 2/-5 | MODEL_FAIL |
| 16 | Transformer/m | 1 | 0.611/0.578 (0.598/0.571) | 0.517/0.499 | 0.006/-0.001 | 0.000/0.002 | -6/6 | MODEL_FAIL |
| 16 | XLSTM/m | 1 | 0.605/0.580 (0.598/0.571) | 0.515/0.502 | 0.005/0.002 | -0.001/0.005 | 7/12 | MODEL_FAIL |

- beats the same-window tree on return AUC in both eras: 1 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W16: l ret 0.512/0.501, m ret 0.512/0.503

## multi_horizon_vote × raw8

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 16 | LSTM_RAW/l | 1 | 0.612/0.579 (0.596/0.563) | 0.522/0.506 | 0.012/0.003 | 0.002/0.006 | 12/17 | MODEL_FAIL |
| 16 | LSTM_RAW/m | 1 | 0.616/0.580 (0.596/0.563) | 0.522/0.505 | 0.013/0.003 | 0.003/0.006 | 14/15 | MODEL_FAIL |
| 16 | MLP/m | 1 | 0.607/0.576 (0.596/0.563) | 0.520/0.503 | 0.011/0.001 | 0.000/0.004 | 5/13 | MODEL_FAIL |
| 16 | TCN_FAM/m | 1 | 0.603/0.567 (0.596/0.563) | 0.519/0.501 | 0.010/-0.001 | -0.001/0.002 | 1/15 | MODEL_FAIL |
| 16 | Transformer/m | 1 | 0.611/0.571 (0.596/0.563) | 0.523/0.504 | 0.014/0.002 | 0.003/0.005 | 7/8 | MODEL_FAIL |
| 16 | XLSTM/m | 1 | 0.604/0.578 (0.596/0.563) | 0.522/0.506 | 0.013/0.004 | 0.003/0.007 | 17/14 | MODEL_FAIL |
| 64 | LSTM_RAW/l | 1 | 0.619/0.582 (0.609/0.567) | 0.514/0.499 | 0.009/0.004 | 0.001/0.010 | 11/5 | MODEL_FAIL |
| 64 | LSTM_RAW/m | 1 | 0.627/0.581 (0.609/0.567) | 0.523/0.501 | 0.018/0.006 | 0.009/0.012 | 20/13 | MODEL_FAIL |
| 64 | MLP/m | 1 | 0.592/0.573 (0.609/0.567) | 0.510/0.495 | 0.005/-0.000 | -0.004/0.006 | 3/4 | MODEL_FAIL |
| 64 | TCN_FAM/m | 1 | 0.606/0.564 (0.609/0.567) | 0.512/0.492 | 0.006/-0.003 | -0.002/0.002 | -6/-5 | MODEL_FAIL |
| 64 | Transformer/m | 1 | 0.618/0.572 (0.609/0.567) | 0.516/0.499 | 0.011/0.004 | 0.003/0.010 | -1/-12 | MODEL_FAIL |
| 64 | XLSTM/m | 1 | 0.623/0.584 (0.609/0.567) | 0.521/0.506 | 0.016/0.011 | 0.007/0.016+ | 14/25 | MODEL_FAIL |

- beats the same-window tree on return AUC in both eras: 9 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W16: l ret 0.522/0.506, m ret 0.522/0.505
- size ladder LSTM_RAW W64: l ret 0.514/0.499, m ret 0.523/0.501
- window ladder LSTM_RAW/l: W16 ret 0.522/0.506, W64 ret 0.514/0.499
- window ladder LSTM_RAW/m: W16 ret 0.522/0.505, W64 ret 0.523/0.501
- window ladder MLP/m: W16 ret 0.520/0.503, W64 ret 0.510/0.495
- window ladder TCN_FAM/m: W16 ret 0.519/0.501, W64 ret 0.512/0.492
- window ladder Transformer/m: W16 ret 0.523/0.504, W64 ret 0.516/0.499
- window ladder XLSTM/m: W16 ret 0.522/0.506, W64 ret 0.521/0.506

## multi_horizon_vote × raw8_xa

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 64 | LSTM_RAW/l | 1 | 0.603/0.589 (0.595/0.573) | 0.516/0.509 | -0.009/-0.001 | 0.005/0.008 | 5/26 | MODEL_FAIL |
| 64 | LSTM_RAW/m | 1 | 0.594/0.590 (0.595/0.573) | 0.511/0.506 | -0.014/-0.003 | -0.001/0.006 | 14/31 | MODEL_FAIL |
| 64 | MLP/m | 1 | 0.572/0.575 (0.595/0.573) | 0.507/0.506 | -0.018/-0.003 | -0.004/0.006 | -2/20 | MODEL_FAIL |
| 64 | TCN_FAM/m | 1 | 0.580/0.558 (0.595/0.573) | 0.516/0.490 | -0.009/-0.019 | 0.004/-0.010 | 19/-15 | MODEL_FAIL |
| 64 | Transformer/m | 1 | 0.615/0.573 (0.595/0.573) | 0.516/0.498 | -0.009/-0.011 | 0.004/-0.002 | 30/4 | MODEL_FAIL |
| 64 | XLSTM/m | 1 | 0.600/0.586 (0.595/0.573) | 0.512/0.506 | -0.014/-0.003 | -0.000/0.006 | 22/16 | MODEL_FAIL |

- beats the same-window tree on return AUC in both eras: 1 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W64: l ret 0.516/0.509, m ret 0.511/0.506

## ret_sign_h48 × aro24

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 16 | LSTM_RAW/l | 1 | 0.519/0.516 (0.525/0.511) | 0.518/0.515 | 0.008/-0.003 | -0.001/0.005 | 29/4 | MODEL_FAIL |
| 16 | LSTM_RAW/m | 1 | 0.530/0.523 (0.525/0.511) | 0.529/0.522 | 0.019+/0.004 | 0.010/0.011 | 33/-2 | MODEL_FAIL |
| 16 | MLP/m | 1 | 0.531/0.515 (0.525/0.511) | 0.535/0.514 | 0.026/-0.004 | 0.016/0.003 | 28/16 | MODEL_FAIL |
| 16 | TCN_FAM/m | 1 | 0.505/0.514 (0.525/0.511) | 0.499/0.513 | -0.011/-0.005 | -0.020/0.003 | 25/-0 | MODEL_FAIL |
| 16 | Transformer/m | 1 | 0.517/0.519 (0.525/0.511) | 0.511/0.518 | 0.002/0.000 | -0.008/0.008 | 43/7 | MODEL_FAIL |
| 16 | XLSTM/m | 1 | 0.518/0.522 (0.525/0.511) | 0.514/0.522 | 0.004/0.004 | -0.005/0.011 | 16/7 | MODEL_FAIL |

- **unlearnable on these inputs**: no model or tree has own-label skill above chance in both eras
- beats the same-window tree on return AUC in both eras: 2 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W16: l ret 0.518/0.515, m ret 0.529/0.522

## ret_sign_h48 × raw8

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 16 | LSTM_RAW/l | 1 | 0.525/0.514 (0.522/0.514) | 0.522/0.514 | 0.008/0.005 | -0.003/0.000 | 35/10 | MODEL_FAIL |
| 16 | LSTM_RAW/m | 1 | 0.529/0.513 (0.522/0.514) | 0.525/0.512 | 0.012/0.003 | 0.001/-0.001 | 34/15 | MODEL_FAIL |
| 16 | MLP/m | 1 | 0.522/0.513 (0.522/0.514) | 0.523/0.513 | 0.009/0.004 | -0.002/-0.001 | 32/18 | MODEL_FAIL |
| 16 | TCN_FAM/m | 1 | 0.527/0.509 (0.522/0.514) | 0.525/0.509 | 0.011/0.000 | 0.000/-0.004 | 33/19 | MODEL_FAIL |
| 16 | Transformer/m | 1 | 0.526/0.518 (0.522/0.514) | 0.523/0.517 | 0.009/0.008 | -0.002/0.004 | 35/-3 | MODEL_FAIL |
| 16 | XLSTM/m | 1 | 0.524/0.514 (0.522/0.514) | 0.521/0.514 | 0.007/0.005 | -0.004/0.000 | 34/14 | MODEL_FAIL |
| 64 | LSTM_RAW/l | 1 | 0.517/0.516 (0.519/0.510) | 0.511/0.515 | -0.003/0.005 | -0.006/0.006 | 53/10 | MODEL_FAIL |
| 64 | LSTM_RAW/m | 1 | 0.531/0.518 (0.519/0.510) | 0.531/0.517 | 0.017/0.007 | 0.014/0.008 | 34/12 | MODEL_FAIL |
| 64 | MLP/m | 1 | 0.524/0.510 (0.519/0.510) | 0.529/0.510 | 0.015/-0.001 | 0.012/0.001 | 16/25 | MODEL_FAIL |
| 64 | TCN_FAM/m | 1 | 0.519/0.503 (0.519/0.510) | 0.519/0.502 | 0.005/-0.008 | 0.002/-0.007 | 16/12 | MODEL_FAIL |
| 64 | TRANSFORMER_FAM/v2 | 1 | 0.512/0.517 (0.519/0.510) | 0.507/0.517 | -0.008/0.007 | -0.010/0.008 | 33/17 | MODEL_FAIL |
| 64 | Transformer/m | 1 | 0.518/0.515 (0.519/0.510) | 0.522/0.514 | 0.008/0.004 | 0.005/0.005 | 31/29 | MODEL_FAIL |
| 64 | XLSTM/m | 1 | 0.531/0.512 (0.519/0.510) | 0.530/0.512 | 0.016/0.001 | 0.013/0.002 | 39/28 | MODEL_FAIL |
| 256 | LSTM_RAW/l | 1 | 0.520/0.525 (0.511/0.521) | 0.516/0.524 | 0.004/0.005 | 0.004/0.003 | 43/20 | MODEL_FAIL |
| 256 | LSTM_RAW/m | 1 | 0.522/0.520 (0.511/0.521) | 0.517/0.519 | 0.006/0.000 | 0.006/-0.002 | 29/13 | MODEL_FAIL |
| 256 | MLP/m | 1 | 0.497/0.510 (0.511/0.521) | 0.494/0.510 | -0.018/-0.009 | -0.017/-0.011 | 16/28 | MODEL_FAIL |
| 256 | TCN_FAM/m | 1 | 0.506/0.528 (0.511/0.521) | 0.504/0.527 | -0.008/0.008 | -0.007/0.006 | 3/25 | MODEL_FAIL |
| 256 | TRANSFORMER_FAM/v2 | 1 | 0.503/0.523 (0.511/0.521) | 0.508/0.522 | -0.004/0.004 | -0.003/0.001 | 6/12 | MODEL_FAIL |
| 256 | Transformer/m | 1 | 0.501/0.506 (0.511/0.521) | 0.503/0.507 | -0.008/-0.012 | -0.008/-0.014 | -21/26 | MODEL_FAIL |

- **unlearnable on these inputs**: no model or tree has own-label skill above chance in both eras
- beats the same-window tree on return AUC in both eras: 5 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W16: l ret 0.522/0.514, m ret 0.525/0.512
- size ladder LSTM_RAW W64: l ret 0.511/0.515, m ret 0.531/0.517
- size ladder LSTM_RAW W256: l ret 0.516/0.524, m ret 0.517/0.519
- window ladder LSTM_RAW/l: W16 ret 0.522/0.514, W64 ret 0.511/0.515, W256 ret 0.516/0.524
- window ladder LSTM_RAW/m: W16 ret 0.525/0.512, W64 ret 0.531/0.517, W256 ret 0.517/0.519
- window ladder MLP/m: W16 ret 0.523/0.513, W64 ret 0.529/0.510, W256 ret 0.494/0.510
- window ladder TCN_FAM/m: W16 ret 0.525/0.509, W64 ret 0.519/0.502, W256 ret 0.504/0.527
- window ladder TRANSFORMER_FAM/v2: W64 ret 0.507/0.517, W256 ret 0.508/0.522
- window ladder Transformer/m: W16 ret 0.523/0.517, W64 ret 0.522/0.514, W256 ret 0.503/0.507
- window ladder XLSTM/m: W16 ret 0.521/0.514, W64 ret 0.530/0.512

## ret_sign_h48 × raw8_xa

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 64 | LSTM_RAW/l | 1 | 0.535/0.533 (0.532/0.522) | 0.536/0.533 | 0.011/0.013 | 0.005/0.011 | 27/33 | MODEL_FAIL |
| 64 | LSTM_RAW/m | 1 | 0.540/0.536 (0.532/0.522) | 0.542/0.536 | 0.016/0.016 | 0.011/0.014 | 46/26 | MODEL_FAIL |
| 64 | MLP/m | 1 | 0.501/0.527 (0.532/0.522) | 0.502/0.526 | -0.024/0.006 | -0.029/0.004 | 9/31 | MODEL_FAIL |
| 64 | TCN_FAM/m | 1 | 0.503/0.500 (0.532/0.522) | 0.500/0.501 | -0.025/-0.019 | -0.031/-0.021 | -0/-31 | MODEL_FAIL |
| 64 | Transformer/m | 1 | 0.506/0.512 (0.532/0.522) | 0.505/0.512 | -0.020/-0.009 | -0.026/-0.010 | 11/-21 | MODEL_FAIL |
| 64 | XLSTM/m | 1 | 0.536/0.529 (0.532/0.522) | 0.536/0.529 | 0.011/0.009 | 0.005/0.007 | 29/28 | MODEL_FAIL |

- **unlearnable on these inputs**: no model or tree has own-label skill above chance in both eras
- beats the same-window tree on return AUC in both eras: 3 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W64: l ret 0.536/0.533, m ret 0.542/0.536

## triple_barrier_atr × aro24

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 16 | LSTM_RAW/l | 1 | 0.549/0.554 (0.551/0.551) | 0.479/0.504 | -0.021/0.000 | -0.025-/-0.002 | -1/-19 | MODEL_FAIL |
| 16 | LSTM_RAW/m | 1 | 0.550/0.555 (0.551/0.551) | 0.485/0.502 | -0.016/-0.001 | -0.019/-0.004 | -8/-15 | MODEL_FAIL |
| 16 | MLP/m | 1 | 0.539/0.550 (0.551/0.551) | 0.479/0.504 | -0.022-/0.000 | -0.025-/-0.002 | 13/-15 | MODEL_FAIL |
| 16 | TCN_FAM/m | 1 | 0.529/0.530 (0.551/0.551) | 0.481/0.494 | -0.020/-0.009 | -0.023-/-0.012 | -13/-31 | MODEL_FAIL |
| 16 | Transformer/m | 1 | 0.547/0.546 (0.551/0.551) | 0.485/0.500 | -0.016/-0.003 | -0.019/-0.006 | -6/-25 | MODEL_FAIL |
| 16 | XLSTM/m | 1 | 0.547/0.546 (0.551/0.551) | 0.486/0.503 | -0.015/-0.000 | -0.018-/-0.003 | 2/-20 | MODEL_FAIL |

- beats the same-window tree on return AUC in both eras: 0 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W16: l ret 0.479/0.504, m ret 0.485/0.502

## triple_barrier_atr × raw8

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 16 | LSTM_RAW/l | 1 | 0.557/0.562 (0.552/0.547) | 0.482/0.504 | -0.015/0.005 | -0.012/0.002 | 1/-2 | MODEL_FAIL |
| 16 | LSTM_RAW/m | 1 | 0.556/0.563 (0.552/0.547) | 0.480/0.505 | -0.017/0.006 | -0.014/0.003 | -4/-3 | MODEL_FAIL |
| 16 | MLP/m | 1 | 0.550/0.555 (0.552/0.547) | 0.479/0.501 | -0.019/0.003 | -0.016-/-0.001 | 2/-2 | MODEL_FAIL |
| 16 | TCN_FAM/m | 1 | 0.541/0.544 (0.552/0.547) | 0.472/0.497 | -0.025/-0.002 | -0.022-/-0.005 | 16/-3 | MODEL_FAIL |
| 16 | Transformer/m | 1 | 0.549/0.556 (0.552/0.547) | 0.480/0.501 | -0.017/0.002 | -0.014/-0.001 | -2/-5 | MODEL_FAIL |
| 16 | XLSTM/m | 1 | 0.554/0.557 (0.552/0.547) | 0.485/0.504 | -0.013/0.005 | -0.010/0.002 | 5/-5 | MODEL_FAIL |
| 64 | LSTM_RAW/l | 1 | 0.555/0.560 (0.540/0.546) | 0.477/0.504 | -0.016/0.010 | -0.013/0.001 | -5/-6 | MODEL_FAIL |
| 64 | LSTM_RAW/m | 1 | 0.555/0.562 (0.540/0.546) | 0.478/0.504 | -0.015/0.010 | -0.012/0.001 | -8/-5 | MODEL_FAIL |
| 64 | MLP/m | 1 | 0.536/0.546 (0.540/0.546) | 0.475/0.496 | -0.018/0.002 | -0.015/-0.007 | -1/-16 | MODEL_FAIL |
| 64 | TCN_FAM/m | 1 | 0.518/0.531 (0.540/0.546) | 0.472/0.488 | -0.020/-0.006 | -0.017/-0.015 | 9/-28 | MODEL_FAIL |
| 64 | Transformer/m | 1 | 0.530/0.553 (0.540/0.546) | 0.466/0.498 | -0.027/0.004 | -0.024-/-0.005 | -13/-9 | MODEL_FAIL |
| 64 | XLSTM/m | 1 | 0.547/0.554 (0.540/0.546) | 0.480/0.503 | -0.013/0.009 | -0.010/0.000 | -6/-6 | MODEL_FAIL |

- beats the same-window tree on return AUC in both eras: 0 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W16: l ret 0.482/0.504, m ret 0.480/0.505
- size ladder LSTM_RAW W64: l ret 0.477/0.504, m ret 0.478/0.504
- window ladder LSTM_RAW/l: W16 ret 0.482/0.504, W64 ret 0.477/0.504
- window ladder LSTM_RAW/m: W16 ret 0.480/0.505, W64 ret 0.478/0.504
- window ladder MLP/m: W16 ret 0.479/0.501, W64 ret 0.475/0.496
- window ladder TCN_FAM/m: W16 ret 0.472/0.497, W64 ret 0.472/0.488
- window ladder Transformer/m: W16 ret 0.480/0.501, W64 ret 0.466/0.498
- window ladder XLSTM/m: W16 ret 0.485/0.504, W64 ret 0.480/0.503

## triple_barrier_atr × raw8_xa

| W | arch/size | seed | own AUC e/l (tree) | ret AUC e/l | −lin e/l | −tree e/l | top10 bp e/l | verdict |
|---|---|---|---|---|---|---|---|---|
| 64 | LSTM_RAW/l | 1 | 0.549/0.560 (0.531/0.551) | 0.488/0.514 | -0.022/0.008 | -0.016/0.002 | -2/11 | MODEL_FAIL |
| 64 | LSTM_RAW/m | 1 | 0.552/0.557 (0.531/0.551) | 0.491/0.509 | -0.019/0.003 | -0.013/-0.003 | 12/-0 | MODEL_FAIL |
| 64 | MLP/m | 1 | 0.515/0.540 (0.531/0.551) | 0.475/0.502 | -0.035/-0.005 | -0.029/-0.011 | -24/-30 | MODEL_FAIL |
| 64 | TCN_FAM/m | 1 | 0.510/0.517 (0.531/0.551) | 0.484/0.491 | -0.026/-0.016 | -0.020/-0.022 | -12/-32 | MODEL_FAIL |
| 64 | Transformer/m | 1 | 0.525/0.525 (0.531/0.551) | 0.504/0.485 | -0.006/-0.022 | 0.000/-0.028 | 10/-50 | MODEL_FAIL |
| 64 | XLSTM/m | 1 | 0.542/0.550 (0.531/0.551) | 0.491/0.509 | -0.018/0.003 | -0.013/-0.003 | 6/-3 | MODEL_FAIL |

- beats the same-window tree on return AUC in both eras: 0 cell(s) by point estimate, 0 with CI > 0 (-)
- size ladder LSTM_RAW W64: l ret 0.488/0.514, m ret 0.491/0.509

