"""055 diagnostic (descriptive, not in the pre-registration): the 4 era-cells whose null failed, over 20 permutation seeds."""
import json, numpy as np, pandas as pd
from research.zlema_oracle import predict as P
fails = [("nnp","zl24_h16","early"),("nnp","zl48_h48","late"),("nnp","raw_h16","early"),("wfree","zl24_h16","early")]
pairs = sorted({p.stem.split("__")[0] for b in ("NNP_ZL","NNNC_W_FREE_ZL") for p in P.SINK.glob(f"{b}_raw_h16_f*/*.feather")})
pf = {p: P.pair_frame(p) for p in pairs}
out = {}
for book, tag, era in fails:
    d = P.frame(book, tag, pf); w = P.windows(book)
    bas = []
    for s in range(1, 21):
        P.SEED = s
        pr = P.walk_forward(d, w, null=True)
        m = (d.era == era) & pr.notna()
        bas.append(P.ba(d.bit[m].astype(bool).to_numpy(), pr[m].astype(bool).to_numpy()))
    P.SEED = 1
    bas = np.array(bas)
    out[f"{book}:{tag}:{era}"] = {"seed1": round(bas[0],4), "mean20": round(bas.mean(),4), "sd20": round(bas.std(ddof=1),4),
                                  "min": round(bas.min(),4), "max": round(bas.max(),4), "share_outside_0.49_0.51": float(((bas<.49)|(bas>.51)).mean())}
    print(out[f"{book}:{tag}:{era}"], flush=True)
json.dump(out, open("research/zlema_oracle/results/null_seeds_diagnostic.json","w"), indent=1)
