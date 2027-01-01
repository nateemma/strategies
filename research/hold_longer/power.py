"""130, amendment 1: shuffled later prices only. Which rule blocks a planted gain, and at which size is it found."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from collections import Counter
from research.hold_longer import hl
def job(a):
    arm,k,p=a; R={}
    for s in hl.SEEDS:
        t,r,rng=hl.book(s),hl.arrays(s)[arm][1].copy(),np.random.default_rng([k,7])
        for ix in t[t.may].groupby('fold').groups.values():
            r[ix]=r[np.asarray(ix)[rng.permutation(len(ix))]]; r[ix]-=r[ix].mean()
        R[s]=r+p*hl.flags(s,hl.grid())
    j=hl.judge(arm,R); return arm,p,j['rules'],[j['gain'][e] for e in hl.H]
if __name__=='__main__':
    jobs=[(a,k,p) for a in hl.ARMS for p in (.02,.03,.04,.05) for k in range(20)]
    with ProcessPoolExecutor(7) as ex: o=list(ex.map(job,jobs))
    for a in hl.ARMS:
        for p in (.02,.03,.04,.05):
            z=[x for x in o if x[0]==a and x[1]==p]
            print(a,p,'all',sum(all(x[2].values()) for x in z),{k:sum(x[2][k] for x in z) for k in z[0][2]},'mean gain e/l',np.mean([x[3] for x in z],axis=0).round(2))
