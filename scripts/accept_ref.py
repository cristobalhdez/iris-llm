#!/usr/bin/env python3
"""Reference for greedy draft collection (argmax + softmax p pmin) and target greedy acceptance (variable m)."""
import math
def row(tok, n=16, hi=5.0):
    r=[0.0]*n; r[tok]=hi; return r
def collect(draft_rows, nmax, pmin):
    ids=[]
    for r in draft_rows[:nmax]:
        mx=max(r); s=sum(math.exp(x-mx) for x in r); p=1.0/s
        if p < pmin: break
        ids.append(r.index(mx))
    return ids
def accept(target_rows, drafts):
    m=len(drafts); acc=[]
    for i in range(m):
        pred=target_rows[i].index(max(target_rows[i]))
        if pred==drafts[i]: acc.append(drafts[i])
        else: return acc,pred
    return acc, target_rows[m].index(max(target_rows[m]))
def check(name, got, exp):
    ok=got==exp; print(name,"PASS" if ok else f"FAIL got={got} exp={exp}"); return ok
ok=True
# draft collection: single peaked row p=exp(4)/(exp(4)+15) ~0.800? compute; use pmin synthetic based on row shapes
rows=[[0.0,0.0] for _ in range(4)]  # logits both0 -> p=0.5
ok &= check("pmin0 collects4", collect(rows,4,0.0), [0,0,0,0])
ok &= check("pmin0.6 stops0", collect(rows,4,0.6), [])
ok &= check("nmax2 cutoff", collect(rows,2,0.0), [0,0])
rows2=[row(0, n=2, hi=2.0), row(0, n=2, hi=0.0), row(0,n=2,hi=2.0)]  # p .88, .5, .88
ok &= check("early stop prefix m=1 pmin.8", collect(rows2,3,0.8), [0])
ok &= check("all accept bonus row2", accept([row(5),row(5),row(7)],[5,5]), ([5,5],7))
ok &= check("reject0", accept([row(5),row(5)],[4]), ([],5))
ok &= check("reject last m-1", accept([row(5),row(6),row(7)],[5,9]), ([5],6))
ok &= check("m=0 accept", accept([row(8)],[]), ([],8))
print("ACCEPT_REF", "PASS" if ok else "FAIL")
