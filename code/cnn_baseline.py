#!/usr/bin/env python3
"""1D-CNN baseline over the packet-size sequence (requires torch).

Input per flow: first N datagrams per direction -> two channels (up sizes, dn
sizes), each zero-padded to length N. Model: 2x (Conv1d + ReLU + MaxPool) ->
Flatten -> FC(64) -> FC(4). 5-fold CV macro-F1 + cross-condition.
"""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

DDIR = sys.argv[1]
N = 200
V2 = 1798521807

def build_seqs(flow_id, N):
    rows=[json.loads(l) for l in open(os.path.join(DDIR,"traces",flow_id+".jsonl"),encoding="utf-8") if l.strip()]
    up=[r["size"] for r in rows if r["dir"]=="up"][:N]
    dn=[r["size"] for r in rows if r["dir"]=="dn"][:N]
    a=np.zeros(N, dtype=np.float32); b=np.zeros(N, dtype=np.float32)
    a[:len(up)]=np.log1p(up); b[:len(dn)]=np.log1p(dn)  # log-scale sizes
    return np.stack([a,b], axis=0)  # (2, N)

class CNN(nn.Module):
    def __init__(self, n_cls=4):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv1d(2,32,5,padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32,64,5,padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Linear(64*(N//4),64), nn.ReLU(), nn.Linear(64,n_cls))
    def forward(self,x): return self.net(x)

def main():
    man=[json.loads(l) for l in open(os.path.join(DDIR,"manifest.jsonl"),encoding="utf-8") if l.strip()]
    ok=[m for m in man if m.get("ok")]
    classes=sorted({m["app"] for m in ok}); cls={c:i for i,c in enumerate(classes)}
    X=np.stack([build_seqs(m["flow_id"],N) for m in ok]).astype(np.float32)
    y=np.array([cls[m["app"]] for m in ok]); cond=np.array([m["condition"] for m in ok])
    print(f"flows={len(ok)} N={N} classes={classes}")

    def train_eval(tr, te):
        model=CNN(len(classes)); opt=torch.optim.Adam(model.parameters(),1e-3)
        lossf=nn.CrossEntropyLoss()
        ds=TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y[tr]))
        dl=DataLoader(ds,batch_size=32,shuffle=True)
        for ep in range(30):
            model.train()
            for xb,yb in dl:
                opt.zero_grad(); loss=lossf(model(xb),yb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pred=model(torch.from_numpy(X[te])).argmax(1).numpy()
        return f1_score(y[te],pred,average="macro")

    skf=StratifiedKFold(5,shuffle=True,random_state=0)
    scores=[train_eval(tr,te) for tr,te in skf.split(X,y)]
    print(f"1D-CNN 5-fold macro-F1: {np.mean(scores):.3f}+-{np.std(scores):.3f}")

    # cross-condition: train baseline -> test delay/limited
    tr=np.where(cond=="baseline")[0]
    for c in ["delay","limited"]:
        te=np.where(cond==c)[0]
        if len(te)==0: continue
        f=train_eval(tr,te)
        print(f"  baseline->{c}: {f:.3f}")

if __name__=="__main__":
    main()
