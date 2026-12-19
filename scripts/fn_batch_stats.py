import sys, re, numpy as np, pandas as pd
sys.path.insert(0, "src")
from dl_final_project.data.dataset import UnlabeledSICAPv2Dataset
ds = UnlabeledSICAPv2Dataset("SICAPv2", "test")
names = ds.image_names
tr = pd.read_excel("SICAPv2/partition/Test/Train.xlsx")
print(tr.columns.tolist()); 
cls_cols = [c for c in ["NC","G3","G4","G5"] if c in tr.columns]
lab = dict(zip(tr.image_name, tr[cls_cols].values.argmax(1)))
y = np.array([lab.get(n, -1) for n in names])
slide = np.array([n.split("_Block")[0] for n in names])
xy = np.array([[int(re.search(r"xini_(\d+)", n)[1]), int(re.search(r"yini_(\d+)", n)[1])] for n in names])
print("pool", len(names), "labelled", (y>=0).sum(), "class counts", np.bincount(y[y>=0]))
rng = np.random.default_rng(0); B=96; same_c=[]; same_s=[]; adj=[]; same_c_lab=[]
for _ in range(2000):
    idx = rng.choice(len(names), B, replace=False)
    yy, ss, pp = y[idx], slide[idx], xy[idx]
    off = ~np.eye(B, dtype=bool)
    both = (yy[:,None]>=0)&(yy[None,:]>=0)&off
    same_c.append(((yy[:,None]==yy[None,:])&both).sum()/both.sum())
    same_s.append(((ss[:,None]==ss[None,:])&off).sum()/(B*(B-1)))
    d = np.abs(pp[:,None,:]-pp[None,:,:]).max(-1)
    adj.append(((ss[:,None]==ss[None,:])&(d<=1024)&off).sum()/B)  # overlapping neighbours per anchor
    # per anchor: does it have >=1 same-class negative
    same_c_lab.append((((yy[:,None]==yy[None,:])&both).sum(1)>0)[yy>=0].mean())
print(f"same-class fraction of labelled negatives: {np.mean(same_c):.3f}")
print(f"same-slide fraction of negatives: {np.mean(same_s):.4f}  (~{np.mean(same_s)*95:.2f} per anchor)")
print(f"overlapping-tile negatives per anchor: {np.mean(adj):.4f}")
print(f"anchors with >=1 same-class negative: {np.mean(same_c_lab):.3f}")
# chance baseline: sum p_k^2
p = np.bincount(y[y>=0])/ (y>=0).sum(); print("sum p^2", (p**2).sum())
# spatial: fraction of tiles whose 8-neighbours (same slide) share label
