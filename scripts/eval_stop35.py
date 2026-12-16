# Label-saving check across the LCBench 2k lightweight set (35 datasets), SLIME, 16 Dec. Prereg in the header.
# Same rules as eval_stop.py: observe epochs 1..20 of 50; keep the top 30% by LC-PFN predicted final (L) or by
# last observed value (B); kept train to 50, stopped cost 20. Metrics per dataset: regret_pp (best true final minus
# best kept true final), miss_top10 (share of the true top-10% configs that were stopped).
# Prereg (before running): on most datasets miss_top10_L <= miss_top10_B, and miss_top10_L <= 0.03 on at least
# half of them. Both are checked against the 3% large-loss bar from the lane.
# usage: eval_stop35.py <weights.pt> <data_2k_lw.json> <out.json>   (run with -I)
import sys, json, time, os
sys.path.insert(0, os.getcwd())  # lcpfn package lives in the repo root (python -I ignores PYTHONPATH)
import numpy as np
import torch
import lcpfn

weights, data_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed(0)
model = lcpfn.LCPFN(weights)
x_all = torch.arange(1, 51, dtype=torch.float32).unsqueeze(1)
k = 20
raw = json.load(open(data_path))
print("datasets", len(raw), flush=True)
first = next(iter(raw.values()))
cfg0 = next(iter(first.values()))
print("config keys", list(cfg0.keys())[:20], flush=True)
def curve_of(cfg):
    # LCBench 2k lightweight: per-epoch lists live under "log" (16 Dec: the top-level read failed with KeyError).
    for src in (cfg.get("log", {}), cfg):
        for name in ("Train/val_accuracy", "val_accuracy"):  # LCBench 2k lw logs use the "Train/" prefix (run 49856086280 keys)
            if isinstance(src, dict) and isinstance(src.get(name), list):
                return src[name]
    raise KeyError(f"no val_accuracy list; keys {list(cfg.keys())}, log keys {list(cfg.get('log', {}).keys())[:20]}")
print("log keys", list(cfg0.get("log", {}).keys())[:20], flush=True)
results = {}
for ds, cfgs in raw.items():
    t0 = time.time()
    curves = []
    for cid in sorted(cfgs, key=lambda s: int(s)):
        v = curve_of(cfgs[cid])
        if len(v) < 50:
            continue
        curves.append(v[:50])
    c = np.array(curves, dtype=float)
    if c.max() > 1.0:
        c = c / 100.0
    n = len(c)
    pred = []
    for y in c:
        yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        pred.append(float(model.predict_mean(x_train=x_all[:k], y_train=yt[:k], x_test=x_all[49:50]).reshape(-1)[0]))
    pred, true, last = np.array(pred), c[:, 49], c[:, k - 1]
    keep_n = int(0.3 * n)
    top10 = set(np.argsort(-true)[: n // 10])
    r = {"n": n, "seconds": time.time() - t0}
    for rule, score in (("L", pred), ("B", last)):
        kept = np.argsort(-score)[:keep_n]
        r[f"regret_pp_{rule}"] = float((true.max() - true[kept].max()) * 100)
        r[f"miss_top10_{rule}"] = float(len(top10 - set(kept)) / len(top10))
    results[ds] = r
    print(ds, r, flush=True)
    json.dump(results, open(out, "w"), indent=1)
Ls = [v["miss_top10_L"] for v in results.values()]
Bs = [v["miss_top10_B"] for v in results.values()]
print("SUMMARY datasets", len(results), "L<=B on", sum(l <= b for l, b in zip(Ls, Bs)),
      "L<=0.03 on", sum(l <= 0.03 for l in Ls), "median miss L", float(np.median(Ls)), "B", float(np.median(Bs)), flush=True)
