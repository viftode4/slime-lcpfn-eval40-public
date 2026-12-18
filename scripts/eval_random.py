# Protocol-matched check (SLIME, 16 Dec). Paper: Empirical GP arXiv 2602.12082 sec 4.4, LCBench, 2000 configs, 1000 test,
# 40% observed (epochs 1..20 of 50), target epoch 50. Our first run used configs 0..999 only, which is not a random sample.
# Here: for seeds 0..9, draw 1000 of the 2000 configs at random (numpy default_rng(seed)) and run the same LC-PFN predict and
# last-observed baseline. Also all 2000. Reports mean and sd over seeds, per dataset.
# usage: eval_random.py <weights.pt> <out.json> <dataset.npz> [more npz...]   (run with -I)
import sys, json, time
import numpy as np
import torch
import lcpfn

weights, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
torch.manual_seed(0)
model = lcpfn.LCPFN(weights)
x_all = torch.arange(1, 51, dtype=torch.float32).unsqueeze(1)
k = 20
results = {}
for f in files:
    name = f.split("/")[-1].replace(".npz", "")
    c = np.load(f)["curves"] / 100.0  # (2000, 50)
    subsets = {f"seed{s}": np.random.default_rng(s).choice(c.shape[0], 1000, replace=False) for s in range(10)}
    subsets["all2000"] = np.arange(c.shape[0])
    for sname, idx in subsets.items():
        t0 = time.time()
        preds, last, truth = [], [], []
        for y in c[idx]:
            yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
            # predict epochs k+1..50 in one call; score the final epoch (50), not epoch k+1
            p = model.predict_mean(x_train=x_all[:k], y_train=yt[:k], x_test=x_all[k:50])
            preds.append(float(p.reshape(-1)[-1]))
            last.append(float(y[k - 1]))
            truth.append(float(y[49]))
        preds, last, truth = map(np.array, (preds, last, truth))
        r = {"rmse_lcpfn_pp": float(np.sqrt(np.mean((preds - truth) ** 2)) * 100),
             "rmse_last_observed_pp": float(np.sqrt(np.mean((last - truth) ** 2)) * 100),
             "n": len(truth), "seconds": time.time() - t0}
        results[f"{name}/{sname}"] = r
        print(name, sname, r, flush=True)
        json.dump(results, open(out, "w"), indent=1)
    for key in ("rmse_lcpfn_pp", "rmse_last_observed_pp"):
        vals = [results[f"{name}/seed{s}"][key] for s in range(10)]
        print(f"SUMMARY {name} {key} mean={np.mean(vals):.4f} sd={np.std(vals, ddof=1):.4f} min={min(vals):.4f} max={max(vals):.4f}", flush=True)
