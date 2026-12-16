# Variant check (SLIME, 16 Dec). Same data, subsets (seeds 0-4 of random 1000-of-2000) and 40% observed as eval_random.py.
# Variants, prediction written before running:
#   mean       : predict_mean on raw curves (as before)
#   median     : predict_quantiles qs=[0.5] on raw curves (the point estimate the paper's inference notebook uses)
#   median_norm: predict_quantiles qs=[0.5] with lcpfn.utils.pfn_normalize, bounds from the dataset's observed values
#                (lb=0, ub=1, soft_lb=min(observed)-0.01, soft_ub=max(observed)+0.01, maximize: LCBench accuracy)
# Prediction: median vs mean differ by < 0.1 pp; normalization moves LC-PFN by < 0.2 pp. A larger move means the
# protocol choice matters and goes into the record.
# usage: eval_variants.py <weights.pt> <out.json> <dataset.npz> [more npz...]   (run with -I)
import sys, json, time
import numpy as np
import torch
import lcpfn
from lcpfn import utils

weights, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
torch.manual_seed(0)
model = lcpfn.LCPFN(weights)
x_all = torch.arange(1, 51, dtype=torch.float32).unsqueeze(1)
k = 20
results = {}
for f in files:
    name = f.split("/")[-1].replace(".npz", "")
    c = np.load(f)["curves"] / 100.0
    obs_min, obs_max = c[:, :k].min() - 0.01, c[:, :k].max() + 0.01
    normalizer = utils.pfn_normalize(lb=torch.tensor(0.0), ub=torch.tensor(1.0),
                                     soft_lb=float(obs_min), soft_ub=float(obs_max), minimize=False)
    for s in range(5):
        idx = np.random.default_rng(s).choice(c.shape[0], 1000, replace=False)
        rows = {"mean": [], "median": [], "median_norm": []}
        last, truth = [], []
        t0 = time.time()
        for y in c[idx]:
            yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
            xtr, ytr, xte = x_all[:k], yt[:k], x_all[k:k + 1]
            rows["mean"].append(float(model.predict_mean(x_train=xtr, y_train=ytr, x_test=xte).reshape(-1)[0]))
            rows["median"].append(float(model.predict_quantiles(x_train=xtr, y_train=ytr, x_test=xte, qs=[0.5]).reshape(-1)[0]))
            rows["median_norm"].append(float(model.predict_quantiles(x_train=xtr, y_train=ytr, x_test=xte, qs=[0.5], normalizer=normalizer).reshape(-1)[0]))
            last.append(float(y[k - 1])); truth.append(float(y[49]))
        truth = np.array(truth)
        r = {v: float(np.sqrt(np.mean((np.array(p) - truth) ** 2)) * 100) for v, p in rows.items()}
        r["last_observed"] = float(np.sqrt(np.mean((np.array(last) - truth) ** 2)) * 100)
        r["seconds"] = time.time() - t0
        results[f"{name}/seed{s}"] = r
        print(name, s, r, flush=True)
        json.dump(results, open(out, "w"), indent=1)
