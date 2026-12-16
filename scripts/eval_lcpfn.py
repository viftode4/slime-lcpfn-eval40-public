# LC-PFN (default released weights) on LCBench val_accuracy curves.
# Protocol (ours, written before running): configs = trial IDs 0..999; observed = epochs 1..20 (40% of 50);
# target = epoch 50 val accuracy; RMSE in percentage points over the 1000 configs; baseline = last observed (epoch 20).
# usage: eval_lcpfn.py <weights.pt> <out.json> <dataset.npz> [more npz...]   (run with -I)
import sys, json, time
import numpy as np
import torch
import lcpfn

weights, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
torch.manual_seed(0)
model = lcpfn.LCPFN(weights)
x_all = torch.arange(1, 51, dtype=torch.float32).unsqueeze(1)
results = {}
try:
    results = json.load(open(out))
except Exception:
    pass
for f in files:
    name = f.split("/")[-1].replace(".npz", "")
    if name in results:
        continue
    c = np.load(f)["curves"] / 100.0  # (2000, 50) in [0,1]
    cfg = c[:1000]
    k = 20
    t0 = time.time()
    preds, last, truth = [], [], []
    for y in cfg:
        yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        p = model.predict_mean(x_train=x_all[:k], y_train=yt[:k], x_test=x_all[k:k + 1])
        preds.append(float(p.reshape(-1)[0]))
        last.append(float(y[k - 1]))
        truth.append(float(y[49]))
    preds, last, truth = map(np.array, (preds, last, truth))
    rmse_lc = float(np.sqrt(np.mean((preds - truth) ** 2)) * 100)
    rmse_last = float(np.sqrt(np.mean((last - truth) ** 2)) * 100)
    results[name] = {"rmse_lcpfn_pp": rmse_lc, "rmse_last_observed_pp": rmse_last, "n": len(truth), "seconds": time.time() - t0}
    print(name, results[name], flush=True)
    json.dump(results, open(out, "w"), indent=1)
