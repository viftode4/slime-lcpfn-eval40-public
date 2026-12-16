# Label-saving check (SLIME, 16 Dec). Prereg written before running.
# All 2000 configs per dataset. Observe epochs 1..20. Predict final (epoch 50) with LC-PFN predict_mean.
# Rule L (LC-PFN): keep the top 30% by predicted final; the rest stop at epoch 20.
# Rule B (last observed): keep the top 30% by epoch-20 value; the rest stop at epoch 20.
# Kept configs train to 50; stopped ones cost 20 epochs. Epoch saving = 1 - (0.3*50 + 0.7*20)/50 = 42%.
# Metrics against true final values (epoch 50):
#   regret_pp   = best true final over all configs - best true final over kept configs (pp, lower better)
#   miss_top10  = fraction of the true top-10% configs that were stopped (large-loss risk; lower better)
# Prediction written before running: rule L miss_top10 < rule B miss_top10 on adult, and regret_pp L <= B.
# usage: eval_stop.py <weights.pt> <out.json> <dataset.npz> [more npz...]   (run with -I)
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
    c = np.load(f)["curves"] / 100.0
    t0 = time.time()
    pred = []
    for y in c:
        yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        pred.append(float(model.predict_mean(x_train=x_all[:k], y_train=yt[:k], x_test=x_all[49:50]).reshape(-1)[0]))
    pred = np.array(pred)
    np.save(f"results/{name}_pred_final.npy", pred)
    true = c[:, 49]
    last = c[:, k - 1]
    n = len(true)
    keep_n = int(0.3 * n)
    top10 = set(np.argsort(-true)[: n // 10])
    r = {"n": n, "epoch_saving": 1 - (0.3 * 50 + 0.7 * 20) / 50, "seconds": time.time() - t0}
    for rule, score in (("L", pred), ("B", last)):
        kept = np.argsort(-score)[:keep_n]
        r[f"regret_pp_{rule}"] = float((true.max() - true[kept].max()) * 100)
        r[f"miss_top10_{rule}"] = float(len(top10 - set(kept)) / len(top10))
    r["regret_pp_oracle"] = 0.0
    results[name] = r
    print(name, r, flush=True)
    json.dump(results, open(out, "w"), indent=1)
