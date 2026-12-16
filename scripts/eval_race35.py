# Race schedule on the LCBench 2k lightweight set (35 datasets), SLIME, 16 Dec. Prereg written before running.
# Schedule = prior-runner's two-decisions-v1 (race-pd1/repro/race.py), horizon 50: all configs run to epoch 16;
# the single worst is cut at 16; the rest run to 33; the best at 33 runs to 50. Cost = epochs run.
# Two arms, same schedule, different scores:
#   race_obs:   score at 16 = observed epoch-16 value; score at 33 = median of observed epochs 29..33 (their rule).
#   race_lcpfn: score at 16 = LC-PFN predict_mean from epochs 1..16; score at 33 = LC-PFN predict_mean from epochs 1..33.
# Metrics per dataset: cost_frac (epochs run / 50n), regret_pp (best true final minus chosen config's true final),
# miss_top10 (share of the true top-10% configs that were cut before epoch 50).
# Prereg (18:30 UTC, after race35 v1): the miss_top10 criterion was void (see HANDOVER). Test: for race_lcpfn, the true best is cut at 16 on at least a third of datasets; for race_obs, on fewer.
# Lane bar: miss_top10 <= 0.03 on at least half. This is LCBench accuracy, not LCDB.
# usage: eval_race35.py <weights.pt> <data_2k_lw.json> <out.json>   (run with -I; repo root on sys.path)
import sys, json, time, os
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import lcpfn

weights, data_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed(0)
model = lcpfn.LCPFN(weights)
x_all = torch.arange(1, 51, dtype=torch.float32).unsqueeze(1)
raw = json.load(open(data_path))

def curve_of(cfg):
    for src in (cfg.get("log", {}), cfg):
        for name in ("Train/val_accuracy", "val_accuracy"):
            if isinstance(src, dict) and isinstance(src.get(name), list):
                return src[name]
    raise KeyError("no val_accuracy list")

def pred_at(y, k):
    yt = torch.tensor(y[:k], dtype=torch.float32).unsqueeze(1)
    return float(model.predict_mean(x_train=x_all[:k], y_train=yt, x_test=x_all[49:50]).reshape(-1)[0])

def race(score16, score33, true, n):
    order1 = np.argsort(-score16, kind="stable")
    cut = np.full(n, 16)
    cut[order1[n - 1]] = 16                       # the single worst is cut at 16
    ext = order1[: n - 1]
    order2 = ext[np.argsort(-score33[ext], kind="stable")]
    winner = order2[0]
    cut[ext] = 33
    cut[winner] = 50
    return cut, winner

results = {}
for ds, cfgs in raw.items():
    t0 = time.time()
    curves = [curve_of(cfgs[cid])[:50] for cid in sorted(cfgs, key=lambda s: int(s)) if len(curve_of(cfgs[cid])) >= 50]
    c = np.array(curves, dtype=float)
    if c.max() > 1.0:
        c = c / 100.0
    n = len(c)
    true = c[:, 49]
    top10 = set(np.argsort(-true, kind="stable")[: n // 10])
    obs16 = c[:, 15]
    obs33 = np.median(c[:, 28:33], axis=1)
    pred16 = np.array([pred_at(y, 16) for y in c])
    pred33 = np.array([pred_at(y, 33) for y in c])
    r = {"n": n}
    for arm, s16, s33 in (("race_obs", obs16, obs33), ("race_lcpfn", pred16, pred33)):
        cut, winner = race(s16, s33, true, n)
        stopped = {int(i) for i in range(n) if cut[i] < 50}
        r[arm] = {
            "cost_frac": float(cut.sum() / (50 * n)),
            "regret_pp": float((true.max() - true[winner]) * 100),
            "miss_top10": float(len(top10 & stopped) / len(top10)),
            "best_cut_at": int(cut[int(np.argmax(true))]),   # 16 = lost at stage one, 33 = lost at stage two, 50 = kept
        }
    r["seconds"] = time.time() - t0
    results[ds] = r
    print(ds, r, flush=True)
    json.dump(results, open(out, "w"), indent=1)
wins = sum(v["race_lcpfn"]["miss_top10"] < v["race_obs"]["miss_top10"] for v in results.values())
low = sum(v["race_lcpfn"]["miss_top10"] <= 0.03 for v in results.values())
print("SUMMARY datasets", len(results), "lcpfn miss < obs on", wins, "lcpfn miss <= 0.03 on", low,
      "median miss obs", float(np.median([v["race_obs"]["miss_top10"] for v in results.values()])),
      "lcpfn", float(np.median([v["race_lcpfn"]["miss_top10"] for v in results.values()])), flush=True)
