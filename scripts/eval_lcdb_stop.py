# Frozen LC-PFN stop rule on LCDB 1.1 learner curves (SLIME curve-transfer, 16 Dec 2026). Prereg written before running.
# Data: LCDB 1.1 (learning-curve-research, 4TU, CC BY 4.0), ER error rate, outer split 0, inner split 0, no feature
# scaling, no data leakage; 72 CC18 datasets, 28 learners, first 50 anchors (anchor index used as the epoch index, the
# same translation prior-runner used). Val curve selects; test curve judges (prior-runner's protocol).
# Rule: a learner is usable if its 50 val and test anchors are finite. A dataset is skipped if it has under 8 usable learners.
# Observe val anchors 1..20. Keep the top 30% (int(0.3 n), at least 1) by score. Rules:
#   L: score = LC-PFN predict_mean of the val anchor 50 from anchors 1..20.
#   B: score = val anchor 20 (last observed).
# Kept learners train to 50 anchors, the rest stop at 20. Saving = 1 - (0.3*50 + 0.7*20)/50 = 42%.
# Full selection F = argmin val at anchor 50 over all usable learners. Lost = test regret > 0 for the chosen learner
# (ties are not losses). Newly lost = the rule lost while F kept the best (prior-runner's definition).
# Prereg prediction: newly-lost fraction for L is above the 3% bar on this data (it fails, like prior-runner's PD1 and LCDB race rules).
# If L is at or below 3%, that is a result, but not a claim until the outside judge (prior-runner's full LCDB numbers) is read against it.
# usage: eval_lcdb_stop.py <weights.pt> <lcdb_er_cc18_outer0_50anchors.npz> <out.json>   (run with -I; repo root on sys.path)
import sys, json, os
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import lcpfn

weights, data_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed(0)
model = lcpfn.LCPFN(weights)
x_all = torch.arange(1, 51, dtype=torch.float32).unsqueeze(1)
z = np.load(data_path)
val_all, test_all, cc18 = z["val"], z["test"], z["cc18"]
H, MIN_USABLE = 50, 8
KEEP_FRAC = float(os.environ.get("KEEP_FRAC", "0.3"))  # frontier sweep: keep fraction per run
ALL = {}
for K in (10, 20, 35):
  rows, skipped = {}, []
  for di, d in enumerate(cc18):
    ok = np.isfinite(val_all[di]).all(axis=1) & np.isfinite(test_all[di]).all(axis=1)
    idx = np.where(ok)[0]
    if len(idx) < MIN_USABLE:
        skipped.append(int(d)); continue
    v = val_all[di][idx]; t = test_all[di][idx]
    n = len(idx)
    pred = []
    for y in 1.0 - v:  # LC-PFN is trained on accuracy curves (rising); ER is 1 - accuracy
        yt = torch.tensor(y[:K], dtype=torch.float32).unsqueeze(1)
        pred.append(float(model.predict_mean(x_train=x_all[:K], y_train=yt, x_test=x_all[H - 1:H]).reshape(-1)[0]))
    pred = np.array(pred)  # predicted accuracy at anchor 50
    pred_err = 1.0 - pred  # predicted error rate
    keep_n = max(1, int(KEEP_FRAC * n))
    best_test = t[:, H - 1].min()
    full = int(np.argmin(v[:, H - 1]))
    full_reg = t[full, H - 1] - best_test
    r = {"n_usable": n, "full_regret_pp": float(full_reg * 100),
         "mae_L_pp": float(np.mean(np.abs(pred_err - v[:, H - 1])) * 100),
         "mae_B_pp": float(np.mean(np.abs(v[:, K - 1] - v[:, H - 1])) * 100)}
    for arm, score in (("L", pred), ("B", 1.0 - v[:, K - 1])):  # score = accuracy; keep the highest
        kept = np.argsort(-score, kind="stable")[:keep_n]
        chosen = int(kept[np.argmin(v[kept, H - 1])])
        reg = t[chosen, H - 1] - best_test
        lost = bool(reg > 1e-12)
        r[arm] = {"regret_pp": float(reg * 100), "lost": lost,
                  "newly_lost": bool(lost and full_reg <= 1e-12)}
    rows[str(int(d))] = r
    print(int(d), r, flush=True)
    ALL[K] = {"rows": rows, "skipped": skipped}
  json.dump(ALL, open(out, "w"), indent=1)
  m = len(rows)
  nl = {a: sum(rows[k][a]["newly_lost"] for k in rows) for a in ("L", "B")}
  lo = {a: sum(rows[k][a]["lost"] for k in rows) for a in ("L", "B")}
  print("MAE K", K, "mean mae_L", round(sum(rows[k]["mae_L_pp"] for k in rows)/m,3), "mean mae_B", round(sum(rows[k]["mae_B_pp"] for k in rows)/m,3), "L<B on", sum(rows[k]["mae_L_pp"]<rows[k]["mae_B_pp"] for k in rows), "of", m, flush=True)
  print("SUMMARY K", K, "datasets", m, "skipped", len(skipped), "newly_lost L", nl["L"], f"({100*nl['L']/m:.1f}%)",
        "B", nl["B"], f"({100*nl['B']/m:.1f}%)", "lost L", lo["L"], "B", lo["B"], flush=True)
