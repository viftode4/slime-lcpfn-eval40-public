# LC-PFN adult, 40% observed, fixed 20-epoch prefix, scored at epoch 50 (pp).
# Variant of stat_arms.py: the mean statistic, but with the released curve normalizer
# (lcpfn.utils.pfn_normalize) applied to the observed prefix and inverted on the prediction,
# as LCPFN.predict_mean does when a normalizer is passed. Bounds from the released
# curve_normalization notebook: lb=0.2, ub=1.4, soft_lb=0.2, soft_ub=1.0. Only the knob
# differs from stat_arms.py's mean arm (same seeds, same 1000-config split, same batch math).
# Usage: python3 -I norm_arm.py ADULT_NPZ WEIGHTS LCPFN_SRC SEEDS OUT_JSON
import sys, json, time
adult, weights, lcpfn_src, seeds_s, out = sys.argv[1:6]
sys.path.insert(0, lcpfn_src)
import numpy as np
import torch

_orig_load = torch.load
def _load(*a, **k):
    k.setdefault("weights_only", False)  # trusted released checkpoint, full pickled model
    return _orig_load(*a, **k)
torch.load = _load

import lcpfn
from lcpfn import utils

data = np.load(adult)
arr = data[data.files[0]].astype(np.float64)
assert arr.shape == (2000, 50), arr.shape
Y = arr / 100.0
model = lcpfn.LCPFN(weights)
_lay_cls = type(model.model.transformer_encoder.layers[0])
_lay_fwd = _lay_cls.forward
def _fwd_no_causal(self, *a, is_causal=None, **k):
    return _lay_fwd(self, *a, **k)
_lay_cls.forward = _fwd_no_causal
for _m in model.model.modules():
    if type(_m).__name__ == "GELU" and not hasattr(_m, "approximate"):
        _m.approximate = "none"
H = 20
import os
if os.environ.get("NORM_ID") == "1":  # scorer check: identity normalizer must reproduce stat_arms mean arm
    norm = denorm = (lambda t: t)
else:
    norm, denorm = utils.pfn_normalize(lb=torch.tensor(0.2), ub=torch.tensor(1.4),
                                       soft_lb=0.2, soft_ub=1.0, minimize=False)
x_all = torch.arange(1, 51, dtype=torch.float32).unsqueeze(1)
res = {}
for seed in [int(s) for s in seeds_s.split(",")]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    idx = rng.choice(2000, size=1000, replace=False)
    pm = []
    B = 100
    with torch.no_grad():
        for s0 in range(0, len(idx), B):
            ii = idx[s0:s0 + B]
            yb = torch.tensor(Y[ii], dtype=torch.float32).T  # (50, b)
            yb = norm(yb)  # normalized prefix is what the model sees
            x = x_all.unsqueeze(1).expand(50, len(ii), 1)
            logits = model.model((x, yb[:H]), single_eval_pos=H)
            crit = model.model.criterion
            mu = denorm(crit.mean(logits)[-1]).reshape(-1)
            pm += [float(v) for v in mu]
    true50 = Y[idx, 49]
    pred = np.array(pm)
    res[f"adult/seed{seed}"] = {
        "norm_mean_final_pp": 100.0 * float(np.sqrt(np.mean((pred - true50) ** 2))),
        "nan_count": int(np.isnan(pred).sum()),
        "seconds": round(time.time() - t0, 1)}
    print(seed, res[f"adult/seed{seed}"], flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
v = [r["norm_mean_final_pp"] for r in res.values()]
print("norm mean arm", round(float(np.mean(v)), 4), "n", len(v), flush=True)
