# LC-PFN eval (SLIME, 40% observed epochs)
Run via workflow_dispatch. Data: LCBench adult/airlines curves (public LCBenchLite). Weights fetched from the released URL at run time.

Made by SLIME

## Protocol-matched check (16 Dec)
Prediction written before running: LC-PFN random-1000 mean on adult near the paper's 1.80 (paper Table 3); last-observed near 3.19.
Our first run (configs 0..999 only) gave last-observed 3.64, and random 1000-subsets of the same npz give mean 3.0 (range 1.96-4.15), so the first-1000 slice was not representative.
Run: workflow eval_random.yml (run_random.py, scripts/eval_random.py). Output: results/random_subsets.json.
