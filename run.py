# Kaggle entry for the LC-PFN eval (protocol unchanged, see scripts/eval_lcpfn.py header).
# Fetches the public LC-PFN weights from the released URL (the lcpfn package's MODEL_URL), unpacks them,
# and runs the same eval with the packaged lcpfn source. Data: LCBench adult + airlines npz from the
# public LCBenchLite repo, packed here as npz/ (same files as /tmp/lcpfn-work/npz).
import gzip, os, shutil, sys, urllib.request, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)  # lcpfn package lives here
NAME = "pfn_EPOCH1000_EMSIZE512_NLAYERS12_NBUCKETS1000.pt"
URL = "https://ml.informatik.uni-freiburg.de/research-artifacts/lcpfn/" + NAME + ".gz"
os.makedirs("weights", exist_ok=True)
gz = os.path.join("weights", NAME + ".gz")
urllib.request.urlretrieve(URL, gz)
with gzip.open(gz, "rb") as fi, open(os.path.join("weights", NAME), "wb") as fo:
    shutil.copyfileobj(fi, fo)
os.makedirs("results", exist_ok=True)
sys.argv = ["eval_lcpfn.py", os.path.join("weights", NAME), "results/lcpfn_40pct.json",
            "npz/adult.npz", "npz/airlines.npz"]
runpy.run_path("scripts/eval_lcpfn.py", run_name="__main__")
