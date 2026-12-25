"""Run P7 (image exemplars) with YOLOE on the three Bangladesh dev subsets, two GPUs at a time.
Each dataset first runs on 4 images; the full run starts only if all three pass.
Run (Kaggle, three datasets attached): python src/run_p7_yoloe.py --out results/{run_id}
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

from run_e1 import DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    gpus = Queue()
    for g in "01":
        gpus.put(g)

    def run(dataset, folder, n):
        split, dev, pool_split, pool = DATA[dataset]
        folder.mkdir(parents=True, exist_ok=True)
        g = gpus.get()
        try:
            with open(folder / f"{dataset}.log", "w") as log:
                r = subprocess.run([sys.executable, "src/e1_exemplars.py", "--model", "yoloe", "--dataset", dataset,
                                    "--split", split, "--split-file", dev, "--pool-split", pool_split, "--pool-file", pool,
                                    "--max-images", str(n), "--out", str(folder / dataset)],
                                   stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": g})
        finally:
            gpus.put(g)
        print(f"{folder.name}/{dataset}: {'ok' if r.returncode == 0 else 'FAILED'}", flush=True)
        if r.returncode:
            print((folder / f"{dataset}.log").read_text()[-2000:], flush=True)
        return r.returncode

    for name, n in (("smoke", 4), ("full", 0)):
        with ThreadPoolExecutor(2) as pool:
            if any(list(pool.map(lambda d: run(d, out / name, n), ["bangladeshi-native", "rsud20k", "poribohon"]))):
                sys.exit(1)


if __name__ == "__main__":
    main()
