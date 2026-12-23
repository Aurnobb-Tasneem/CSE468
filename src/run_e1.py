"""Run all E1 jobs for one dataset, one job per GPU at a time (a Kaggle T4x2 session runs two at once).
A failed job does not stop the others; the exit code is 1 if any failed.
Run (Kaggle): python src/run_e1.py --dataset rsud20k --prompts prompts/v1.json --out results/{run_id} [--max-images 4]
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

DATA = {  # eval split, frozen dev subset, pool split, pool file
    "rsud20k": ("val", "splits/rsud20k/dev_subset.txt", "train", "splits/rsud20k/train_dedup.txt"),
    "bangladeshi-native": ("", "splits/bnvd/dev_subset.txt", "", "splits/bnvd/fewshot_pool.txt"),
    "poribohon": ("train,valid,test", "splits/poribohon/dev_subset.txt", "train,valid,test", "splits/poribohon/fewshot_pool.txt"),
}
ALL, CORE = "P0,P1,P2,P3,P4,P5,P6,C1", "P0,P2,P5,C1"  # GDINO single mode runs CORE only (docs/decisions.md)


def jobs(dataset):
    """[(output name, argument list)], longest first so the two GPUs finish together."""
    split, dev, pool_split, pool = DATA[dataset]
    base = ["--dataset", dataset, "--split", split, "--split-file", dev, "--fp16", "--n-boot", "0"]
    out = [(f"{m}_{mode}", ["src/e1_prompts.py", *base, "--model", m, "--mode", mode, "--conditions", conds])
           for m, mode, conds in [("gdino-base", "single", CORE), ("gdino-tiny", "single", CORE),
                                  ("yolo-world", "single", ALL), ("gdino-base", "full", ALL),
                                  ("gdino-tiny", "full", ALL), ("yoloe", "single", ALL), ("owlv2", "single", ALL),
                                  ("owlv2", "full", ALL), ("yolo-world", "full", ALL), ("yoloe", "full", ALL)]]
    return out + [("owlv2_p7", ["src/e1_exemplars.py", *base, "--pool-split", pool_split, "--pool-file", pool])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATA)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-images", default="0")
    args = ap.parse_args()
    import gzip
    import json
    import torch
    from e1_prompts import load_shared
    split, _, _, _ = DATA[args.dataset]
    dev = {"bangladeshi-native": "splits/bnvd/dev.txt", "poribohon": "splits/poribohon/dev.txt"}.get(args.dataset, "")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with gzip.open(Path(args.out) / "gt_dev_full.json.gz", "wt") as fh:  # E2 aligns the supervised predictions with it
        json.dump(load_shared(args.dataset, split, dev)[1], fh)
    n = max(1, torch.cuda.device_count())
    gpus = Queue()
    for g in range(n):
        gpus.put(str(g))

    def run(job):
        name, cmd = job
        extra = ["--prompts", args.prompts] if "e1_prompts" in cmd[0] else []
        g = gpus.get()
        try:
            with open(Path(args.out) / f"{name}.log", "w") as log:
                r = subprocess.run([sys.executable, *cmd, *extra, "--max-images", args.max_images,
                                    "--out", f"{args.out}/{name}"], stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "CUDA_VISIBLE_DEVICES": g})
        finally:
            gpus.put(g)
        print(f"{name}: {'ok' if r.returncode == 0 else 'FAILED'} (gpu {g})", flush=True)
        return r.returncode

    print(f"{n} GPU(s)", flush=True)
    with ThreadPoolExecutor(n) as pool:
        sys.exit(int(any(list(pool.map(run, jobs(args.dataset))))))


if __name__ == "__main__":
    main()
