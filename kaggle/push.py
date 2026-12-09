"""Run a repo command on a Kaggle GPU kernel and fetch its results.

Bundles src/ and the commit hash into one Kaggle script kernel, pushes it with the Kaggle CLI
under the account that is logged in on this machine, and (with --wait) polls until it finishes,
downloads /kaggle/working into results/<run_id>/ and adds a row to docs/gpu_log.md.
A teammate runs this exact script on their own machine to spend their own GPU quota;
credentials never leave the machine they belong to.

Run:  python kaggle/push.py --name e0-coco --cmd "python src/e0_coco.py --out results/{run_id}" --wait
"""
import argparse
import base64
import io
import json
import re
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Kaggle images ship torch/torchvision; install the rest at the pinned versions.
PIP = "transformers==5.27.0 huggingface_hub==2.6.0 ultralytics==8.4.230 pycocotools==2.0.11 timm==1.0.32 accelerate==1.16.0"

KERNEL = '''import base64, io, os, shutil, subprocess, sys, zipfile
zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall("/tmp/repo")
subprocess.run(f"{sys.executable} -m pip install -q {PIP}", shell=True, check=True)
r = subprocess.run(CMD, shell=True, cwd="/tmp/repo", env={**os.environ, "PYTHONPATH": "/tmp/repo/src"})
if os.path.isdir("/tmp/repo/results"):
    shutil.copytree("/tmp/repo/results", "/kaggle/working", dirs_exist_ok=True)
sys.exit(r.returncode)
'''


def sh(cmd):
    try:  # a hung CLI call (seen once while polling) must not stall the poller forever
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 1, "", "timeout")


def bundle(commit, include=()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "src").rglob("*.py")) + [ROOT / f for f in include]:
            z.write(p, p.relative_to(ROOT).as_posix())
        z.writestr("COMMIT", commit)
    return base64.b64encode(buf.getvalue()).decode()


def kaggle_user():
    out = sh(["kaggle", "kernels", "list", "--mine", "--page-size", "1", "--csv"]).stdout.splitlines()
    refs = [l.split("/")[0] for l in out[1:] if "/" in l]  # the CLI puts blank lines between CSV rows
    if not refs:
        sys.exit("Could not find your Kaggle username; pass --user.")
    return refs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="experiment name; one Kaggle kernel per name, new version per push")
    ap.add_argument("--cmd", help="command run from the repo root; {run_id} is substituted")
    ap.add_argument("--attach", help="RUN_ID of a kernel already pushed under --name: just wait for it and fetch "
                                     "its results (when the local poller died)")
    ap.add_argument("--user", help="Kaggle username (default: read from your own kernel list)")
    ap.add_argument("--datasets", default="", help="comma-separated Kaggle dataset refs to attach")
    ap.add_argument("--include", default="", help="comma-separated committed repo files to ship with src/ (e.g. audit outputs)")
    ap.add_argument("--cpu", action="store_true", help="no GPU (data prep jobs); saves quota and GPU session slots")
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()

    if args.attach:
        run_id, commit = args.attach, args.attach.rsplit("_", 1)[1]
        user, slug = args.user or kaggle_user(), f"cse468-{args.name}"
        args.wait = True
    else:
        if not args.cmd:
            sys.exit("--cmd is required unless --attach is given")
        if sh(["git", "status", "--porcelain", "src", *[f for f in args.include.split(",") if f]]).stdout.strip():
            sys.exit("src/ has uncommitted changes; commit first so the result can name its commit.")
        commit = sh(["git", "rev-parse", "HEAD"]).stdout.strip()
        run_id = f"{args.name}_{datetime.now(timezone.utc):%Y%m%d-%H%M}_{commit[:7]}"
        user = args.user or kaggle_user()
        slug = f"cse468-{args.name}"

        build = ROOT / "kaggle" / "build" / run_id
        build.mkdir(parents=True)
        cmd = args.cmd.format(run_id=run_id)
        (build / "run.py").write_text(f"BUNDLE = {bundle(commit, [f for f in args.include.split(',') if f])!r}\nPIP = {PIP!r}\nCMD = {cmd!r}\n" + KERNEL)
        (build / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": not args.cpu, "enable_internet": True,
            "dataset_sources": [d for d in args.datasets.split(",") if d], "competition_sources": [], "kernel_sources": []}, indent=1))
        for attempt in range(25):  # Kaggle allows 2 concurrent GPU sessions; wait for a free slot (up to ~2 h)
            r = sh(["kaggle", "kernels", "push", "-p", str(build)])
            print(r.stdout, r.stderr, flush=True)
            if "session count" not in (r.stdout + r.stderr).lower():
                break
            time.sleep(300)
        # The CLI can report a failed push with exit code 0, so check the text too.
        if r.returncode or "error" in (r.stdout + r.stderr).lower():
            sys.exit("push failed")
        print("run_id:", run_id)
    if not args.wait:
        return

    t0 = time.time()
    while True:
        time.sleep(60)
        st = sh(["kaggle", "kernels", "status", f"{user}/{slug}"])
        out = (st.stdout + st.stderr).lower()
        m = re.search(r"kernelworkerstatus\.(\w+)", out)
        # Only Kaggle's status field decides; a network error ("...nameresolutionerror...") just means poll again.
        status = m.group(1) if m else ("not found" if any(k in out for k in ("404", "not found", "cannot access kernel")) else "")
        print(f"{(time.time() - t0) / 60:.0f} min: {status or 'no status (network?): ' + out.strip()[-120:]}", flush=True)
        if status in ("complete", "error", "cancel_acknowledged", "cancel_requested", "not found"):
            break
    dest = ROOT / "results" / run_id
    log = ROOT / "results" / f"{slug}.log"  # the kernel's stdout/stderr log, downloaded last
    for _ in range(5):  # downloads can break off on a flaky connection; the log arriving means it finished
        print(sh(["kaggle", "kernels", "output", f"{user}/{slug}", "-p", str(ROOT / "results"), "-o"]).stdout[-500:])
        if log.exists():
            break
        time.sleep(60)
    dest.mkdir(exist_ok=True)
    if log.exists():
        log.replace(dest / "kaggle.log")
    hours = (time.time() - t0) / 3600  # wall time incl. queueing: an upper bound on GPU time
    with open(ROOT / "docs" / "gpu_log.md", "a", encoding="utf-8") as f:
        f.write(f"| {datetime.now():%Y-%m-%d} | {user} | {slug} / {run_id} | Kaggle {'CPU' if args.cpu else 'GPU'} | {'0 (CPU)' if args.cpu else ('? (re-attached; see meta.json train_seconds)' if args.attach else f'<= {hours:.2f}')} "
                f"| {args.name} | {commit[:7]} |\n")
    final = "complete" if "complete" in status else "FAILED"
    print(f"{final}: results in {dest}")
    sys.exit(0 if final == "complete" else 1)


if __name__ == "__main__":
    main()
