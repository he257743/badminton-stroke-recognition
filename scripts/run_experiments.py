"""Run the remaining experiments one after another on a local GPU (e.g. Windows + RTX 5090).

Every step is skipped when its result already exists, so the script can simply be started
again after an interruption. Logs go to runs/<name>/log.txt.

    python scripts/run_experiments.py --list            # show the plan
    python scripts/run_experiments.py                   # run everything that is not done yet
    python scripts/run_experiments.py --only ablation   # run one group

Needs:
    data/VideoBadminton_Dataset/   the unzipped dataset (full-size videos)
    data/pose/players.npz          from scripts/select_players.py (copy it from Google Drive)
The test set is NOT used here.
"""
import argparse
import os
import subprocess
import sys
import time

PY = sys.executable
CACHE128 = "data/cache_player"
CACHE180 = "data/cache_player180"


def plan(workers, bs):
    tr = [PY, "-u", "train.py", "--model", "rgb_r2plus1d", "--workers", str(workers)]
    ev = [PY, "evaluate.py", "--split", "val"]
    return [
        # group, name, command, file that marks the step as done
        ("prep", "cache_player", [PY, "scripts/build_cache.py", "--root", "data", "--mode", "player",
                                  "--out", CACHE128, "--size", "128", "--procs", "8"], CACHE128 + "/.done"),
        ("prep", "cache_player180", [PY, "scripts/build_cache.py", "--root", "data", "--mode", "player",
                                     "--out", CACHE180, "--size", "180", "--procs", "8"], CACHE180 + "/.done"),
        # 1. ablation: no class weights (pose stream + RGB player crop), then their fusion
        ("ablation", "pose_lstm_noweight", [PY, "-u", "train_pose.py", "--class-weight", "none",
                                            "--out", "runs/pose_lstm_noweight"], "runs/pose_lstm_noweight/history.json"),
        ("ablation", "pose_lstm_noweight_eval", [PY, "train_pose.py", "--eval", "runs/pose_lstm_noweight/best.pt",
                                                 "--split", "val"], "runs/pose_lstm_noweight/scores_val.npy"),
        ("ablation", "rgb_crop_noweight", tr + ["--root", CACHE128, "--epochs", "15", "--bs", str(bs),
                                                "--class-weight", "none", "--out", "runs/rgb_crop_noweight"],
         "runs/rgb_crop_noweight/history.json"),
        ("ablation", "rgb_crop_noweight_eval", ev + ["--ckpt", "runs/rgb_crop_noweight/best.pt", "--root", CACHE128],
         "runs/rgb_crop_noweight/scores_val.npy"),
        ("ablation", "fusion_noweight", [PY, "fuse.py", "--rgb", "runs/rgb_crop_noweight", "--pose",
                                         "runs/pose_lstm_noweight", "--out", "runs/fusion_noweight", "--split", "val"],
         "runs/fusion_noweight/metrics_val.json"),
        # 2. more temporal and spatial detail: 32 frames, 160 x 160 crops
        ("bigger", "rgb_crop_t32_s160", tr + ["--root", CACHE180, "--epochs", "15", "--bs", str(bs),
                                              "--num-frames", "32", "--resize", "180", "--crop", "160",
                                              "--out", "runs/rgb_crop_t32_s160"], "runs/rgb_crop_t32_s160/history.json"),
        ("bigger", "rgb_crop_t32_s160_eval", ev + ["--ckpt", "runs/rgb_crop_t32_s160/best.pt", "--root", CACHE180],
         "runs/rgb_crop_t32_s160/scores_val.npy"),
        # 3. two more seeds of the main RGB setting, for mean +- std
        *[("seeds", f"rgb_crop_seed{s}", tr + ["--root", CACHE128, "--epochs", "15", "--bs", str(bs), "--seed", str(s),
                                               "--out", f"runs/rgb_crop_seed{s}"], f"runs/rgb_crop_seed{s}/history.json")
          for s in (1, 2)],
        *[("seeds", f"rgb_crop_seed{s}_eval", ev + ["--ckpt", f"runs/rgb_crop_seed{s}/best.pt", "--root", CACHE128],
           f"runs/rgb_crop_seed{s}/scores_val.npy") for s in (1, 2)],
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default=None, help="run one group: prep, ablation, bigger or seeds")
    p.add_argument("--list", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--bs", type=int, default=16, help="lower to 8 if the GPU runs out of memory")
    a = p.parse_args()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(here)
    if os.name == "nt" and not here.isascii():
        raise SystemExit(f"Project path {here} contains non-ASCII characters; OpenCV on Windows cannot read "
                         "videos there. Move the project to a plain path such as D:\\badminton.")
    for need in ("data/VideoBadminton_Dataset", "data/pose/players.npz", "data/splits/train.csv"):
        if not os.path.exists(need):
            raise SystemExit(f"missing {need} (see docs/windows_5090.md)")

    steps = [s for s in plan(a.workers, a.bs) if a.only in (None, s[0]) or s[0] == "prep"]
    for group, name, cmd, done in steps:
        state = "done" if os.path.exists(done) else "todo"
        print(f"[{state}] {group:9s} {name}")
    if a.list:
        return
    for group, name, cmd, done in steps:
        if os.path.exists(done):
            continue
        log_dir = os.path.dirname(done) if not name.startswith("cache") else "runs"
        os.makedirs(log_dir, exist_ok=True)
        log = os.path.join(log_dir, f"log_{name}.txt")
        print(f"\n=== {name}: {' '.join(cmd[1:])}\n    log: {log}", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace")
            for line in proc.stdout:
                if "UserWarning" in line or "check_worker_number" in line:
                    continue
                print("   ", line.rstrip(), flush=True)
                f.write(line)
            proc.wait()
        if proc.returncode != 0:
            raise SystemExit(f"step {name} failed (exit code {proc.returncode}); see {log}")
        if name.startswith("cache"):
            open(done, "w").close()
        print(f"=== {name} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("\nall steps done. Results: runs/*/metrics_val.json")


if __name__ == "__main__":
    main()
