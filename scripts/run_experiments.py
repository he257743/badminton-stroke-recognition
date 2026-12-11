"""Run the remaining experiments one after another on a local GPU (e.g. Windows + RTX 5090).

Every step is skipped when its result already exists, so the script can simply be started
again after an interruption. Logs go to runs/<name>/log.txt.

    python scripts/run_experiments.py --list            # show the plan
    python scripts/run_experiments.py                   # run everything that is not done yet
    python scripts/run_experiments.py --only main       # the main comparison (3 seeds each)
    python scripts/run_experiments.py --only ablation   # run one group
    python scripts/run_experiments.py --only gradcam    # Grad-CAM analysis on the validation set
    python scripts/run_experiments.py --only test       # final test-set evaluation (only once, at the end)

Needs:
    data/VideoBadminton_Dataset/   the unzipped dataset (full-size videos)
    data/pose/players.npz          from scripts/select_players.py (copy it from Google Drive)
The test set is only used by --only test.
"""
import argparse
import os
import subprocess
import sys
import time

PY = sys.executable
CACHE128 = "data/cache_player"
CACHE180 = "data/cache_player180"
CACHEFULL = "data/cache_full"
SEEDS = (42, 1, 2)


def main_plan(workers, bs):
    """The main comparison, every model with the same settings and three seeds:
    full frame vs. player crop (R(2+1)D), pose BiLSTM, and RGB + pose late fusion."""
    tr = [PY, "-u", "train.py", "--model", "rgb_r2plus1d", "--workers", str(workers), "--bs", str(bs), "--epochs", "15"]
    ev = [PY, "evaluate.py", "--split", "val", "--workers", str(workers)]
    steps = [
        ("prep", "cache_full", [PY, "scripts/build_cache.py", "--root", "data", "--mode", "full",
                                "--out", CACHEFULL, "--size", "128", "--procs", "8"], CACHEFULL + "/.done"),
        ("main", "frame_resnet", [PY, "-u", "train.py", "--model", "frame_resnet", "--workers", str(workers),
                                  "--bs", str(bs), "--epochs", "15", "--root", CACHEFULL,
                                  "--out", "runs/main/frame_resnet"], "runs/main/frame_resnet/history.json"),
        ("main", "frame_resnet_eval", ev + ["--ckpt", "runs/main/frame_resnet/best.pt", "--root", CACHEFULL],
         "runs/main/frame_resnet/scores_val.npy"),
    ]
    for s in SEEDS:
        full, crop, pose, fus, fusf = (f"runs/main/{k}_s{s}" for k in
                                       ("rgb_full", "rgb_crop", "pose_lstm", "fusion", "fusion_full"))
        steps += [
            ("main", f"rgb_full_s{s}", tr + ["--root", CACHEFULL, "--seed", str(s), "--out", full], full + "/history.json"),
            ("main", f"rgb_full_s{s}_eval", ev + ["--ckpt", full + "/best.pt", "--root", CACHEFULL], full + "/scores_val.npy"),
            ("main", f"rgb_crop_s{s}", tr + ["--root", CACHE128, "--seed", str(s), "--out", crop], crop + "/history.json"),
            ("main", f"rgb_crop_s{s}_eval", ev + ["--ckpt", crop + "/best.pt", "--root", CACHE128], crop + "/scores_val.npy"),
            ("main", f"pose_lstm_s{s}", [PY, "-u", "train_pose.py", "--seed", str(s), "--out", pose], pose + "/history.json"),
            ("main", f"pose_lstm_s{s}_eval", [PY, "train_pose.py", "--eval", pose + "/best.pt", "--split", "val"],
             pose + "/scores_val.npy"),
            ("main", f"fusion_s{s}", [PY, "fuse.py", "--rgb", crop, "--pose", pose, "--out", fus, "--split", "val"],
             fus + "/metrics_val.json"),
            ("main", f"fusion_full_s{s}", [PY, "fuse.py", "--rgb", full, "--pose", pose, "--out", fusf, "--split", "val"],
             fusf + "/metrics_val.json"),
        ]
    steps.append(("main", "summary", [PY, "scripts/summarize_runs.py", "runs/main"], "runs/main/summary_val.md"))
    return steps


def analysis_plan(workers):
    """Grad-CAM on the validation set, and the final test-set evaluation (run once, at the end)."""
    steps = [("gradcam", "gradcam", [PY, "-u", "scripts/gradcam.py", "--full", "runs/main/rgb_full_s42/best.pt",
                                     "--crop", "runs/main/rgb_crop_s42/best.pt", "--out", "runs/gradcam",
                                     "--workers", str(workers)], "runs/gradcam/summary.json")]
    ev = [PY, "evaluate.py", "--split", "test", "--workers", str(workers)]
    steps.append(("test", "frame_resnet_test", ev + ["--ckpt", "runs/main/frame_resnet/best.pt", "--root", CACHEFULL],
                  "runs/main/frame_resnet/scores_test.npy"))
    for s in SEEDS:
        full, crop, pose, fus, fusf = (f"runs/main/{k}_s{s}" for k in
                                       ("rgb_full", "rgb_crop", "pose_lstm", "fusion", "fusion_full"))
        steps += [
            ("test", f"rgb_full_s{s}_test", ev + ["--ckpt", full + "/best.pt", "--root", CACHEFULL], full + "/scores_test.npy"),
            ("test", f"rgb_crop_s{s}_test", ev + ["--ckpt", crop + "/best.pt", "--root", CACHE128], crop + "/scores_test.npy"),
            ("test", f"pose_lstm_s{s}_test", [PY, "train_pose.py", "--eval", pose + "/best.pt", "--split", "test"],
             pose + "/scores_test.npy"),
            # fuse.py reuses the alpha chosen on the validation set (alpha.json); nothing is tuned on test
            ("test", f"fusion_s{s}_test", [PY, "fuse.py", "--rgb", crop, "--pose", pose, "--out", fus, "--split", "test"],
             fus + "/metrics_test.json"),
            ("test", f"fusion_full_s{s}_test", [PY, "fuse.py", "--rgb", full, "--pose", pose, "--out", fusf,
                                                "--split", "test"], fusf + "/metrics_test.json"),
        ]
    steps.append(("test", "summary_test", [PY, "scripts/summarize_runs.py", "runs/main", "test"],
                  "runs/main/summary_test.md"))
    return steps


def plan(workers, bs):
    tr = [PY, "-u", "train.py", "--model", "rgb_r2plus1d", "--workers", str(workers)]
    ev = [PY, "evaluate.py", "--split", "val"]
    return main_plan(workers, bs) + analysis_plan(workers) + [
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
    p.add_argument("--only", default=None,
                   help="run one group: main, ablation, bigger, seeds, gradcam, or test (the test set, once at the end)")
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

    # The test set is only used when asked for explicitly (--only test), once, at the very end.
    steps = [s for s in plan(a.workers, a.bs)
             if (a.only is None and s[0] != "test") or s[0] in (a.only, "prep")]
    steps.sort(key=lambda s: s[0] != "prep")  # build the caches first (stable sort keeps the rest in order)
    if a.only:  # only the caches this group needs
        need = {"main": (CACHEFULL, CACHE128), "ablation": (CACHE128,), "seeds": (CACHE128,), "bigger": (CACHE180,),
                "gradcam": (CACHEFULL, CACHE128), "test": (CACHEFULL, CACHE128)}
        steps = [s for s in steps if s[0] != "prep" or s[3].rsplit("/", 1)[0] in need.get(a.only, ())]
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
        ok = proc.returncode == 0
        if not ok:
            # On Windows the Python process sometimes crashes while shutting down (exit code 3221226505),
            # after all results were written. Accept the step if its output is complete.
            if name.startswith("cache"):
                text = open(log, encoding="utf-8").read()
                ok = "finished:" in text and " 0 failed" in text
            else:
                ok = os.path.exists(done)
            if not ok:
                raise SystemExit(f"step {name} failed (exit code {proc.returncode}); see {log}")
            print(f"    (exit code {proc.returncode} after the results were written; continuing)", flush=True)
        if name.startswith("cache"):
            open(done, "w").close()
        print(f"=== {name} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("\nall steps done. Results: runs/*/metrics_val.json, main table: runs/main/summary_val.md")


if __name__ == "__main__":
    main()
