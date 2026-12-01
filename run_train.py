"""
Train SSS on the heterogeneous UAV task-allocation env.

Examples:
  python run_train.py --seed 22 --uavs 5 --tasks 50 --scale 1 --episodes 3000
  python run_train.py --seed 22 --uavs 5 --tasks 50 --scale 1 --episodes 50 --num_envs 1  # smoke
"""

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

# Cap BLAS/OMP threads before importing torch-heavy modules.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

mp.set_start_method("spawn", force=True)

from config_loader import get_config  # noqa: E402
from train.loop import main as train_main  # noqa: E402

def parse_args():
    # parse command line arguments
    parser = argparse.ArgumentParser(description="Train SSS")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--num_envs", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--uavs", type=int, required=True)
    parser.add_argument("--tasks", type=int, required=True)
    parser.add_argument("--scale", type=int, default=1, help="Map scale id in 1..6")
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--resume_runid", type=int, default=None)
    parser.add_argument("--mc", type=int, default=None, help="Override max competition edges per UAV")
    parser.add_argument("--ml", type=int, default=None, help="Override max collaboration edges per UAV")
    return parser.parse_args()

if __name__ == "__main__":
    # main entry point
    args = parse_args()
    cfg = get_config(args.config)
    cfg.setdefault("params", {})

    cfg["params"]["num_envs"] = args.num_envs
    cfg["params"]["device"] = args.device
    cfg["params"]["seed"] = args.seed
    cfg["params"]["total_episodes"] = args.episodes
    cfg["params"]["resume_runid"] = args.resume_runid

    cfg["uav"]["num_uavs"] = args.uavs
    cfg["env"]["total_tasks"] = args.tasks
    if args.mc is not None:
        cfg["train"]["max_comp_edges_per_uav"] = args.mc
    if args.ml is not None:
        cfg["train"]["max_coll_edges_per_uav"] = args.ml

    scale_key = f"scale_{args.scale}"
    scale_config = cfg["world"][scale_key]
    cfg["world"]["x_min"] = scale_config["x_min"]
    cfg["world"]["x_max"] = scale_config["x_max"]
    cfg["world"]["y_min"] = scale_config["y_min"]
    cfg["world"]["y_max"] = scale_config["y_max"]
    cfg["params"]["scale_key"] = scale_key

    train_main(cfg)
