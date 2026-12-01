"""
Evaluate a trained S³ checkpoint (deterministic argmax + action mask).

Examples:
  python run_inference.py --weights-dir results/SSS/run0/weights \\
      --seed 22 --uavs 5 --tasks 50 --scale 1 --episodes 100
  python run_inference.py --weights-dir results/SSS/run0/weights \\
      --seed 22 --uavs 5 --tasks 50 --scale 1 --episodes 2  # smoke
"""

import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))  # expose src/ packages

from config_loader import get_config  # noqa: E402
from envs.uav_task_allocation import parallel_env  # noqa: E402
from separate import DynamicLocalBipartiteEncoder, IdentityAwareSharedActor  # noqa: E402
from train.utils import (  # noqa: E402
    apply_action_mask_to_probs,
    available_actions_from_obs_vector,
    sanitize_numerics,
    set_seed,
)

EVAL_SEED_BASE = 100_000  # keep eval seeds away from training seed space

def _build_cfg(config_path, uavs, tasks, scale):
    # apply CLI overrides for fleet size and map scale
    cfg = get_config(config_path)
    cfg.setdefault("params", {})
    cfg["uav"]["num_uavs"] = uavs
    cfg["env"]["total_tasks"] = tasks
    scale_key = f"scale_{scale}"
    scale_config = cfg["world"][scale_key]
    cfg["world"]["x_min"] = scale_config["x_min"]
    cfg["world"]["x_max"] = scale_config["x_max"]
    cfg["world"]["y_min"] = scale_config["y_min"]
    cfg["world"]["y_max"] = scale_config["y_max"]
    cfg["params"]["scale_key"] = scale_key
    return cfg

def _load_policy(weights_dir, cfg, device):
    # build DLBE + ISA from actor_best / dlbe_best; return a deterministic policy_fn
    obs_cfg = cfg["observation"]
    train_cfg = cfg["train"]
    uav_feat_dim = obs_cfg["uav_feat_dim"]
    task_feat_dim = obs_cfg["task_feat_dim"]
    max_visible_tasks = obs_cfg["max_visible_tasks"]
    action_dim = max_visible_tasks + 1
    num_agents = cfg["uav"]["num_uavs"]
    hidden_dim_dlbe = train_cfg["hidden_dim_dlbe"]
    hidden_dim_actor = train_cfg["hidden_dim_actor"]
    numerics = sanitize_numerics(train_cfg["numerics"])
    eps_avoid_zero = numerics["eps_avoid_zero"]

    actor_path = weights_dir / "actor_best.pth"
    dlbe_path = weights_dir / "dlbe_best.pth"
    if not actor_path.exists() or not dlbe_path.exists():
        raise FileNotFoundError(
            f"Expected actor_best.pth and dlbe_best.pth under {weights_dir}"
        )

    actor_ckpt = torch.load(actor_path, map_location=device)
    dlbe_sd = torch.load(dlbe_path, map_location=device)

    dlbe = DynamicLocalBipartiteEncoder(
        uav_feat_dim, task_feat_dim, hidden_dim_dlbe, max_visible_tasks, numerics
    ).to(device)
    dlbe.load_state_dict(dlbe_sd)
    dlbe.eval()

    actor = IdentityAwareSharedActor(
        hidden_dim_dlbe,
        hidden_dim_actor,
        action_dim,
        num_agents,
        actor_ckpt["agent_emb_dim"],
    ).to(device)
    actor.load_state_dict(actor_ckpt["actor_shared"])
    actor.eval()

    def policy_fn(obs_dict):
        # batched DLBE + ISA; masked argmax per UAV
        t0 = time.perf_counter()
        obs_mat = torch.stack(
            [
                torch.tensor(obs_dict[f"uav_{i}"], dtype=torch.float32, device=device)
                for i in range(num_agents)
            ],
            dim=0,
        )
        agent_ids = torch.arange(num_agents, dtype=torch.long, device=device)
        with torch.inference_mode():
            z_all, _ = dlbe(obs_mat)
            probs_all = actor(z_all, agent_ids)

        actions = {}
        for i in range(num_agents):
            aid = f"uav_{i}"
            avail = torch.tensor(
                available_actions_from_obs_vector(
                    obs_dict[aid], uav_feat_dim, task_feat_dim, max_visible_tasks, action_dim
                ),
                dtype=probs_all.dtype,
                device=device,
            )
            probs = apply_action_mask_to_probs(probs_all[i], avail, eps_avoid_zero)
            actions[aid] = int(torch.argmax(probs).item())
        return actions, time.perf_counter() - t0

    return policy_fn

def _run_episode(env, policy_fn, seed):
    # one eval episode; return reward / completion / timing metrics
    obs, _ = env.reset(seed=seed)
    done = False
    ep_reward = 0.0
    steps = 0
    infer_time_total = 0.0
    ep_t0 = time.perf_counter()

    while not done:
        actions, infer_sec = policy_fn(obs)
        infer_time_total += infer_sec
        obs, rewards, terminations, truncations, _infos = env.step(actions)
        ep_reward += sum(rewards.values())
        steps += 1
        done = all(terminations[a] or truncations[a] for a in rewards)

    task_stats = env.get_task_stats()
    completion_rate = 100.0 * task_stats["completed"] / task_stats["total"]
    return {
        "episode_reward": ep_reward,
        "episode_length": steps,
        "completion_rate": completion_rate,
        "episode_infer_time_s": infer_time_total,
        "episode_wall_time_s": time.perf_counter() - ep_t0,
        "infer_time_per_step_ms": 1000.0 * infer_time_total / steps,
    }

def parse_args():
    # parse CLI arguments
    parser = argparse.ArgumentParser(description="Inference for trained S³")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument(
        "--weights-dir",
        type=str,
        required=True,
        help="Directory with actor_best.pth and dlbe_best.pth",
    )
    parser.add_argument("--seed", type=int, required=True, help="Training seed used for this run")
    parser.add_argument("--uavs", type=int, required=True)
    parser.add_argument("--tasks", type=int, required=True)
    parser.add_argument("--scale", type=int, default=1, help="Map scale id in 1..6")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "output"),
        help="CSV output directory (created on demand)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="inference",
        help="CSV filename prefix (e.g. inference or eval)",
    )
    return parser.parse_args()

def main():
    # load best policy, run eval episodes, write detail / summary CSV
    args = parse_args()
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg = _build_cfg(Path(args.config), args.uavs, args.tasks, args.scale)
    weights_dir = Path(args.weights_dir)
    policy_fn = _load_policy(weights_dir, cfg, device)
    env = parallel_env(config=cfg, render_mode=None)

    rows = []
    try:
        for ep in range(args.episodes):
            # deterministic per-episode seed derived from training seed
            eval_seed = EVAL_SEED_BASE + ep + args.seed * 1000
            set_seed(eval_seed)
            metrics = _run_episode(env, policy_fn, seed=eval_seed)
            rows.append(
                {
                    "scale": f"scale{args.scale}",
                    "seed": args.seed,
                    "episode_idx": ep,
                    "eval_seed": eval_seed,
                    **metrics,
                }
            )
            print(
                f"[ep {ep}] reward={metrics['episode_reward']:.2f} "
                f"completion={metrics['completion_rate']:.1f}% "
                f"steps={metrics['episode_length']}"
            )
    finally:
        env.close()

    # write per-episode detail and mean/std summary
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"scale{args.scale}_u{args.uavs}_t{args.tasks}_seed{args.seed}"
    detail_path = out_dir / f"{args.prefix}_{tag}_detail.csv"
    summary_path = out_dir / f"{args.prefix}_{tag}_summary.csv"

    with detail_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metric_keys = [
        "episode_reward",
        "completion_rate",
        "episode_length",
        "episode_infer_time_s",
        "episode_wall_time_s",
        "infer_time_per_step_ms",
    ]
    summary = {
        "scale": f"scale{args.scale}",
        "seed": args.seed,
        "samples": len(rows),
    }
    for mk in metric_keys:
        vals = np.array([r[mk] for r in rows], dtype=np.float64)
        summary[f"{mk}_mean"] = f"{np.mean(vals):.4f}"
        summary[f"{mk}_std"] = f"{np.std(vals, ddof=1) if len(vals) > 1 else 0.0:.4f}"

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(f"detail_csv={detail_path.as_posix()}")
    print(f"summary_csv={summary_path.as_posix()}")

if __name__ == "__main__":
    main()
