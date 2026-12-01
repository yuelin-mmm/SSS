"""
Render a greedy rollout GIF + 0/25/75/100% screenshots from a checkpoint.

Defaults to the shipped scale-1 example. Same weights contract as run_inference
(actor_best.pth + dlbe_best.pth), so it also works on your own training runs.

Examples:
  python run_demo.py
  python run_demo.py --weights-dir results/SSS/run0/weights \\
      --seed 22 --uavs 5 --tasks 50 --scale 1 --out results/SSS/run0/demo.gif
"""

import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT))

from envs.uav_task_allocation import parallel_env  # noqa: E402
from run_inference import EVAL_SEED_BASE, _build_cfg, _load_policy  # noqa: E402
from train.utils import set_seed  # noqa: E402

DEFAULT_WEIGHTS = ROOT / "results" / "example_scale1" / "weights"
DEFAULT_OUT = ROOT / "results" / "example_scale1" / "demo.gif"
SNAPSHOT_PCTS = (0, 25, 75, 100)

def _world_to_px(xy, scale_px, offset):
    p = xy * scale_px + offset
    return int(p[0]), int(p[1])

def save_frame_png(env, out_path, screen_size=900, margin_px=48):
    # offscreen draw matching README colors (+ soft perception fill)
    try:
        import pygame
    except ImportError as exc:
        raise ImportError("pygame is required for demo rendering (pip install pygame)") from exc

    pygame.init()
    screen = pygame.Surface((screen_size, screen_size))
    screen.fill((255, 255, 255))

    world_cfg = env.cfg["world"]
    x_min, x_max = float(world_cfg["x_min"]), float(world_cfg["x_max"])
    y_min, y_max = float(world_cfg["y_min"]), float(world_cfg["y_max"])
    span = max(x_max - x_min, y_max - y_min, 1.0)
    inner = screen_size - 2 * margin_px
    scale_px = inner / span
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    offset = np.array(
        [screen_size / 2.0 - cx * scale_px, screen_size / 2.0 - cy * scale_px],
        dtype=np.float64,
    )

    world = env.world
    obs_r = float(env.perception_radius)

    for i, task in enumerate(world.all_tasks):
        status_code = int(world._task_status[i])
        if status_code == -1:
            continue
        pos = _world_to_px(world._task_positions[i], scale_px, offset)
        colors = {
            0: (255, 128, 0),    # pending
            1: (255, 0, 0),      # assigned
            2: (128, 128, 128),  # completed
            3: (128, 0, 128),    # expired
        }
        color = colors.get(status_code, (0, 0, 0))
        radius = max(4, int(getattr(task, "size", 0.15) * scale_px))
        pygame.draw.circle(screen, color, pos, radius)

    for i, agent in enumerate(world.agents):
        pos = _world_to_px(world._uav_positions[i], scale_px, offset)
        status_code = int(world._uav_status[i])
        uav_colors = {
            0: (255, 255, 0),   # idle
            1: (0, 255, 0),     # busy
            2: (0, 0, 255),     # charging
        }
        color = uav_colors.get(status_code, (0, 0, 0))
        radius_px = int(obs_r * scale_px)
        if radius_px > 0:
            surface = pygame.Surface((radius_px * 2, radius_px * 2), pygame.SRCALPHA)
            pygame.draw.circle(surface, (150, 180, 230, 50), (radius_px, radius_px), radius_px)
            screen.blit(surface, (pos[0] - radius_px, pos[1] - radius_px))
        uav_r = max(9, int(getattr(agent, "size", 0.2) * scale_px * 1.35))
        pygame.draw.circle(screen, color, pos, uav_r)

    pygame.draw.rect(screen, (72, 72, 72), screen.get_rect(), width=3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(screen, str(out_path))
    pygame.quit()

def _rollout_length(env, policy_fn, eval_seed, max_steps):
    # measure episode length under the same seed / policy
    set_seed(eval_seed)
    obs, _ = env.reset(seed=eval_seed)
    done = False
    step = 0
    while not done and step < max_steps:
        actions, _ = policy_fn(obs)
        obs, _, term, trunc, _ = env.step(actions)
        step += 1
        done = all(term[a] or trunc[a] for a in term)
    return step

def _snapshot_schedule(episode_len):
    # map 0/25/75/100% onto (pct, step); if steps collide, keep the later pct label
    t = max(int(episode_len), 0)
    step_to_pct = {}
    for pct in SNAPSHOT_PCTS:
        step_to_pct[int(round(t * (pct / 100.0)))] = pct
    return step_to_pct

def parse_args():
    p = argparse.ArgumentParser(description="Render SSS demo GIF + progress screenshots")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "config.yaml"))
    p.add_argument("--weights-dir", type=str, default=str(DEFAULT_WEIGHTS))
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--uavs", type=int, default=5)
    p.add_argument("--tasks", type=int, default=50)
    p.add_argument("--scale", type=int, default=1)
    p.add_argument("--episode-idx", type=int, default=0)
    p.add_argument("--steps", type=int, default=500, help="Max env steps (episode usually ends earlier)")
    p.add_argument("--every", type=int, default=2, help="GIF: save every N env steps")
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    p.add_argument(
        "--snapshots-dir",
        type=str,
        default="",
        help="Directory for 0/25/75/100%% PNGs (default: <out-dir>/snapshots)",
    )
    p.add_argument("--keep-frames", action="store_true")
    p.add_argument("--no-gif", action="store_true", help="Only write screenshots")
    return p.parse_args()

def main():
    args = parse_args()
    if not args.no_gif:
        try:
            import imageio.v2 as imageio
        except ImportError as exc:
            raise ImportError("imageio is required for demo GIF (pip install imageio)") from exc
    else:
        imageio = None

    import torch

    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg = _build_cfg(Path(args.config), args.uavs, args.tasks, args.scale)
    policy_fn = _load_policy(Path(args.weights_dir), cfg, device)
    env = parallel_env(config=cfg, render_mode=None)

    eval_seed = EVAL_SEED_BASE + args.episode_idx + args.seed * 1000
    out_path = Path(args.out)
    snap_dir = (
        Path(args.snapshots_dir)
        if args.snapshots_dir
        else (out_path.parent / "snapshots")
    )
    frame_dir = out_path.parent / f"_demo_frames_{out_path.stem}"

    try:
        print(
            f"weights={Path(args.weights_dir).as_posix()} "
            f"seed={args.seed} episode_idx={args.episode_idx} eval_seed={eval_seed}"
        )
        episode_len = _rollout_length(env, policy_fn, eval_seed, int(args.steps))
        step_to_pct = _snapshot_schedule(episode_len)
        print(
            f"episode_len={episode_len} snapshots="
            + ",".join(f"{pct}%@step{step}" for step, pct in sorted(step_to_pct.items()))
        )

        set_seed(eval_seed)
        obs, _ = env.reset(seed=eval_seed)

        if not args.no_gif:
            frame_dir.mkdir(parents=True, exist_ok=True)
            for old in frame_dir.glob("*.png"):
                old.unlink()

        frame_paths = []
        snap_paths = []

        def maybe_save_snapshot(step):
            pct = step_to_pct.get(step)
            if pct is None:
                return
            path = snap_dir / f"snapshot_{pct:03d}pct.png"
            save_frame_png(env, path)
            snap_paths.append(path)
            print(f"wrote {path.as_posix()} (step={step})")

        maybe_save_snapshot(0)
        if not args.no_gif:
            path0 = frame_dir / "frame_0000.png"
            save_frame_png(env, path0)
            frame_paths.append(path0)

        done = False
        step = 0
        every = max(1, int(args.every))
        while not done and step < int(args.steps):
            actions, _ = policy_fn(obs)
            obs, _, term, trunc, _ = env.step(actions)
            step += 1
            done = all(term[a] or trunc[a] for a in term)
            maybe_save_snapshot(step)
            if not args.no_gif and (step % every == 0 or step == episode_len or done):
                path = frame_dir / f"frame_{step:04d}.png"
                save_frame_png(env, path)
                frame_paths.append(path)

        if not args.no_gif:
            duration = 1.0 / max(float(args.fps), 1e-3)
            frames = [imageio.imread(p) for p in frame_paths]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(out_path, frames, duration=duration, loop=0)
            print(f"gif_frames={len(frame_paths)} every={every} fps={args.fps}")
            print(f"wrote {out_path.as_posix()}")
            if not args.keep_frames:
                for p in frame_paths:
                    p.unlink(missing_ok=True)
                try:
                    frame_dir.rmdir()
                except OSError:
                    pass

        print(f"snapshots={len(snap_paths)} dir={snap_dir.as_posix()}")
    finally:
        env.close()

if __name__ == "__main__":
    main()
