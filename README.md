# S³ (Separate, Sparse, Scale)

*A Scalable Multi-agent Reinforcement Learning Framework for Large-Scale Heterogeneous UAV Task Allocation* (ICONIP 2026).

🔗 Paper: [https://link.springer.com/chapter/10.1007/978-981-92-8140-4_17](https://link.springer.com/chapter/10.1007/978-981-92-8140-4_17)

## 📦 Layout

```text
SSS/
  configs/config.yaml     # default hyperparams and scale maps
  requirements.txt        # Python deps
  src/
    config_loader.py      # yaml -> algorithm kwargs
    separate/             # Separate: DLBE + IdentityAwareSharedActor
    sparse/               # Sparse: UTCG / UUCG / SparseCritic
    scale/                # Scale: bounded-length rollouts, periodic parameter sync, chunked critic forward
    train/                # PopArt, workers, PPO update, loop
    envs/uav_task_allocation.py
  run_train.py            # training CLI
  run_inference.py        # eval best checkpoint, write CSV
  run_demo.py             # greedy rollout GIF from a checkpoint
  results/example_scale1/ # shipped scale-1 demo bundle (weights + eval + GIF)
```

Training logs / checkpoints go under `results/`. Inference CSVs go under `output/` (unless you point them at the example folder).

## 🎬 Demo (scale-1 example)

Shipped under `results/example_scale1/`:

| File | Role |
|------|------|
| `weights/` | `actor_best.pth` + `dlbe_best.pth` (scale-1, seed 12, 3000-ep train) |
| `plots/training_metrics.png` | training curves |
| `eval_scale1_u5_t50_seed12_summary.csv` | 100-episode greedy eval summary |
| `demo.gif` | episode visualization (4 fps) |
| `snapshots/snapshot_{000,025,075,100}pct.png` | stills at 0% / 25% / 75% / 100% of that episode |

Minimal demo bundle for inference / GIF / screenshots. Resume still needs a full self-trained `results/SSS/run{K}/weights/` (last `*.pth` + `training_state.pkl`).

<p align="center">
  <img src="results/example_scale1/demo.gif" width="320" alt="scale-1 demo" />
</p>

<div align="center">
  <table>
    <tr>
      <td align="center"><img src="results/example_scale1/snapshots/snapshot_000pct.png" width="180" /></td>
      <td align="center"><img src="results/example_scale1/snapshots/snapshot_025pct.png" width="180" /></td>
      <td align="center"><img src="results/example_scale1/snapshots/snapshot_075pct.png" width="180" /></td>
      <td align="center"><img src="results/example_scale1/snapshots/snapshot_100pct.png" width="180" /></td>
    </tr>
    <tr>
      <td align="center">0%</td>
      <td align="center">25%</td>
      <td align="center">75%</td>
      <td align="center">100%</td>
    </tr>
  </table>
</div>

### Render colors

| Entity | Status | Color |
|--------|--------|-------|
| UAV | Idle | 🟡 |
| UAV | Busy | 🟢 |
| UAV | Charging | 🔵 |
| Task | Pending | 🟠 |
| Task | Assigned | 🔴 |
| Task | Completed | ⚪ |
| Task | Expired | 🟣 |

```bash
python run_demo.py
python run_inference.py \
  --weights-dir results/example_scale1/weights \
  --seed 12 --uavs 5 --tasks 50 --scale 1 --episodes 100 \
  --output-dir results/example_scale1 --prefix eval
```

`run_demo.py` uses the same checkpoint contract as inference, so it also works on your own runs:

```bash
python run_demo.py --weights-dir results/SSS/run0/weights \
  --seed 22 --uavs 5 --tasks 50 --scale 1 \
  --out results/SSS/run0/demo.gif
```

## ⚙️ Install

```bash
pip install -r requirements.txt
pip install torch   # or follow https://pytorch.org/get-started/locally/
```

`requirements.txt` includes PettingZoo / Gymnasium / **mpe2** (env core) plus **pygame** / **imageio** for `run_demo.py`. Torch is installed separately for the right CUDA/CPU build.

## 🗂️ Config

Edit [`configs/config.yaml`](configs/config.yaml). CLI flags override yaml when given.

### Scale table

| scale | UAVs | tasks | map bounds (approx.) | train episodes |
|-------|------|-------|----------------------|----------------|
| 1     | 5    | 50    | [-35, 35]            | 3000           |
| 2     | 10   | 100   | [-50, 50]            | 4000           |
| 3     | 20   | 200   | [-70, 70]            | 5000           |
| 4     | 50   | 500   | [-110, 110]          | 6000           |
| 5     | 100  | 1000  | [-160, 160]          | 8000           |
| 6     | 200  | 2000  | [-195, 195]          | 10000          |

Suggested training seeds: `{12, 22, 32, 42, 52}`.

## 🚀 Train

```bash
python run_train.py --seed 22 --uavs 5 --tasks 50 --scale 1 --episodes 3000
python run_train.py --seed 22 --uavs 5 --tasks 50 --scale 1 --episodes 50 --num_envs 1   # smoke
python run_train.py --seed 22 --uavs 5 --tasks 50 --scale 1 --episodes 3000 --resume_runid 0
```

Useful flags: `--device cuda|cpu`, `--num_envs 3`, `--mc` / `--ml` (edge caps).

Resume (`--resume_runid N`) continues `results/SSS/run{N}/` and needs a complete `weights/` folder: `dlbe.pth`, `actor.pth`, `critic.pth` (with PopArt), and `training_state.pkl` (with optimizer states). Missing any of these fails loudly. Keep the same `--seed` / `--uavs` / `--tasks` / `--scale` as the original run.

Each run writes to:

```text
results/SSS/run{K}/
  logs/training_log.txt
  plots/
  weights/          # actor_best.pth, dlbe_best.pth, critic_best.pth, training_state.pkl, ...
```

## 📊 Inference

Point `--weights-dir` at a finished run’s `weights/` folder (needs `actor_best.pth` + `dlbe_best.pth`). Policy is deterministic argmax with action masking. Match CLI size to the checkpoint (`--uavs` must equal the actor’s agent-embedding table).

```bash
python run_inference.py \
  --weights-dir results/SSS/run0/weights \
  --seed 22 --uavs 5 --tasks 50 --scale 1 --episodes 100

python run_inference.py \
  --weights-dir results/example_scale1/weights \
  --seed 12 --uavs 5 --tasks 50 --scale 1 --episodes 2   # smoke
```

Eval env reset seed: `100000 + episode_idx + seed * 1000` (same schedule as the paper).

Default outputs: `output/{prefix}_scale{S}_u{U}_t{T}_seed{seed}_{detail,summary}.csv` (`--prefix` defaults to `inference`).

## 📚 Citation

If you use this code, please cite:

```bibtex
@InProceedings{Ma2027SSS,
  author    = {Ma, Yuelin and Zhang, Zeren and Chen, Hao and Fan, Guoliang},
  title     = {Separate, Sparse, Scale: A Scalable Multi-agent Reinforcement Learning Framework for Large-Scale Heterogeneous UAV Task Allocation},
  booktitle = {Neural Information Processing},
  series    = {Communications in Computer and Information Science},
  volume    = {3202},
  year      = {2027},
  publisher = {Springer},
  address   = {Singapore},
  doi       = {10.1007/978-981-92-8140-4_17},
  url       = {https://doi.org/10.1007/978-981-92-8140-4_17}
}
```
