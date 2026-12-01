"""
Shared training helpers: seed, GAE, masks, schedules, logging, checkpoints.
"""

import os
import pickle
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

def sanitize_numerics(numerics):
    # cast numeric constants to float; YAML / pickle may leave strings
    return {k: float(v) for k, v in numerics.items()}

def compute_gae_advantages(td_deltas, dones, gamma, lmbda):
    # GAE in PyTorch; td_deltas / dones: [T, N]; returns advantages [T, N]
    T, N = td_deltas.shape
    device = td_deltas.device
    advantages = torch.zeros_like(td_deltas, device=device)
    gae = torch.zeros(N, device=device)

    for t in reversed(range(T)):
        gae = gae * (1 - dones[t])  # reset after episode end
        gae = td_deltas[t] + gamma * lmbda * gae
        advantages[t] = gae

    return advantages

def plot_all_metrics(metrics_dict, evaluation_episodes, plots_dir):
    # save a 2x3 training-metrics figure
    if len(evaluation_episodes) == 0:
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'Training Metrics of UAV Task Allocation (Up to Episode {evaluation_episodes[-1]})', fontsize=16)
    axes = axes.flatten()

    x_values = evaluation_episodes
    window_size = min(5, len(x_values))

    for i, (metric_name, values) in enumerate(metrics_dict.items()):
        if i >= 6:
            break
        ax = axes[i]
        values_array = np.array(values)

        if len(values) > window_size:
            smoothed = np.convolve(values_array, np.ones(window_size) / window_size, mode='valid')
            std_values = []
            for j in range(len(values) - window_size + 1):
                std_values.append(np.std(values_array[j:j + window_size]))
            std_values = np.array(std_values)
            smoothed_x = x_values[window_size - 1:]

            ax.plot(smoothed_x, smoothed, '-', linewidth=2, label='Smoothed')
            ax.scatter(x_values, values, alpha=0.3, label='Original')
            ax.fill_between(smoothed_x, smoothed - std_values, smoothed + std_values, alpha=0.2, label='±1 StdDev')
        else:
            ax.plot(x_values, values, 'o-', label='Data')

        ax.set_title(metric_name.replace('_', ' '))
        ax.set_xlabel('Episodes')
        ax.set_ylabel(metric_name.replace('_', ' '))
        ax.grid(True, alpha=0.3)
        ax.legend()

    if len(metrics_dict) < 6:
        fig.delaxes(axes[5])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(plots_dir, 'training_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

def log_message(message, log_file):
    # append one line to training_log.txt
    with open(log_file, "a") as f:
        f.write(message + "\n")

def emit_run_header(log_file, lines):
    # print and append run-header lines
    for line in lines:
        print(line)
        log_message(line, log_file)

def optimizer_state_to_device(optimizer, device):
    # move optimizer state tensors to the training device after load
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def save_model_weights(weights_dir, dlbe, actors, critic, popart, agent_emb_dim, suffix=""):
    # write actor / critic+PopArt / DLBE; suffix="" or "_best"
    torch.save(
        {"actor_shared": actors.state_dict(), "agent_emb_dim": agent_emb_dim},
        os.path.join(weights_dir, f"actor{suffix}.pth"),
    )
    torch.save(
        {"critic": critic.state_dict(), "popart": popart.state_dict()},
        os.path.join(weights_dir, f"critic{suffix}.pth"),
    )
    torch.save(dlbe.state_dict(), os.path.join(weights_dir, f"dlbe{suffix}.pth"))


def save_training_state(weights_dir, episode, best_avg_reward,
                       total_rewards_per_episode, episode_lengths,
                       policy_losses, value_losses, entropies, completions_per_episode,
                       avg_total_rewards_per_50, avg_episode_length_per_50,
                       avg_policy_loss_per_50, avg_value_loss_per_50,
                       avg_entropy_per_50, avg_completion_rate_per_50,
                       evaluation_episodes,
                       dlbe_optim=None, actor_optims=None, critic_optim=None):
    # persist metrics and optional optimizer state for resume
    state = {
        'episode': episode,
        'best_avg_reward': best_avg_reward,
        'total_rewards_per_episode': total_rewards_per_episode,
        'episode_lengths': episode_lengths,
        'policy_losses': policy_losses,
        'value_losses': value_losses,
        'entropies': entropies,
        'completions_per_episode': completions_per_episode,
        'avg_total_rewards_per_50': avg_total_rewards_per_50,
        'avg_episode_length_per_50': avg_episode_length_per_50,
        'avg_policy_loss_per_50': avg_policy_loss_per_50,
        'avg_value_loss_per_50': avg_value_loss_per_50,
        'avg_entropy_per_50': avg_entropy_per_50,
        'avg_completion_rate_per_50': avg_completion_rate_per_50,
        'evaluation_episodes': evaluation_episodes,
    }
    if dlbe_optim is not None and actor_optims is not None and critic_optim is not None:
        state['optimizer_states'] = {
            'dlbe_optim': dlbe_optim.state_dict(),
            'actor_optims': [opt.state_dict() for opt in actor_optims],
            'critic_optim': critic_optim.state_dict(),
        }

    with open(os.path.join(weights_dir, "training_state.pkl"), "wb") as f:
        pickle.dump(state, f)

def load_training_state(weights_dir):
    # load training_state.pkl if present; else None
    state_path = os.path.join(weights_dir, "training_state.pkl")
    if not os.path.exists(state_path):
        return None
    with open(state_path, "rb") as f:
        return pickle.load(f)

def set_seed(seed):
    # seed torch, numpy, and python RNG
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def available_actions_from_obs_vector(obs, uav_feat_dim, task_feat_dim, max_visible_tasks, action_dim):
    # action mask from local obs; idle always on; task slots until remaining_norm < 0
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    task_block = obs[uav_feat_dim:uav_feat_dim + max_visible_tasks * task_feat_dim].reshape(
        max_visible_tasks, task_feat_dim
    )
    visible_count = 0
    for ridx in range(max_visible_tasks):
        if float(task_block[ridx, 3]) < 0.0:
            break
        visible_count += 1
    mask = np.zeros((action_dim,), dtype=np.float32)
    mask[0] = 1.0
    for a in range(1, action_dim):
        mask[a] = 1.0 if a <= visible_count else 0.0
    return mask

def apply_action_mask_to_probs(probs, available_actions, eps_avoid_zero):
    # mask actor probs and renormalize; fall back to uniform over available actions if needed
    eps = float(eps_avoid_zero)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = torch.clamp(probs, min=0.0)
    masked = probs * available_actions
    denom = masked.sum(dim=-1, keepdim=True)
    row_sum = denom.squeeze(-1)
    bad = (~torch.isfinite(row_sum)) | (row_sum <= eps)
    safe_denom = denom.clamp_min(eps)
    out = masked / safe_denom
    if bad.any():
        avail_sum = available_actions.sum(dim=-1, keepdim=True).clamp_min(eps)
        uniform = available_actions / avail_sum
        out = torch.where(bad.unsqueeze(-1), uniform, out)
    return out

def linear_decay_with_warmup(base_value, final_value, progress, warmup_ratio):
    # hold base_value until warmup_ratio; then linearly decay toward final_value
    p = min(1.0, max(0.0, float(progress)))
    w = min(0.99, max(0.0, float(warmup_ratio)))
    if p <= w:
        return float(base_value)
    alpha = (p - w) / max(1e-8, (1.0 - w))
    return float(base_value + alpha * (final_value - base_value))

def state_dict_to_cpu(state_dict):
    # move state_dict tensors to CPU for cross-process pickling
    return {k: v.detach().cpu() for k, v in state_dict.items()}

_THREADS_CONFIGURED = False

def configure_process_threads():
    # limit PyTorch CPU threads in this process; once
    global _THREADS_CONFIGURED
    if _THREADS_CONFIGURED:
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _THREADS_CONFIGURED = True
