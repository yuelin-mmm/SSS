"""
Scale helpers: bounded-length rollouts, periodic parameter sync,
chunked critic forward.
"""

import numpy as np
import torch

def _deterministic_bounded_rollout_start(total_steps, rollout_horizon, base_seed, episode, env_idx, stage_tag):
    # Deterministic start index for a bounded-length rollout window.
    max_start = total_steps - rollout_horizon
    seed_seq = np.random.SeedSequence([
        base_seed,
        episode,
        env_idx,
        stage_tag,
        total_steps,
        rollout_horizon,
    ])
    rng = np.random.default_rng(seed_seq)
    return int(rng.integers(0, max_start + 1))

def bounded_rollout_start(total_steps, rollout_horizon, total_uavs, sync_large_uav_threshold,
                          base_seed, episode, env_idx, stage_tag):
    # Bounded-length rollouts: last horizon steps, or a deterministic window when fleet is large.
    if rollout_horizon <= 0 or total_steps <= rollout_horizon:
        return 0
    if total_uavs >= sync_large_uav_threshold:
        return _deterministic_bounded_rollout_start(
            total_steps, rollout_horizon, base_seed, episode, env_idx, stage_tag
        )
    return total_steps - rollout_horizon

def periodic_parameter_sync(
    cached_model_weights_bytes,
    episode,
    start_episode,
    total_uavs,
    sync_large_uav_threshold,
    model_sync_interval,
    model_sync_switch_ratio,
    total_training_episodes,
):
    # Whether this episode should run periodic parameter sync.
    if cached_model_weights_bytes is None:
        return True
    if total_uavs >= sync_large_uav_threshold:
        progress = (episode - start_episode + 1) / total_training_episodes
        current_interval = 1 if progress >= model_sync_switch_ratio else model_sync_interval
    else:
        current_interval = model_sync_interval
    return ((episode - start_episode) % current_interval == 0)

def chunked_critic_forward(critic, global_batch, actor_probs_t, selected_task_ids_t, critic_time_chunk):
    # Chunked critic forward along the time axis to bound peak memory.
    total_t = actor_probs_t.shape[0]
    if critic_time_chunk <= 0 or total_t <= critic_time_chunk:
        return critic(global_batch, actor_probs_t, selected_task_ids_t)

    value_chunks = []
    for start in range(0, total_t, critic_time_chunk):
        end = min(start + critic_time_chunk, total_t)
        batch_chunk = {
            "uav_states": global_batch["uav_states"][start:end],
            "task_states": global_batch["task_states"][start:end],
            "visibility": global_batch["visibility"][start:end],
        }
        value_chunks.append(
            critic(batch_chunk, actor_probs_t[start:end], selected_task_ids_t[start:end])
        )
    return torch.cat(value_chunks, dim=0)
