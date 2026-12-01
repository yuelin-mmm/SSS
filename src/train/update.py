"""
MAPPO update: GAE + clipped PPO with PopArt critic targets.
"""

import numpy as np
import torch
import torch.nn.functional as F

from scale import chunked_critic_forward
from train.utils import (
    apply_action_mask_to_probs,
    compute_gae_advantages,
    linear_decay_with_warmup,
)

def update_models(all_env_data, actors, critic, dlbe, popart,
                  actor_optims, critic_optim, dlbe_optim, cfg, device, total_uavs, episode):
    # PPO / MAPPO-style update from aggregated rollouts
    train_cfg = cfg['train']
    gamma = train_cfg['gamma']
    lmbda = train_cfg['lmbda']
    eps_clip = train_cfg['eps_clip']
    entropy_coef = train_cfg['entropy_coef']
    critic_time_chunk = train_cfg['critic_time_chunk']
    eps_avoid_zero = train_cfg["numerics"]["eps_avoid_zero"]

    # entropy / clip schedules
    total_episodes = cfg['params']['total_episodes']
    progress = episode / total_episodes
    entropy_coef = linear_decay_with_warmup(
        entropy_coef, train_cfg['entropy_coef_final'], progress, train_cfg['schedule_warmup_ratio']
    )
    eps_clip = linear_decay_with_warmup(
        eps_clip, train_cfg['eps_clip_final'], progress, train_cfg['schedule_warmup_ratio']
    )
    grad_clip_norm = train_cfg['grad_clip_norm']

    # per-env GAE / returns, then concatenate
    all_values_norm_list = []  # [T, N]
    all_td_targets_list = []  # [T, N]
    all_advantages_list = []  # [T, N]

    # per-UAV actor update buffers
    all_actor_raw_states = [[] for _ in range(total_uavs)]
    all_actor_actions = [[] for _ in range(total_uavs)]
    all_actor_old_probs = [[] for _ in range(total_uavs)]
    all_actor_available_actions = [[] for _ in range(total_uavs)]

    for env_data in all_env_data:
        # get per-env buffers and global states
        buffers = env_data['buffers']
        global_states = env_data['global_states_buffer']
        global_uav_states = global_states['uav_states']
        global_task_states = global_states['task_states']
        global_visibility = global_states['visibility']
        T = global_uav_states.shape[0]
        if T == 0:
            continue

        selected_task_ids_np = np.stack([buffers[i]['selected_task_global_ids'] for i in range(total_uavs)], axis=1)
        selected_task_ids_t = torch.from_numpy(selected_task_ids_np).long().to(device)  # [T, N]

        # critic values V(s); returns [T, N]
        uav_states = torch.from_numpy(global_uav_states).float().to(device)
        task_states = torch.from_numpy(global_task_states).float().to(device)
        visibility = torch.from_numpy(global_visibility).to(device=device, dtype=torch.bool)

        # get per-UAV actor update buffers
        actor_states_np = np.stack([buffers[i]['states'] for i in range(total_uavs)], axis=1)
        actor_actions_np = np.stack([buffers[i]['actions'] for i in range(total_uavs)], axis=1)
        actor_probs_np = np.stack([buffers[i]['action_probs'] for i in range(total_uavs)], axis=1)
        actor_available_np = np.stack([buffers[i]['available_actions'] for i in range(total_uavs)], axis=1)
        rewards_np = np.stack([buffers[i]['rewards'] for i in range(total_uavs)], axis=1)
        dones_np = np.stack([buffers[i]['dones'] for i in range(total_uavs)], axis=1)

        # convert to tensors and move to device
        actor_states_t = torch.from_numpy(actor_states_np).float().to(device)  # [T, N, obs_dim]
        actor_actions_t = torch.from_numpy(actor_actions_np).long().to(device)  # [T, N]
        actor_probs_t = torch.from_numpy(actor_probs_np).float().to(device)  # [T, N, A]
        actor_available_t = torch.from_numpy(actor_available_np).float().to(device)  # [T, N, A]
        rewards_t = torch.from_numpy(rewards_np).float().to(device)  # [T, N]
        dones_t = torch.from_numpy(dones_np).float().to(device)  # [T, N]

        global_batch = {'uav_states': uav_states, 'task_states': task_states, 'visibility': visibility}
        # chunked critic forward
        values_norm = chunked_critic_forward(
            critic, global_batch, actor_probs_t, selected_task_ids_t, critic_time_chunk
        )
        all_values_norm_list.append(values_norm)
        values_denorm = popart.denormalize_tensor(values_norm)

        # next V(s) via temporal shift; skip extra critic forward
        if T > 1:
            next_values_norm = torch.cat([values_norm[1:], torch.zeros_like(values_norm[:1])], dim=0).detach()
        else:
            next_values_norm = torch.zeros_like(values_norm)
        next_values_denorm = popart.denormalize_tensor(next_values_norm)

        # TD targets and GAE advantages
        td_target = rewards_t + gamma * next_values_denorm * (1 - dones_t)
        td_delta = td_target - values_denorm.detach()
        advantages = compute_gae_advantages(
            td_deltas=td_delta,
            dones=dones_t,
            gamma=gamma,
            lmbda=lmbda,
        )

        all_td_targets_list.append(td_target)
        all_advantages_list.append(advantages)

        # collect per-UAV policy update buffers
        for i in range(total_uavs):
            all_actor_raw_states[i].append(actor_states_t[:, i, :])
            all_actor_actions[i].append(actor_actions_t[:, i])
            all_actor_old_probs[i].append(actor_probs_t[:, i, :])
            all_actor_available_actions[i].append(actor_available_t[:, i, :])

    if not all_values_norm_list:
        return 0.0, 0.0, 0.0

    # concatenate all env windows into one update batch
    big_values_norm = torch.cat(all_values_norm_list, dim=0)  # [Total_T, N]
    big_td_targets = torch.cat(all_td_targets_list, dim=0)  # [Total_T, N]

    # critic update; PopArt-normalized targets
    target_norm = popart(big_td_targets.detach(), train=True)
    critic_loss = F.mse_loss(big_values_norm, target_norm.detach())
    critic_optim.zero_grad()
    critic_loss.backward()
    critic_optim.step()

    # actor and DLBE update
    dlbe_optim.zero_grad()
    for opt in actor_optims:
        opt.zero_grad()

    actor_states_concat = []
    actor_actions_concat = []
    actor_old_probs_concat = []
    actor_available_concat = []
    actor_advantages_concat = []
    actor_state_lengths = []
    shared_ids = []
    for i in range(total_uavs):
        # concatenate per-UAV buffers
        raw_states_i = torch.cat(all_actor_raw_states[i], dim=0)  # [Total_T_i, obs_dim]
        actions_i = torch.cat(all_actor_actions[i], dim=0)  # [Total_T_i]
        old_probs_i = torch.cat(all_actor_old_probs[i], dim=0)  # [Total_T_i, action_dim]
        available_i = torch.cat(all_actor_available_actions[i], dim=0)  # [Total_T_i, action_dim]
        advantages_i = torch.cat([adv[:, i] for adv in all_advantages_list], dim=0).unsqueeze(1)  # [Total_T_i, 1]
        adv_mean = advantages_i.mean()
        adv_std = advantages_i.std(unbiased=False).clamp_min(eps_avoid_zero)
        advantages_i = (advantages_i - adv_mean) / adv_std

        actor_states_concat.append(raw_states_i)
        actor_actions_concat.append(actions_i)
        actor_old_probs_concat.append(old_probs_i)
        actor_available_concat.append(available_i)
        actor_advantages_concat.append(advantages_i)
        actor_state_lengths.append(raw_states_i.size(0))
        shared_ids.append(
            torch.full((raw_states_i.size(0),), i, dtype=torch.long, device=device)
        )

    # concatenate all per-UAV buffers and encode with DLBE
    all_actor_states_cat = torch.cat(actor_states_concat, dim=0)
    all_encoded_states_cat, _ = dlbe(all_actor_states_cat)
    encoded_states_by_actor = torch.split(all_encoded_states_cat, actor_state_lengths, dim=0)

    shared_states_t = torch.cat(encoded_states_by_actor, dim=0)
    shared_actions_t = torch.cat(actor_actions_concat, dim=0)
    shared_old_probs_t = torch.cat(actor_old_probs_concat, dim=0)
    shared_available_t = torch.cat(actor_available_concat, dim=0)
    shared_advs_t = torch.cat(actor_advantages_concat, dim=0)
    shared_ids_t = torch.cat(shared_ids, dim=0)

    # compute actor probs and apply action mask
    new_probs = actors(shared_states_t, shared_ids_t)
    new_probs = apply_action_mask_to_probs(new_probs, shared_available_t, eps_avoid_zero)
    log_probs = torch.log(new_probs.gather(1, shared_actions_t.unsqueeze(1)) + eps_avoid_zero)
    old_log_probs = torch.log(shared_old_probs_t.gather(1, shared_actions_t.unsqueeze(1)) + eps_avoid_zero).detach()

    ratio = torch.exp(log_probs - old_log_probs)
    surr1 = ratio * shared_advs_t
    surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * shared_advs_t
    actor_loss = -torch.min(surr1, surr2).mean()

    # compute entropy loss
    avg_entropy = 0.0
    if entropy_coef > 0:
        entropy = -(new_probs * torch.log(new_probs + eps_avoid_zero)).sum(dim=1).mean()
        actor_loss = actor_loss - entropy_coef * entropy
        avg_entropy = entropy.item()

    # single backward pass for DLBE and ISA
    actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(dlbe.parameters(), grad_clip_norm)
    torch.nn.utils.clip_grad_norm_(actors.parameters(), grad_clip_norm)
    dlbe_optim.step()
    for opt in actor_optims:
        opt.step()

    return critic_loss.item(), actor_loss.item(), avg_entropy
