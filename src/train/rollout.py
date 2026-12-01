"""
Parallel episode workers and trajectory collection.
"""

import pickle
import numpy as np
import torch

from envs.uav_task_allocation import parallel_env
from scale import bounded_rollout_start
from separate import DynamicLocalBipartiteEncoder, IdentityAwareSharedActor
from train.utils import (
    apply_action_mask_to_probs,
    available_actions_from_obs_vector,
    configure_process_threads,
    sanitize_numerics,
    set_seed,
    state_dict_to_cpu,
)

WORKER_RUNTIME_CACHE = {}

# worker model cache
def create_and_load_models(model_weights, total_uavs, uav_feat_dim, task_feat_dim,
                            hidden_dim_dlbe, max_visible_tasks, action_dim, hidden_dim_actor, numerics):
    # build worker-side DLBE + ISA and load pickled weights
    dlbe_weight, actor_weight = pickle.loads(model_weights)

    dlbe_module = DynamicLocalBipartiteEncoder(
        uav_feat_dim, task_feat_dim, hidden_dim_dlbe, max_visible_tasks, numerics
    )
    dlbe_module.load_state_dict(dlbe_weight)
    dlbe_module.eval()

    shared_actor = IdentityAwareSharedActor(
        hidden_dim_dlbe,
        hidden_dim_actor,
        action_dim,
        total_uavs,
        actor_weight["agent_emb_dim"],
    )
    shared_actor.load_state_dict(actor_weight["actor_shared"])
    shared_actor.eval()
    return dlbe_module, shared_actor

def load_weights_into_models(model_weights, dlbe_module, shared_actor):
    # refresh weights on cached worker models; no need to rebuild modules
    dlbe_weight, actor_weight = pickle.loads(model_weights)
    dlbe_module.load_state_dict(dlbe_weight)
    dlbe_module.eval()
    shared_actor.load_state_dict(actor_weight["actor_shared"])
    shared_actor.eval()

def run_single_env_process(args):
    # worker: run one full episode and return trajectory buffers
    env_idx, episode, config_bytes, model_weights = args
    cfg = pickle.loads(config_bytes)
    configure_process_threads()

    uav_config = cfg['uav']
    obs_config = cfg['observation']
    train_config = cfg['train']
    params_config = cfg['params']

    base_seed = params_config['seed']
    worker_seed = base_seed + env_idx + episode * 10000
    set_seed(worker_seed)

    hidden_dim_actor = train_config['hidden_dim_actor']
    hidden_dim_dlbe = train_config['hidden_dim_dlbe']
    rollout_horizon = train_config['rollout_horizon']
    sync_large_uav_threshold = train_config['sync_large_uav_threshold']
    numerics = sanitize_numerics(train_config["numerics"])

    total_uavs = uav_config['num_uavs']
    max_visible_tasks = obs_config['max_visible_tasks']
    uav_feat_dim = obs_config['uav_feat_dim']
    task_feat_dim = obs_config['task_feat_dim']
    action_dim = max_visible_tasks + 1

    cache_key = config_bytes
    runtime = WORKER_RUNTIME_CACHE.get(cache_key)
    if runtime is None:
        # create and load models
        dlbe, actors = create_and_load_models(
            model_weights, total_uavs, uav_feat_dim, task_feat_dim,
            hidden_dim_dlbe, max_visible_tasks, action_dim, hidden_dim_actor, numerics
        )
        runtime = {
            "dlbe": dlbe,
            "actors": actors,
            "agent_list": [f"uav_{i}" for i in range(total_uavs)],
            "env": parallel_env(config=cfg),
        }
        WORKER_RUNTIME_CACHE[cache_key] = runtime
    else:
        # refresh weights on cached worker models; no need to rebuild modules
        load_weights_into_models(model_weights, runtime["dlbe"], runtime["actors"])

    dlbe = runtime["dlbe"]
    actors = runtime["actors"]
    agent_list = runtime["agent_list"]
    env = runtime["env"]
    obs, _ = env.reset(seed=worker_seed)

    buffers = [{
        'states': [],
        'actions': [],
        'rewards': [],
        'dones': [],
        'action_probs': [],
        'selected_task_global_ids': [],
        'available_actions': [],
    } for _ in range(total_uavs)]
    states_buf = [buf['states'] for buf in buffers]
    actions_buf = [buf['actions'] for buf in buffers]
    rewards_buf = [buf['rewards'] for buf in buffers]
    dones_buf = [buf['dones'] for buf in buffers]
    action_probs_buf = [buf['action_probs'] for buf in buffers]
    selected_task_ids_buf = [buf['selected_task_global_ids'] for buf in buffers]
    available_actions_buf = [buf['available_actions'] for buf in buffers]

    global_uav_states_buffer = []
    global_task_states_buffer = []
    global_visibility_buffer = []
    terminated = False
    ep_reward = 0.0
    step = 0

    while not terminated:
        # get global state for critic
        global_state = env.get_global_state_for_critic()
        global_uav_states_buffer.append(global_state['uav_states'])
        global_task_states_buffer.append(global_state['task_states'])
        global_visibility_buffer.append(global_state['visibility'])

        action_probs_list = []
        sampled_actions = [0] * total_uavs
        # batch DLBE + ISA forward over all UAVs
        obs_mat = torch.tensor(
            np.stack([obs[aid] for aid in agent_list], axis=0),
            dtype=torch.float,
            device=next(dlbe.parameters()).device,
        )  # [M, obs_dim]
        with torch.inference_mode():
            z_all, _ = dlbe(obs_mat)  # [M, hidden_dim_dlbe]
            agent_ids_t = torch.arange(total_uavs, dtype=torch.long, device=z_all.device)
            probs_all = actors(z_all, agent_ids_t)  # [M, action_dim]
            for i in range(total_uavs):
                probs = probs_all[i]
                avail_np = available_actions_from_obs_vector(
                    obs[agent_list[i]], uav_feat_dim, task_feat_dim, max_visible_tasks, action_dim
                )
                avail_t = torch.tensor(avail_np, dtype=probs.dtype, device=probs.device)
                probs = apply_action_mask_to_probs(
                    probs.unsqueeze(0), avail_t.unsqueeze(0), numerics["eps_avoid_zero"]
                ).squeeze(0)
                action = torch.multinomial(probs, num_samples=1).item()
                sampled_actions[i] = action
                action_probs_list.append(probs.detach().cpu().numpy())
        actions = dict(zip(agent_list, sampled_actions))

        next_obs, rewards, terminations, truncations, infos = env.step(actions)
        done_flags = [bool(terminations[aid] or truncations[aid]) for aid in agent_list]

        for i, aid in enumerate(agent_list):
            info_i = infos.get(aid)
            visible_task_indices = info_i.get('visible_task_indices', []) if info_i is not None else []
            chosen_action = sampled_actions[i]
            if chosen_action > 0 and chosen_action <= len(visible_task_indices):
                selected_task_global_id = int(visible_task_indices[chosen_action - 1])
            else:
                selected_task_global_id = -1

            states_buf[i].append(obs[aid])
            actions_buf[i].append(chosen_action)
            rewards_buf[i].append(rewards[aid])
            dones_buf[i].append(float(done_flags[i]))
            action_probs_buf[i].append(action_probs_list[i])
            selected_task_ids_buf[i].append(selected_task_global_id)
            avail_np = available_actions_from_obs_vector(
                obs[aid], uav_feat_dim, task_feat_dim, max_visible_tasks, action_dim
            )
            available_actions_buf[i].append(avail_np)

        obs = next_obs
        ep_reward += sum(rewards.values())
        step += 1
        terminated = all(done_flags)

    final_task_stats = env.get_task_stats()
    completion_rate = final_task_stats["completed"] / final_task_stats["total"]

    # bounded-length rollouts
    start_t = bounded_rollout_start(
        total_steps=step,
        rollout_horizon=rollout_horizon,
        total_uavs=total_uavs,
        sync_large_uav_threshold=sync_large_uav_threshold,
        base_seed=base_seed,
        episode=episode,
        env_idx=env_idx,
        stage_tag=1,
    )
    if start_t > 0:
        global_uav_states_buffer = global_uav_states_buffer[start_t:]
        global_task_states_buffer = global_task_states_buffer[start_t:]
        global_visibility_buffer = global_visibility_buffer[start_t:]
        for i in range(total_uavs):
            for key in ['states', 'actions', 'rewards', 'dones', 'action_probs', 'selected_task_global_ids', 'available_actions']:
                buffers[i][key] = buffers[i][key][start_t:]

    # pack buffers as numpy for cheaper IPC
    for i in range(len(buffers)):
        buffers[i]['states'] = np.asarray(buffers[i]['states'], dtype=np.float32)
        buffers[i]['actions'] = np.asarray(buffers[i]['actions'], dtype=np.int64)
        buffers[i]['rewards'] = np.asarray(buffers[i]['rewards'], dtype=np.float32)
        buffers[i]['dones'] = np.asarray(buffers[i]['dones'], dtype=np.float32)
        buffers[i]['action_probs'] = np.asarray(buffers[i]['action_probs'], dtype=np.float32)
        buffers[i]['selected_task_global_ids'] = np.asarray(buffers[i]['selected_task_global_ids'], dtype=np.int64)
        buffers[i]['available_actions'] = np.asarray(buffers[i]['available_actions'], dtype=np.float32)

    packed_global_states = {
        'uav_states': np.asarray(global_uav_states_buffer, dtype=np.float32),
        'task_states': np.asarray(global_task_states_buffer, dtype=np.float32),
        'visibility': np.asarray(global_visibility_buffer, dtype=np.bool_),
    }

    return {
        'buffers': buffers,
        'global_states_buffer': packed_global_states,
        'ep_reward': ep_reward,
        'episode_length': step,
        'completion_rate': completion_rate,
    }

def collect_parallel_trajectories(
    executor,
    episode,
    cfg,
    dlbe,
    actors,
    num_parallel_envs,
    model_weights_bytes=None,
    refresh_model_weights=True,
):
    # dispatch episode jobs to workers; gather trajectories
    config_bytes = pickle.dumps(cfg)

    if refresh_model_weights or model_weights_bytes is None:
        # serialize CPU weights for spawn-safe periodic parameter sync
        current_dlbe_params = state_dict_to_cpu(dlbe.state_dict())
        current_actor_params = {
            "actor_shared": state_dict_to_cpu(actors.state_dict()),
            "agent_emb_dim": actors.agent_emb_dim,
        }
        model_weights_bytes = pickle.dumps((current_dlbe_params, current_actor_params))

    # submit by env_idx; gather order stays deterministic
    future_by_idx = {}
    for i in range(num_parallel_envs):
        future_by_idx[i] = executor.submit(
            run_single_env_process,
            (i, episode, config_bytes, model_weights_bytes),
        )
    all_env_data = [future_by_idx[i].result() for i in range(num_parallel_envs)]

    ep_rewards = [env_data['ep_reward'] for env_data in all_env_data]
    ep_lengths = [env_data['episode_length'] for env_data in all_env_data]
    ep_completions = [env_data['completion_rate'] for env_data in all_env_data]

    return all_env_data, ep_rewards, ep_lengths, ep_completions, model_weights_bytes
