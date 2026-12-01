"""
Training loop: setup, resume, collect, update, checkpoint.
"""

import os
import time
import numpy as np
import torch
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

from scale import periodic_parameter_sync
from separate import DynamicLocalBipartiteEncoder, IdentityAwareSharedActor
from sparse import SparseCritic
from train.popart import PopArt
from train.rollout import collect_parallel_trajectories
from train.update import update_models
from train.utils import (
    configure_process_threads,
    emit_run_header,
    load_training_state,
    log_message,
    optimizer_state_to_device,
    plot_all_metrics,
    sanitize_numerics,
    save_model_weights,
    save_training_state,
    set_seed,
)

def main(cfg):
    # print loaded config contents
    print("LOADED CONFIG CONTENTS:")
    print(f" script = run_train.py")
    print(f" experiment = SSS")
    print(f" total_uavs = {cfg['uav']['num_uavs']}")
    print(f" total_tasks = {cfg['env']['total_tasks']}")
    print(f" seed = {cfg['params']['seed']}")
    print(f" scale = {cfg['params']['scale_key']}")
    print(f" max_comp_edges_per_uav = {cfg['train']['max_comp_edges_per_uav']}")
    print(f" max_coll_edges_per_uav = {cfg['train']['max_coll_edges_per_uav']}")
    print(f" rollout_horizon = {cfg['train']['rollout_horizon']}")
    print(f" critic_time_chunk = {cfg['train']['critic_time_chunk']}")
    print("=" * 50)

    env_config = cfg['env']
    uav_config = cfg['uav']
    obs_config = cfg['observation']
    train_config = cfg['train']
    log_config = cfg['log']
    params_config = cfg['params']

    env_name = env_config['name']

    seed = params_config['seed']
    set_seed(seed)
    configure_process_threads()
    total_episodes = params_config['total_episodes']
    num_parallel_envs = params_config['num_envs']
    resume_runid = params_config['resume_runid']

    actor_lr = train_config['actor_lr']
    critic_lr = train_config['critic_lr']
    hidden_dim_actor = train_config['hidden_dim_actor']
    agent_emb_dim = train_config["agent_emb_dim"]
    hidden_dim_critic = train_config['hidden_dim_critic']
    hidden_dim_dlbe = train_config['hidden_dim_dlbe']

    uav_state_dim = obs_config['uav_state_dim']
    uav_feat_dim = obs_config['uav_feat_dim']
    task_state_dim = obs_config['task_state_dim']
    task_feat_dim = obs_config['task_feat_dim']

    result_base_dir = log_config['base_dir']

    device = torch.device("cuda" if torch.cuda.is_available() and params_config['device'] != "cpu" else "cpu")
    print(f"Using device: {device}, Parallel environments: {num_parallel_envs}")

    env_result_dir = os.path.join(result_base_dir, env_name)
    os.makedirs(env_result_dir, exist_ok=True)

    # resolve result_dir; resume vs new run
    if resume_runid is not None:
        candidate_result_dir = os.path.join(env_result_dir, f"run{resume_runid}")
        weights_dir_candidate = os.path.join(candidate_result_dir, "weights")

        if os.path.exists(weights_dir_candidate):
            print(f"Resume mode activated: run{resume_runid}")
            result_dir = candidate_result_dir
            resume_path = weights_dir_candidate
        else:
            print(f"Warning: --resume_runid={resume_runid} specified, but model files not found. Starting fresh training.")
            resume_runid = None
            resume_path = None
    else:
        resume_path = None

    if resume_runid is None:
        # allocate next free runN directory; new run
        run_id = 0
        while True:
            result_dir = os.path.join(env_result_dir, f"run{run_id}")
            if not os.path.exists(result_dir):
                break
            run_id += 1
        print(f"Starting fresh training in: {result_dir}")

    logs_dir = os.path.join(result_dir, "logs")
    plots_dir = os.path.join(result_dir, "plots")
    weights_dir = os.path.join(result_dir, "weights")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)

    log_file = os.path.join(logs_dir, "training_log.txt")
    print(f"Training results will be saved to: {result_dir}")
    log_message(f"Training started with seed = {seed}", log_file)
    max_coll_edges_per_uav = train_config['max_coll_edges_per_uav']
    max_comp_edges_per_uav = train_config['max_comp_edges_per_uav']
    emit_run_header(log_file, [
        "========== RUN HEADER ==========",
        "script = run_train.py",
        "experiment = SSS",
        f"seed = {seed}",
        f"scale = {params_config['scale_key']}",
        f"uavs = {uav_config['num_uavs']}",
        f"tasks = {cfg['env']['total_tasks']}",
        f"episodes = {total_episodes}",
        f"num_envs = {num_parallel_envs}",
        f"max_comp_edges_per_uav (mc) = {max_comp_edges_per_uav}",
        f"max_coll_edges_per_uav (ml) = {max_coll_edges_per_uav}",
        f"rollout_horizon = {train_config['rollout_horizon']}",
        f"critic_time_chunk = {train_config['critic_time_chunk']}",
        f"model_sync_interval_large = {train_config['model_sync_interval_large']}",
        f"model_sync_interval_small = {train_config['model_sync_interval_small']}",
        f"result_dir = {result_dir}",
        "================================",
    ])

    total_uavs = uav_config['num_uavs']
    max_visible_tasks = obs_config['max_visible_tasks']
    action_dim = max_visible_tasks + 1
    perception_radius = uav_config['perception_radius']
    numerics = sanitize_numerics(train_config["numerics"])

    # build trainable modules and optimizers
    dlbe = DynamicLocalBipartiteEncoder(
        uav_feat_dim, task_feat_dim, hidden_dim_dlbe, max_visible_tasks, numerics
    ).to(device)
    dlbe.train()
    dlbe_optim = torch.optim.Adam(dlbe.parameters(), lr=actor_lr)

    # build shared actor
    actors = IdentityAwareSharedActor(
        hidden_dim_dlbe,
        hidden_dim_actor,
        action_dim,
        total_uavs,
        agent_emb_dim,
    ).to(device)
    actor_optims = [torch.optim.Adam(actors.parameters(), lr=actor_lr)]

    # build critic
    critic = SparseCritic(
        uav_state_dim, task_state_dim, hidden_dim_critic, perception_radius,
        max_coll_edges_per_uav, max_comp_edges_per_uav,
        numerics,
    ).to(device)
    popart = PopArt(
        total_uavs,
        beta=train_config['popart_beta'],
        epsilon=train_config['popart_epsilon'],
        device=device,
    ).to(device)
    critic_optim = torch.optim.Adam(critic.parameters(), lr=critic_lr)

    # metric history buffers
    total_rewards_per_episode = []
    episode_lengths = []
    policy_losses = []
    value_losses = []
    entropies = []
    completions_per_episode = []

    avg_total_rewards_per_50 = []
    avg_episode_length_per_50 = []
    avg_policy_loss_per_50 = []
    avg_value_loss_per_50 = []
    avg_entropy_per_50 = []
    avg_completion_rate_per_50 = []
    evaluation_episodes = []

    best_avg_reward = -float('inf')
    training_start_time = time.time()
    start_episode = 1
    end_episode = total_episodes

    if resume_path is not None:
        # full resume: weights, training_state, and optimizer_states; fail loudly if incomplete
        print(f"Loading models from run{resume_runid} to resume training...")

        dlbe_sd = torch.load(os.path.join(resume_path, "dlbe.pth"), map_location=device)
        actor_ckpt = torch.load(os.path.join(resume_path, "actor.pth"), map_location=device)
        critic_ckpt = torch.load(os.path.join(resume_path, "critic.pth"), map_location=device)
        state = load_training_state(resume_path)
        if state is None:
            raise FileNotFoundError(f"training_state.pkl not found under {resume_path}")
        optim_states = state['optimizer_states']

        dlbe.load_state_dict(dlbe_sd)
        actors.load_state_dict(actor_ckpt["actor_shared"])
        critic.load_state_dict(critic_ckpt["critic"])
        popart.load_state_dict(critic_ckpt["popart"])

        start_episode = state['episode'] + 1
        best_avg_reward = state['best_avg_reward']
        total_rewards_per_episode = state['total_rewards_per_episode']
        episode_lengths = state['episode_lengths']
        policy_losses = state['policy_losses']
        value_losses = state['value_losses']
        entropies = state['entropies']
        completions_per_episode = state['completions_per_episode']
        avg_total_rewards_per_50 = state['avg_total_rewards_per_50']
        avg_episode_length_per_50 = state['avg_episode_length_per_50']
        avg_policy_loss_per_50 = state['avg_policy_loss_per_50']
        avg_value_loss_per_50 = state['avg_value_loss_per_50']
        avg_entropy_per_50 = state['avg_entropy_per_50']
        avg_completion_rate_per_50 = state['avg_completion_rate_per_50']
        evaluation_episodes = state['evaluation_episodes']

        # load optimizer states
        dlbe_optim.load_state_dict(optim_states['dlbe_optim'])
        optimizer_state_to_device(dlbe_optim, device)
        for opt, opt_state in zip(actor_optims, optim_states['actor_optims']):
            opt.load_state_dict(opt_state)
            optimizer_state_to_device(opt, device)
        critic_optim.load_state_dict(optim_states['critic_optim'])
        optimizer_state_to_device(critic_optim, device)
        print(
            f"Training state loaded! Resuming from episode {start_episode} "
            f"(best reward: {best_avg_reward:.3f}); optimizer states restored."
        )

    # determine model sync interval
    sync_large_uav_threshold = train_config['sync_large_uav_threshold']
    model_sync_interval_large = train_config['model_sync_interval_large']
    model_sync_interval_small = train_config['model_sync_interval_small']
    model_sync_interval = (
        model_sync_interval_large if total_uavs >= sync_large_uav_threshold else model_sync_interval_small
    )
    model_sync_switch_ratio = train_config['model_sync_switch_ratio']
    cached_model_weights_bytes = None

    # training loop
    with ProcessPoolExecutor(max_workers=num_parallel_envs) as executor:
        total_training_episodes = end_episode - start_episode + 1
        with tqdm(total=total_training_episodes, desc="Training", dynamic_ncols=True) as pbar:
            for episode in range(start_episode, end_episode + 1):

                # parallel rollouts and periodic parameter sync
                do_sync = periodic_parameter_sync(
                    cached_model_weights_bytes,
                    episode,
                    start_episode,
                    total_uavs,
                    sync_large_uav_threshold,
                    model_sync_interval,
                    model_sync_switch_ratio,
                    total_training_episodes,
                )
                all_env_data, ep_rewards, ep_lengths, ep_completions, cached_model_weights_bytes = \
                    collect_parallel_trajectories(
                        executor,
                        episode,
                        cfg,
                        dlbe,
                        actors,
                        num_parallel_envs,
                        model_weights_bytes=cached_model_weights_bytes,
                        refresh_model_weights=do_sync,
                    )

                # update models
                critic_loss, actor_loss, entropy = update_models(
                    all_env_data, actors, critic, dlbe, popart,
                    actor_optims, critic_optim, dlbe_optim,
                    cfg, device, total_uavs, episode,
                )

                # update metric history buffers
                total_rewards_per_episode.extend(ep_rewards)
                episode_lengths.extend(ep_lengths)
                policy_losses.append(actor_loss)
                value_losses.append(critic_loss)
                if entropy > 0:
                    entropies.append(entropy)
                completions_per_episode.extend(ep_completions)

                save_interval = log_config['save_interval']
                if episode % save_interval == 0:
                    # save latest weights and training_state
                    save_model_weights(
                        weights_dir, dlbe, actors, critic, popart, agent_emb_dim
                    )
                    save_training_state(
                        weights_dir, episode, best_avg_reward,
                        total_rewards_per_episode, episode_lengths,
                        policy_losses, value_losses, entropies, completions_per_episode,
                        avg_total_rewards_per_50, avg_episode_length_per_50,
                        avg_policy_loss_per_50, avg_value_loss_per_50,
                        avg_entropy_per_50, avg_completion_rate_per_50,
                        evaluation_episodes,
                        dlbe_optim=dlbe_optim,
                        actor_optims=actor_optims,
                        critic_optim=critic_optim,
                    )
                    log_message(f"Model saved at episode {episode}", log_file)

                    # rolling averages over last 50 logged windows
                    start_idx = max(0, len(total_rewards_per_episode) - 50 * num_parallel_envs)
                    recent_rewards = total_rewards_per_episode[start_idx:]
                    recent_lengths = episode_lengths[start_idx:]
                    recent_policy_losses = policy_losses[-50:]
                    recent_value_losses = value_losses[-50:]
                    recent_entropies = entropies[-50:]
                    recent_completions = completions_per_episode[start_idx:]

                    avg_reward_50 = np.mean(recent_rewards)
                    avg_length_50 = np.mean(recent_lengths)
                    avg_policy_loss_50 = np.mean(recent_policy_losses)
                    avg_value_loss_50 = np.mean(recent_value_losses)
                    avg_entropy_50 = np.mean(recent_entropies) if recent_entropies else 0.0
                    avg_completion_50 = np.mean(recent_completions)

                    if avg_reward_50 > best_avg_reward:
                        best_avg_reward = avg_reward_50
                        save_model_weights(
                            weights_dir, dlbe, actors, critic, popart, agent_emb_dim,
                            suffix="_best",
                        )
                        log_message(
                            f"New best model saved at episode {episode} "
                            f"(AvgReward={avg_reward_50:.3f})",
                            log_file,
                        )

                    avg_total_rewards_per_50.append(avg_reward_50)
                    avg_episode_length_per_50.append(avg_length_50)
                    avg_policy_loss_per_50.append(avg_policy_loss_50)
                    avg_value_loss_per_50.append(avg_value_loss_50)
                    avg_entropy_per_50.append(avg_entropy_50)
                    avg_completion_rate_per_50.append(avg_completion_50)
                    evaluation_episodes.append(episode)

                    log_msg = (
                        f"Episode {episode}: "
                        f"AvgTotalReward(last50)={avg_reward_50:.6f}, "
                        f"AvgCompletionRate(last50)={avg_completion_50:.2%}, "
                        f"AvgEpisodeLength(last50)={avg_length_50:.6f}, "
                        f"AvgPolicyLoss(last50)={avg_policy_loss_50:.6f}, "
                        f"AvgValueLoss(last50)={avg_value_loss_50:.6f}, "
                        f"AvgEntropy(last50)={avg_entropy_50:.6f}"
                    )
                    log_message(log_msg, log_file)

                    metrics_dict = {
                        "Average_Total_Reward": avg_total_rewards_per_50,
                        "Average_Completion_Rate": avg_completion_rate_per_50,
                        "Average_Episode_Length": avg_episode_length_per_50,
                        "Average_Policy_Loss": avg_policy_loss_per_50,
                        "Average_Value_Loss": avg_value_loss_per_50,
                        "Average_Entropy": avg_entropy_per_50,
                    }
                    plot_all_metrics(metrics_dict, evaluation_episodes, plots_dir)

                pbar.update(1)

    print(f"\n Training completed! Results saved to {result_dir}")
    total_training_time = time.time() - training_start_time
    hours, rem = divmod(total_training_time, 3600)
    minutes, seconds = divmod(rem, 60)
    time_str = f"{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}"
    log_message(f"Total training time: {total_training_time:.2f} seconds ({time_str})", log_file)
    print(f"Total training time: {time_str}")
