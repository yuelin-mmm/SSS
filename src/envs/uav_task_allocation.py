"""
PettingZoo parallel environment for heterogeneous UAV task allocation.
"""

import numpy as np
import gymnasium as gym
from pettingzoo import ParallelEnv
from collections import defaultdict

from mpe2._mpe_utils.core import Agent, Entity, World
from mpe2._mpe_utils.scenario import BaseScenario

class UAV(Agent):
    # Single UAV agent in the task-allocation environment.
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.movable = False
        self.silent = True
        self.collide = False
        self.size = 0.5  # render radius scale (MPE Entity field)

        self.target_task_id = None  # assigned task ID
        self.num_completed = 0

        # [search, transport, communications, rescue]
        self.capability = np.zeros(4)

class Task(Entity):
    # Single task entity in the task-allocation environment.
    def __init__(self):
        super().__init__()
        self.id = None
        self.movable = False
        self.collide = False
        self.size = 1.0  # render radius scale (MPE Entity field)

        self.urgency = None  # urgency in [0, 1]
        self.validity = None  # lifetime in steps
        # [search, transport, communications, rescue]
        self.requirement = np.zeros(4)

class Scenario(BaseScenario):
    # Build and reset the multi-UAV task-allocation world from config.
    def __init__(self, config):
        self.env_cfg = config['env']
        self.world_cfg = config['world']
        self.uav_cfg = config['uav']
        self.task_cfg = config['task']
        self.obs_cfg = config['observation']

    def make_world(self):
        world = World()

        # world
        world.dim_p = self.world_cfg['dim_pos']  # x, y

        # UAVs
        num_agents = self.uav_cfg['num_uavs']
        world.agents = [UAV(f"uav_{i}") for i in range(num_agents)]

        # tasks
        total_tasks = self.env_cfg['total_tasks']
        world.all_tasks = [Task() for _ in range(total_tasks)]
        
        world._uav_positions = None
        world._uav_energy = None
        world._uav_capabilities = None
        world._uav_status = None          # 0: Idle, 1: Busy, 2: Charging
        world._uav_target_task_id = None   
        world._uav_num_completed = None
        
        world._task_positions = None
        world._task_urgency = None
        world._task_validity = None
        world._task_spawn_times = None
        world._task_requirements = None
        world._task_status = None         # -1: Not spawned, 0: Pending, 1: Assigned, 2: Completed, 3: Expired
        world._task_remaining = None
        
        return world
  
    def reset_world(self, world, np_random, total_tasks, task_generation_horizon):
        # reset the world to initial state
        
        world_cfg = self.world_cfg
        uav_cfg = self.uav_cfg
        task_cfg = self.task_cfg
        obs_cfg = self.obs_cfg
        
        num_uavs = uav_cfg['num_uavs']
        max_energy = uav_cfg['max_energy']
        max_visible_tasks = obs_cfg['max_visible_tasks']
         
        # UAVs
        world._uav_positions = np_random.uniform(
            [world_cfg['x_min'], world_cfg['y_min']],
            [world_cfg['x_max'], world_cfg['y_max']],
            size=(num_uavs, world.dim_p),
        ).astype(np.float32)
        world._uav_energy = np.full(num_uavs, max_energy, dtype=np.float32)
        world._uav_capabilities = np_random.uniform(uav_cfg['capability_min'], uav_cfg['capability_max'], \
            size=(num_uavs, 4)).astype(np.float32)
        world._uav_status = np.zeros(num_uavs, dtype=np.int8)  # All Idle
        world._uav_target_task_id = np.full(num_uavs, -1, dtype=np.int32) # -1 means no target
        world._uav_num_completed = np.zeros(num_uavs, dtype=np.int8)
        
        for i, agent in enumerate(world.agents):
            agent.state.p_pos = world._uav_positions[i].copy()
            agent.capability = world._uav_capabilities[i].copy()
            agent.status = world._uav_status[i]
            agent.target_task_id = world._uav_target_task_id[i]
            agent.num_completed = world._uav_num_completed[i]

        # tasks
        world._task_positions = np_random.uniform(
            [world_cfg['x_min'], world_cfg['y_min']],
            [world_cfg['x_max'], world_cfg['y_max']],
            size=(total_tasks, world.dim_p),
        ).astype(np.float32)
        world._task_urgency = np_random.uniform(task_cfg['urgency_min'], task_cfg['urgency_max'], \
            size=total_tasks).astype(np.float32)
        world._task_validity = np_random.integers(task_cfg['validity_min'], task_cfg['validity_max'] + 1, \
            size=total_tasks).astype(np.int32)
        world._task_spawn_times = np_random.integers(0, task_generation_horizon + 1, \
            size=total_tasks).astype(np.int32)
        world._task_requirements = np_random.uniform(task_cfg['requirement_min'], task_cfg['requirement_max'], \
            size=(total_tasks, 4)).astype(np.float32)
        world._task_remaining = world._task_validity.copy()
        world._task_status = np.full(total_tasks, -1, dtype=np.int8)  # -1 = Not spawned
        world._task_status[world._task_spawn_times == 0] = 0 
 
        for i, task in enumerate(world.all_tasks):
            task.id = i
            task.name = f"task_{i}"
            task.state.p_pos = world._task_positions[i].copy()
            task.urgency = world._task_urgency[i]
            task.validity = world._task_validity[i]
            task.spawn_time = world._task_spawn_times[i]
            task.requirement = world._task_requirements[i].copy()
            if task.spawn_time == 0:
                task.status = 0 # Pending
            else:
                task.status = world._task_status[i]
        
        # update action / observation spaces        
        obs_dim = obs_cfg['uav_feat_dim'] + max_visible_tasks * obs_cfg['task_feat_dim']
        for agent in world.agents:
            agent.action_space = gym.spaces.Discrete(max_visible_tasks + 1) 
            agent.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
            )

    def _get_visible_pending_tasks(self, agent_idx, world, distances_to_all_tasks=None):
        # get and sort visible pending tasks
        
        uav_cfg = self.uav_cfg
        obs_cfg = self.obs_cfg
        
        own_pos = world._uav_positions[agent_idx]
        
        # all pending tasks
        pending_mask = (world._task_status == 0)
        if not np.any(pending_mask):
            return []
        
        # distances
        if distances_to_all_tasks is not None:
            # reuse precomputed pairwise distances
            distances = distances_to_all_tasks[agent_idx]
            pending_distances = distances[pending_mask]
        else:
            # compute distances on the fly
            pending_positions = world._task_positions[pending_mask]
            deltas = pending_positions - own_pos
            pending_distances = np.linalg.norm(deltas, axis=1)
        
        # keep tasks within perception range
        perception_radius = uav_cfg['perception_radius']
        visible_mask = pending_distances <= perception_radius
        if not np.any(visible_mask):
            return []
        
        # global task indices
        all_pending_indices = np.where(pending_mask)[0]
        visible_indices = all_pending_indices[visible_mask]
        visible_distances = pending_distances[visible_mask]

        # sort by distance
        sorted_order = np.argsort(visible_distances)
        sorted_indices = visible_indices[sorted_order]

        # keep top-k visible tasks
        max_visible = obs_cfg['max_visible_tasks']
        selected_indices = sorted_indices[:max_visible]

        return selected_indices.tolist() 

class ParallelUAVEnv(ParallelEnv):
    # PettingZoo parallel environment for multi-UAV task allocation.
    metadata = {"render_modes": ["human"], "name": "uav_task_allocation"}

    def __init__(self, config, render_mode=None):
        # initialize environment configuration
        self.cfg = config
        self.env_cfg = config['env']
        self.world_cfg = config['world']
        self.uav_cfg = config['uav']
        self.con_cfg = config['constraints']
        self.reward_cfg = config['rewards']
        self.obs_cfg = config['observation']

        self.total_tasks = self.env_cfg['total_tasks']
        self.max_episode_steps = self.env_cfg['max_episode_steps']
        self.task_generation_horizon = self.env_cfg['task_generation_horizon']
        self.max_visible_tasks = self.obs_cfg['max_visible_tasks']
        self.sync_objects_each_step = bool(self.env_cfg.get('sync_objects_each_step', False))
        self._theta_c = np.asarray(self.con_cfg['theta_c'], dtype=np.float32)
        self._inv_validity_max = 1.0 / float(self.cfg['task']['validity_max'])

        obs_dim = self.obs_cfg['uav_feat_dim'] + self.max_visible_tasks * self.obs_cfg['task_feat_dim']
        self.perception_radius = self.uav_cfg['perception_radius']

        # initialize scenario and world
        self.scenario = Scenario(config)
        self.world = self.scenario.make_world()
        self.possible_agents = [a.name for a in self.world.agents]
        self.agent_name_to_idx = {a.name: i for i, a in enumerate(self.world.agents)}

        # initialize action / observation spaces
        single_action_space = gym.spaces.Discrete(self.max_visible_tasks + 1)
        single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_spaces = {agent.name: single_action_space for agent in self.world.agents}
        self.observation_spaces = {agent.name: single_observation_space for agent in self.world.agents}

        self.render_mode = render_mode
        self.t = 0  # timestep
        self.last_actions = None

    def reset(self, seed=None, options=None):
        # reset the environment to initial state
        self.np_random = np.random.default_rng(seed)
        self.scenario.reset_world(
            world=self.world,
            np_random=self.np_random,
            total_tasks=self.total_tasks,
            task_generation_horizon=self.task_generation_horizon
        )
        self.t = 0
        self.agents = self.possible_agents[:]

        # initialize last actions to idle
        idle_action = 0
        self.last_actions = {agent.name: idle_action for agent in self.world.agents}
        self._sync_internal_state_to_objects()

        observations = self._build_observations_fast()
        infos = {a.name: {} for a in self.world.agents}
        return observations, infos

    def _build_observations_fast(self):
        # build observations for all UAVs with shared distance matrix
        world = self.world
        num_uavs = len(world.agents)
        max_visible_tasks = self.obs_cfg['max_visible_tasks']
        task_feat_dim = self.obs_cfg['task_feat_dim']
        inv_validity_max = self._inv_validity_max

        observations = {}
        uav_pos = world._uav_positions
        uav_energy_norm = world._uav_energy / self.uav_cfg['max_energy']
        uav_cap = world._uav_capabilities

        pending_mask = (world._task_status == 0)
        all_pending_indices = np.where(pending_mask)[0]
        has_pending = all_pending_indices.size > 0

        if has_pending:
            # compute pairwise distances between UAVs and pending tasks
            pending_positions = world._task_positions[all_pending_indices]  # [P, 2]
            dist_matrix_pending = np.linalg.norm(
                uav_pos[:, None, :] - pending_positions[None, :, :],
                axis=2
            )  # [M, P]
        else:
            # no pending tasks, set distance matrix to None
            dist_matrix_pending = None

        dummy_task_row = np.zeros(task_feat_dim, dtype=np.float32)
        dummy_task_row[3] = -1.0  # padding marker for remaining_norm

        for i in range(num_uavs):
            # build observation for a single UAV
            own_pos = uav_pos[i]
            obs_head = np.concatenate([
                own_pos.astype(np.float32),
                np.array([uav_energy_norm[i]], dtype=np.float32),
                uav_cap[i].astype(np.float32)
            ], axis=0)

            task_obs_mat = np.tile(dummy_task_row, (max_visible_tasks, 1))
            visible_indices = np.empty(0, dtype=np.int64)
            if has_pending:
                # compute distances between the UAV and pending tasks
                pending_distances = dist_matrix_pending[i]  # [P]
                visible_mask = (pending_distances <= self.perception_radius)
                if np.any(visible_mask):
                    # get visible pending task indices
                    visible_global = all_pending_indices[visible_mask]
                    visible_distances = pending_distances[visible_mask]
                    sorted_order = np.argsort(visible_distances)
                    visible_indices = visible_global[sorted_order][:max_visible_tasks]

            if visible_indices.size > 0:
                # build observation for visible pending tasks
                k = visible_indices.size
                rel = world._task_positions[visible_indices] - own_pos
                remaining_norm = np.minimum(world._task_remaining[visible_indices] * inv_validity_max, 1.0)
                task_obs_mat[:k, 0:2] = rel.astype(np.float32, copy=False)
                task_obs_mat[:k, 2] = world._task_urgency[visible_indices]
                task_obs_mat[:k, 3] = remaining_norm.astype(np.float32, copy=False)
                task_obs_mat[:k, 4:] = world._task_requirements[visible_indices]

            task_obs = task_obs_mat.reshape(-1)
            observations[world.agents[i].name] = np.concatenate([obs_head, task_obs], axis=0).astype(np.float32)

        return observations

    def get_global_state_for_critic(self):
        # build global state for the centralized critic
        task_cfg = self.scenario.task_cfg
        uav_cfg = self.scenario.uav_cfg
        num_uavs = uav_cfg['num_uavs']

        # UAV state: pos(2) + energy_norm(1) + cap(4) + idle/busy/charging
        uav_pos = self.world._uav_positions
        uav_energy_norm = self.world._uav_energy / self.uav_cfg['max_energy']
        uav_cap = self.world._uav_capabilities
        uav_status = self.world._uav_status
        uav_status_onehot = np.zeros((num_uavs, 3), dtype=np.float32)
        uav_status_onehot[np.arange(num_uavs), uav_status] = 1.0
        uav_states = np.concatenate([
            uav_pos,
            uav_energy_norm[:, None],
            uav_cap,
            uav_status_onehot
        ], axis=1).astype(np.float32)  # [M, 10]

        # task state: pos(2) + urgency(1) + rem_val(1) + req(4) + pending/assigned/completed/expired
        total_tasks = self.total_tasks
        task_pos = self.world._task_positions
        task_urgency = self.world._task_urgency[:, None]
        task_requirements = self.world._task_requirements
        task_status = self.world._task_status

        task_remaining_norm = np.zeros(total_tasks, dtype=np.float32)
        spawned_mask = (self.world._task_spawn_times <= self.t)
        active_mask = (task_status == 0) | (task_status == 1)
        valid_remaining_mask = spawned_mask & active_mask
        task_remaining_norm[valid_remaining_mask] = (
            self.world._task_remaining[valid_remaining_mask] / task_cfg['validity_max']
        )
        task_remaining_norm = np.clip(task_remaining_norm, 0.0, 1.0)[:, None]

        task_status_onehot = np.zeros((total_tasks, 4), dtype=np.float32)
        valid_status_mask = (task_status >= 0) & (task_status < 4)
        task_status_onehot[np.arange(total_tasks)[valid_status_mask], task_status[valid_status_mask]] = 1.0
        task_states = np.concatenate([
            task_pos,
            task_urgency,
            task_remaining_norm,
            task_requirements,
            task_status_onehot
        ], axis=1).astype(np.float32)  # [N, 12]

        # compute UAV-task visibility matrix
        dist_matrix = np.linalg.norm(
            self.world._uav_positions[:, None, :] - self.world._task_positions[None, :, :],
            axis=2
        )  # [M, N]
        visibility_matrix = (dist_matrix <= self.perception_radius)

        return {
            "uav_states": uav_states,
            "task_states": task_states,
            "visibility": visibility_matrix
        }

    def _spawn_new_tasks(self):
        # Step 1: spawn tasks due at the current timestep     
        spawn_mask = (self.world._task_spawn_times == self.t)
        if np.any(spawn_mask):
            self.world._task_status[spawn_mask] = 0  # Pending

    def _update_task_lifetimes(self):
        # Step 2: update task lifetimes and mark expired tasks
        pending_mask = (self.world._task_status == 0)
        if not np.any(pending_mask):
            return
        self.world._task_remaining[pending_mask] -= 1
        expired_mask = pending_mask & (self.world._task_remaining <= 0)
        if np.any(expired_mask):
            self.world._task_status[expired_mask] = 3  # Expired
    
    def _update_charging_uavs(self):
        # Step 3: update energy of charging UAVs
        charging_mask = (self.world._uav_status == 2)
        if not np.any(charging_mask):
            return
        charging_rate = self.uav_cfg['charging_rate']
        max_energy = self.uav_cfg['max_energy']
        
        self.world._uav_energy[charging_mask] += charging_rate
        np.clip(self.world._uav_energy, None, max_energy, out=self.world._uav_energy)
        
        fully_charged_mask = charging_mask & (self.world._uav_energy >= max_energy)
        self.world._uav_status[fully_charged_mask] = 0  # Idle
    
    def _process_action_requests(self, actions, alpha, beta, speed):
        # Step 4: collect valid assignment requests
        
        assignment_requests = []  # (agent, task, distance, match_score)
        
        world = self.world
        name_to_idx = self.agent_name_to_idx
        
        energy_threshold = self.uav_cfg['energy_threshold']
        
        # compute pairwise distances between UAVs and tasks
        dist_matrix = np.linalg.norm(
            world._uav_positions[:, None, :] - world._task_positions[None, :, :],
            axis=2
        ) # (num_uavs, total_tasks)

        self._last_visible_task_indices = {}

        for agent_name, action in actions.items():
            # get agent index from name
            agent_idx = name_to_idx[agent_name]

            # skip non-idle UAVs
            if self.world._uav_status[agent_idx] != 0:
                continue
            
            # low energy: switch to charging
            if self.world._uav_energy[agent_idx] <= energy_threshold:
                self.world._uav_status[agent_idx] = 2
                continue

            # rebuild the locally visible pending-task list
            observed_pending = self.scenario._get_visible_pending_tasks(
                agent_idx, world, dist_matrix
            )
            self._last_visible_task_indices[agent_name] = observed_pending
            
            # validate action
            if action == 0:  # idle is always valid
                continue
            elif 1 <= action <= len(observed_pending):
                task_idx = observed_pending[action - 1]
                if self.world._task_status[task_idx] != 0:
                    continue
            else:
                continue

            # compute match score
            match_score = self.compute_match_score(world.agents[agent_idx], world.all_tasks[task_idx])

            # check time constraint
            dist_to_task = dist_matrix[agent_idx, task_idx]
            time_to_reach = dist_to_task / speed
            task_deadline = self.world._task_spawn_times[task_idx] + \
                self.world._task_validity[task_idx]
            if self.t + time_to_reach > task_deadline:
                continue

            # check energy constraint
            task_energy = beta * np.sum(self.world._task_requirements[task_idx])  # L1 norm
            total_energy_needed = alpha * dist_to_task + task_energy  # flight + execution energy
            if total_energy_needed > (self.world._uav_energy[agent_idx] - energy_threshold):
                continue

            # add valid assignment request
            assignment_requests.append((world.agents[agent_idx], \
                world.all_tasks[task_idx], dist_to_task, match_score))

        return assignment_requests
    
    def _resolve_task_assignments(self, assignment_requests):
        # Step 5: resolve assignment conflicts
        task_to_candidates = defaultdict(list)

        for agent, task, dist, match_score in assignment_requests:
            task_to_candidates[task.id].append((agent, dist, match_score))

        assigned_agents = set()
        for tid, candidate_list in task_to_candidates.items():
            if not candidate_list:
                continue

            # pick highest match score, then nearest distance
            best_candidate = None
            best_key = None
            for agent, dist, match_score in candidate_list:
                if agent.name in assigned_agents:
                    continue
                key = (float(match_score), -float(dist))
                if best_key is None or key > best_key:
                    best_key = key
                    best_candidate = agent

            if best_candidate is not None:
                # assign the best candidate to the task
                agent = best_candidate
                agent_idx = self.agent_name_to_idx[agent.name]
                self.world._task_status[tid] = 1  # Assigned
                self.world._uav_target_task_id[agent_idx] = tid
                self.world._uav_status[agent_idx] = 1  # Busy
                assigned_agents.add(agent.name)
        
    def _cleanup_invalid_targets(self):
        # Step 6: clear invalid assigned targets
        busy_mask = (self.world._uav_status == 1)
        if not np.any(busy_mask):
            return
        
        target_task_ids = self.world._uav_target_task_id[busy_mask]
        task_statues = self.world._task_status[target_task_ids]
        
        to_reset = np.zeros_like(busy_mask)
        to_reset[busy_mask] = (task_statues != 1) # busy UAVs whose target is no longer assigned
        
        if np.any(to_reset):
            self.world._uav_status[to_reset] = 0  # Idle
            self.world._uav_target_task_id[to_reset] = -1  
    
    def _update_positions_and_energy(self, alpha, beta, speed):
        # Step 7: update UAV positions and energy
        
        x_min, x_max = self.world_cfg['x_min'], self.world_cfg['x_max']
        y_min, y_max = self.world_cfg['y_min'], self.world_cfg['y_max']
        
        uav_pos = self.world._uav_positions 
        uav_status = self.world._uav_status
        uav_energy = self.world._uav_energy 
        uav_target_task_id = self.world._uav_target_task_id
        uav_num_completed = self.world._uav_num_completed
        
        task_pos = self.world._task_positions  
        task_status = self.world._task_status
        task_req = self.world._task_requirements
        task_spawn = self.world._task_spawn_times
        task_validity = self.world._task_validity
        task_urgency = self.world._task_urgency
        
        # update positions and energy for busy UAVs
        busy_mask = (uav_status == 1) & (uav_target_task_id >= 0)
        
        if np.any(busy_mask):
            # get target task indices for busy UAVs
            target_ids = uav_target_task_id[busy_mask]
            curr_pos = uav_pos[busy_mask] 
            target_pos = task_pos[target_ids]
            
            delta = target_pos - curr_pos
            dist_to_tgt = np.linalg.norm(delta, axis=1)
            
            # check if the UAV can reach the target within one step
            can_reach = dist_to_tgt <= (speed + 1e-8)    

            # update positions and energy for UAVs that can reach the target
            if np.any(can_reach):
                # get indices of UAVs that can reach the target
                reach_idx = np.where(busy_mask)[0][can_reach] 
                reach_target_ids = target_ids[can_reach]
                
                # update positions of UAVs that can reach the target
                uav_pos[reach_idx] = target_pos[can_reach]
                
                # subtract flight energy
                uav_energy[reach_idx] -= alpha * dist_to_tgt[can_reach]
                
                # subtract execution energy
                uav_energy[reach_idx] -= beta * np.sum(task_req[reach_target_ids], axis=1)
                     
                # mark tasks as completed
                task_status[reach_target_ids] = 2 # completed
                                
                # update number of completed tasks
                uav_num_completed[reach_idx] += 1

                # compute timeliness bonus
                elapsed = self.t - task_spawn[reach_target_ids]
                validity = task_validity[reach_target_ids]
                urgency = task_urgency[reach_target_ids] 

                with np.errstate(divide='ignore', invalid='ignore'):
                    # compute timeliness ratio: zero if overdue; otherwise proportional to earliness and urgency 
                    timeliness_ratio = np.maximum(0.0, 1.0 - (elapsed / validity))
                    timeliness_ratio = np.where(validity > 0, timeliness_ratio, 0.0) 
                
                timeliness_bonus = self.reward_cfg['r_timeliness'] * urgency * timeliness_ratio

                # cache completed task and timeliness bonus for reward computation
                for i, uav_idx in enumerate(reach_idx):
                    agent = self.world.agents[uav_idx]
                    completed_task = self.world.all_tasks[reach_target_ids[i]]
                    agent._just_completed_task = completed_task
                    agent._timeliness_bonus = float(timeliness_bonus[i])

                # reset UAV to idle
                uav_status[reach_idx] = 0  # Idle
                uav_target_task_id[reach_idx] = -1

            # update positions and energy for UAVs that cannot reach the target
            not_reach = ~can_reach
            if np.any(not_reach):
                not_reach_idx = np.where(busy_mask)[0][not_reach]
                remaining_curr = uav_pos[not_reach_idx]
                remaining_target = task_pos[uav_target_task_id[not_reach_idx]]
                direction = remaining_target - remaining_curr
                dist_remaining = np.linalg.norm(direction, axis=1, keepdims=True)
                move_vec = direction / dist_remaining
                new_pos = remaining_curr + move_vec * speed
                new_pos = np.clip(new_pos, [x_min, y_min], [x_max, y_max])
                moved_dist = np.linalg.norm(new_pos - remaining_curr, axis=1)
                uav_pos[not_reach_idx] = new_pos
                uav_energy[not_reach_idx] -= alpha * moved_dist

        # update positions and energy for idle UAVs(random walk)
        idle_mask = (uav_status == 0)
        if np.any(idle_mask):
            num_idle = np.sum(idle_mask)
            angles = self.np_random.uniform(0, 2 * np.pi, size=num_idle)
            move_vec = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
            new_pos = uav_pos[idle_mask] + move_vec * speed
            new_pos = np.clip(new_pos, [x_min, y_min], [x_max, y_max])
            moved_dist = np.linalg.norm(new_pos - uav_pos[idle_mask], axis=1)
            uav_pos[idle_mask] = new_pos
            uav_energy[idle_mask] -= alpha * moved_dist

        # ensure energy is non-negative
        uav_energy[:] = np.maximum(uav_energy, 0.0)

    def _check_termination(self):
        # Step 8: termination checks
        # terminated: all tasks completed or expired
        episode_done = np.all((self.world._task_status == 2) | (self.world._task_status == 3))
        # truncated: max episode steps reached
        time_limit_exceeded = (self.t >= self.env_cfg['max_episode_steps'])
        return episode_done, time_limit_exceeded

    def _compute_rewards(self):
        # Step 9: team reward
        rewards = {a.name: 0.0 for a in self.world.agents}
        total_system_reward = 0.0

        for agent in self.world.agents:
            # completion reward
            if hasattr(agent, '_just_completed_task'):
                completed_task = agent._just_completed_task
                match_score = self.compute_match_score(agent, completed_task)
                completion_bonus = self.reward_cfg['r_completion'] * completed_task.urgency * match_score
                total_system_reward += completion_bonus
                delattr(agent, '_just_completed_task')

            # timeliness reward
            if hasattr(agent, '_timeliness_bonus'):
                total_system_reward += agent._timeliness_bonus
                delattr(agent, '_timeliness_bonus')

        # share the same team reward across UAVs
        if total_system_reward > 0:
            team_base_per_uav = total_system_reward / len(self.world.agents)
            for agent_name in rewards.keys():
                rewards[agent_name] = team_base_per_uav
        return rewards

    def _sync_internal_state_to_objects(self):
        # sync vectorized arrays to agent/task objects for render() / external APIs
        world = self.world

        # sync UAV status
        for i, agent in enumerate(world.agents):
            agent.state.p_pos = world._uav_positions[i].copy()
            status_code = world._uav_status[i]
            if status_code == 0:
                agent.status = "Idle"
            elif status_code == 1:
                agent.status = "Busy"
            elif status_code == 2:
                agent.status = "Charging"
            else:
                raise ValueError(f"Unknown UAV status code: {status_code}")

        # sync task status
        for j, task in enumerate(world.all_tasks):
            status_code = world._task_status[j]
            if status_code == -1:
                task.status = "NotSpawned"
            elif status_code == 0:
                task.status = "Pending"
            elif status_code == 1:
                task.status = "Assigned"
            elif status_code == 2:
                task.status = "Completed"
            elif status_code == 3:
                task.status = "Expired"
            else:
                raise ValueError(f"Unknown Task status code: {status_code}")
    
    def step(self, actions):
        # advance the environment by one timestep

        self.t += 1
        self.last_actions = actions.copy()

        alpha = self.uav_cfg['alpha_energy_per_dist']
        beta = self.uav_cfg['beta_energy_per_task']
        speed = self.uav_cfg['speed']

        self._spawn_new_tasks()
        self._update_task_lifetimes()
        self._update_charging_uavs()
        assignment_requests = self._process_action_requests(actions, alpha, beta, speed)
        self._resolve_task_assignments(assignment_requests)
        self._cleanup_invalid_targets()
        self._update_positions_and_energy(alpha, beta, speed)

        if self.sync_objects_each_step or self.render_mode == "human":
            self._sync_internal_state_to_objects()

        observations = self._build_observations_fast()
        rewards = self._compute_rewards()
        terminated, truncated = self._check_termination()
        if terminated or truncated:
            terminated_dict = {a.name: terminated for a in self.world.agents}
            truncated_dict = {a.name: truncated for a in self.world.agents}
            self.agents = []
        else:
            terminated_dict = {a.name: False for a in self.world.agents}
            truncated_dict = {a.name: False for a in self.world.agents}

        infos = {a.name: {} for a in self.world.agents}
        if hasattr(self, "_last_visible_task_indices"):
            for agent in self.world.agents:
                infos[agent.name]["visible_task_indices"] = self._last_visible_task_indices.get(agent.name, [])

        return observations, rewards, terminated_dict, truncated_dict, infos

    def get_task_stats(self):
        # current task statistics
        task_status = self.world._task_status
        completed = int(np.sum(task_status == 2))
        expired = int(np.sum(task_status == 3))
        pending_or_assigned = int(np.sum((task_status == 0) | (task_status == 1)))
        return {
            "completed": completed,
            "expired": expired,
            "pending_or_assigned": pending_or_assigned,
            "total": len(self.world.all_tasks)
        }

    def compute_match_score(self, agent, task):
        # capability–requirement match score (0 if below theta_c)
        required_min_cap = self._theta_c * task.requirement
        if not np.all(agent.capability >= required_min_cap):
            return 0.0
        # cosine similarity
        cap = agent.capability
        req = task.requirement
        cosine_sim = np.dot(cap, req) / (np.linalg.norm(cap) * np.linalg.norm(req) + 1e-8)
        return float(np.clip(cosine_sim, 0.0, 1.0))

    def action_space(self, agent):
        return self.action_spaces[agent]

    def observation_space(self, agent):
        return self.observation_spaces[agent]
    
    def render(self):
        # pygame human-mode rendering
        if self.render_mode != "human":
            return

        try:
            import pygame
        except ImportError:
            raise ImportError("pygame is required for rendering")

        if not hasattr(self, 'screen'):
            pygame.init()
            self.screen_width = 800
            self.screen_height = 800
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            pygame.display.set_caption("UAV Task Allocation")
            self.clock = pygame.time.Clock()
            self.scale = 7.0
            self.offset = np.array([self.screen_width // 2, self.screen_height // 2])

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

        self.screen.fill((255, 255, 255))

        # draw tasks
        for i, task in enumerate(self.world.all_tasks):
            status_code = self.world._task_status[i]
            if status_code == -1:  # NotSpawned
                continue

            pos = (self.world._task_positions[i] * self.scale + self.offset).astype(int)
            if status_code == 0:  # Pending
                color = (255, 128, 0)
            elif status_code == 1:  # Assigned
                color = (255, 0, 0)
            elif status_code == 2:  # Completed
                color = (128, 128, 128)
            elif status_code == 3:  # Expired
                color = (128, 0, 128)
            else:
                raise ValueError(f"Unknown Task status code in render: {status_code}")

            radius = max(4, int(task.size * self.scale))
            pygame.draw.circle(self.screen, color, pos, radius)

        # draw UAVs
        for i, agent in enumerate(self.world.agents):
            pos = (self.world._uav_positions[i] * self.scale + self.offset).astype(int)
            status_code = self.world._uav_status[i]

            if status_code == 0:  # Idle
                color = (255, 255, 0)
            elif status_code == 1:  # Busy
                color = (0, 255, 0)
            elif status_code == 2:  # Charging
                color = (0, 0, 255)
            else:
                raise ValueError(f"Unknown UAV status code in render: {status_code}")

            # perception range
            radius_px = int(self.perception_radius * self.scale)
            surface = pygame.Surface((radius_px * 2, radius_px * 2), pygame.SRCALPHA)
            pygame.draw.circle(surface, (0, 0, 255, 30), (radius_px, radius_px), radius_px)
            self.screen.blit(surface, (pos[0] - radius_px, pos[1] - radius_px))

            # draw UAV on top of the range circle
            pygame.draw.circle(self.screen, color, pos, max(6, int(agent.size * self.scale)))
            font = pygame.font.SysFont(None, 18)
            text = font.render(agent.name, True, (0, 0, 0))
            self.screen.blit(text, (pos[0] + 10, pos[1] - 20))

        pygame.display.flip()
        self.clock.tick(10)

    def close(self):
        if hasattr(self, 'screen'):
            import pygame
            pygame.quit()

def parallel_env(**kwargs):
    return ParallelUAVEnv(**kwargs)