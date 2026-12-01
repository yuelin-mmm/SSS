"""
Sparse critic: UTCG then UUCG value estimation.
"""

import torch
from .layers import SparseMPLayer

class UTCG(torch.nn.Module):
    # UAV-Task Competition Graph config; edges built in SparseCritic

    @staticmethod
    def topk_visible_uav_task_pairs(match_scores, visibility, max_comp_edges_per_uav, numerics):
        # keep top-k visible UAV-task pairs by match score along the task dim
        # returns (top_vals, top_idx, edge_mask); caller guarantees k > 0
        *_, N = match_scores.shape
        num_tasks_per_uav = min(int(max_comp_edges_per_uav), N)
        masked_scores = match_scores.masked_fill(~visibility, numerics["softmax_mask_neg"])
        top_vals, top_idx = torch.topk(
            masked_scores, k=num_tasks_per_uav, dim=-1, largest=True)
        edge_mask = visibility.gather(-1, top_idx)
        return top_vals, top_idx, edge_mask

    def __init__(self, perception_radius, max_comp_edges_per_uav):
        # initialize UTCG
        super().__init__()
        self.perception_radius = perception_radius
        self.max_comp_edges_per_uav = max_comp_edges_per_uav

class UUCG(torch.nn.Module):
    # UAV-UAV Collaboration Graph config; edges built in SparseCritic

    def __init__(self, perception_radius, max_coll_edges_per_uav):
        # initialize UUCG
        super().__init__()
        self.perception_radius = perception_radius
        self.max_coll_edges_per_uav = max_coll_edges_per_uav

class SparseCritic(torch.nn.Module):
    # UTCG then UUCG message passing, then per-UAV value head

    def __init__(self, uav_state_dim, task_state_dim, hidden_dim_critic,
                 perception_radius,
                 max_coll_edges_per_uav, max_comp_edges_per_uav, numerics):
        # initialize SparseCritic
        super().__init__()
        self._numerics = numerics

        self.utcg = UTCG(perception_radius, max_comp_edges_per_uav)
        self.uucg = UUCG(perception_radius, max_coll_edges_per_uav)

        self.uav_proj = torch.nn.Linear(uav_state_dim, hidden_dim_critic)
        self.task_proj = torch.nn.Linear(task_state_dim, hidden_dim_critic)

        self.utcg_mp = SparseMPLayer(hidden_dim_critic, hidden_dim_critic)
        self.uucg_mp = SparseMPLayer(hidden_dim_critic, hidden_dim_critic)

        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim_critic, hidden_dim_critic // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim_critic // 2, 1),
        )

    @staticmethod
    def _empty_compe_edges(device):
        # return empty edges for UTCG
        empty_l = torch.empty((0,), dtype=torch.long, device=device)
        empty_f = torch.empty((0,), dtype=torch.float, device=device)
        return empty_l, empty_l, empty_l, empty_f

    @staticmethod
    def _empty_collab_edges(device):
        # return empty edges for UUCG
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float, device=device),
        )

    def _build_sparse_compe_edges(self, uav_states, task_states, visibility):
        # build sparse UAV-task edges: same top-k / cap-req rule as DLBE match scores
        # returns (b_idx, u_idx, t_idx, chosen_match)
        B, M, _ = uav_states.shape
        _, N, _ = task_states.shape
        device = uav_states.device

        max_comp_edges = self.utcg.max_comp_edges_per_uav
        if min(int(max_comp_edges), N) <= 0:
            return self._empty_compe_edges(device)

        u_cap = uav_states[:, :, 3:7]  # [B, M, 4]
        t_req = task_states[:, :, 4:8]  # [B, N, 4]
        idle_uav_mask = (uav_states[:, :, 7] > 0.5).unsqueeze(2)  # [B, M, 1]
        pending_task_mask = (task_states[:, :, 8] > 0.5).unsqueeze(1)  # [B, 1, N]
        effective_visibility = visibility & idle_uav_mask & pending_task_mask
        eps = self._numerics["eps_avoid_zero"]

        # dense path is faster at small M/N (avoids Python batch loops)
        if N <= 256 and M <= 16:
            dot = torch.einsum('bmd,bnd->bmn', u_cap, t_req)  # [B, M, N]
            denom = (
                torch.norm(u_cap, dim=-1, keepdim=True) *
                torch.norm(t_req, dim=-1).unsqueeze(1)
            ) + eps
            match_scores = torch.clamp_min(dot / denom, 0.0)  # [B, M, N]
            top_vals, top_idx, edge_mask = UTCG.topk_visible_uav_task_pairs(
                match_scores,
                effective_visibility,
                max_comp_edges,
                self._numerics
            )
            if not edge_mask.any():
                return self._empty_compe_edges(device)
            b_idx, u_idx, rank_slot = torch.where(edge_mask)
            t_idx = top_idx[b_idx, u_idx, rank_slot].to(torch.long)
            chosen_match = top_vals[b_idx, u_idx, rank_slot].to(torch.float)
            return b_idx.to(torch.long), u_idx.to(torch.long), t_idx, chosen_match

        neg_large = self._numerics["softmax_mask_neg"]
        max_keep = int(max_comp_edges)
        b_chunks = []
        u_chunks = []
        t_chunks = []
        s_chunks = []
        for b in range(B):
            # process each batch element
            eff_vis_b = effective_visibility[b]  # [M, N]
            candidate_task_mask = eff_vis_b.any(dim=0)  # [N]
            if not candidate_task_mask.any():
                continue
            cand_task_idx = torch.where(candidate_task_mask)[0]  # [N']
            n_cand = int(cand_task_idx.numel())
            t_req_b = t_req[b, cand_task_idx]  # [N', 4]
            dot = torch.einsum('md,nd->mn', u_cap[b], t_req_b)  # [M, N']
            denom = (
                torch.norm(u_cap[b], dim=-1, keepdim=True) *
                torch.norm(t_req_b, dim=-1).unsqueeze(0)
            ) + eps
            match_scores = torch.clamp_min(dot / denom, 0.0)  # [M, N']
            eff_vis_sub = eff_vis_b[:, cand_task_idx]  # [M, N']
            masked_scores = match_scores.masked_fill(~eff_vis_sub, neg_large)
            k = min(max_keep, n_cand)
            top_vals, top_pos = torch.topk(masked_scores, k=k, dim=1, largest=True)  # [M, k]
            edge_mask = eff_vis_sub.gather(1, top_pos)  # [M, k]
            if not edge_mask.any():
                continue
            u_idx_b, rank_slot = torch.where(edge_mask)
            t_idx_b = cand_task_idx[top_pos[u_idx_b, rank_slot]].to(torch.long)
            s_idx_b = top_vals[u_idx_b, rank_slot].to(torch.float)
            b_idx_b = torch.full((u_idx_b.numel(),), b, dtype=torch.long, device=device)
            b_chunks.append(b_idx_b)
            u_chunks.append(u_idx_b.to(torch.long))
            t_chunks.append(t_idx_b)
            s_chunks.append(s_idx_b)
        if len(s_chunks) == 0:
            return self._empty_compe_edges(device)
        b_idx = torch.cat(b_chunks, dim=0)
        u_idx = torch.cat(u_chunks, dim=0)
        t_idx = torch.cat(t_chunks, dim=0)
        chosen_match = torch.cat(s_chunks, dim=0)
        return b_idx, u_idx, t_idx, chosen_match

    def _build_sparse_collab_edges(self, uav_states):
        # build sparse UAV-UAV edges from distance + capability similarity within perception radius
        B, M, _ = uav_states.shape
        device = uav_states.device
        radius = self.uucg.perception_radius
        max_nb = self.uucg.max_coll_edges_per_uav

        if M <= 1 or max_nb <= 0 or radius <= 0:
            return self._empty_collab_edges(device)

        max_neighbors_effective = min(max_nb, M - 1)
        positions = uav_states[:, :, :2]  # [B, M, 2]
        active_mask = (uav_states[:, :, 7] > 0.5)  # [B, M]
        u_cap = uav_states[:, :, 3:7]  # [B, M, 4]
        eps = self._numerics["eps_avoid_zero"]
        masked_large = self._numerics["masked_dist_large"]

        # dense path for small fleets
        if M <= 16:
            dist_mm = torch.cdist(positions, positions, p=2)  # [B, M, M]
            within_radius = (dist_mm <= radius) & (dist_mm > 0)
            active_pair = active_mask.unsqueeze(2) & active_mask.unsqueeze(1)
            cand_mask = within_radius & active_pair
            if not cand_mask.any():
                return self._empty_collab_edges(device)
            dist_masked = dist_mm.masked_fill(~cand_mask, masked_large)
            topd, topj = torch.topk(dist_masked, k=max_neighbors_effective, dim=2, largest=False)
            nb_mask = cand_mask.gather(2, topj)
            if not nb_mask.any():
                return self._empty_collab_edges(device)
            b_idx, u_idx, rank_slot = torch.where(nb_mask)
            v_idx = topj[b_idx, u_idx, rank_slot].to(torch.long)
            d_sel = topd[b_idx, u_idx, rank_slot]
            dist_scores = 1.0 - (d_sel / radius)
            dist_scores = torch.clamp(dist_scores, 0.0, 1.0)
            cap_dot = torch.sum(u_cap[b_idx, u_idx] * u_cap[b_idx, v_idx], dim=-1)
            cap_den = (
                torch.norm(u_cap[b_idx, u_idx], dim=-1) *
                torch.norm(u_cap[b_idx, v_idx], dim=-1)
            ) + eps
            cap_scores = torch.clamp(cap_dot / cap_den, 0.0, 1.0)
            factors = torch.stack([dist_scores, cap_scores], dim=1)
            factors = torch.clamp(factors, eps, 1.0)
            edge_weights = torch.exp(torch.mean(torch.log(factors), dim=1)).to(torch.float)
            src = (b_idx * M + u_idx).to(torch.long)
            tgt = (b_idx * M + v_idx).to(torch.long)
            edge_index = torch.stack([src, tgt], dim=0)
            return edge_index, edge_weights

        src_chunks = []
        tgt_chunks = []
        w_chunks = []
        for b in range(B):
            # process each batch element
            active_idx = torch.where(active_mask[b])[0]
            active_cnt = int(active_idx.numel())
            if active_cnt <= 1:
                continue
            k_b = min(max_neighbors_effective, active_cnt - 1)
            pos_active = positions[b, active_idx]  # [A, 2]
            cap_active = u_cap[b, active_idx]  # [A, 4]
            dist_aa = torch.cdist(pos_active, pos_active, p=2)  # [A, A]
            cand_mask = (dist_aa <= radius) & (dist_aa > 0)
            if not cand_mask.any():
                continue
            dist_masked = dist_aa.masked_fill(~cand_mask, masked_large)
            topd, topj = torch.topk(dist_masked, k=k_b, dim=1, largest=False)  # [A, k_b]
            nb_mask = cand_mask.gather(1, topj)  # [A, k_b]
            if not nb_mask.any():
                continue
            src_local, rank_slot = torch.where(nb_mask)
            tgt_local = topj[src_local, rank_slot]
            d_sel = topd[src_local, rank_slot]
            src_global = active_idx[src_local]
            tgt_global = active_idx[tgt_local]
            dist_scores = 1.0 - (d_sel / radius)
            dist_scores = torch.clamp(dist_scores, 0.0, 1.0)
            cap_src = cap_active[src_local]
            cap_tgt = cap_active[tgt_local]
            cap_dot = torch.sum(cap_src * cap_tgt, dim=-1)
            cap_den = torch.norm(cap_src, dim=-1) * torch.norm(cap_tgt, dim=-1) + eps
            cap_scores = torch.clamp(cap_dot / cap_den, 0.0, 1.0)
            factors = torch.stack([dist_scores, cap_scores], dim=1)
            factors = torch.clamp(factors, eps, 1.0)
            w_sel = torch.exp(torch.mean(torch.log(factors), dim=1)).to(torch.float)
            src_flat = (b * M + src_global).to(torch.long)
            tgt_flat = (b * M + tgt_global).to(torch.long)
            src_chunks.append(src_flat)
            tgt_chunks.append(tgt_flat)
            w_chunks.append(w_sel)

        if len(w_chunks) == 0:
            return self._empty_collab_edges(device)

        src = torch.cat(src_chunks, dim=0)
        tgt = torch.cat(tgt_chunks, dim=0)
        edge_weights = torch.cat(w_chunks, dim=0)
        edge_index = torch.stack([src, tgt], dim=0)
        return edge_index, edge_weights

    def forward(self, global_state_dict, actor_probs, selected_task_ids):
        # per-UAV values from global state + actor probs + selected task ids
        # keys: uav_states, task_states, visibility; actor_probs [B, M, A]; returns [B, M]
        uav_states = global_state_dict['uav_states']  # [B, M, D_u]
        task_states = global_state_dict['task_states']  # [B, N, D_t]
        visibility = global_state_dict['visibility']  # [B, M, N]

        B, M, _ = uav_states.shape
        _, N, _ = task_states.shape
        device = uav_states.device

        uav_emb = self.uav_proj(uav_states)  # [B, M, d]
        task_emb = self.task_proj(task_states)  # [B, N, d]

        # 1) competition graph
        b_idx, u_idx, t_idx, chosen_match = self._build_sparse_compe_edges(
            uav_states, task_states, visibility
        )

        if b_idx.numel() > 0:
            action_conf = torch.clamp(1.0 - actor_probs[:, :, 0], 0.0, 1.0)  # [B, M]
            chosen_action = action_conf[b_idx, u_idx]  # [E]
            # Boost edges that match the actually selected global task id.
            sel = selected_task_ids[b_idx, u_idx]
            is_sel = (sel == t_idx) & (sel >= 0)
            chosen_action = torch.where(is_sel, torch.ones_like(chosen_action), chosen_action)

            task_urg = torch.clamp(task_states[b_idx, t_idx, 2], 0.0, 1.0)  # [E]
            task_rem = torch.clamp(task_states[b_idx, t_idx, 3], 0.0, 1.0)  # [E]
            task_time_pressure = 1.0 - task_rem  # less remaining time means higher pressure

            u_pos = uav_states[:, :, :2]  # [B, M, 2]
            t_pos = task_states[:, :, :2]  # [B, N, 2]
            dists = torch.norm(u_pos[b_idx, u_idx] - t_pos[b_idx, t_idx], dim=1)  # [E]
            dist_score = 1.0 - (dists / self.utcg.perception_radius)
            dist_score = torch.clamp(dist_score, 0.0, 1.0)

            factors = torch.stack(
                [chosen_match, dist_score, chosen_action, task_urg, task_time_pressure], dim=1
            )  # [E, 5]
            factors = torch.clamp(factors, self._numerics["eps_avoid_zero"], 1.0)
            comp_w = torch.exp(torch.mean(torch.log(factors), dim=1))  # [E]

            node_stride = M + N
            src = b_idx * node_stride + u_idx
            tgt = b_idx * node_stride + (M + t_idx)
            comp_edge_index = torch.stack([src, tgt], dim=0).to(torch.long)  # [2, E]
            comp_edge_weights = comp_w.to(torch.float)
        else:
            comp_edge_index, comp_edge_weights = self._empty_collab_edges(device)

        # competition message passing over bipartite UAV+task nodes
        combined_nodes = torch.cat([uav_emb, task_emb], dim=1).reshape(B * (M + N), -1)
        updated_nodes = self.utcg_mp(combined_nodes, comp_edge_index, comp_edge_weights)  # [B*(M+N), d]
        updated_uav = updated_nodes.view(B, M + N, -1)[:, :M, :].reshape(B * M, -1)

        # 2) collaboration graph
        collab_edge_index, collab_edge_weights = self._build_sparse_collab_edges(uav_states)
        final_uav = self.uucg_mp(updated_uav, collab_edge_index, collab_edge_weights)  # [B*M, d]

        values = self.value_head(final_uav).squeeze(-1).view(B, M)  # [B, M]
        return values
