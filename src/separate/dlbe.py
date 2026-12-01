"""
Dynamic Local Bipartite Encoder (DLBE).
"""

import torch
import torch.nn.functional as F

class DynamicLocalBipartiteEncoder(torch.nn.Module):
    # local UAV-task observation encoder

    def __init__(self, uav_feat_dim, task_feat_dim, hidden_dim_dlbe, max_visible_tasks, numerics):
        # initialize DLBE
        super().__init__()
        self.uav_feat_dim = uav_feat_dim 
        self.task_feat_dim = task_feat_dim 
        self.max_visible_tasks = max_visible_tasks
        # learned position embedding for the ordered visible-task slots
        self.pos_embed = torch.nn.Parameter(torch.randn(max_visible_tasks, hidden_dim_dlbe)) 
        
        self._numerics = numerics
        
        # MLP for UAV embedding
        self.uav_mlp = torch.nn.Sequential(
            torch.nn.Linear(uav_feat_dim, hidden_dim_dlbe),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim_dlbe, hidden_dim_dlbe)
        )
        # MLP for task embedding
        self.task_mlp = torch.nn.Sequential(
            torch.nn.Linear(task_feat_dim, hidden_dim_dlbe),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim_dlbe, hidden_dim_dlbe)
        )
        # MLP for output
        self.output_mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim_dlbe * 3, hidden_dim_dlbe),
            torch.nn.ReLU()
        )

    def forward(self, obs):
        # Encode local obs; return summary z [B, d] and cap-req match scores [B, K].
        batch_size, _ = obs.shape
        
        # Split UAV / task blocks; dummy slots use remaining_norm < 0.
        uav_states = obs[:, :self.uav_feat_dim]  # [B, uav_feat_dim]
        task_states_flat = obs[:, self.uav_feat_dim:]  # [B, K * task_feat_dim]
        task_states = task_states_flat.view(batch_size, self.max_visible_tasks, self.task_feat_dim)  # [B, K, task_feat_dim]

        is_dummy = (task_states[:, :, 3] < 0.0)  # [B, K]
        
        # Capability-requirement cosine match in [0, 1].
        uav_capability = uav_states[:, 3:7]  # [B, 4]
        task_requirement = task_states[:, :, 4:8]  # [B, K, 4]
        dot = torch.sum(uav_capability.unsqueeze(1) * task_requirement, dim=-1)  # [B, K]
        uav_norm = torch.norm(uav_capability, dim=-1, keepdim=True)  # [B, 1]
        task_norm = torch.norm(task_requirement, dim=-1)  # [B, K]
        eps = self._numerics["eps_avoid_zero"]
        match_scores = dot / (uav_norm * task_norm + eps)  # [B, K]
        match_scores = torch.clamp_min(match_scores, 0.0)
        match_scores = match_scores.masked_fill(is_dummy, 0.0)
        
        # Embed UAV (query) and tasks (keys / values) with position.
        uav_emb = self.uav_mlp(uav_states)  # [B, d]
        raw_task_emb = self.task_mlp(task_states)  # [B, K, d]
        task_emb_with_pos = raw_task_emb + self.pos_embed.unsqueeze(0)  # [B, K, d]

        # Soft attention over visible tasks.
        attn_scores = torch.bmm(task_emb_with_pos, uav_emb.unsqueeze(-1)).squeeze(-1)
        attn_scores = attn_scores.masked_fill(is_dummy, self._numerics["softmax_mask_neg"])
        attn_weights = F.softmax(attn_scores, dim=-1)  # [B, K]
        context_vec = torch.bmm(attn_weights.unsqueeze(1), task_emb_with_pos).squeeze(1)  # [B, d]

        # Match-weighted task context.
        match_sum = match_scores.sum(dim=-1, keepdim=True).clamp_min(eps)  # [B, 1]
        normalized_match_scores = match_scores / match_sum
        match_context = torch.bmm(normalized_match_scores.unsqueeze(1), task_emb_with_pos).squeeze(1)
        
        combined = torch.cat([uav_emb, context_vec, match_context], dim=-1)  # [B, 3d]
        z = self.output_mlp(combined)  # [B, d]
        
        return z, match_scores
