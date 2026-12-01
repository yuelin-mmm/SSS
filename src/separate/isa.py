"""
Identity-aware Shared Actor (ISA).
"""

import torch
import torch.nn.functional as F

class IdentityAwareSharedActor(torch.nn.Module):
    # shared actor with per-UAV identity embedding

    def __init__(self, input_dim, hidden_dim, action_dim, num_agents, agent_emb_dim):
        super().__init__()
        self.num_agents = int(num_agents)
        self.agent_emb_dim = int(agent_emb_dim)
        self.agent_embedding = torch.nn.Embedding(self.num_agents, self.agent_emb_dim)
        self.fc1 = torch.nn.Linear(int(input_dim) + self.agent_emb_dim, int(hidden_dim))
        self.fc2 = torch.nn.Linear(int(hidden_dim), int(hidden_dim))
        self.fc3 = torch.nn.Linear(int(hidden_dim), int(action_dim))

    def forward(self, x, agent_ids):
        emb = self.agent_embedding(agent_ids)
        x_cat = torch.cat([x, emb], dim=-1)
        h1 = F.relu(self.fc1(x_cat))
        h2 = F.relu(self.fc2(h1))
        logits = self.fc3(h2)
        probs = F.softmax(logits, dim=-1)
        return probs
