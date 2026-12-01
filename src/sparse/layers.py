"""
Sparse graph message-passing layer.
"""

import torch
import torch.nn.functional as F


class SparseMPLayer(torch.nn.Module):
    # weighted neighborhood aggregation with residual; used by UTCG then UUCG

    def __init__(self, in_channels, out_channels):
        # initialize SparseMPLayer
        super().__init__()
        self.out_channels = out_channels
        self.lin = torch.nn.Linear(in_channels, out_channels)

    def forward(self, x, edge_index, edge_weights):
        # x [N, in], edge_index [2, E], edge_weights [E]; returns [N, out]
        num_nodes = x.size(0)

        x_transformed = self.lin(x)  # [N, out]

        # self-loops keep each node's own features
        self_loop_indices = torch.arange(num_nodes, device=x.device)
        self_loop_edge_index = torch.stack([self_loop_indices, self_loop_indices], dim=0)  # [2, N]
        self_loop_weights = torch.ones(num_nodes, device=x.device)

        full_edge_index = torch.cat([edge_index, self_loop_edge_index], dim=1)
        full_edge_weights = torch.cat([edge_weights, self_loop_weights], dim=0)

        source_features = x_transformed[full_edge_index[0]]
        messages = source_features * full_edge_weights.unsqueeze(-1)

        out = torch.zeros(num_nodes, self.out_channels, device=x.device)
        out.scatter_add_(0, full_edge_index[1].unsqueeze(-1).expand(-1, self.out_channels), messages)
        out = out + x  # residual

        return F.relu(out)
