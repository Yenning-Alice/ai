import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

"""GNN binary classifier using GraphSAGE + residual connections + JK-max pooling"""

class Classifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.num_layers = num_layers

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
        )

        # GraphSAGE layers
        self.gnn_layers = nn.ModuleList(
            SAGEConv(hidden_dim, hidden_dim)
            for _ in range(num_layers)
        )

        self.norm_layers = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        )
        self.act_layers = nn.ModuleList(nn.PReLU() for _ in range(num_layers))
        self.drop_layers = nn.ModuleList(
            nn.Dropout(dropout) for _ in range(num_layers)
        )

        # Output head
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.reset_parameters()

    # Initialize linear weights
    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # Forward pass
    def forward(self, x, edge_index):
        # Project features
        h = self.input_proj(x)

        layer_outputs = []

        # GNN layers with residual connections
        for conv, norm, act, drop in zip(
            self.gnn_layers, self.norm_layers, self.act_layers, self.drop_layers
        ):
            residual = h
            h = conv(h, edge_index)
            h = norm(h)
            h = act(h)
            h = drop(h)
            h = h + residual
            layer_outputs.append(h)

        # JK-max: combine all layer outputs
        h_jk = torch.stack(layer_outputs, dim=0).max(dim=0)[0]

        return self.output_head(h_jk).squeeze(-1)
