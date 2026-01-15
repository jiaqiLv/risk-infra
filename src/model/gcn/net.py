import torch
import yaml
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from typing import Dict, Any


class GCN(nn.Module):
    """
    Graph Convolutional Network (GCN) implementation for node representation learning.

    Args:
        config_path: Path to the YAML configuration file.
    """

    # Activation function mapping
    ACTIVATION_MAP = {
        'relu': nn.ReLU,
        'leaky_relu': nn.LeakyReLU,
        'elu': nn.ELU,
        'gelu': nn.GELU,
        'tanh': nn.Tanh,
    }

    def __init__(self, config_path: str = './config.yaml'):
        super(GCN, self).__init__()

        # Load configuration from YAML file
        self.config = self._load_config(config_path)
        self.params = self.config['model']

        # Extract parameters
        self.in_channels = self.params['in_channels']
        self.hidden_channels = self.params['hidden_channels']
        self.out_channels = self.params['out_channels']
        self.num_layers = self.params['num_layers']
        self.dropout = self.params['dropout']
        self.bias = self.params['bias']
        self.normalize = self.params['normalize']
        self.improved = self.params.get('improved', False)
        self.add_self_loops = self.params.get('add_self_loops', True)

        # Initialize activation function
        act_name = self.params.get('activation', 'relu')
        self.activation = self.ACTIVATION_MAP.get(act_name, nn.ReLU)()

        # Build the network
        self._build_layers()

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config

    def _build_layers(self):
        """Build GCN layers."""
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # First layer: input -> hidden
        self.convs.append(
            GCNConv(
                in_channels=self.in_channels,
                out_channels=self.hidden_channels,
                improved=self.improved,
                cached=False,
                add_self_loops=self.add_self_loops,
                normalize=self.normalize,
                bias=self.bias,
            )
        )
        self.bns.append(nn.BatchNorm1d(self.hidden_channels))

        # Hidden layers
        for _ in range(self.num_layers - 2):
            self.convs.append(
                GCNConv(
                    in_channels=self.hidden_channels,
                    out_channels=self.hidden_channels,
                    improved=self.improved,
                    cached=False,
                    add_self_loops=self.add_self_loops,
                    normalize=self.normalize,
                    bias=self.bias,
                )
            )
            self.bns.append(nn.BatchNorm1d(self.hidden_channels))

        # Last layer: hidden -> output
        if self.num_layers > 1:
            self.convs.append(
                GCNConv(
                    in_channels=self.hidden_channels,
                    out_channels=self.out_channels,
                    improved=self.improved,
                    cached=False,
                    add_self_loops=self.add_self_loops,
                    normalize=self.normalize,
                    bias=self.bias,
                )
            )

        # Dropout layer
        self.dropout_layer = nn.Dropout(p=self.dropout)

    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass through GCN.

        Args:
            data: PyG Data object containing:
                - x: Node feature matrix (num_nodes, in_channels)
                - edge_index: Graph connectivity (2, num_edges)

        Returns:
            Node embeddings (num_nodes, out_channels)
        """
        x, edge_index = data.x, data.edge_index

        # Apply GCN layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)

            # Apply batch normalization and activation for all but last layer
            if i < len(self.convs) - 1:
                if len(self.bns) > i:
                    x = self.bns[i](x)
                x = self.activation(x)
                x = self.dropout_layer(x)

        return x

    def reset_parameters(self):
        """Reset all learnable parameters."""
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
