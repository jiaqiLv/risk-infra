from src.utils.logging import get_logger
from src.config import get_settings
from src.grpc.build import risk_infra_pb2, risk_infra_pb2_grpc
from torch_geometric.data import Data
import torch

logger = get_logger(__name__)

class Registry:

    def __init__(self):
        self.settings = get_settings()

    def train(self):
        raise NotImplementedError
    
    def inference(self,
                  request: risk_infra_pb2.InferenceRequest):
        # TODO: Implement inference logic
        return risk_infra_pb2.InferenceResponse.Decision.APPROVE
    
    def request2graph(self,
                      request: risk_infra_pb2.InferenceRequest) -> Data:
        """Convert InferenceRequest to PyG Data object.

        Args:
            request: InferenceRequest containing SubGraph with nodes and edges

        Returns:
            PyG Data object with x, edge_index, and edge_attr
        """
        subgraph = request.subgraph

        # Build node_id -> index mapping
        node_id_to_idx = {node.node_id: idx for idx, node in enumerate(subgraph.nodes)}

        # Extract node features
        # Sort feature keys to ensure consistent ordering across nodes
        feature_keys = sorted(subgraph.nodes[0].features.keys()) if subgraph.nodes else []
        num_nodes = len(subgraph.nodes)
        num_features = len(feature_keys)

        x = torch.zeros((num_nodes, num_features), dtype=torch.float32)
        for idx, node in enumerate(subgraph.nodes):
            for feat_idx, key in enumerate(feature_keys):
                x[idx, feat_idx] = node.features.get(key, 0.0)

        # Build edge_index and edge_attr
        num_edges = len(subgraph.edges)
        edge_index = torch.zeros((2, num_edges), dtype=torch.long)
        edge_attr = torch.zeros((num_edges, 3), dtype=torch.float32)  # [weight, edge_type_encoded]

        for edge_idx, edge in enumerate(subgraph.edges):
            source_idx = node_id_to_idx.get(edge.source_node_id, 0)
            target_idx = node_id_to_idx.get(edge.target_node_id, 0)

            edge_index[0, edge_idx] = source_idx
            edge_index[1, edge_idx] = target_idx

            # Edge features: [weight, edge_type_encoded]
            edge_type_map = {"TRANSACTION": 0.0, "SOCIAL": 1.0, "DEVICE": 2.0}
            edge_type_encoded = edge_type_map.get(edge.edge_type, 0.0)

            edge_attr[edge_idx, 0] = edge.weight
            edge_attr[edge_idx, 1] = edge_type_encoded

            # Add additional edge features if present
            if edge.features:
                edge_feat_list = list(edge.features.values())
                for i, feat_val in enumerate(edge_feat_list):
                    if i + 2 < edge_attr.shape[1]:
                        edge_attr[edge_idx, i + 2] = feat_val

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

class ModelFactory:
    from src.model.gcn.net import GCN
    from src.model.graphsage.net import GraphSAGE
    MODELS = {
        'gcn': GCN,
        'graphsage': GraphSAGE,
    }

_registry: Registry | None = None

def get_registry() -> Registry:
    global _registry
    if _registry is None:
        _registry = Registry()
    return _registry