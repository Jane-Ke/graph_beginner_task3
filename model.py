# 2025-08-02
# model.py
# Graph Neural Network Models

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv, global_mean_pool, global_max_pool

class GCN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes, hidden_dim=64, pooling_type='mean'):
        super(GCN, self).__init__()
        self.pooling_type = pooling_type
        
        self.conv1 = GCNConv(num_node_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x, edge_index, batch):
        # Graph Convolutional Layers
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv3(x, edge_index)
        x = F.relu(x)
        
        # Pooling layer
        if self.pooling_type == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling_type == 'max':
            x = global_max_pool(x, batch)
        elif self.pooling_type == 'min':
            # Implement min pooling using max pooling on negated values
            x = -global_max_pool(-x, batch)
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling_type}")
        
        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

class GAT(torch.nn.Module):
    def __init__(self, num_node_features, num_classes, hidden_dim=64, pooling_type='mean'):
        super(GAT, self).__init__()
        self.pooling_type = pooling_type
        
        # For GAT, we need to account for the heads multiplier
        self.heads = 4
        self.conv1 = GATConv(num_node_features, hidden_dim, heads=self.heads)
        self.conv2 = GATConv(self.heads * hidden_dim, hidden_dim, heads=self.heads)
        self.conv3 = GATConv(self.heads * hidden_dim, hidden_dim, heads=1)  # Last layer with 1 head
        
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x, edge_index, batch):
        # Graph Attention Layers
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv3(x, edge_index)
        x = F.relu(x)
        
        # Pooling layer
        if self.pooling_type == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling_type == 'max':
            x = global_max_pool(x, batch)
        elif self.pooling_type == 'min':
            # Implement min pooling using max pooling on negated values
            x = -global_max_pool(-x, batch)
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling_type}")
        
        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

class GraphSAGE(torch.nn.Module):
    def __init__(self, num_node_features, num_classes, hidden_dim=64, pooling_type='mean'):
        super(GraphSAGE, self).__init__()
        self.pooling_type = pooling_type
        
        self.conv1 = SAGEConv(num_node_features, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.conv3 = SAGEConv(hidden_dim, hidden_dim)
        
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x, edge_index, batch):
        # GraphSAGE Layers
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv3(x, edge_index)
        x = F.relu(x)
        
        # Pooling layer
        if self.pooling_type == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling_type == 'max':
            x = global_max_pool(x, batch)
        elif self.pooling_type == 'min':
            # Implement min pooling using max pooling on negated values
            x = -global_max_pool(-x, batch)
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling_type}")
        
        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

class GIN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes, hidden_dim=64, pooling_type='mean'):
        super(GIN, self).__init__()
        self.pooling_type = pooling_type
        
        # GIN convolution layers
        nn1 = nn.Sequential(nn.Linear(num_node_features, hidden_dim), 
                            nn.ReLU(), 
                            nn.Linear(hidden_dim, hidden_dim))
        self.conv1 = GINConv(nn1)
        
        nn2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), 
                            nn.ReLU(), 
                            nn.Linear(hidden_dim, hidden_dim))
        self.conv2 = GINConv(nn2)
        
        nn3 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), 
                            nn.ReLU(), 
                            nn.Linear(hidden_dim, hidden_dim))
        self.conv3 = GINConv(nn3)
        
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x, edge_index, batch):
        # GIN Layers
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.conv3(x, edge_index)
        x = F.relu(x)
        
        # Pooling layer
        if self.pooling_type == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling_type == 'max':
            x = global_max_pool(x, batch)
        elif self.pooling_type == 'min':
            # Implement min pooling using max pooling on negated values
            x = -global_max_pool(-x, batch)
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling_type}")
        
        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

def get_model(model_name, num_node_features, num_classes, hidden_dim=64, pooling_type='mean'):
    """
    Factory function to get the specified model with the given pooling type
    """
    if model_name == 'GCN':
        return GCN(num_node_features, num_classes, hidden_dim, pooling_type)
    elif model_name == 'GAT':
        return GAT(num_node_features, num_classes, hidden_dim, pooling_type)
    elif model_name == 'GraphSAGE':
        return GraphSAGE(num_node_features, num_classes, hidden_dim, pooling_type)
    elif model_name == 'GIN':
        return GIN(num_node_features, num_classes, hidden_dim, pooling_type)
    else:
        raise ValueError(f"Unknown model name: {model_name}")