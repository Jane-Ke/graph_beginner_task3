# 2025-08-02
# read_data.py
# Download and analyze MUTAG dataset

import torch
import torch_geometric.transforms as T
from torch_geometric.utils import degree
from torch_geometric.datasets import TUDataset
import pandas as pd

class NormalizedDegree(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, data):
        deg = degree(data.edge_index[0], dtype=torch.long)
        deg = ((deg - self.mean) / self.std).long()
        data.x = deg.view(-1, 1)
        return data

def load_dataset(dataset_name):
    # Only process TU_MUTAG dataset
    if dataset_name != 'TU_MUTAG':
        raise ValueError(f"Only TU_MUTAG dataset is supported, got: {dataset_name}")
    
    # TU数据集处理
    name = dataset_name[3:]  # Remove 'TU_' prefix
    dataset = TUDataset(root=f'data/TUDataset/{name}', name=name)

    if dataset.num_node_features == 0:
        max_degree = 0
        degs = []
        for data in dataset:
            degs += [degree(data.edge_index[0], dtype=torch.long)]
            max_degree = max(max_degree, degs[-1].max().item())

        mean_deg = torch.cat(degs).float().mean().item()
        std_deg = torch.cat(degs).float().std().item()

        dataset.transform = NormalizedDegree(mean_deg, std_deg)

    dataset = dataset.shuffle()
    train_dataset = dataset[:int(len(dataset) * 0.8)]
    val_dataset = dataset[int(len(dataset) * 0.8):int(len(dataset) * 0.9)]
    test_dataset = dataset[int(len(dataset) * 0.9):]

    return dataset, train_dataset, val_dataset, test_dataset

def analyze_dataset(dataset, dataset_name):
    """
    Analyze dataset and print basic statistics
    """
    print(f"\n=== Dataset Analysis: {dataset_name} ===")
    
    # Basic information
    print(f"Total number of graphs: {len(dataset)}")
    print(f"Number of node features: {dataset.num_node_features}")
    print(f"Number of edge features: {dataset.num_edge_features}")
    print(f"Number of classes: {dataset.num_classes}")
    
    # Collect statistics
    num_nodes_list = []
    num_edges_list = []
    labels_list = []
    
    for data in dataset:
        num_nodes_list.append(data.num_nodes)
        num_edges_list.append(data.num_edges)
        if hasattr(data, 'y') and data.y is not None:
            labels_list.append(data.y.item())
    
    # Create DataFrame for analysis
    df = pd.DataFrame({
        'num_nodes': num_nodes_list,
        'num_edges': num_edges_list
    })
    
    if labels_list:
        df['label'] = labels_list
        print(f"Number of unique labels: {df['label'].nunique()}")
        print("\nLabel distribution:")
        print(df['label'].value_counts().sort_index())
    
    print("\nGraph statistics:")
    print(df.describe())
    
    return df

def main():
    # Only process MUTAG dataset
    dataset_name = 'TU_MUTAG'
    
    try:
        print(f"\n{'='*50}")
        print(f"Processing {dataset_name}")
        print(f"{'='*50}")
        
        dataset, train_dataset, val_dataset, test_dataset = load_dataset(dataset_name)
        
        # Analyze full dataset
        df = analyze_dataset(dataset, dataset_name)
        
        # Analyze train/val/test splits
        print(f"\n--- Dataset Splits for {dataset_name} ---")
        print(f"Train set size: {len(train_dataset)} ({len(train_dataset)/len(dataset)*100:.1f}%)")
        print(f"Validation set size: {len(val_dataset)} ({len(val_dataset)/len(dataset)*100:.1f}%)")
        print(f"Test set size: {len(test_dataset)} ({len(test_dataset)/len(dataset)*100:.1f}%)")
        
        # Sample data inspection
        print(f"\n--- Sample Graph from {dataset_name} ---")
        sample_data = dataset[0]
        print(f"Sample graph has {sample_data.num_nodes} nodes and {sample_data.num_edges} edges")
        if hasattr(sample_data, 'y') and sample_data.y is not None:
            print(f"Sample graph label: {sample_data.y}")
        if hasattr(sample_data, 'x') and sample_data.x is not None:
            print(f"Sample graph node features shape: {sample_data.x.shape}")
            
    except Exception as e:
        print(f"Error processing {dataset_name}: {e}")
        print("This might be due to network issues or the dataset not being available.")

if __name__ == "__main__":
    main()