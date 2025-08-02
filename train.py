# 2025-08-02
# train.py
# Training script

import torch
import torch.nn.functional as F
from torch_geometric.data import DataLoader
from model import get_model
from read_data import load_dataset
from utils import plot_training_curves, plot_comparison_bar, accuracy, create_dirs_if_not_exist
import os
import json

def train_model(model, train_loader, optimizer, device, max_grad_norm=1.0):
    """
    Train the model for one epoch with gradient clipping
    
    Args:
        model: The model to train
        train_loader: DataLoader for training data
        optimizer: Optimizer for training
        device: Device to use for training
        max_grad_norm: Maximum gradient norm for clipping
    
    Returns:
        Average loss and accuracy for the epoch
    """
    model.train()
    total_loss = 0
    total_acc = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y)
        loss.backward()
        
        # Apply gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
        pred = out.argmax(dim=1)
        total_acc += accuracy(pred, data.y) * data.num_graphs
    return total_loss / len(train_loader.dataset), total_acc / len(train_loader.dataset)
def test_model(model, loader, device):
    """
    Test the model
    
    Args:
        model: The model to test
        loader: DataLoader for test data
        device: Device to use for testing
    
    Returns:
        Average loss and accuracy
    """
    model.eval()
    total_loss = 0
    total_acc = 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            loss = F.cross_entropy(out, data.y)
            total_loss += loss.item() * data.num_graphs
            pred = out.argmax(dim=1)
            total_acc += accuracy(pred, data.y) * data.num_graphs
    return total_loss / len(loader.dataset), total_acc / len(loader.dataset)

def run_experiment(model_name, pooling_type, dataset_name, hidden_dim=64, epochs=100, lr=0.001, max_grad_norm=1.0):
    """
    Run a single experiment with a specific model and pooling type
    
    Args:
        model_name: Name of the model (GCN, GAT, GraphSAGE, GIN)
        pooling_type: Type of pooling (mean, max, min)
        dataset_name: Name of the dataset
        hidden_dim: Hidden dimension size
        epochs: Number of training epochs
        lr: Learning rate
        max_grad_norm: Maximum gradient norm for clipping
    
    Returns:
        Dictionary with results and training history
    """
    # Load dataset
    dataset, train_dataset, val_dataset, test_dataset = load_dataset(dataset_name)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = get_model(
        model_name, 
        dataset.num_node_features, 
        dataset.num_classes, 
        hidden_dim, 
        pooling_type
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Training history
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    
    # Training loop
    best_val_acc = 0
    best_model_state = None
    
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_model(model, train_loader, optimizer, device, max_grad_norm)
        val_loss, val_acc = test_model(model, val_loader, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
        
        if epoch % 20 == 0:
            print(f'Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}, '
                  f'Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
    
    # Load best model state
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Test the model
    test_loss, test_acc = test_model(model, test_loader, device)
    
    # Save training curves
    save_path = f'pic/{dataset_name}/{model_name}_{pooling_type}_training_curves.png'
    plot_training_curves(train_losses, val_losses, train_accuracies, val_accuracies, save_path)
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies,
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc
    }