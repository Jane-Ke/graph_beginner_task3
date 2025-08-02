# 2025-08-02
# utils.py
# Utility functions

import matplotlib.pyplot as plt
import torch
import os
import numpy as np

def plot_training_curves(train_losses, val_losses, train_accuracies, val_accuracies, save_path):
    """
    Plot training and validation loss and accuracy curves
    
    Args:
        train_losses: List of training losses
        val_losses: List of validation losses
        train_accuracies: List of training accuracies
        val_accuracies: List of validation accuracies
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot loss
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot accuracy
    ax2.plot(train_accuracies, label='Train Accuracy')
    ax2.plot(val_accuracies, label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_comparison_bar(models, pooling_methods, results, metric_name, save_path):
    """
    Plot comparison bar chart for different models and pooling methods
    
    Args:
        models: List of model names
        pooling_methods: List of pooling methods
        results: Dictionary with results {model: {pooling: value}}
        metric_name: Name of the metric being plotted
        save_path: Path to save the plot
    """
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, pooling in enumerate(pooling_methods):
        values = [results[model][pooling] for model in models]
        ax.bar(x + i*width, values, width, label=pooling)
    
    ax.set_xlabel('Models')
    ax.set_ylabel(metric_name)
    ax.set_title(f'Comparison of {metric_name} by Model and Pooling Method')
    ax.set_xticks(x + width)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def accuracy(pred_y, y):
    """
    Calculate accuracy
    
    Args:
        pred_y: Predicted labels
        y: True labels
    
    Returns:
        Accuracy as a float
    """
    return (pred_y == y).sum().item() / len(y)

def save_results_to_file(results, file_path):
    """
    Save results to a text file
    
    Args:
        results: Dictionary of results
        file_path: Path to save the file
    """
    with open(file_path, 'w') as f:
        for key, value in results.items():
            f.write(f"{key}: {value}\n")

def create_dirs_if_not_exist(dirs):
    """
    Create directories if they don't exist
    
    Args:
        dirs: List of directory paths
    """
    for dir_path in dirs:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)