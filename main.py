# 2025-08-02
# main.py
# Run experiments for different models and pooling methods

import os
import json
from train import run_experiment
from utils import  plot_comparison_bar,  create_dirs_if_not_exist

def main():
    # Create necessary directories
    create_dirs_if_not_exist(['pic', 'results'])
    
    # Experiment configuration - specifically use only MUTAG dataset
    dataset_name = 'TU_MUTAG'  # Using only MUTAG dataset
    models = ['GCN', 'GAT', 'GraphSAGE', 'GIN']
    pooling_methods = ['mean', 'max', 'min']
    epochs = 100
    hidden_dim = 64
    learning_rate = 0.01
    
    # Store results for comparison
    all_results = {}
    
    # Run experiments for all combinations
    for model_name in models:
        all_results[model_name] = {}
        for pooling_type in pooling_methods:
            print(f"\n{'='*60}")
            print(f"Training {model_name} with {pooling_type} pooling on {dataset_name}")
            print(f"{'='*60}")
            
            # Create directory for dataset if not exists
            dataset_dir = f'pic/{dataset_name}'
            if not os.path.exists(dataset_dir):
                os.makedirs(dataset_dir)
            
            # Run experiment
            result = run_experiment(
                model_name, 
                pooling_type, 
                dataset_name, 
                hidden_dim, 
                epochs, 
                learning_rate
            )
            
            # Store results
            all_results[model_name][pooling_type] = result['test_accuracy']
            
            # Save detailed results
            result_file = f'results/{model_name}_{pooling_type}_{dataset_name}_results.json'
            with open(result_file, 'w') as f:
                json.dump(result, f, indent=2)
            
            print(f"Test Accuracy: {result['test_accuracy']:.4f}")
            print(f"Best Validation Accuracy: {result['best_val_accuracy']:.4f}")
    
    # Plot comparison bar chart
    comparison_save_path = f'pic/{dataset_name}/model_pooling_comparison.png'
    plot_comparison_bar(
        models, 
        pooling_methods, 
        all_results, 
        'Test Accuracy', 
        comparison_save_path
    )
    
    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY OF RESULTS")
    print(f"{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"Epochs: {epochs}")
    print(f"Hidden dimension: {hidden_dim}")
    print("\nTest Accuracies:")
    print("-" * 50)
    for model_name in models:
        print(f"{model_name}:")
        for pooling_type in pooling_methods:
            acc = all_results[model_name][pooling_type]
            print(f"  {pooling_type:>6} pooling: {acc:.4f}")
        print()

if __name__ == "__main__":
    main()