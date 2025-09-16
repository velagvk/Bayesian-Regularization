#!/usr/bin/env python3
"""
Replicate Figure 9: Training process comparison with 100 datasets
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Assuming we have the main BRANN implementation
from scripts.train_brann import SimpleBRANN, load_real_stress_strain_files


def run_multiple_training_runs(X, y, n_runs=100, algorithm='Adam'):
    """
    Run multiple training runs to generate statistical uncertainty bounds
    like in Figure 9 of the paper
    """
    
    all_predictions = []
    all_losses = []
    
    print(f"Running {n_runs} training runs with {algorithm}...")
    
    for run in range(n_runs):
        # Different random seed for each run
        torch.manual_seed(run)
        np.random.seed(run)
        
        # Random train-test split for each run
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=run
        )
        
        # Scale data
        x_scaler = StandardScaler().fit(X_train)
        y_scaler = StandardScaler().fit(y_train)
        
        X_train_s = x_scaler.transform(X_train).astype(np.float32)
        X_test_s = x_scaler.transform(X_test).astype(np.float32)
        y_train_s = y_scaler.transform(y_train).astype(np.float32)
        y_test_s = y_scaler.transform(y_test).astype(np.float32)
        
        # Create and train model
        model = SimpleBRANN(X.shape[1], y.shape[1], [16, 12])
        
        if algorithm == 'Adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        elif algorithm == 'SGD':
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        elif algorithm == 'LBFGS':
            optimizer = torch.optim.LBFGS(model.parameters(), lr=1e-2)
        
        # Training loop
        X_train_t = torch.tensor(X_train_s)
        X_test_t = torch.tensor(X_test_s)
        y_train_t = torch.tensor(y_train_s)
        y_test_t = torch.tensor(y_test_s)
        
        losses = []
        for epoch in range(100):  # Fixed epochs for consistency
            model.train()
            
            def closure():
                optimizer.zero_grad()
                y_pred = model(X_train_t)
                loss = torch.mean((y_pred - y_train_t)**2)
                loss.backward()
                return loss
            
            if algorithm == 'LBFGS':
                optimizer.step(closure)
            else:
                loss = closure()
                optimizer.step()
            
            losses.append(loss.item())
        
        # Final prediction on test set
        model.eval()
        with torch.no_grad():
            y_pred_s = model(X_test_t).numpy()
            y_pred = y_pred_s * y_scaler.scale_ + y_scaler.mean_
        
        all_predictions.append(y_pred)
        all_losses.append(losses)
        
        if run % 10 == 0:
            print(f"  Completed run {run+1}/{n_runs}")
    
    return np.array(all_predictions), np.array(all_losses), y_test


def plot_figure9_style(results_dict, save_path="outputs/paper_figures/figure9_replication.png"):
    """
    Create Figure 9 style plot with multiple algorithms and uncertainty bounds
    """
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    colors = {'MD': 'red', 'predicted': 'blue'}
    
    for i, (algorithm, (predictions, losses, y_true)) in enumerate(results_dict.items()):
        ax = axes[i]
        
        # Calculate statistics across 100 runs
        pred_mean = np.mean(predictions, axis=0)[:, 0]  # First stress component
        pred_std = np.std(predictions, axis=0)[:, 0]
        y_true_plot = y_true[:, 0]
        
        # Sort for better visualization
        sort_idx = np.argsort(y_true_plot)
        y_true_sorted = y_true_plot[sort_idx]
        pred_mean_sorted = pred_mean[sort_idx]
        pred_std_sorted = pred_std[sort_idx]
        
        x_points = np.arange(len(y_true_sorted))
        
        # Plot uncertainty bounds (shaded area)
        ax.fill_between(x_points,
                       pred_mean_sorted - 2*pred_std_sorted,
                       pred_mean_sorted + 2*pred_std_sorted,
                       color='lightblue', alpha=0.4,
                       label='Upper and lower bound')
        
        # Plot true values (MD)
        ax.plot(x_points, y_true_sorted, color='red', linewidth=2,
               label='MD', marker='o', markersize=2)
        
        # Plot mean prediction
        ax.plot(x_points, pred_mean_sorted, color='blue', linewidth=2,
               label=algorithm, marker='s', markersize=2)
        
        # Calculate R² for mean prediction
        r2 = 1 - np.sum((y_true_plot - pred_mean)**2) / np.sum((y_true_plot - y_true_plot.mean())**2)
        
        ax.set_title(f'MD vs {algorithm}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Data Points')
        ax.set_ylabel('Stress [Pa]')
        
        # Add performance text
        ax.text(0.02, 0.98, f'R² = {r2:.3f}\nStd = {np.mean(pred_std):.3e}',
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure 9 style plot saved to {save_path}")


def main():
    """
    Main function to replicate Figure 9 methodology
    """
    print("="*80)
    print("REPLICATING FIGURE 9: 100 DATASETS TRAINING COMPARISON")
    print("="*80)
    
    # Load data
    temperatures = [100, 300, 600, 900, 1200, 1500]
    file_paths = [f"data/uni_stress_strain_{temp}K.out" for temp in temperatures]
    
    data = load_real_stress_strain_files(file_paths, temperatures)
    
    # Subsample for faster computation
    subsample_idx = np.arange(0, len(data), 20)  # Every 20th point
    data_sub = data.iloc[subsample_idx].copy()
    print(f"Using {len(data_sub)} samples for Figure 9 replication")
    
    # Prepare data
    input_cols = ['strain_z', 'strain_x', 'strain_y']
    output_cols = ['stress_z', 'stress_x', 'stress_y']
    
    X = data_sub[input_cols].values.astype(np.float64)
    y = data_sub[output_cols].values.astype(np.float64)
    
    # Run multiple training runs for different algorithms
    algorithms = ['Adam', 'SGD', 'LBFGS']  # Subset for demonstration
    results = {}
    
    for algorithm in algorithms:
        print(f"\n{'='*60}")
        print(f"TRAINING WITH {algorithm.upper()}")
        print(f"{'='*60}")
        
        predictions, losses, y_test = run_multiple_training_runs(
            X, y, n_runs=20, algorithm=algorithm  # Reduced for demo
        )
        results[algorithm] = (predictions, losses, y_test)
    
    # Create Figure 9 style plot
    print(f"\n{'='*60}")
    print("GENERATING FIGURE 9 STYLE PLOT")
    print(f"{'='*60}")
    
    plot_figure9_style(results)
    
    # Print summary statistics
    print(f"\n{'='*60}")
    print("SUMMARY STATISTICS (like Figure 9)")
    print(f"{'='*60}")
    
    for algorithm, (predictions, losses, y_test) in results.items():
        pred_mean = np.mean(predictions, axis=0)
        pred_std = np.std(predictions, axis=0)
        
        # Overall metrics
        overall_r2 = 1 - np.sum((y_test[:, 0] - pred_mean[:, 0])**2) / np.sum((y_test[:, 0] - y_test[:, 0].mean())**2)
        overall_std = np.mean(pred_std[:, 0])
        
        print(f"{algorithm:15s}: R² = {overall_r2:.3f}, Prediction Std = {overall_std:.3e}")
    
    print(f"\n{'='*80}")
    print("FIGURE 9 REPLICATION COMPLETE!")
    print(f"{'='*80}")
    print("✓ Multiple training runs completed")
    print("✓ Statistical uncertainty bounds calculated")
    print("✓ Algorithm comparison generated")
    print("✓ Results saved to outputs/paper_figures/")


if __name__ == "__main__":
    main()
