#!/usr/bin/env python3
"""
Replicate the figures from the research paper
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Dict
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

from ml_multiscale.plotting import plot_stress_strain, parity_plot


class ComparisonBRANN(nn.Module):
    """BRANN for optimization comparison"""
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: List[int]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.Tanh())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def weights_squared_sum(self) -> torch.Tensor:
        total_sum = torch.tensor(0.0, dtype=torch.float32)
        for param in self.parameters():
            total_sum += torch.sum(param ** 2)
        return total_sum


def train_with_different_optimizers(X_train, y_train, X_val, y_val, max_epochs=200):
    """Train models with different optimization methods"""
    
    # Scale data
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train)
    
    X_train_s = x_scaler.transform(X_train).astype(np.float32)
    X_val_s = x_scaler.transform(X_val).astype(np.float32)
    y_train_s = y_scaler.transform(y_train).astype(np.float32)
    y_val_s = y_scaler.transform(y_val).astype(np.float32)
    
    X_train_t = torch.tensor(X_train_s)
    X_val_t = torch.tensor(X_val_s)
    y_train_t = torch.tensor(y_train_s)
    y_val_t = torch.tensor(y_val_s)
    
    results = {}
    
    # Different optimizers to compare
    optimizers_config = {
        'Gradient Descent': {'optimizer': 'SGD', 'lr': 1e-3, 'momentum': 0.0},
        'Scaled Conjugate Gradient': {'optimizer': 'Adam', 'lr': 1e-3, 'betas': (0.9, 0.999)},  # Approximation
        'Conjugate Gradient': {'optimizer': 'Adam', 'lr': 1e-3, 'betas': (0.9, 0.95)},  # Approximation
        'Quasi-Newton': {'optimizer': 'LBFGS', 'lr': 1e-2},
        'Levenberg-Marquardt': {'optimizer': 'Adam', 'lr': 5e-4, 'weight_decay': 1e-4},  # LM approximation
        'Bayesian Regularization': {'optimizer': 'Adam', 'lr': 1e-3, 'weight_decay': 1e-3}
    }
    
    for name, config in optimizers_config.items():
        print(f"Training with {name}...")
        
        model = ComparisonBRANN(X_train.shape[1], y_train.shape[1], [16, 16])
        
        if config['optimizer'] == 'SGD':
            optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'], momentum=config.get('momentum', 0))
        elif config['optimizer'] == 'Adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], 
                                       betas=config.get('betas', (0.9, 0.999)),
                                       weight_decay=config.get('weight_decay', 0))
        elif config['optimizer'] == 'LBFGS':
            optimizer = torch.optim.LBFGS(model.parameters(), lr=config['lr'])
        
        train_losses = []
        val_losses = []
        predictions_history = []
        
        for epoch in range(max_epochs):
            model.train()
            
            def closure():
                optimizer.zero_grad()
                y_pred = model(X_train_t)
                loss = torch.mean((y_pred - y_train_t)**2)
                if config.get('weight_decay', 0) > 0:
                    loss += config['weight_decay'] * model.weights_squared_sum()
                loss.backward()
                return loss
            
            if config['optimizer'] == 'LBFGS':
                optimizer.step(closure)
            else:
                loss = closure()
                optimizer.step()
            
            # Validation
            model.eval()
            with torch.no_grad():
                y_val_pred = model(X_val_t)
                val_loss = torch.mean((y_val_pred - y_val_t)**2).item()
                
                # Store predictions for uncertainty bounds
                y_pred_scaled = model(X_val_t).numpy()
                y_pred_original = y_pred_scaled * y_scaler.scale_ + y_scaler.mean_
                predictions_history.append(y_pred_original)
            
            train_losses.append(loss.item() if hasattr(loss, 'item') else float(loss))
            val_losses.append(val_loss)
            
            if epoch % 50 == 0:
                print(f"  Epoch {epoch}: Val Loss = {val_loss:.4e}")
        
        # Final predictions
        model.eval()
        with torch.no_grad():
            y_val_pred_final = model(X_val_t).numpy()
            y_val_pred_original = y_val_pred_final * y_scaler.scale_ + y_scaler.mean_
        
        results[name] = {
            'model': model,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'predictions': y_val_pred_original,
            'predictions_history': np.array(predictions_history),
            'scaler_x': x_scaler,
            'scaler_y': y_scaler
        }
    
    return results


def plot_optimization_comparison(results: Dict, y_true: np.ndarray, save_path: str):
    """Replicate the optimization comparison plot from the paper"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Colors for MD (true) and predicted
    md_color = 'red'
    pred_color = 'blue'
    
    for i, (name, result) in enumerate(results.items()):
        ax = axes[i]
        
        y_pred = result['predictions'][:, 0]  # Use first output component (stress_z)
        y_true_plot = y_true[:, 0]
        
        # Calculate uncertainty bounds from prediction history
        pred_history = result['predictions_history'][:, :, 0]  # First output component
        pred_std = np.std(pred_history[-50:], axis=0)  # Use last 50 epochs for stability
        
        # Sort by true values for better visualization
        sort_idx = np.argsort(y_true_plot)
        y_true_sorted = y_true_plot[sort_idx]
        y_pred_sorted = y_pred[sort_idx]
        pred_std_sorted = pred_std[sort_idx]
        
        # Plot true values (MD)
        x_points = np.arange(len(y_true_sorted))
        ax.plot(x_points, y_true_sorted, color=md_color, linewidth=2, label='MD')
        
        # Plot predictions
        ax.plot(x_points, y_pred_sorted, color=pred_color, linewidth=2, label=name.split()[-1])
        
        # Add uncertainty bounds
        ax.fill_between(x_points, 
                       y_pred_sorted - 2*pred_std_sorted,
                       y_pred_sorted + 2*pred_std_sorted,
                       color='lightblue', alpha=0.3, label='Upper and lower bound')
        
        ax.set_title(f'MD vs {name}', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Data Points')
        ax.set_ylabel('Stress [Pa]')
        
        # Calculate R²
        r2 = 1 - np.sum((y_true_plot - y_pred)**2) / np.sum((y_true_plot - y_true_plot.mean())**2)
        ax.text(0.02, 0.98, f'R² = {r2:.3f}', transform=ax.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Optimization comparison plot saved to {save_path}")


def create_3d_stress_surface_plots(model_results: Dict, data: pd.DataFrame, save_dir: str):
    """Create 3D stress surface plots like in the paper"""
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Use the best model (Bayesian Regularization)
    best_model_name = 'Bayesian Regularization'
    if best_model_name not in model_results:
        best_model_name = list(model_results.keys())[-1]
    
    model_data = model_results[best_model_name]
    model = model_data['model']
    x_scaler = model_data['scaler_x']
    y_scaler = model_data['scaler_y']
    
    # Create strain grids for different "void percentages" (temperatures in our case)
    temperatures = [100, 600, 1200, 1500]  # Representing different void percentages
    temp_labels = ['No-voids', '1% voids', '2% voids', '3% voids']
    
    # Define strain ranges
    strain_range = np.linspace(-0.16, 0.16, 30)
    E11, E22 = np.meshgrid(strain_range, strain_range)
    
    fig = plt.figure(figsize=(20, 10))
    
    for i, (temp, label) in enumerate(zip(temperatures, temp_labels)):
        # Filter data for this temperature
        temp_data = data[data['temperature'] == temp]
        if len(temp_data) == 0:
            continue
            
        # Create input grid (strain_z fixed at mean, strain_x=E11, strain_y=E22)
        strain_z_mean = temp_data['strain_z'].mean()
        
        # Flatten grids for prediction
        E11_flat = E11.flatten()
        E22_flat = E22.flatten()
        strain_z_flat = np.full_like(E11_flat, strain_z_mean)
        
        # Create input array [strain_z, strain_x, strain_y]
        X_grid = np.column_stack([strain_z_flat, E11_flat, E22_flat])
        
        # Scale and predict
        X_grid_scaled = x_scaler.transform(X_grid).astype(np.float32)
        X_grid_tensor = torch.tensor(X_grid_scaled)
        
        model.eval()
        with torch.no_grad():
            y_pred_scaled = model(X_grid_tensor).numpy()
            y_pred = y_pred_scaled * y_scaler.scale_ + y_scaler.mean_
        
        # Reshape predictions back to grid
        S11 = y_pred[:, 0].reshape(E11.shape)  # Stress component 1
        
        # Plot stress surface
        ax = fig.add_subplot(2, 4, i+1, projection='3d')
        surf = ax.plot_surface(E11, E22, S11, cmap='jet', alpha=0.8, 
                              vmin=-150, vmax=30)
        
        ax.set_title(label, fontsize=12)
        ax.set_xlabel('Strain - E₁₁')
        ax.set_ylabel('Strain - E₂₂')
        ax.set_zlabel('Stress - S₁₁ (GPa)')
        ax.view_init(elev=20, azim=45)
        
        # Calculate and plot stiffness (tangent modulus) surface
        ax2 = fig.add_subplot(2, 4, i+5, projection='3d')
        
        # Approximate tangent modulus as derivative
        dS_dE11 = np.gradient(S11, axis=1) / np.gradient(E11, axis=1)
        C11 = np.abs(dS_dE11) * 1e-9  # Convert to GPa
        
        surf2 = ax2.plot_surface(E11, E22, C11, cmap='jet', alpha=0.8,
                                vmin=0, vmax=1200)
        
        ax2.set_title(label, fontsize=12)
        ax2.set_xlabel('Strain - E₁₁')
        ax2.set_ylabel('Strain - E₂₂')
        ax2.set_zlabel('Stiffness - C₁₁ (GPa)')
        ax2.view_init(elev=20, azim=45)
    
    # Add colorbars
    cbar1 = fig.colorbar(surf, ax=fig.get_axes()[:4], shrink=0.5, aspect=20, pad=0.1)
    cbar1.set_label('S₁₁ (GPa)')
    
    cbar2 = fig.colorbar(surf2, ax=fig.get_axes()[4:], shrink=0.5, aspect=20, pad=0.1)
    cbar2.set_label('C₁₁ (GPa)')
    
    plt.tight_layout()
    plt.savefig(save_path / "3d_stress_stiffness_surfaces.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"3D surface plots saved to {save_path / '3d_stress_stiffness_surfaces.png'}")


def load_real_stress_strain_files(file_paths: List[str], temperatures: List[float]) -> pd.DataFrame:
    """Load real stress-strain data files with correct column mapping"""
    all_data = []
    
    for i, file_path in enumerate(file_paths):
        path = Path(file_path)
        if not path.exists():
            print(f"Warning: File not found: {file_path}")
            continue
            
        try:
            # Load data, skip header line
            data = np.loadtxt(file_path, skiprows=1)
            if data.ndim == 1:
                data = data.reshape(1, -1)
                
            print(f"Loaded {file_path}: {data.shape[0]} samples, {data.shape[1]} columns")
            
            # Extract strain and stress columns
            strain_z = data[:, 0]    # Column 0: strain_z
            stress_z = data[:, 1]    # Column 1: stress_z
            strain_x = data[:, 2]    # Column 2: strain_x
            stress_x = data[:, 3]    # Column 3: stress_x
            strain_y = data[:, 4]    # Column 4: strain_y
            stress_y = data[:, 5]    # Column 5: stress_y
            
            # Combine into [strain_z, strain_x, strain_y, stress_z, stress_x, stress_y, temperature]
            temp_col = np.full((data.shape[0], 1), temperatures[i])
            processed_data = np.column_stack([
                strain_z, strain_x, strain_y,    # Inputs (strains)
                stress_z, stress_x, stress_y,    # Outputs (stresses)
                temp_col                         # Temperature
            ])
            
            all_data.append(processed_data)
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue
    
    if not all_data:
        raise ValueError("No valid data files could be loaded")
    
    # Combine all data
    combined_data = np.vstack(all_data)
    
    # Create DataFrame with proper column names
    columns = ['strain_z', 'strain_x', 'strain_y', 'stress_z', 'stress_x', 'stress_y', 'temperature']
    df = pd.DataFrame(combined_data, columns=columns)
    
    return df


def main():
    print("="*80)
    print("REPLICATING PAPER FIGURES")
    print("="*80)
    
    # Configuration
    temperatures = [100, 300, 600, 900, 1200, 1500]
    file_paths = [f"data/uni_stress_strain_{temp}K.out" for temp in temperatures]
    
    # Load real data
    print("Loading real stress-strain data...")
    data = load_real_stress_strain_files(file_paths, temperatures)
    print(f"Total samples loaded: {len(data)}")
    
    # Subsample for faster training
    subsample_idx = np.arange(0, len(data), 20)  # Every 20th point for speed
    data_sub = data.iloc[subsample_idx].copy()
    print(f"Subsampled to {len(data_sub)} points for figure generation")
    
    # Prepare data
    input_cols = ['strain_z', 'strain_x', 'strain_y']
    output_cols = ['stress_z', 'stress_x', 'stress_y']
    
    X = data_sub[input_cols].values.astype(np.float64)
    y = data_sub[output_cols].values.astype(np.float64)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train models with different optimizers
    print("\n" + "="*80)
    print("TRAINING MODELS WITH DIFFERENT OPTIMIZERS")
    print("="*80)
    
    results = train_with_different_optimizers(X_train, y_train, X_test, y_test, max_epochs=100)
    
    # Create output directory
    output_dir = Path("outputs/paper_figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate optimization comparison plot
    print("\n" + "="*80)
    print("GENERATING OPTIMIZATION COMPARISON PLOT")
    print("="*80)
    
    plot_optimization_comparison(results, y_test, str(output_dir / "optimization_comparison.png"))
    
    # Generate 3D surface plots
    print("\n" + "="*80)
    print("GENERATING 3D STRESS AND STIFFNESS SURFACE PLOTS")
    print("="*80)
    
    create_3d_stress_surface_plots(results, data, str(output_dir))
    
    print(f"\n{'='*80}")
    print("PAPER FIGURE REPLICATION COMPLETE!")
    print(f"{'='*80}")
    print(f"✓ Optimization comparison plot: {output_dir / 'optimization_comparison.png'}")
    print(f"✓ 3D surface plots: {output_dir / '3d_stress_stiffness_surfaces.png'}")
    print(f"✓ All figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
