#!/usr/bin/env python3
"""
Fixed BRANN Training with Real Stress-Strain Data Files
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from ml_multiscale.plotting import plot_stress_strain, parity_plot


class SimpleBRANN(nn.Module):
    """Simplified BRANN using Adam optimizer only"""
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


def train_simple_brann(X_train, y_train, X_val, y_val, hidden_dims=[16], max_epochs=150, lr=5e-4, alpha=0.01):
    """Train simplified BRANN with Adam optimizer"""
    
    # Scale data
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train)
    
    X_train_s = x_scaler.transform(X_train).astype(np.float32)
    X_val_s = x_scaler.transform(X_val).astype(np.float32)
    y_train_s = y_scaler.transform(y_train).astype(np.float32)
    y_val_s = y_scaler.transform(y_val).astype(np.float32)
    
    # Convert to tensors
    X_train_t = torch.tensor(X_train_s)
    X_val_t = torch.tensor(X_val_s)
    y_train_t = torch.tensor(y_train_s)
    y_val_t = torch.tensor(y_val_s)
    
    # Create model
    model = SimpleBRANN(X_train.shape[1], y_train.shape[1], hidden_dims)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    best_val_loss = np.inf
    patience_counter = 0
    patience = 20
    
    print(f"Training Simple BRANN: {X_train.shape[0]} train, {X_val.shape[0]} val samples")
    
    for epoch in range(max_epochs):
        # Training
        model.train()
        optimizer.zero_grad()
        
        y_pred = model(X_train_t)
        data_loss = torch.mean((y_pred - y_train_t)**2)
        reg_loss = alpha * model.weights_squared_sum() / X_train.shape[0]
        total_loss = data_loss + reg_loss
        
        total_loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            y_val_pred = model(X_val_t)
            val_loss = torch.mean((y_val_pred - y_val_t)**2).item()
        
        scheduler.step(val_loss)
        
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d} | Train Loss: {total_loss.item():.4e} | Val Loss: {val_loss:.4e}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break
    
    print(f"  Final validation loss: {best_val_loss:.4e}")
    return model, x_scaler, y_scaler


def train_clustered_brann(X, y, n_clusters=4):
    """Train clustered BRANN models"""
    
    # Cluster based on strain_z (first column)
    cluster_feature = X[:, [0]].astype(np.float64)
    cluster_scaler = StandardScaler()
    cluster_feature_scaled = cluster_scaler.fit_transform(cluster_feature)
    
    # Perform clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(cluster_feature_scaled)
    
    print(f"\nCluster composition (clustered on strain_z):")
    models = {}
    x_scalers = {}
    y_scalers = {}
    
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        if not np.any(mask):
            continue
            
        X_cluster = X[mask]
        y_cluster = y[mask]
        
        strain_min = X_cluster[:, 0].min()
        strain_max = X_cluster[:, 0].max()
        print(f"  Cluster {cluster_id}: {mask.sum():4d} samples | strain range [{strain_min:.4f}, {strain_max:.4f}]")
        
        # Split cluster data
        X_train, X_val, y_train, y_val = train_test_split(
            X_cluster, y_cluster, test_size=0.15, random_state=42
        )
        
        print(f"\n==> Training BRANN for Cluster {cluster_id}")
        
        # Train model for this cluster
        model, x_scaler, y_scaler = train_simple_brann(
            X_train, y_train, X_val, y_val, 
            hidden_dims=[20, 15], max_epochs=200, lr=3e-4, alpha=0.001
        )
        
        models[cluster_id] = model
        x_scalers[cluster_id] = x_scaler
        y_scalers[cluster_id] = y_scaler
    
    return {
        'models': models,
        'x_scalers': x_scalers,
        'y_scalers': y_scalers,
        'kmeans': kmeans,
        'cluster_scaler': cluster_scaler,
        'labels': labels
    }


def predict_clustered(clustered_model, X):
    """Make predictions using clustered model"""
    # Cluster assignment
    cluster_feature = X[:, [0]].astype(np.float64)
    cluster_feature_scaled = clustered_model['cluster_scaler'].transform(cluster_feature)
    labels = clustered_model['kmeans'].predict(cluster_feature_scaled)
    
    # Predict per cluster
    predictions = np.zeros((X.shape[0], 3))  # 3 stress components
    
    for cluster_id in clustered_model['models'].keys():
        mask = labels == cluster_id
        if not np.any(mask):
            continue
        
        model = clustered_model['models'][cluster_id]
        x_scaler = clustered_model['x_scalers'][cluster_id]
        y_scaler = clustered_model['y_scalers'][cluster_id]
        
        X_cluster = X[mask]
        X_norm = x_scaler.transform(X_cluster)
        
        model.eval()
        with torch.no_grad():
            y_norm = model(torch.tensor(X_norm, dtype=torch.float32)).numpy()
        
        y_pred = y_norm * y_scaler.scale_ + y_scaler.mean_
        predictions[mask] = y_pred
        
    return predictions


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
                
            print(f"Loaded {file_path}: {data.shape[0]} samples")
            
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


def plot_results(clustered_model, data, save_dir="outputs/fixed_brann_results"):
    """Plot results"""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    input_cols = ['strain_z', 'strain_x', 'strain_y']
    output_cols = ['stress_z', 'stress_x', 'stress_y']
    
    X = data[input_cols].values.astype(np.float64)
    y = data[output_cols].values.astype(np.float64)
    
    print(f"Generating plots for {len(X)} samples...")
    
    # Get predictions
    y_pred = predict_clustered(clustered_model, X)
    
    # Overall parity plots
    for i, stress_name in enumerate(['stress_z', 'stress_x', 'stress_y']):
        parity_plot(y[:, i], y_pred[:, i], 
                   title=f"Fixed BRANN Parity Plot ({stress_name})", 
                   out_path=str(save_path / f"parity_{stress_name}.png"))
    
    # Cluster-specific plots
    labels = clustered_model['labels']
    
    for cluster_id in clustered_model['models'].keys():
        mask = labels == cluster_id
        if not np.any(mask):
            continue
            
        X_cluster = X[mask]
        y_cluster = y[mask]
        y_pred_cluster = y_pred[mask]
        
        # Sort by strain_z for better visualization
        sort_idx = np.argsort(X_cluster[:, 0])
        
        # Stress-strain curve for stress_z
        plt.figure(figsize=(10, 6))
        plt.plot(X_cluster[sort_idx, 0], y_cluster[sort_idx, 0], 'o-', 
                label='True', markersize=2, alpha=0.7)
        plt.plot(X_cluster[sort_idx, 0], y_pred_cluster[sort_idx, 0], 's-', 
                label='BRANN Predicted', markersize=2, alpha=0.7)
        plt.xlabel('Strain Z')
        plt.ylabel('Stress Z [Pa]')
        plt.title(f'Cluster {cluster_id} - Stress Z vs Strain Z\n'
                 f'({mask.sum()} samples)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path / f"cluster_{cluster_id}_stress_z.png", dpi=200)
        plt.close()
    
    # Calculate and print metrics
    mse_z = np.mean((y[:, 0] - y_pred[:, 0])**2)
    mse_x = np.mean((y[:, 1] - y_pred[:, 1])**2)
    mse_y = np.mean((y[:, 2] - y_pred[:, 2])**2)
    
    r2_z = 1 - np.sum((y[:, 0] - y_pred[:, 0])**2) / np.sum((y[:, 0] - y[:, 0].mean())**2)
    r2_x = 1 - np.sum((y[:, 1] - y_pred[:, 1])**2) / np.sum((y[:, 1] - y[:, 1].mean())**2)
    r2_y = 1 - np.sum((y[:, 2] - y_pred[:, 2])**2) / np.sum((y[:, 2] - y[:, 2].mean())**2)
    
    print(f"\nOverall Model Performance:")
    print(f"  Stress Z - RMSE: {np.sqrt(mse_z):.2e}, R²: {r2_z:.4f}")
    print(f"  Stress X - RMSE: {np.sqrt(mse_x):.2e}, R²: {r2_x:.4f}")
    print(f"  Stress Y - RMSE: {np.sqrt(mse_y):.2e}, R²: {r2_y:.4f}")
    
    print(f"Plots saved to {save_dir}")


def main():
    print("="*80)
    print("FIXED BRANN TRAINING ON REAL DATA")
    print("="*80)
    
    # Configuration
    temperatures = [100, 300, 600, 900, 1200, 1500]
    file_paths = [f"data/uni_stress_strain_{temp}K.out" for temp in temperatures]
    
    # Load real data
    print("Loading real stress-strain data...")
    data = load_real_stress_strain_files(file_paths, temperatures)
    print(f"Total samples loaded: {len(data)}")
    
    # Subsample for manageable training
    subsample_idx = np.arange(0, len(data), 8)  # Every 8th point
    data_sub = data.iloc[subsample_idx].copy()
    print(f"Subsampled to {len(data_sub)} points for efficient training")
    
    # Prepare data
    input_cols = ['strain_z', 'strain_x', 'strain_y']
    output_cols = ['stress_z', 'stress_x', 'stress_y']
    
    X = data_sub[input_cols].values.astype(np.float64)
    y = data_sub[output_cols].values.astype(np.float64)
    
    print(f"\nData shape: X={X.shape}, y={y.shape}")
    
    # Train clustered BRANN
    print("\n" + "="*80)
    print("TRAINING CLUSTERED BRANN")
    print("="*80)
    
    clustered_model = train_clustered_brann(X, y, n_clusters=4)
    
    # Generate plots and evaluation
    print("\n" + "="*80)
    print("GENERATING PLOTS AND EVALUATION")
    print("="*80)
    
    plot_results(clustered_model, data_sub)
    
    print(f"\n{'='*80}")
    print("FIXED BRANN TRAINING COMPLETE!")
    print(f"{'='*80}")
    print(f"✓ Trained {len(clustered_model['models'])} cluster models")
    print(f"✓ Evaluated on {len(data_sub)} samples")
    print(f"✓ Plots saved to: outputs/fixed_brann_results/")


if __name__ == "__main__":
    main()
