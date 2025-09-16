from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch

from .brann import BRANN, BRANNTrainConfig, train_brann, compute_stress_and_jacobian


@dataclass
class ClusteredBRANNModel:
    """Complete clustered BRANN model with scalers and metadata"""
    kmeans: KMeans
    cluster_scaler: StandardScaler
    models: Dict[int, BRANN]
    x_scalers: Dict[int, StandardScaler]
    y_scalers: Dict[int, StandardScaler]
    cluster_info: Dict[int, Dict]
    
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict stress for given strain inputs"""
        # Ensure input is float64 for consistency
        x = x.astype(np.float64)
        
        # Use the same clustering feature that was used during training
        # (assuming cluster_on_strain_component=0 for strain_z)
        cluster_feature = x[:, [0]].astype(np.float64)  # Extract strain_z component as float64
        cluster_feature_scaled = self.cluster_scaler.transform(cluster_feature).astype(np.float64)
        
        # Assign clusters
        labels = self.kmeans.predict(cluster_feature_scaled)
        
        # Predict per cluster
        predictions = np.zeros((x.shape[0], next(iter(self.models.values())).net[-1].out_features))
        
        for cluster_id in self.models.keys():
            mask = labels == cluster_id
            if not np.any(mask):
                continue
                
            x_cluster = x[mask]
            model = self.models[cluster_id]
            x_scaler = self.x_scalers[cluster_id]
            y_scaler = self.y_scalers[cluster_id]
            
            # Normalize and predict
            x_norm = (x_cluster - x_scaler.mean_) / x_scaler.scale_
            x_tensor = torch.from_numpy(x_norm.astype(np.float32))
            
            with torch.no_grad():
                y_norm = model(x_tensor).numpy()
            
            # Denormalize
            y_pred = y_norm * y_scaler.scale_ + y_scaler.mean_
            predictions[mask] = y_pred
            
        return predictions
    
    def predict_with_jacobian(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict stress and tangent modulus for FEA integration"""
        # Ensure input is float64 for consistency
        x = x.astype(np.float64)
        
        # Use the same clustering feature that was used during training
        cluster_feature = x[:, [0]].astype(np.float64)  # Extract strain_z component as float64
        cluster_feature_scaled = self.cluster_scaler.transform(cluster_feature).astype(np.float64)
        labels = self.kmeans.predict(cluster_feature_scaled)
        
        stress_predictions = np.zeros((x.shape[0], next(iter(self.models.values())).net[-1].out_features))
        jacobian_predictions = np.zeros((x.shape[0], 
                                       next(iter(self.models.values())).net[-1].out_features,
                                       x.shape[1]))
        
        for cluster_id in self.models.keys():
            mask = labels == cluster_id
            if not np.any(mask):
                continue
                
            x_cluster = x[mask]
            model = self.models[cluster_id]
            x_scaler = self.x_scalers[cluster_id]
            y_scaler = self.y_scalers[cluster_id]
            
            stress, jacobian = compute_stress_and_jacobian(model, x_scaler, y_scaler, x_cluster)
            stress_predictions[mask] = stress
            jacobian_predictions[mask] = jacobian
            
        return stress_predictions, jacobian_predictions


@dataclass
class ClusteredBRANNConfig:
    """Configuration for clustered BRANN training"""
    # Clustering
    n_clusters: int = 4
    cluster_on_strain_component: int = 0  # Which strain component to cluster on (0=strain_z)
    
    # Architecture search
    neuron_min: int = 8
    neuron_max: int = 20
    depth: int = 2
    num_trials: int = 3
    
    # Training
    search_epochs: int = 100
    final_epochs: int = 300
    test_size: float = 0.15
    random_state: int = 42
    
    # BRANN specific
    brann_config: BRANNTrainConfig = None
    
    def __post_init__(self):
        if self.brann_config is None:
            self.brann_config = BRANNTrainConfig(
                max_epochs=self.final_epochs,
                patience=max(20, self.final_epochs // 10),
                max_jacobian_samples=200,
                verbose=True
            )


def load_stress_strain_files(file_paths: List[str], temperatures: Optional[List[float]] = None) -> pd.DataFrame:
    """
    Load stress-strain data from multiple files
    
    Expected file format (space/tab separated):
    strain_z  stress_zz  strain_xx  stress_xx  strain_yy  stress_yy
    
    Args:
        file_paths: List of paths to stress-strain files
        temperatures: Optional list of temperatures for each file
    
    Returns:
        DataFrame with columns: strain_z, stress_zz, strain_xx, stress_xx, strain_yy, stress_yy, temperature
    """
    all_data = []
    
    for i, file_path in enumerate(file_paths):
        path = Path(file_path)
        if not path.exists():
            print(f"Warning: File not found: {file_path}")
            continue
            
        try:
            # Try to load the data
            data = np.loadtxt(file_path)
            if data.ndim == 1:
                data = data.reshape(1, -1)
                
            # Add temperature column if provided
            if temperatures is not None and i < len(temperatures):
                temp_col = np.full((data.shape[0], 1), temperatures[i])
                data = np.hstack([data, temp_col])
            else:
                # Default temperature
                temp_col = np.full((data.shape[0], 1), 300.0)  
                data = np.hstack([data, temp_col])
                
            all_data.append(data)
            print(f"Loaded {file_path}: {data.shape[0]} samples")
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue
    
    if not all_data:
        raise ValueError("No valid data files could be loaded")
    
    # Combine all data
    combined_data = np.vstack(all_data)
    
    # Create DataFrame
    columns = ['strain_z', 'stress_zz', 'strain_xx', 'stress_xx', 'strain_yy', 'stress_yy', 'temperature']
    df = pd.DataFrame(combined_data, columns=columns)
    
    return df


def train_clustered_brann(
    data: pd.DataFrame,
    config: ClusteredBRANNConfig,
    input_cols: List[str] = None,
    output_cols: List[str] = None
) -> ClusteredBRANNModel:
    """
    Train clustered BRANN models
    
    Args:
        data: DataFrame with stress-strain data
        config: Training configuration
        input_cols: Input column names (default: strain components)
        output_cols: Output column names (default: stress components)
    
    Returns:
        Trained clustered BRANN model
    """
    if input_cols is None:
        input_cols = ['strain_z', 'strain_xx', 'strain_yy']
    if output_cols is None:
        output_cols = ['stress_zz', 'stress_xx', 'stress_yy']
    
    # Prepare data
    X = data[input_cols].values.astype(np.float32)
    y = data[output_cols].values.astype(np.float32)
    
    print(f"Training clustered BRANN with {len(data)} samples")
    print(f"Input features: {input_cols}")
    print(f"Output features: {output_cols}")
    
    # Cluster based on specified strain component
    cluster_feature = X[:, [config.cluster_on_strain_component]].astype(np.float64)
    cluster_scaler = StandardScaler()
    cluster_feature_scaled = cluster_scaler.fit_transform(cluster_feature)
    
    # Perform clustering
    kmeans = KMeans(n_clusters=config.n_clusters, random_state=config.random_state, n_init=10)
    labels = kmeans.fit_predict(cluster_feature_scaled)
    
    # Print cluster information
    print(f"\nCluster composition (clustered on {input_cols[config.cluster_on_strain_component]}):")
    cluster_info = {}
    for k in range(config.n_clusters):
        mask = labels == k
        if np.any(mask):
            strain_min = float(X[mask, config.cluster_on_strain_component].min())
            strain_max = float(X[mask, config.cluster_on_strain_component].max())
            n_samples = int(mask.sum())
            cluster_info[k] = {
                'n_samples': n_samples,
                'strain_min': strain_min,
                'strain_max': strain_max
            }
            print(f"  Cluster {k}: {n_samples:5d} samples | strain range [{strain_min:.4f}, {strain_max:.4f}]")
        else:
            print(f"  Cluster {k}: EMPTY")
    
    # Train models for each cluster
    models = {}
    x_scalers = {}
    y_scalers = {}
    
    for k in range(config.n_clusters):
        mask = labels == k
        if not np.any(mask):
            continue
            
        print(f"\n==> Training BRANN for Cluster {k}")
        
        # Split cluster data
        X_cluster = X[mask]
        y_cluster = y[mask]
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_cluster, y_cluster, 
            test_size=config.test_size, 
            random_state=config.random_state
        )
        
        # Scale data
        x_scaler = StandardScaler().fit(X_train)
        y_scaler = StandardScaler().fit(y_train)
        
        X_train_scaled = x_scaler.transform(X_train)
        X_val_scaled = x_scaler.transform(X_val)
        y_train_scaled = y_scaler.transform(y_train)
        y_val_scaled = y_scaler.transform(y_val)
        
        # Architecture search
        print(f"  Searching optimal architecture...")
        best_neurons = None
        best_val_mse = float('inf')
        
        for n_neurons in range(config.neuron_min, config.neuron_max + 1):
            trial_mses = []
            
            for trial in range(config.num_trials):
                # Create and train model
                model = BRANN(len(input_cols), len(output_cols), [n_neurons] * config.depth)
                
                # Quick training for architecture search
                search_config = BRANNTrainConfig(
                    max_epochs=config.search_epochs,
                    patience=max(10, config.search_epochs // 5),
                    verbose=False
                )
                
                history = train_brann(model, X_train_scaled, y_train_scaled, 
                                    X_val_scaled, y_val_scaled, search_config)
                
                trial_mses.append(min(history['val_mse']))
            
            avg_mse = np.mean(trial_mses)
            print(f"    {n_neurons:2d} neurons: avg val MSE = {avg_mse:.4e}")
            
            if avg_mse < best_val_mse:
                best_val_mse = avg_mse
                best_neurons = n_neurons
        
        print(f"  Best architecture: {best_neurons} neurons (val MSE = {best_val_mse:.4e})")
        
        # Final training with best architecture
        print(f"  Final training...")
        final_model = BRANN(len(input_cols), len(output_cols), [best_neurons] * config.depth)
        
        final_history = train_brann(
            final_model, X_train_scaled, y_train_scaled,
            X_val_scaled, y_val_scaled, config.brann_config
        )
        
        models[k] = final_model
        x_scalers[k] = x_scaler
        y_scalers[k] = y_scaler
        
        final_val_mse = min(final_history['val_mse'])
        print(f"  Final validation MSE: {final_val_mse:.4e}")
    
    return ClusteredBRANNModel(
        kmeans=kmeans,
        cluster_scaler=cluster_scaler,
        models=models,
        x_scalers=x_scalers,
        y_scalers=y_scalers,
        cluster_info=cluster_info
    )


def save_clustered_brann_model(model: ClusteredBRANNModel, save_dir: str) -> None:
    """Save trained clustered BRANN model to disk"""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Save KMeans
    import joblib
    joblib.dump(model.kmeans, save_path / "kmeans.pkl")
    joblib.dump(model.cluster_scaler, save_path / "cluster_scaler.pkl")
    
    # Save each cluster model
    for cluster_id in model.models.keys():
        cluster_dir = save_path / f"cluster_{cluster_id}"
        cluster_dir.mkdir(exist_ok=True)
        
        # Save PyTorch model
        torch.save(model.models[cluster_id].state_dict(), cluster_dir / "model.pth")
        
        # Save scalers
        joblib.dump(model.x_scalers[cluster_id], cluster_dir / "x_scaler.pkl")
        joblib.dump(model.y_scalers[cluster_id], cluster_dir / "y_scaler.pkl")
    
    # Save metadata
    import json
    with open(save_path / "cluster_info.json", 'w') as f:
        json.dump(model.cluster_info, f, indent=2)
    
    print(f"Model saved to {save_dir}")


def load_clustered_brann_model(save_dir: str, input_dim: int, output_dim: int, 
                              hidden_sizes: Dict[int, List[int]]) -> ClusteredBRANNModel:
    """Load trained clustered BRANN model from disk"""
    save_path = Path(save_dir)
    
    # Load KMeans and cluster scaler
    import joblib
    kmeans = joblib.load(save_path / "kmeans.pkl")
    cluster_scaler = joblib.load(save_path / "cluster_scaler.pkl")
    
    # Load cluster info
    import json
    with open(save_path / "cluster_info.json", 'r') as f:
        cluster_info = json.load(f)
    
    # Load models and scalers
    models = {}
    x_scalers = {}
    y_scalers = {}
    
    for cluster_id_str in cluster_info.keys():
        cluster_id = int(cluster_id_str)
        cluster_dir = save_path / f"cluster_{cluster_id}"
        
        # Load model
        model = BRANN(input_dim, output_dim, hidden_sizes[cluster_id])
        model.load_state_dict(torch.load(cluster_dir / "model.pth"))
        models[cluster_id] = model
        
        # Load scalers
        x_scalers[cluster_id] = joblib.load(cluster_dir / "x_scaler.pkl")
        y_scalers[cluster_id] = joblib.load(cluster_dir / "y_scaler.pkl")
    
    return ClusteredBRANNModel(
        kmeans=kmeans,
        cluster_scaler=cluster_scaler,
        models=models,
        x_scalers=x_scalers,
        y_scalers=y_scalers,
        cluster_info=cluster_info
    )
