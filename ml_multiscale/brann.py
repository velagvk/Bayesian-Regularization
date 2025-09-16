from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass


class BRANN(nn.Module):
    """Bayesian Regularized Artificial Neural Network with Levenberg-Marquardt training"""
    
    def __init__(self, in_dim: int, out_dim: int, hidden: List[int]):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.Tanh())  # Tanh activation like in the reference code
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)
        
        # Initialize weights with Glorot uniform
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    
    def get_flat_weights(self) -> np.ndarray:
        """Get all trainable parameters as a flat array"""
        weights = []
        for p in self.parameters():
            weights.append(p.data.view(-1))
        return torch.cat(weights).detach().cpu().numpy()
    
    def set_flat_weights(self, flat_weights: np.ndarray) -> None:
        """Set all trainable parameters from a flat array"""
        idx = 0
        for p in self.parameters():
            size = p.numel()
            p.data = torch.from_numpy(flat_weights[idx:idx+size]).view(p.shape).to(p.device)
            idx += size
    
    def compute_jacobian(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Jacobian of outputs w.r.t. weights and current predictions"""
        x = x.requires_grad_(False)
        batch_size, input_dim = x.shape
        
        # Forward pass to get predictions
        y_pred = self(x)
        output_dim = y_pred.shape[1]
        
        # Compute Jacobian: d(output)/d(weights)
        jacobians = []
        
        for i in range(batch_size):
            for j in range(output_dim):
                # Compute gradient of output[i,j] w.r.t. all parameters
                if i == 0 and j == 0:
                    # Create computation graph for first element
                    y_pred = self(x)
                
                grads = torch.autograd.grad(
                    outputs=y_pred[i, j],
                    inputs=self.parameters(),
                    create_graph=False,
                    retain_graph=True if (i < batch_size-1 or j < output_dim-1) else False
                )
                
                # Flatten gradients
                flat_grad = torch.cat([g.view(-1) for g in grads])
                jacobians.append(flat_grad)
        
        J = torch.stack(jacobians).detach()  # Shape: [batch_size * output_dim, num_params]
        return J, y_pred.detach()
    
    def weights_squared_sum(self) -> float:
        """Compute sum of squared weights for regularization"""
        return sum(torch.sum(p**2).item() for p in self.parameters())
    
    def num_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters())


@dataclass
class BRANNTrainConfig:
    max_epochs: int = 300
    patience: int = 30
    max_jacobian_samples: int = 200
    lm_damping_init: float = 1e-3
    lm_damping_multiplier: float = 10.0
    alpha_init: float = 1.0
    beta_init: float = 1.0
    fallback_lr: float = 1e-3
    verbose: bool = True


def train_brann(
    model: BRANN,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: BRANNTrainConfig
) -> Dict[str, List[float]]:
    """Train BRANN with Levenberg-Marquardt and Bayesian regularization"""
    
    device = next(model.parameters()).device
    x_train_t = torch.from_numpy(x_train.astype(np.float32)).to(device)
    y_train_t = torch.from_numpy(y_train.astype(np.float32)).to(device)
    x_val_t = torch.from_numpy(x_val.astype(np.float32)).to(device)
    y_val_t = torch.from_numpy(y_val.astype(np.float32)).to(device)
    
    # Initialize hyperparameters
    alpha = config.alpha_init  # Weight decay
    beta = config.beta_init    # Data precision
    mu = config.lm_damping_init  # LM damping
    
    # Fallback optimizer
    fallback_optimizer = torch.optim.Adam(model.parameters(), lr=config.fallback_lr)
    
    # Training history
    history = {
        'train_mse': [], 'val_mse': [], 'alpha': [], 'beta': [], 'gamma': [], 'mu': []
    }
    
    # Early stopping
    best_val_mse = float('inf')
    best_weights = model.get_flat_weights()
    patience_counter = 0
    
    # Subsample for Jacobian computation
    n_jac = min(config.max_jacobian_samples, len(x_train))
    jac_indices = np.random.choice(len(x_train), n_jac, replace=False)
    x_jac = x_train_t[jac_indices]
    y_jac = y_train_t[jac_indices]
    
    N = len(x_train) * y_train.shape[1]  # Total data points
    P = model.num_parameters()
    
    if config.verbose:
        print(f"Training BRANN: N_train={len(x_train)}, N_val={len(x_val)}, P={P}, Jac_samples={n_jac}")
    
    for epoch in range(config.max_epochs):
        model.train()
        
        # Compute current errors
        with torch.no_grad():
            train_pred = model(x_train_t)
            val_pred = model(x_val_t)
            train_mse = torch.mean((train_pred - y_train_t)**2).item()
            val_mse = torch.mean((val_pred - y_val_t)**2).item()
            E_D = 0.5 * torch.sum((train_pred - y_train_t)**2).item()
            E_W = 0.5 * model.weights_squared_sum()
        
        # Try Levenberg-Marquardt step
        lm_success = False
        try:
            # Compute Jacobian on subset
            model.eval()
            J, y_pred_jac = model.compute_jacobian(x_jac)
            residual = (y_pred_jac - y_jac).view(-1, 1)
            
            # Convert to numpy for linear algebra
            J_np = J.cpu().numpy().astype(np.float64)
            residual_np = residual.cpu().numpy().astype(np.float64)
            
            # Gauss-Newton approximation: H ≈ J^T J
            JTJ = J_np.T @ J_np
            JTr = J_np.T @ residual_np
            
            # Save current weights
            weights_before = model.get_flat_weights()
            E_D_before = E_D
            
            # Try LM step with current damping
            for lm_attempt in range(6):
                try:
                    # Levenberg-Marquardt: H_lm = J^T J + (μ + α/β) I
                    # Add numerical stability checks
                    reg_term = alpha/beta if beta > 1e-12 else alpha * 1e12
                    reg_term = np.clip(reg_term, 1e-12, 1e12)  # Prevent extreme values
                    mu_clipped = np.clip(mu, 1e-12, 1e12)
                    
                    H_lm = JTJ + (mu_clipped + reg_term) * np.eye(JTJ.shape[0])
                    delta = -np.linalg.solve(H_lm, JTr.flatten()).astype(np.float32)
                    
                    # Apply weight update
                    new_weights = weights_before + delta
                    model.set_flat_weights(new_weights)
                    
                    # Check if improvement
                    with torch.no_grad():
                        new_pred = model(x_train_t)
                        E_D_after = 0.5 * torch.sum((new_pred - y_train_t)**2).item()
                    
                    if E_D_after < E_D_before:
                        # Accept step, reduce damping
                        mu = max(mu / config.lm_damping_multiplier, 1e-12)
                        lm_success = True
                        break
                    else:
                        # Reject step, increase damping
                        model.set_flat_weights(weights_before)
                        mu *= config.lm_damping_multiplier
                        
                except np.linalg.LinAlgError:
                    # Singular matrix, increase damping
                    model.set_flat_weights(weights_before)
                    mu *= config.lm_damping_multiplier
            
        except Exception as e:
            if config.verbose and epoch % 10 == 0:
                print(f"  LM failed at epoch {epoch}: {e}")
        
        # Fallback to gradient descent if LM failed
        if not lm_success:
            model.train()
            fallback_optimizer.zero_grad()
            pred = model(x_train_t)
            loss = beta * torch.mean((pred - y_train_t)**2) + alpha * model.weights_squared_sum() / (2 * P)
            loss.backward()
            fallback_optimizer.step()
        
        # Update Bayesian hyperparameters
        with torch.no_grad():
            train_pred = model(x_train_t)
            E_D = 0.5 * torch.sum((train_pred - y_train_t)**2).item()
            E_W = 0.5 * model.weights_squared_sum()
            
            # Compute effective number of parameters (gamma)
            try:
                # Approximate Hessian for gamma calculation
                H_approx = beta * JTJ + alpha * np.eye(P)
                gamma = P - alpha * np.trace(np.linalg.pinv(H_approx))
                gamma = max(0, min(P, gamma))  # Clamp gamma
            except:
                gamma = P  # Fallback
            
            # Update hyperparameters
            if E_W > 1e-12:
                alpha = max(1e-12, gamma / (2.0 * E_W))
            if E_D > 1e-12 and (N - gamma) > 0:
                beta = max(1e-12, (N - gamma) / (2.0 * E_D))
        
        # Validation and early stopping
        with torch.no_grad():
            val_pred = model(x_val_t)
            val_mse = torch.mean((val_pred - y_val_t)**2).item()
            train_mse = torch.mean((train_pred - y_train_t)**2).item()
        
        # Record history
        history['train_mse'].append(train_mse)
        history['val_mse'].append(val_mse)
        history['alpha'].append(alpha)
        history['beta'].append(beta)
        history['gamma'].append(gamma)
        history['mu'].append(mu)
        
        # Early stopping
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_weights = model.get_flat_weights()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                if config.verbose:
                    print(f"  Early stopping at epoch {epoch}")
                break
        
        # Logging
        if config.verbose and (epoch % 20 == 0 or epoch < 5):
            method = "LM" if lm_success else "Adam"
            print(f"  Epoch {epoch:3d} | Val MSE: {val_mse:.4e} | α: {alpha:.3e} | β: {beta:.3e} | γ: {gamma:.1f} | μ: {mu:.3e} | {method}")
    
    # Restore best weights
    model.set_flat_weights(best_weights)
    return history


def compute_stress_and_jacobian(
    model: BRANN, 
    x_scaler, 
    y_scaler, 
    strain: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute stress and tangent modulus (∂stress/∂strain) for FEA integration
    
    Args:
        model: Trained BRANN model
        x_scaler: Input scaler
        y_scaler: Output scaler  
        strain: Physical strain tensor [n_samples, n_strain_components]
    
    Returns:
        stress: Physical stress tensor [n_samples, n_stress_components]
        tangent: Tangent modulus ∂stress/∂strain [n_samples, n_stress, n_strain]
    """
    device = next(model.parameters()).device
    
    # Normalize input
    strain_norm = (strain - x_scaler.mean_) / x_scaler.scale_
    strain_t = torch.from_numpy(strain_norm.astype(np.float32)).to(device).requires_grad_(True)
    
    # Forward pass
    model.eval()
    stress_norm = model(strain_t)
    
    # Denormalize output
    stress = stress_norm * torch.from_numpy(y_scaler.scale_).to(device) + torch.from_numpy(y_scaler.mean_).to(device)
    
    # Compute Jacobian ∂stress/∂strain
    batch_size, n_stress = stress.shape
    n_strain = strain_t.shape[1]
    
    jacobians = []
    for i in range(batch_size):
        sample_jacobian = []
        for j in range(n_stress):
            grad = torch.autograd.grad(
                outputs=stress[i, j],
                inputs=strain_t,
                create_graph=False,
                retain_graph=True if j < n_stress-1 else False
            )[0]
            sample_jacobian.append(grad[i])  # Gradient for this sample
        jacobians.append(torch.stack(sample_jacobian))
    
    tangent = torch.stack(jacobians)  # [batch_size, n_stress, n_strain]
    
    return stress.detach().cpu().numpy(), tangent.detach().cpu().numpy()
