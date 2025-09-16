from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.cluster import KMeans

from .data import DatasetSplits
from .model import MLP, ClusteredModel


@dataclass
class TrainConfig:
	k: int = 4
	hidden: List[int] = None
	dropout: float = 0.0
	l1_lambda: float = 0.0
	l2_lambda: float = 0.0
	lr: float = 1e-3
	batch_size: int = 256
	epochs: int = 200
	patience: int = 20
	device: str = "cpu"
	# Bayesian regularization options
	bayes_reg: bool = False
	alpha_init: float = 1e-3
	beta_init: float = 1.0

	def __post_init__(self):
		if self.hidden is None:
			self.hidden = [64, 64]


def create_dataloaders(x: np.ndarray, y: np.ndarray, batch_size: int) -> Tuple[torch.utils.data.DataLoader, int]:
	ds = torch.utils.data.TensorDataset(torch.from_numpy(x.astype(np.float32)),
										 torch.from_numpy(y.astype(np.float32)))
	loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
	return loader, len(ds)


def _num_parameters(model: nn.Module) -> int:
	return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_per_cluster_models(splits: DatasetSplits, cfg: TrainConfig) -> ClusteredModel:
	device = torch.device(cfg.device)
	# compute stats from train
	input_mean = splits.x_train.mean(axis=0)
	input_std = splits.x_train.std(axis=0) + 1e-8
	output_mean = splits.y_train.mean(axis=0)
	output_std = splits.y_train.std(axis=0) + 1e-8

	xn_train = (splits.x_train - input_mean) / input_std
	xn_val = (splits.x_val - input_mean) / input_std
	xn_test = (splits.x_test - input_mean) / input_std

	yn_train = (splits.y_train - output_mean) / output_std
	yn_val = (splits.y_val - output_mean) / output_std

	# KMeans on normalized inputs
	kmeans = KMeans(n_clusters=cfg.k, random_state=42, n_init=10)
	kmeans.fit(xn_train)

	train_labels = kmeans.predict(xn_train)
	val_labels = kmeans.predict(xn_val)

	in_dim = splits.x_train.shape[1]
	out_dim = splits.y_train.shape[1]

	models: List[MLP] = []
	for k in range(cfg.k):
		# Set static l1/l2 only if not using bayesian reg (alpha will drive L2 if enabled)
		l2 = 0.0 if cfg.bayes_reg else cfg.l2_lambda
		model = MLP(in_dim, out_dim, cfg.hidden, dropout=cfg.dropout,
					l1_lambda=cfg.l1_lambda, l2_lambda=l2).to(device)
		models.append(model)

	# Criterion: sum for BR, mean otherwise
	crit_sum = nn.MSELoss(reduction='sum')
	crit_mean = nn.MSELoss(reduction='mean')

	for k in range(cfg.k):
		idx_train = np.where(train_labels == k)[0]
		idx_val = np.where(val_labels == k)[0]
		if idx_train.size == 0:
			continue
		xtr, ytr = xn_train[idx_train], yn_train[idx_train]
		xvl, yvl = (xn_val[idx_val], yn_val[idx_val]) if idx_val.size > 0 else (xn_val[:0], yn_val[:0])

		loader, ntrain = create_dataloaders(xtr, ytr, cfg.batch_size)
		model = models[k]
		opt = optim.Adam(model.parameters(), lr=cfg.lr)

		# Initialize alpha (weight decay) and beta (data noise precision)
		alpha = cfg.alpha_init
		beta = cfg.beta_init

		best_val = float('inf')
		pat = 0
		for epoch in range(cfg.epochs):
			model.train()
			train_loss_mean = 0.0
			E_D_sum_epoch = 0.0
			for xb, yb in loader:
				xb = xb.to(device)
				yb = yb.to(device)
				opt.zero_grad(set_to_none=True)
				pred = model(xb)
				if cfg.bayes_reg:
					E_D_batch = crit_sum(pred, yb)
					# Use previous epoch's alpha/beta; regularize per-batch with E_W scaled
					E_W = model.weights_squared_sum()
					# Distribute E_W across batches approximately
					loss = beta * E_D_batch + alpha * E_W / max(1, len(loader))
					E_D_sum_epoch += E_D_batch.item()
				else:
					loss = crit_mean(pred, yb) + model.regularization_loss()
				loss.backward()
				opt.step()
				train_loss_mean += loss.item() * xb.size(0)
			train_loss_mean /= max(1, ntrain)

			# Validation MSE (mean) for early stopping
			model.eval()
			with torch.no_grad():
				if idx_val.size > 0:
					pv = model(torch.from_numpy(xvl.astype(np.float32)).to(device))
					val_loss = crit_mean(pv, torch.from_numpy(yvl.astype(np.float32)).to(device)).item()
				else:
					val_loss = train_loss_mean

			# Update alpha/beta after each epoch (Bayesian reg)
			if cfg.bayes_reg:
				# Data: total targets N = n_samples * out_dim
				N = ntrain * out_dim
				P = _num_parameters(model)
				gamma = float(P)  # approximation of effective parameters
				E_W = model.weights_squared_sum().detach().item() + 1e-12
				E_D = float(E_D_sum_epoch) + 1e-12
				alpha = gamma / (2.0 * E_W)
				beta = max(1e-12, (N - gamma) / (2.0 * E_D))

			if val_loss < best_val - 1e-6:
				best_val = val_loss
				pat = 0
			else:
				pat += 1
				if pat >= cfg.patience:
					break

	return ClusteredModel(
		kmeans=kmeans,
		models=models,
		input_mean=input_mean,
		input_std=input_std,
		output_mean=output_mean,
		output_std=output_std,
	)
