from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans


class MLP(nn.Module):
	def __init__(self, in_dim: int, out_dim: int, hidden: List[int], dropout: float = 0.0,
				 l1_lambda: float = 0.0, l2_lambda: float = 0.0):
		super().__init__()
		layers: List[nn.Module] = []
		prev = in_dim
		for h in hidden:
			layers.append(nn.Linear(prev, h))
			layers.append(nn.ReLU())
			if dropout > 0:
				layers.append(nn.Dropout(dropout))
			prev = h
		layers.append(nn.Linear(prev, out_dim))
		self.net = nn.Sequential(*layers)
		self.l1_lambda = l1_lambda
		self.l2_lambda = l2_lambda

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x)

	def regularization_loss(self) -> torch.Tensor:
		l1 = torch.tensor(0.0, device=next(self.parameters()).device)
		l2 = torch.tensor(0.0, device=next(self.parameters()).device)
		if self.l1_lambda > 0 or self.l2_lambda > 0:
			for p in self.parameters():
				if p.requires_grad:
					if self.l1_lambda > 0:
						l1 = l1 + p.abs().sum()
					if self.l2_lambda > 0:
						l2 = l2 + (p ** 2).sum()
		return self.l1_lambda * l1 + self.l2_lambda * l2

	def weights_squared_sum(self) -> torch.Tensor:
		w2 = torch.tensor(0.0, device=next(self.parameters()).device)
		for p in self.parameters():
			if p.requires_grad:
				w2 = w2 + (p ** 2).sum()
		return w2


@dataclass
class ClusteredModel:
	kmeans: KMeans
	models: List[MLP]
	input_mean: np.ndarray
	input_std: np.ndarray
	output_mean: np.ndarray
	output_std: np.ndarray

	def predict(self, x: np.ndarray) -> np.ndarray:
		xn = (x - self.input_mean) / (self.input_std + 1e-8)
		labels = self.kmeans.predict(xn)
		x_t = torch.from_numpy(xn.astype(np.float32))
		preds = np.zeros((x.shape[0], self.output_mean.shape[0]), dtype=np.float32)
		for i in range(len(self.models)):
			idx = np.where(labels == i)[0]
			if idx.size == 0:
				continue
			with torch.no_grad():
				yn = self.models[i](x_t[idx])
				y = yn.numpy() * (self.output_std + 1e-8) + self.output_mean
				preds[idx] = y
		return preds
