from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplits:
	x_train: np.ndarray
	y_train: np.ndarray
	x_val: np.ndarray
	y_val: np.ndarray
	x_test: np.ndarray
	y_test: np.ndarray


def load_csv_dataset(csv_path: str, input_cols: list[str], target_cols: list[str],
					   test_size: float = 0.15, val_size: float = 0.15,
					   random_state: int = 42,
					   normalize: bool = True) -> Tuple[DatasetSplits, dict]:
	path = Path(csv_path)
	if not path.exists():
		raise FileNotFoundError(f"CSV not found: {csv_path}")
	df = pd.read_csv(path)
	x = df[input_cols].to_numpy(dtype=np.float32)
	y = df[target_cols].to_numpy(dtype=np.float32)

	stats = {}
	if normalize:
		x_mean, x_std = x.mean(axis=0), x.std(axis=0) + 1e-8
		y_mean, y_std = y.mean(axis=0), y.std(axis=0) + 1e-8
		x = (x - x_mean) / x_std
		y = (y - y_mean) / y_std
		stats = {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}

	x_train, x_tmp, y_train, y_tmp = train_test_split(x, y, test_size=test_size + val_size,
																							 random_state=random_state)
	val_ratio = val_size / (test_size + val_size)
	x_val, x_test, y_val, y_test = train_test_split(x_tmp, y_tmp, test_size=1 - val_ratio,
																		 random_state=random_state)

	return DatasetSplits(x_train, y_train, x_val, y_val, x_test, y_test), stats


def generate_synthetic_stress_strain(n: int = 5000,
										epsilon_max: float = 0.2,
										noise_std: float = 0.01,
										random_state: int = 42) -> pd.DataFrame:
	"""
	Generate synthetic 1D strain input with nonlinear stress and strain-rate features,
	mimicking MD-derived data segmented by strain levels.
	"""
	rng = np.random.default_rng(random_state)
	# Strain and strain rate
	epsilon = rng.uniform(0.0, epsilon_max, size=n)
	d_eps = rng.normal(0.0, 2.0, size=n)
	# Temperature or other feature (optional)
	T = rng.uniform(290.0, 800.0, size=n)
	# Nonlinear stress model with piecewise behavior
	E0 = 150e9
	alpha = 3.0
	stress_elastic = E0 * epsilon * (1 + 0.5 * epsilon)
	visc = 2e9
	stress_rate = visc * np.tanh(0.05 * d_eps)
	therm = -1e8 * np.log1p((T - 290.0) / 100.0)
	stress = stress_elastic * np.exp(alpha * np.clip(epsilon - 0.06, 0, None)) + stress_rate + therm
	stress = stress + rng.normal(0.0, noise_std * np.std(stress), size=n)

	df = pd.DataFrame({
		"strain": epsilon,
		"strain_rate": d_eps,
		"temp": T,
		"stress": stress
	})
	return df


def save_dataframe(df: pd.DataFrame, out_path: str) -> None:
	Path(out_path).parent.mkdir(parents=True, exist_ok=True)
	df.to_csv(out_path, index=False)
