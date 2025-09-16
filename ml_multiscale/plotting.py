from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_context("talk")
sns.set_style("whitegrid")


def plot_stress_strain(strain: np.ndarray, stress_true: np.ndarray, stress_pred: Optional[np.ndarray] = None,
					  title: str = "Stress-Strain", out_path: Optional[str] = None) -> None:
	plt.figure(figsize=(7, 5))
	plt.plot(strain, stress_true, label="True", lw=2)
	if stress_pred is not None:
		plt.plot(strain, stress_pred, label="Pred", lw=2)
	plt.xlabel("Strain")
	plt.ylabel("Stress")
	plt.title(title)
	plt.legend()
	plt.tight_layout()
	if out_path:
		Path(out_path).parent.mkdir(parents=True, exist_ok=True)
		plt.savefig(out_path, dpi=200)
	plt.close()


def parity_plot(y_true: np.ndarray, y_pred: np.ndarray, title: str = "Parity Plot",
				 out_path: Optional[str] = None) -> None:
	plt.figure(figsize=(6, 6))
	plt.scatter(y_true, y_pred, s=12, alpha=0.6)
	minv = min(np.min(y_true), np.min(y_pred))
	maxv = max(np.max(y_true), np.max(y_pred))
	plt.plot([minv, maxv], [minv, maxv], 'k--', lw=1)
	plt.xlabel("True")
	plt.ylabel("Pred")
	plt.title(title)
	plt.tight_layout()
	if out_path:
		Path(out_path).parent.mkdir(parents=True, exist_ok=True)
		plt.savefig(out_path, dpi=200)
	plt.close()
