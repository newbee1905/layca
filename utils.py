import random
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import numpy as np

try:
	import matplotlib.pyplot as plt
	_HAVE_PLT = True
except ImportError:
	_HAVE_PLT = False

def set_seed(seed: int):
	"""Sets the seed for reproducibility."""
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.deterministic = False
	torch.backends.cudnn.benchmark = True


def _is_weight_param(name: str, p: torch.nn.Parameter) -> bool:
	"""Identifies if a parameter is a 'weight' (conv, linear) vs bias/BN."""
	return p.ndim > 1


def flatten_weights(p: torch.Tensor) -> torch.Tensor:
	"""Flattens a tensor for vector operations."""
	return p.detach().reshape(-1)


@dataclass
class LayerInit:
	"""Stores initial state of a layer's weights."""
	name: str
	w0: torch.Tensor
	w0_norm: float


class RotationMonitor:
	"""Tracks cosine distance to initialization for selected layers."""
	def __init__(self, model: nn.Module):
		self.layers: List[LayerInit] = []
		with torch.no_grad():
			for name, p in model.named_parameters():
				if not _is_weight_param(name, p):
					continue

				w0 = flatten_weights(p).clone().cpu()
				w0_norm = float(w0.norm()) + 1e-12
				self.layers.append(LayerInit(name=name, w0=w0, w0_norm=w0_norm))

	@torch.no_grad()
	def measure(self, model: nn.Module) -> Dict[str, float]:
		"""Measures the current cosine distance for all tracked layers."""
		cos_d: Dict[str, float] = {}

		for li in self.layers:
			p = dict(model.named_parameters())[li.name]

			w = flatten_weights(p).cpu()
			w_norm = float(w.norm()) + 1e-12

			dot = float(w @ li.w0)
			cos = dot / (w_norm * li.w0_norm)
			cos_distance = 1.0 - max(min(cos, 1.0), -1.0)
			cos_d[li.name] = cos_distance

		return cos_d

def plot_rotations(rot_hist: List[Dict[str, float]], out_path: str):
	if not _HAVE_PLT or not rot_hist:
		print("Matplotlib not found or no rotation history. Skipping plot.")
		return

	plt.figure(figsize=(12, 7))

	keys = sorted(list(rot_hist[0].keys()))
	for k in keys:
		ys = [epoch_rotation_data[k] for epoch_rotation_data in rot_hist]
		plt.plot(range(1, len(ys) + 1), ys, label=k)

	plt.xlabel('Epoch')
	plt.ylabel('Cosine Distance to Init (1 - cos)')
	plt.title('Layer Rotations Over Training')
	plt.grid(True, linestyle='--', alpha=0.6)
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()