import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from optimizers.base import LaycaBase

class LaycaSGD(LaycaBase):
	@torch.no_grad()
	def step(self, closure=None):
		if closure is not None:
			with torch.enable_grad():
				closure()

		self._t += 1
		rho_t = self._rho_t()

		is_weight_group = True
		for group in self.param_groups:
			for p in group['params']:
				if p.grad is None: continue
				g = p.grad

				if is_weight_group:
					self._apply_layca_update(p, g, rho_t, group)
				else:
					p.add_(g, alpha=-rho_t)
			is_weight_group = False