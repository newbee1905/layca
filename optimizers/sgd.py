import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from optimizers.base import LaycaBase

class LaycaSGD(LaycaBase):
	@torch.no_grad()
	def step(self, closure=None):
		loss = None

		if closure is not None: 
			with torch.enable_grad(): 
				loss = closure()

		self._t += 1
		rho_t = self._rho_t()

		is_weight_group = True
		for group in self.param_groups:
			wd = group.get('weight_decay', 0.0)
			for p in group['params']:
				if p.grad is None: continue
				g = p.grad

				if is_weight_group:
					if wd != 0.0: 
						g = g.add(p, alpha=wd)

					self._apply_layca_update(p, g, rho_t, group)
				else:
					p.add_(g, alpha=-rho_t)
			is_weight_group = False

		return loss