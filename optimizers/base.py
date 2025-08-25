import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class LaycaBase(optim.Optimizer):
	def __init__(
		self, params,
		rho0: float = 3e-3, alpha: float = 0.0,
		eps: float = 1e-12,
		use_projection: bool = True, use_sphere_projection: bool = True,
	):
		defaults = dict(rho0=rho0, alpha=alpha, eps=eps)
		super().__init__(params, defaults)
		self._t = 0
		self.use_projection = use_projection
		self.use_sphere_projection = use_sphere_projection

		self.alpha_multipliers = {}
		self.initial_norms = {}

		if self.param_groups:
			weight_params = self.param_groups[0]['params']
			L = len(weight_params)

			for l, p in enumerate(weight_params):
				if self.use_sphere_projection:
					self.initial_norms[id(p)] = p.detach().norm()

				if alpha != 0.0 and L > 1:
						if alpha > 0:
							multiplier = (1 - alpha) ** (5 * (L - 1 - l) / (L - 1))
						else:
							multiplier = (1 + alpha) ** (5 * l / (L - 1))
						self.alpha_multipliers[id(p)] = multiplier

	def step(self, closure=None):
		raise NotImplementedError

	def _rho_t(self):
		return self.param_groups[0].get('lr', self.param_groups[0]['rho0'])

	def _apply_layca_update(self, p: torch.Tensor, d: torch.Tensor, rho_t: float, group: dict):
		eps = group['eps']
		w = p.detach()

		d_ortho = d
		if self.use_projection:
			w_flat, d_flat = w.view(-1), d.view(-1)
			w_norm2 = torch.dot(w_flat, w_flat) + eps
			proj_alpha = torch.dot(d_flat, w_flat) / w_norm2
			d_ortho = d - proj_alpha * w

		denom = d_ortho.norm().add_(eps)
		d_norm = d_ortho / denom

		multiplier = self.alpha_multipliers.get(id(p), 1.0)
		step = (rho_t * multiplier * w.norm()) * d_norm
		p.add_(-step)

		if self.use_sphere_projection:
			initial_norm = self.initial_norms.get(id(p), 1.0)
			current_norm = p.norm()
			p.mul_(initial_norm / (current_norm + eps))