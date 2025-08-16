import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class LaycaBase(optim.Optimizer):
	def __init__(
		self, params, 
		rho0: float = 3e-3, alpha: float = 0.0, weight_decay: float = 0.0, eps: float = 1e-12,
		use_projection: bool = True, use_sphere_projection: bool = True,
	):
		defaults = dict(rho0=rho0, alpha=alpha, weight_decay=weight_decay, eps=eps)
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
				# Store initial norm if we need it for step 4
				if self.use_sphere_projection:
					self.initial_norms[id(p)] = p.detach().norm()

				# Calculate alpha multiplier
				if alpha != 0.0:
					if L > 1:
						if alpha > 0: multiplier = (1 - alpha) ** (5 * (L - 1 - l) / (L - 1))
						else: multiplier = (1 + alpha) ** (5 * l / (L - 1))
						self.alpha_multipliers[id(p)] = multiplier
					elif weight_params:
						self.alpha_multipliers[id(p)] = 1.0

	def step(self, closure=None):
		raise NotImplementedError

	def _rho_t(self):
		return self.param_groups[0].get('rho', self.param_groups[0]['rho0'])

	def _apply_layca_update(self, p: torch.Tensor, d: torch.Tensor, rho_t: float, group: dict):
		eps = group['eps']
		w = p
		
		d_ortho = d
		if self.use_projection:
			# (1: project step on space orthogonal to w_t^l)
			w_flat, d_flat = w.view(-1), d.view(-1)
			w_norm2 = torch.dot(w_flat, w_flat) + eps
			proj_alpha = torch.dot(d_flat, w_flat) / w_norm2
			d_ortho = d - proj_alpha * w

		# (2: rotation-based normalization)
		denom = d_ortho.norm().add_(eps)
		d_norm = d_ortho / denom
		
		# (3: perform update)
		multiplier = self.alpha_multipliers.get(id(p), 1.0)
		step = (rho_t * multiplier * w.norm()) * d_norm
		p.add_(-step)

		if self.use_sphere_projection:
			# (4: project weights back on sphere)
			initial_norm = self.initial_norms.get(id(p), 1.0)
			current_norm = p.norm()
			p.mul_(initial_norm / (current_norm + eps))