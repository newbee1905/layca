import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from optimizers.base import LaycaBase

class LaycaAdamW(LaycaBase):
	def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps_adam=1e-8, **kwargs):
		super().__init__(params, **kwargs)
		self.lr, self.betas, self.eps_adam = lr, betas, eps_adam

	@torch.no_grad()
	def step(self, closure=None):
		loss = None
		if closure is not None: 
			with torch.enable_grad(): 
				loss = closure()

		self._t += 1
		rho_t = self._rho_t()
		b1, b2 = self.betas

		is_weight_group = True

		for group in self.param_groups:
			wd = group.get('weight_decay', 0.0)

			for p in group['params']:
				if p.grad is None:
					continue

				g = p.grad
				if wd != 0.0: 
					p.mul_(1.0 - (rho_t if is_weight_group else self.lr) * wd)
				
				state = self.state.setdefault(p, {})
				if len(state) == 0: 
					state['step'], state['exp_avg'], state['exp_avg_sq'] = 0, torch.zeros_like(p), torch.zeros_like(p)

				state['step'] += 1

				exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
				exp_avg.mul_(b1).add_(g, alpha=1 - b1)
				exp_avg_sq.mul_(b2).addcmul_(g, g, value=1 - b2)

				m_hat = exp_avg / (1 - b1 ** state['step'])
				v_hat = exp_avg_sq / (1 - b2 ** state['step'])
				precond = m_hat / (v_hat.sqrt() + self.eps_adam)

				if is_weight_group:
					self._apply_layca_update(p, precond, rho_t, group)
				else:
					p.add_(precond, alpha=-self.lr)

			is_weight_group = False

		return loss