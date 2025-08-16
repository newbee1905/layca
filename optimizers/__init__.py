import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from optimizers.base import LaycaBase
from optimizers.sgd import LaycaSGD
from optimizers.adam import LaycaAdam
from optimizers.adamw import LaycaAdamW

from utils import _is_weight_param

def build_optimizer(model, args):
	weights = [p for name, p in model.named_parameters() if p.requires_grad and _is_weight_param(name, p)]
	other = [p for name, p in model.named_parameters() if p.requires_grad and not _is_weight_param(name, p)]
	
	param_groups = [
		{'params': weights, 'weight_decay': args.l2},
		{'params': other, 'weight_decay': 0.0},
	]

	optim_name = args.optim.lower()
	if optim_name == 'sgd':
		return optim.SGD(param_groups, lr=args.lr, momentum=0.9, nesterov=True)
	if optim_name == 'adam':
		return optim.Adam(param_groups, lr=args.lr)
	if optim_name == 'adamw':
		return optim.AdamW(param_groups, lr=args.lr)
	
	for group in param_groups:
		group['alpha'] = args.alpha

	if optim_name == 'layca_sgd':
		# Non-weights in LaycaSGD use rho as LR, so we pass the main LR for them
		param_groups[1]['lr'] = args.lr
		return LaycaSGD(param_groups, rho0=args.rho0)
	if optim_name == 'layca_adam':
		return LaycaAdam(param_groups, rho0=args.rho0, lr=args.lr)
	if optim_name == 'layca_adamw':
		return LaycaAdamW(param_groups, rho0=args.rho0, lr=args.lr)
			
	raise ValueError(f"Unknown optimizer {args.optim}")
