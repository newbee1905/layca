import argparse
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms as T
from torchvision.transforms import v2
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from utils import set_seed, RotationMonitor, plot_rotations
from models import make_model
from optimizers import build_optimizer

try:
	import matplotlib.pyplot as plt
	_HAVE_PLT = True
except ImportError:
	_HAVE_PLT = False

# -------------------------
# Data
# -------------------------

def make_dataloaders(dataset_name: str, data_augm: bool, batch_size: int, workers: int, data_root: str):
	"""Creates data loaders for CIFAR10/100 and TinyImageNet."""
	name = dataset_name.lower()
	if name == 'cifar10':
		mean, std = (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)
		DatasetClass = datasets.CIFAR10
		num_classes = 10
		img_size = 32
	elif name == 'cifar100':
		mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
		DatasetClass = datasets.CIFAR100
		num_classes = 100
		img_size = 32
	elif name == 'tiny-imagenet':
		mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225) 
		DatasetClass = lambda root, train, download, transform: datasets.ImageFolder(os.path.join(root, 'train' if train else 'val'), transform=transform)
		num_classes = 200
		img_size = 64
	else:
			raise ValueError(f"Unknown dataset: {dataset_name}")

	if data_augm:
		train_tf = v2.Compose([
			v2.ToImage(),
			v2.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
			v2.RandomHorizontalFlip(),
			v2.TrivialAugmentWide(),
			v2.ToDtype(torch.float32, scale=True),
			v2.Normalize(mean, std),
		])
	else:
		train_tf = v2.Compose([
			v2.ToImage(),
			v2.ToDtype(torch.float32, scale=True),
			v2.Normalize(mean, std),
		])
	
	test_tf = v2.Compose([
		v2.ToImage(),
		v2.ToDtype(torch.float32, scale=True),
		v2.Normalize(mean, std),
	])

	train_set = DatasetClass(data_root, train=True, download=True, transform=train_tf)
	test_set = DatasetClass(data_root, train=False, download=True, transform=test_tf)
	
	train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
	test_loader = DataLoader(test_set, batch_size=batch_size*2, shuffle=False, num_workers=workers, pin_memory=True)
	
	return train_loader, test_loader, num_classes

# -------------------------
# Training Logic
# -------------------------

def train_and_evaluate(
	model, device,
	train_dl, val_dl,
	criterion, optimizer, scheduler=None,
	epochs=100, patience=float('inf'),
	writer=None, checkpoint_path='best_model.pth',
):
	history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'rotations': []}
	best_loss = np.inf
	epochs_no_improve = 0

	rot_monitor = RotationMonitor(model)

	# Assign tqdm iterator to a variable to access set_postfix
	progress_bar = tqdm(range(epochs), total=epochs, desc=f"Training {type(model).__name__}")

	for epoch in progress_bar:
		model.train()
		running_train_loss = 0.0
		if train_dl is None or len(train_dl.dataset) == 0:
			print("Warning: Training dataloader is empty. Skipping training loop.")
			continue

		for inputs, labels in train_dl:
			inputs, labels = inputs.to(device), labels.to(device)
			optimizer.zero_grad()
			outputs = model(inputs)
			loss = criterion(outputs, labels)
			loss.backward()
			optimizer.step()
			running_train_loss += loss.item() * inputs.size(0)

		epoch_train_loss = running_train_loss / len(train_dl.dataset)

		model.eval()
		running_val_loss, correct, total = 0.0, 0, 0
		if val_dl is None or len(val_dl.dataset) == 0:
			print("Warning: Validation dataloader is empty. Skipping validation loop.")
			continue

		with torch.no_grad():
			for inputs, labels in val_dl:
				inputs, labels = inputs.to(device), labels.to(device)
				outputs = model(inputs)
				loss = criterion(outputs, labels)
				running_val_loss += loss.item() * inputs.size(0)
				_, predicted = torch.max(outputs.data, 1)
				total += labels.size(0)
				correct += (predicted == labels).sum().item()

		epoch_val_acc = correct / total if total > 0 else 0
		epoch_val_loss = running_val_loss / len(val_dl.dataset) if total > 0 else 0
		rotations = rot_monitor.measure(model)

		history['train_loss'].append(epoch_train_loss)
		history['val_loss'].append(epoch_val_loss)
		history['val_acc'].append(epoch_val_acc)
		history['rotations'].append(rotations)

		if writer:
			writer.add_scalar('Loss/train', epoch_train_loss, epoch)
			writer.add_scalar('Loss/validation', epoch_val_loss, epoch)
			writer.add_scalar('Accuracy/validation', epoch_val_acc, epoch)
			for layer_name, rot_val in rotations.items():
				writer.add_scalar(f'Rotations/{layer_name}', rot_val, epoch)

		if scheduler:
			scheduler.step()

		if epoch_val_loss < best_loss:
			best_loss = epoch_val_loss
			epochs_no_improve = 0
			torch.save(model.state_dict(), checkpoint_path)
		else:
			epochs_no_improve += 1

		if epochs_no_improve >= patience:
			print(f"Early stopping triggered after {patience} epochs.")
			break

		progress_bar.set_postfix({
			'train_loss': f'{epoch_train_loss:.4f}',
			'val_loss': f'{epoch_val_loss:.4f}',
			'val_acc': f'{epoch_val_acc:.4f}',
			'best_loss': f'{best_loss:.4f}'
		})

	print(f"\nTraining finished. Best validation loss: {best_loss:.4f}.")
	if os.path.exists(checkpoint_path):
		model.load_state_dict(torch.load(checkpoint_path))

	return history


# -------------------------
# Main Execution
# -------------------------
def main():
	p = argparse.ArgumentParser(description="Layca Training Script - Replicated Experiments")
	p.add_argument('--experiment', type=str, default='c10-cnn1', choices=['c10-cnn1', 'c100-resnet', 'tiny-cnn', 'c10-cnn2', 'c100-wrn'])
	p.add_argument('--batch-size', type=int, default=128)
	p.add_argument('--workers', type=int, default=4)
	p.add_argument('--epochs', type=int, default=100)
	p.add_argument('--patience', type=int, default=15, help="Early stopping patience")
	p.add_argument('--lr', type=float, default=0.1, help="Base LR for SGD")
	p.add_argument('--l2', type=float, default=5e-4, help='Weight decay for weights only')
	p.add_argument('--optim', type=str, default='layca_sgd', choices=['sgd', 'layca_sgd'])
	p.add_argument('--rho0', type=float, default=3e-3, help='Initial rotation rate for Layca')
	p.add_argument('--no-data-augm', action='store_true', help="Disable data augmentation")
	p.add_argument('--seed', type=int, default=0)
	p.add_argument('--data-root', type=str, default='./data', help="Root directory for datasets")
	p.add_argument('--outdir', type=str, default='./runs_replicated')
	args = p.parse_args()

	if 'c100' in args.experiment:
		args.dataset = 'cifar100'
	elif 'c10' in args.experiment:
		args.dataset = 'cifar10'
	elif 'tiny' in args.experiment:
		args.dataset = 'tiny-imagenet'

	alphas_to_test = [-0.6, 0.0, 0.6] if 'layca' in args.optim else [0.0]

	for alpha_val in alphas_to_test:
		args.alpha = alpha_val
		
		run_name = f"{args.experiment}_{args.optim}_alpha{args.alpha}_seed{args.seed}"
		print(f"\n{'='*25}\nStarting Run: {run_name}\n{'='*25}")

		set_seed(args.seed)
		device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

		train_dl, val_dl, num_classes = make_dataloaders(
			dataset_name=args.dataset,
			data_augm=not args.no_data_augm,
			batch_size=args.batch_size,
			workers=args.workers,
			data_root=args.data_root
		)

		model = make_model(args.experiment, num_classes).to(device)
		optimizer = build_optimizer(model, args)
		criterion = nn.CrossEntropyLoss()
		scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(args.epochs*0.5), int(args.epochs*0.75)], gamma=0.1)

		run_dir = os.path.join(args.outdir, run_name)
		os.makedirs(run_dir, exist_ok=True)
		writer = SummaryWriter(log_dir=run_dir)
		checkpoint_path = os.path.join(run_dir, 'best_model.pth')

		# Run training
		history = train_and_evaluate(
			model, device,
			train_dl, val_dl,
			criterion, optimizer, scheduler,
			epochs=args.epochs,
			patience=args.patience,
			writer=writer,
			checkpoint_path=checkpoint_path
		)
		
		writer.close()
		
		if _HAVE_PLT and history['rotations']:
			plot_path = os.path.join(run_dir, 'rotations.png')
			plot_rotations([epoch_rots for epoch_rots in history['rotations']], plot_path)
			print(f"Saved rotation plot to {plot_path}")

if __name__ == '__main__':
	main()
