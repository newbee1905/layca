import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Tuple

VGG_CONFIGS = {
	# VGG-11: 8 convolutional layers + 3 fully-connected layers
	'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
	# VGG-13: 10 convolutional layers + 3 fully-connected layers
	'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
	# VGG-16: 13 convolutional layers + 3 fully-connected layers
	# Assuming this is also the C10-CNN2 model based on http://torch.ch/blog/2015/07/30/cifar.html
	'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
	# VGG-19: 16 convolutional layers + 3 fully-connected layers
	'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
	# VGG-25 (Custom): 22 convolutional layers + 3 fully-connected layers
	'VGG25': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 256, 'M', 512, 512, 512, 512, 512, 512, 'M', 512, 512, 512, 512, 512, 512, 'M'],
}

class VGG(nn.Module):
	def __init__(self, vgg_name: str, c_in: int = 3, n_class: int = 1000, init_weights: bool = True, input_size: Tuple[int, int] = (32, 32)):
		super(VGG, self).__init__()

		if vgg_name not in VGG_CONFIGS:
			raise ValueError(f"Configuration '{vgg_name}' not found. Available options: {list(VGG_CONFIGS.keys())}")

		config = VGG_CONFIGS[vgg_name]
		self.features = self._make_layers(config, c_in)

		num_pool_layers = config.count('M')
		feature_map_h = input_size[0] // (2 ** num_pool_layers)
		feature_map_w = input_size[1] // (2 ** num_pool_layers)

		if feature_map_h == 0 or feature_map_w == 0:
			raise ValueError(f"Input size {input_size} is too small for {num_pool_layers} pooling layers.")

		last_conv_c_out  = 512
		classifier_features_in = last_conv_c_out * feature_map_h * feature_map_w

		self.classifier = nn.Sequential(
			nn.Linear(classifier_features_in, 4096),
			nn.ReLU(True),
			nn.Dropout(),
			nn.Linear(4096, 4096),
			nn.ReLU(True),
			nn.Dropout(),
			nn.Linear(4096, n_class),
		)

		if init_weights:
			self._initialize_weights()

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.features(x)
		x = torch.flatten(x, 1)
		x = self.classifier(x)

		return x

	def _make_layers(self, config: list, c_in: int) -> nn.Sequential:
		layers = []
		current_c_in = c_in

		for item in config:
			if item == 'M':
				layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
			else:
				c_out = item
				conv2d = nn.Conv2d(current_c_in, c_out, kernel_size=3, padding=1)
				layers.extend([conv2d, nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)])
				current_c_in = c_out

		return nn.Sequential(*layers)

	def _initialize_weights(self):
		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)
			elif isinstance(m, nn.BatchNorm2d):
				nn.init.constant_(m.weight, 1)
				nn.init.constant_(m.bias, 0)
			elif isinstance(m, nn.Linear):
				nn.init.normal_(m.weight, 0, 0.01)
				nn.init.constant_(m.bias, 0)