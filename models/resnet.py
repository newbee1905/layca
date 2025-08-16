import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
	expansion = 1

	def __init__(self, c_in, c_out, stride=1, dropout=0.1):
		super().__init__()
		self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
		self.bn1 = nn.BatchNorm2d(c_out)

		self.conv2 = nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=False)
		self.bn2 = nn.BatchNorm2d(c_out)

		self.shortcut = nn.Sequential()
		if stride != 1 or c_in != self.expansion * c_out:
			self.shortcut = nn.Sequential(
				nn.Conv2d(c_in, self.expansion * c_out, kernel_size=1, stride=stride, bias=False),
				nn.BatchNorm2d(self.expansion * c_out)
			)

		self.dropout = nn.Dropout(dropout)

	def forward(self, x):
		out = F.relu(self.bn1(self.conv1(x)))
		out = self.dropout(out)
		out = self.bn2(self.conv2(out))

		out = out + self.shortcut(x)
		out = F.relu(out)

		return out

class WideBasicBlock(nn.Module):
	def __init__(self, c_in, c_out, stride=1, dropout_rate=0.0):
		super(WideBasicBlock, self).__init__()
		self.bn1 = nn.BatchNorm2d(c_in)
		self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False)
		
		self.dropout = nn.Dropout(p=dropout_rate)
		
		self.bn2 = nn.BatchNorm2d(c_out)
		self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, stride=stride, padding=1, bias=False)

		self.shortcut = nn.Sequential()
		if stride != 1 or c_in != c_out:
			self.shortcut = nn.Sequential(
				nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False)
			)

	def forward(self, x):
		# Pre-activation path
		# https://arxiv.org/pdf/1605.07146
		out = self.conv1(F.relu(self.bn1(x)))
		out = self.dropout(out)
		out = self.conv2(F.relu(self.bn2(x)))
		
		out += self.shortcut(x)
		
		return out


class ResNet(nn.Module):
	def __init__(self, block, num_blocks, num_classes=100):
		super(ResNet, self).__init__()
		self.c_in = 16

		self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
		self.bn1 = nn.BatchNorm2d(16)
		self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
		self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
		self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
		self.linear = nn.Linear(64 * block.expansion, num_classes)

	def _make_layer(self, block, planes, num_blocks, stride):
		strides = [stride] + [1] * (num_blocks - 1)
		layers = []

		for stride in strides:
			layers.append(block(self.c_in, planes, stride))
			self.c_in = planes * block.expansion

		return nn.Sequential(*layers)

	def forward(self, x):
		out = F.relu(self.bn1(self.conv1(x)))

		out = self.layer1(out)
		out = self.layer2(out)
		out = self.layer3(out)

		out = F.avg_pool2d(out, out.size()[3])
		out = out.view(out.size(0), -1)
		out = self.linear(out)

		return out

class WideResNet(nn.Module):
	def __init__(self, depth, widen_factor, dropout_rate, num_classes=100):
		super().__init__()
		self.c_in = 16

		assert (depth - 4) % 6 == 0, 'Wide-resnet depth should be 6n+4'
		n = (depth - 4) // 6
		k = widen_factor

		n_stages = [16, 16 * k, 32 * k, 64 * k]

		self.conv1 = nn.Conv2d(3, n_stages[0], kernel_size=3, stride=1, padding=1, bias=False)
		self.bn1 = nn.BatchNorm2d(n_stages[0])

		self.layer1 = self._make_layer(BasicBlock, n_stages[1], n, stride=1, dropout_rate=dropout_rate)
		self.layer2 = self._make_layer(BasicBlock, n_stages[2], n, stride=2, dropout_rate=dropout_rate)
		self.layer3 = self._make_layer(BasicBlock, n_stages[3], n, stride=2, dropout_rate=dropout_rate)

		self.linear = nn.Linear(n_stages[3] * BasicBlock.expansion, num_classes)

	def _make_layer(self, block, planes, num_blocks, stride, dropout_rate):
		strides = [stride] + [1] * (num_blocks - 1)
		layers = []

		for stride in strides:
			layers.append(block(self.c_in, planes, stride, dropout_rate))
			self.c_in = planes * block.expansion

		return nn.Sequential(*layers)

	def forward(self, x):
		out = F.relu(self.bn1(self.conv1(x)))
		out = self.layer1(out)
		out = self.layer2(out)
		out = self.layer3(out)

		out = F.avg_pool2d(out, out.size()[3])
		out = out.view(out.size(0), -1)
		out = self.linear(out)

		return out