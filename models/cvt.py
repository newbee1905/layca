import torch
import torch.nn as nn
import torch.nn.functional as F

import math

from dataclasses import dataclass

class RMSNorm(nn.Module):
	"""
	Root Mean Square Layer Normalization.
	From the Gemma paper: https://github.com/google/gemma_pytorch/blob/main/gemma/model.py
	"""
	def __init__(self, dim: int, eps: float = 1e-6, add_unit_offset: bool = True):
		super().__init__()
		self.eps = eps
		self.add_unit_offset = add_unit_offset
		self.weight = nn.Parameter(torch.zeros(dim))

	def forward(self, x):
		variance = x.pow(2).mean(dim=-1, keepdim=True)
		out = x * torch.rsqrt(variance + self.eps)
		if self.add_unit_offset:
			out = out * (1 + self.weight)
		else:
			out = out * self.weight
		return out

@dataclass
class CvTConfig:
	""" Configuration class for the Improved CvT model. """
	d_model: int = 192
	n_heads: int = 6
	# For Grouped-Query Attention, current does not work well, please set n_kv_heads the same as n_heads
	n_kv_heads: int = 2	
	depth: int = 5
	dropout: float = 0.1
	# CvT specific
	img_size: int = 32
	in_channels: int = 3
	num_classes: int = 10
	patch_size: int = 4
	stride: int = 2

	norm: nn.Module = RMSNorm

class FeedForward(nn.Module):
	""" ReGLU Feed Forward"""
	def __init__(self, config: CvTConfig):
		super().__init__()
		d_ff = config.d_model * 4
		self.fc1 = nn.Linear(config.d_model, d_ff * 2)
		self.fc2 = nn.Linear(d_ff, config.d_model)
		self.dropout = nn.Dropout(config.dropout)

	def forward(self, x):
		x, gate = self.fc1(x).chunk(2, dim=-1)
		x = F.relu(x) * gate

		x = self.fc2(x)

		x = self.dropout(x)

		return x


class GhostModule(nn.Module):
	def __init__(self, in_channels, out_channels, kernel_size=1, ratio=2, dw_kernel_size=3, stride=1):
		super().__init__()
		self.out_channels = out_channels
		init_channels = math.ceil(out_channels / ratio)
		new_channels = init_channels * (ratio - 1)

		self.primary_conv = nn.Sequential(
			nn.Conv2d(in_channels, init_channels, kernel_size, stride, padding=(kernel_size//2), bias=False),
			nn.BatchNorm2d(init_channels),
			nn.ReLU(inplace=True)
		)
		self.cheap_operation = nn.Sequential(
			nn.Conv2d(init_channels, new_channels, dw_kernel_size, 1, padding=(dw_kernel_size//2), groups=init_channels, bias=False),
			nn.BatchNorm2d(new_channels),
			nn.ReLU(inplace=True)
		)

	def forward(self, x):
		x1 = self.primary_conv(x)
		x2 = self.cheap_operation(x1)
		out = torch.cat([x1, x2], dim=1)
		
		return out[:, :self.out_channels, :, :]

class ConvProjection(nn.Module):
	def __init__(self, dim, heads, dim_head, kernel_size=3, stride=1):
		super().__init__()
		inner_dim = dim_head * heads
		self.proj = GhostModule(dim, inner_dim, kernel_size=1, stride=stride)

	def forward(self, x, H, W):
		B, N, C = x.shape

		x = x.transpose(1, 2).view(B, C, H, W)
		x = self.proj(x)
		
		x = x.flatten(2).transpose(1, 2)

		return x

class ConvolutionalAttention(nn.Module):
	"""
	Grouped-Query Attention with asymmetric convolutional projections for Q, K, V.
	"""
	def __init__(self, config: CvTConfig):
		super().__init__()
		self.d_model = config.d_model
		self.n_heads = config.n_heads
		self.n_kv_heads = config.n_kv_heads
		self.d_head = self.d_model // self.n_heads
		self.n_q_per_kv = self.n_heads // self.n_kv_heads

		# Asymmetric projections: Q has stride 1, K and V have stride 2 for efficiency
		self.q_proj = ConvProjection(self.d_model, self.n_heads, self.d_head, stride=1)
		self.k_proj = ConvProjection(self.d_model, self.n_kv_heads, self.d_head, stride=2)
		self.v_proj = ConvProjection(self.d_model, self.n_kv_heads, self.d_head, stride=2)

		self.proj = nn.Linear(self.d_model, self.d_model)
		self.attn_dropout = nn.Dropout(config.dropout)
		self.res_dropout = nn.Dropout(config.dropout)

	def forward(self, x, H, W):
		bsz, seq_len, _ = x.shape

		q = self.q_proj(x, H, W)
		k = self.k_proj(x, H, W)
		v = self.v_proj(x, H, W)

		q = q.view(bsz, q.shape[1], self.n_heads, self.d_head).transpose(1, 2)
		k = k.view(bsz, k.shape[1], self.n_kv_heads, self.d_head).transpose(1, 2)
		v = v.view(bsz, v.shape[1], self.n_kv_heads, self.d_head).transpose(1, 2)

		if self.n_kv_heads != self.n_heads:
			k = k.repeat_interleave(self.n_q_per_kv, dim=1)
			v = v.repeat_interleave(self.n_q_per_kv, dim=1)

		output = F.scaled_dot_product_attention(
			q, k, v,
			dropout_p=self.attn_dropout.p if self.training else 0.0,
			is_causal=False
		)

		output = output.transpose(1, 2).contiguous().view(bsz, q.shape[2], self.d_model)
		output = self.proj(output)
		output = self.res_dropout(output)
		
		return output

class CvTBlock(nn.Module):
	def __init__(self, config: CvTConfig):
		super().__init__()
		self.attn_norm = config.norm(config.d_model)
		self.attn = ConvolutionalAttention(config)
		self.attn_layer_scale = nn.Parameter(torch.ones(config.d_model) * 1e-4)
		self.attn_dropout = nn.Dropout(config.dropout)

		self.ff_norm = config.norm(config.d_model)
		self.ff = FeedForward(config)
		self.ff_layer_scale = nn.Parameter(torch.ones(config.d_model) * 1e-4)
		self.ff_dropout = nn.Dropout(config.dropout)

	def forward(self, x, H, W):
		x = x + self.attn_dropout(self.attn(self.attn_norm(x), H, W) * self.attn_layer_scale)
		x = x + self.ff_dropout(self.ff(self.ff_norm(x)) * self.ff_layer_scale)

		return x

class CvT(nn.Module):
	def __init__(self, config: CvTConfig):
		super().__init__()
		self.config = config

		self.token_embed_conv = nn.Conv2d(
			config.in_channels, config.d_model,
			kernel_size=config.patch_size, stride=config.stride,
			padding=(config.patch_size // 2) - 1
		)
		self.token_embed_norm = config.norm(config.d_model)

		feature_map_size = config.img_size // config.stride
		num_patches = feature_map_size * feature_map_size
		self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, config.d_model))

		self.transformer_blocks = nn.ModuleList([
			CvTBlock(config) for _ in range(config.depth)
		])

		self.head_norm = config.norm(config.d_model)
		self.head = nn.Linear(config.d_model, config.num_classes)

	def forward(self, x):
		x = self.token_embed_conv(x)
		B, C, H, W = x.shape
		x = x.flatten(2).transpose(1, 2)
		x = self.token_embed_norm(x)

		x = x + self.pos_embedding

		for block in self.transformer_blocks:
			x = block(x, H, W)

		x = x.mean(dim=1)
		x = self.head_norm(x)

		return self.head(x)