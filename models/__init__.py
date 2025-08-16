from models.resnet import ResNet, BasicBlock, WideResNet
from models.vgg import VGG

def make_model(model_name: str, num_classes: int):
	"""Creates a model instance based on the paper's experiments."""
	name = model_name.lower()
	if name == 'c10-cnn1': # VGG-style 25 layers
		return VGG("VGG25", num_classes=num_classes)
	if name == 'c100-resnet': # ResNet-32
		return ResNet(BasicBlock, [5, 5, 5], num_classes=num_classes)
	if name == 'tiny-cnn': # VGG-style 11 layers
		return VGG("VGG11", num_classes=num_classes)
	if name == 'c10-cnn2': # Deep CNN from torch blog
		return VGG("VGG16", num_classes=num_classes)
	if name == 'c100-wrn': # Wide ResNet 28-10
		return WideResNet(depth=28, widen_factor=10, drop_rate=0.3, num_classes=num_classes)
	raise ValueError(f"Unknown model name: {model_name}")
