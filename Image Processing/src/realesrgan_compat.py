import sys
import types

import torchvision.transforms.functional as functional


module = types.ModuleType("torchvision.transforms.functional_tensor")

module.rgb_to_grayscale = functional.rgb_to_grayscale

sys.modules["torchvision.transforms.functional_tensor"] = module