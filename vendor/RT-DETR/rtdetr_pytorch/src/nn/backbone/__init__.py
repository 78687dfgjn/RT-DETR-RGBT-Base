
from .presnet import *
from .test_resnet import *
from importlib.util import find_spec

# R18 uses PResNet. Register RegNet only when its optional dependency is installed.
if find_spec('transformers') is not None:
    from .regnet import *
from .common import *
from .dla import *