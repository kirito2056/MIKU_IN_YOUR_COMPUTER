import runpy
import sys

import pytorch_lightning.strategies as strategies
import torch.distributed as dist
from pytorch_lightning.strategies import SingleDeviceStrategy

strategies.DDPStrategy = lambda **kwargs: SingleDeviceStrategy(device="cuda:0")
dist.get_world_size = lambda *args, **kwargs: 1
dist.get_rank = lambda *args, **kwargs: 0

sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
