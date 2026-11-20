from .deltanet import DeltaNet
from .hybrid import Hybrid
from .mamba import Mamba
from .transformer import Transformer

MODELS = {"transformer": Transformer, "mamba": Mamba, "deltanet": DeltaNet, "hybrid": Hybrid}


def build_model(name, **kwargs):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; valid names: {sorted(MODELS)}")
    return MODELS[name](**kwargs)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
