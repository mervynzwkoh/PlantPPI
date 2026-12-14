"""Model registry for PlantPPI architectures."""

from typing import Callable, Dict, List, Type

from models.base import BasePPIModel

MODEL_REGISTRY: Dict[str, Type[BasePPIModel]] = {}


def register_model(name: str) -> Callable[[Type[BasePPIModel]], Type[BasePPIModel]]:
    """Register a BasePPIModel subclass under `name`."""

    def decorator(cls: Type[BasePPIModel]) -> Type[BasePPIModel]:
        key = name.lower()
        if key in MODEL_REGISTRY:
            raise ValueError(f"Duplicate model registration: {name}")
        MODEL_REGISTRY[key] = cls
        return cls

    return decorator


def list_models() -> List[str]:
    """Return sorted names of registered models."""
    return sorted(MODEL_REGISTRY.keys())


def build_model(name: str, **kwargs) -> BasePPIModel:
    """Instantiate a registered model by name."""
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{name}'. Available models: {list_models()}"
        )
    return MODEL_REGISTRY[key](**kwargs)


# Import concrete model definitions so decorators execute on package import.
from models import ban_motif_hybrid  # noqa: E402, F401
from models import degree_debiased  # noqa: E402, F401
from models import example_mlp  # noqa: E402, F401
from models import multiscale_motif_cnn  # noqa: E402, F401
from models import residue_ban_contact  # noqa: E402, F401
from models import spectral_bilinear  # noqa: E402, F401
from models import tuna_sngp  # noqa: E402, F401
from models import unified_plant_ppi  # noqa: E402, F401
