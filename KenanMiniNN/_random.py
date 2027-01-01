from typing import Any

from KenanMiniNN._backend import get_backend, import_array_module


def manual_seed(seed: int) -> None:
    """Reset package and backend-module random generators to a seed."""
    module = import_array_module()
    _generators[get_backend()] = module.random.default_rng(seed)
    module.random.seed(seed)


_generators: dict[str, Any] = {
    "numpy": import_array_module().random.default_rng(),
}


def _get_rng() -> Any:
    backend = get_backend()
    if backend not in _generators:
        _generators[backend] = import_array_module().random.default_rng()
    return _generators[backend]
