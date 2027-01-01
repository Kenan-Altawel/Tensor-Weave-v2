from __future__ import annotations

from contextlib import contextmanager
import importlib
import sys
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import numpy


xp: ModuleType = numpy
is_gpu = False
backend_name = "numpy"
_cupy_module: ModuleType | None = None


def _load_cupy() -> ModuleType:
    try:
        cupy = importlib.import_module("cupy")
    except ImportError as error:
        raise RuntimeError(
            "The CuPy backend requires CuPy to be installed"
        ) from error

    try:
        device_count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError as error:
        raise RuntimeError(
            "The CuPy backend requires an available CUDA device"
        ) from error
    if device_count < 1:
        raise RuntimeError(
            "The CuPy backend requires an available CUDA device"
        )
    return cupy


def _refresh_package_bindings(previous: ModuleType, current: ModuleType) -> None:
    for name, module in tuple(sys.modules.items()):
        if (
            name.startswith("KenanMiniNN.")
            and isinstance(module, ModuleType)
            and getattr(module, "xp", None) is previous
        ):
            module.xp = current


def get_backend() -> str:
    return backend_name


def set_backend(name: str) -> None:
    global xp, is_gpu, backend_name, _cupy_module

    if name == "numpy":
        next_module = numpy
        next_is_gpu = False
        next_cupy = _cupy_module
    elif name == "cupy":
        next_module = _load_cupy()
        next_is_gpu = True
        next_cupy = next_module
    else:
        raise ValueError("backend must be 'numpy' or 'cupy'")

    previous_module = xp
    xp = next_module
    is_gpu = next_is_gpu
    backend_name = name
    _cupy_module = next_cupy
    _refresh_package_bindings(previous_module, next_module)


@contextmanager
def use_backend(name: str) -> Iterator[str]:
    previous = get_backend()
    set_backend(name)
    try:
        yield get_backend()
    finally:
        set_backend(previous)


def import_array_module() -> ModuleType:
    return xp


def to_host(value: Any) -> Any:
    if type(value).__module__.split(".", 1)[0] == "cupy":
        return value.get()
    return value


def as_device(value: Any) -> Any:
    if type(value).__module__.split(".", 1)[0] == "cupy" and not is_gpu:
        value = value.get()
    return xp.asarray(value)


def rng_permutation(n: int) -> Any:
    if is_gpu:
        return xp.random.permutation(n)
    from KenanMiniNN._random import _get_rng

    return _get_rng().permutation(n)
