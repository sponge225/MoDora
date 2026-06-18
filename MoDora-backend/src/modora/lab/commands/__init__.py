from __future__ import annotations

from importlib import import_module
from typing import Callable


_REGISTER_MODULES = {
    "register_batch_qa": "batch_qa",
    "register_build_tree": "build_tree",
    "register_config": "config",
    "register_evaluate": "evaluate",
    "register_financebench": "financebench",
    "register_health": "health",
    "register_prepare_ocr": "prepare_ocr",
    "register_preprocess": "preprocess",
    "register_cache_images": "cache_images",
    "register_qa": "qa",
}


def __getattr__(name: str) -> Callable:
    module_name = _REGISTER_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)

    def _register(*args, **kwargs):
        module = import_module(f"{__name__}.{module_name}")
        return module.register(*args, **kwargs)

    return _register


__all__ = list(_REGISTER_MODULES)
