"""Reuse the Lamina native IEEE boundary for the Green Python package."""
import sys
from pathlib import Path
from types import FunctionType
from lamina import _native as _lamina_native
from lamina._fp import _guard, _install_class, _install_native


def _execute(namespace):
    name = namespace["__name__"]
    path = Path(__file__).with_name("_api.py")
    exec(compile(path.read_bytes(), str(path), "exec"), namespace)
    _install_native(namespace["_native"])
    # Include public submodules and their locally defined functions/classes;
    # imported dependencies retain their own boundary contracts.
    for key, module in list(sys.modules.items()):
        if key != name and not key.startswith(name + "."):
            continue
        if key.endswith(("._native", "._fp")) or module is None:
            continue
        for attr, value in list(vars(module).items()):
            owner = getattr(value, "__module__", None)
            if owner != key:
                continue
            if isinstance(value, FunctionType):
                setattr(module, attr, _guard(value))
            elif isinstance(value, type) and not issubclass(value, BaseException):
                _install_class(value)
    # Top-level re-exports must refer to the guarded submodule functions too.
    for attr, value in list(namespace.items()):
        owner = getattr(value, "__module__", "")
        if isinstance(value, FunctionType) and owner.startswith(name + "."):
            namespace[attr] = _guard(value)


def execute(namespace):
    return _lamina_native._with_ieee(_execute, (namespace,), None)
