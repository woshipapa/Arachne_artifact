from .tensor_utils import TensorUtils

__all__ = ["DynamicForwardStepHandler", "TensorUtils"]


def __getattr__(name: str):
    if name == "DynamicForwardStepHandler":
        from .DynamicForwardStepHandler import DynamicForwardStepHandler

        return DynamicForwardStepHandler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")