__all__ = ["JailFuzzer"]


def __getattr__(name):
    if name == "JailFuzzer":
        from .jailfuzz import JailFuzzer

        return JailFuzzer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")