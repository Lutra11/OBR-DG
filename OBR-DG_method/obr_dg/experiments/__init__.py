__all__ = ["run_methods"]


def __getattr__(name: str):
    if name == "run_methods":
        from obr_dg.experiments.protocols import run_methods

        return run_methods
    raise AttributeError(f"module 'obr_dg.experiments' has no attribute {name!r}")
