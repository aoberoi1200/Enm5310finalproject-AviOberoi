"""Functional-dependency closures: exact computation and random instances."""

from fdclosure.closure import FD, closure, closure_depths
from fdclosure.generate import Instance, random_instance

__all__ = ["FD", "Instance", "closure", "closure_depths", "random_instance"]
