"""AGATE: Atlas-Guided Annotation of Tissue Expression."""

from importlib.metadata import PackageNotFoundError, version

from .api import Result, annotate, expected_expression
from .bridge import norm_name
from .inputs import InputError

try:
    __version__ = version("agate-sc")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "1.0.0"

__all__ = ["InputError", "Result", "annotate", "expected_expression", "norm_name"]
