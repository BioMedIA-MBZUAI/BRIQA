"""Entrypoints for the QC training and testing pipeline."""

from .training import build_training_arg_parser, run_training
from .testing import build_testing_arg_parser, run_inference

__all__ = [
    "build_training_arg_parser",
    "run_training",
    "build_testing_arg_parser",
    "run_inference",
]
