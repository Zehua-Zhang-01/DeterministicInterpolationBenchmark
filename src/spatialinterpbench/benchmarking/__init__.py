"""Benchmarking module.

Provides interpolation comparison and experiment execution utilities."""

from .runner import run_rho_comparison_experiment, run_real_data_comparison

__all__ = [
    'run_rho_comparison_experiment',
    'run_real_data_comparison',
]
