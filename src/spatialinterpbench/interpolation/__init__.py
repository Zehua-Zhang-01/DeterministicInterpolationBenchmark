"""Interpolation module.

Provides implementations and comparison utilities for spatial interpolation."""

from .core import SpatialInterpolationComparison, run_rho_comparison_experiment, run_real_data_comparison

__all__ = ['SpatialInterpolationComparison', 'run_rho_comparison_experiment', 'run_real_data_comparison']
