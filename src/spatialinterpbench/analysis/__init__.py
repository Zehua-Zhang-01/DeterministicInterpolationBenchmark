"""Analysis module.

Provides statistical analysis and report generation utilities."""

from .statistics import analyze_interpolation_results, analyze_real_data_results

__all__ = [
    'analyze_interpolation_results',
    'analyze_real_data_results',
]
