"""Visualization module.

Provides plotting and style configuration."""

from .styles import get_method_color_map, CANONICAL_METHOD_ORDER
from .plots import (
    create_visualizations,
    create_heatmap,
    create_tradeoff_plot,
    create_real_data_plots,
)

__all__ = [
    'get_method_color_map',
    'CANONICAL_METHOD_ORDER',
    'create_visualizations',
    'create_heatmap',
    'create_tradeoff_plot',
    'create_real_data_plots',
]
