"""Data module.

Provides data loading, generation, sampling utilities."""

from .io import load_real_data
from .weights import create_weights_matrix
from .generation import generate_data, visualize_data_distribution, generate_and_save_data, check_data_exists, generate_missing_data, main as data_generation_main
from .sampling import prepare_spatial_data, prepare_real_data

__all__ = [
    'load_real_data',
    'create_weights_matrix',
    'generate_data',
    'visualize_data_distribution',
    'generate_and_save_data',
    'check_data_exists',
    'generate_missing_data',
    'data_generation_main',
    'prepare_spatial_data',
    'prepare_real_data',
]
