"""
SpatialInterpBench - A Unified Benchmark for Explicit Numerical and Geostatistical Spatial Interpolation Methods

A comprehensive benchmark framework for comparing spatial interpolation methods across different levels of spatial autocorrelation.
Provides tools for data generation, interpolation experiments, and performance analysis with statistical rigor.

Features:
- 10 interpolation methods: IDW, Kriging, B-spline, RBF, LPI, MARS, Bilinear, Bicubic, Chebyshev, Bezier
- Spatial autocorrelation analysis (ρ values from 0.0 to 0.9)
- Monte Carlo simulation (10 ρ values × 100 seeds = 1,000 experiments)
- SCI-level visualizations with statistical analysis

Basic Usage:
    >>> from spatialinterpbench import SpatialInterpolationComparison
    >>> interpolator = SpatialInterpolationComparison()
    >>> predictions = interpolator.idw_interpolation(
    ...     train_coords, train_values, test_coords
    ... )

CLI Usage:
    $ ./run.sh quick              # Quick test
    $ ./run.sh full               # Full experiment
    $ ./run.sh real-data Perth NO2_2024  # Real data experiment

For more information, visit: https://github.com/your-org/spatialinterpbench

Version 1.2.0 (2025-01-05):
- Fixed naming convention: y → Y, x → x_coord
- Removed Y value normalization in data generation
- Unified interpolation interface: coordinates now explicitly passed
- Fixed sampling function: random_state defaults to None for true randomness
- Added libpysal for spatial weight matrix generation
- Reorganized file structure for better modularity
"""

__version__ = "1.2.0"
__author__ = "Spatial Interpolation Research Team"
__email__ = "research@spatialinterpbench.org"
__description__ = "A Unified Benchmark for Explicit Numerical and Geostatistical Spatial Interpolation Methods"
__url__ = "http://cq10.dpfrp.top:1030/mxk/experiments4ENIM"

# Core classes and functions - New modular imports
from .interpolation import SpatialInterpolationComparison
from .benchmarking import run_rho_comparison_experiment, run_real_data_comparison
from .analysis import analyze_interpolation_results, analyze_real_data_results
from .visualization import create_visualizations, create_heatmap, create_tradeoff_plot
from .metrics import evaluate_interpolation

# Data functions - import from submodules directly to avoid circular import
from .data.io import load_real_data
from .data.weights import create_weights_matrix
from .data.generation import (
    generate_data,
    generate_and_save_data,
    visualize_data_distribution,
    check_data_exists,
    generate_missing_data,
    main as data_generation_main,
)
from .data.sampling import (
    prepare_spatial_data,
    prepare_real_data,
)

# Configuration utilities
from .config import (
    GRID_SIZE,
    RHO_VALUES,
    N_SEEDS,
    TRAIN_RATIO,
    IDW_POWER,
    get_rho_values,
    get_data_file_path,
    get_results_file_path,
    print_config_summary,
    EXPERIMENT_CONFIG,
)

__all__ = [
    # Core
    "SpatialInterpolationComparison",
    # Benchmarking
    "run_rho_comparison_experiment",
    "run_real_data_comparison",
    # Analysis
    "analyze_interpolation_results",
    "analyze_real_data_results",
    # Visualization
    "create_visualizations",
    "create_heatmap",
    "create_tradeoff_plot",
    # Metrics
    "evaluate_interpolation",
    # Data
    "load_real_data",
    "create_weights_matrix",
    "generate_data",
    "generate_and_save_data",
    "visualize_data_distribution",
    "check_data_exists",
    "generate_missing_data",
    "prepare_spatial_data",
    "prepare_real_data",
    "data_generation_main",
    # Config
    "GRID_SIZE",
    "RHO_VALUES",
    "N_SEEDS",
    "TRAIN_RATIO",
    "IDW_POWER",
    "get_rho_values",
    "get_data_file_path",
    "get_results_file_path",
    "print_config_summary",
    "EXPERIMENT_CONFIG",
]
