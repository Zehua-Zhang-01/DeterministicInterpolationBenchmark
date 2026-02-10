"""Unified configuration for spatial interpolation experiments.

Contains all experiment parameters to keep scripts consistent.
"""

import numpy as np

# =============================================================================
# Core experiment parameters
# =============================================================================

# Spatial grid settings
# Grid size (10x10 = 100 spatial cells)
GRID_SIZE = 10

# Spatial autocorrelation parameters
# Rho values: 0.0, 0.1, ..., 0.9 (rounded to avoid floating-point issues)
RHO_VALUES = np.round(np.arange(0.0, 1.0, 0.1), 1)
RHO_START = 0.0
RHO_END = 1.0
RHO_STEP = 0.1

# Monte Carlo simulation parameters
# Number of random seeds per rho value
N_SEEDS = 1000
SEEDS_START = 1
# Seeds are 1-100, total 100 seeds
SEEDS_END = N_SEEDS + 1

# Data split parameters
# Training ratio
TRAIN_RATIO = 0.7
# Testing ratio
TEST_RATIO = 0.3
SIM_SPLIT_SEED = 42

# =============================================================================
# Data generation parameters
# =============================================================================

# Spatial weights matrix settings
# 8-neighbor weights matrix
WEIGHT_MATRIX_TYPE = '8-neighbor'
# Row normalization
WEIGHT_NORMALIZATION = 'row'

# Explanatory variable distribution parameters
# Uniform distribution U(0,1)
X_DISTRIBUTION = 'uniform'
X_MIN = 0.0
X_MAX = 1.0
# X1, X2, X3
N_EXPLANATORY_VARS = 3

# Error term parameters
ERROR_MEAN = 0.0
# ε ~ N(0, 0.1)
ERROR_STD = 0.1

# Y normalization setting (currently no normalization)
Y_NORMALIZATION = 'none'
Y_MIN = 0.0
Y_MAX = 1.0

# =============================================================================
# Interpolation method parameters
# =============================================================================

# IDW parameters
# Distance power
IDW_POWER = 2

# B-spline parameters
# Spline degree along x
BSPLINE_KX = 3
# Spline degree along y
BSPLINE_KY = 3
# Adaptive smoothing factor
BSPLINE_SMOOTHING = 'adaptive'

# RBF parameters
# Radial basis function kernel
RBF_KERNEL = 'multiquadric'
# Maximum number of neighbors
RBF_MAX_NEIGHBORS = 50
# Smoothing parameter
RBF_SMOOTHING = 0

# LPI parameters
# Number of nearest neighbors
LPI_K_NEIGHBORS = 10
# Polynomial degree
LPI_POLYNOMIAL_DEGREE = 2

# MARS parameters
# Maximum number of terms
MARS_MAX_TERMS = 10
# Maximum degree
MARS_MAX_DEGREE = 3

# Kriging parameters
# Variogram model
KRIGING_VARIOGRAM_MODEL = 'spherical'

# Chebyshev parameters
# Degrees along x and y
CHEBYSHEV_DEGREE = (3, 3)

# Bezier parameters
# Bezier surface degree
BEZIER_DEGREE = 3

# =============================================================================
# File path settings
# =============================================================================

# Data directory
DATA_DIR = './monte_carlo_data'
SIMULATION_RESULTS_DIR = './simulation_results'
REAL_CASE_RESULTS_DIR = './real_case_results'
# RESULTS_DIR kept for backward compatibility during refactor, pointing to simulation results
RESULTS_DIR = SIMULATION_RESULTS_DIR
FIGURE_DIR = './fig'
REPORT_DIR = './report'

# Filename templates
DATA_FILE_TEMPLATE = 'spatial_data_rho_{rho:.1f}_sample_{seed:04d}.csv'
RESULTS_FILE_TEMPLATE = 'interpolation_results_rho_{rho:.1f}.csv'

# =============================================================================
# Visualization parameters
# =============================================================================

# Figure style
FIGURE_STYLE = 'nature'  # Scientific journal style
FIGURE_DPI = 300
FIGURE_FORMAT = 'png'

# Font settings
FONT_FAMILY = 'Arial'
FONT_SIZE_BASE = 12
FONT_SIZE_TITLE = 16
FONT_SIZE_LABEL = 14
FONT_SIZE_TICK = 12
FONT_SIZE_LEGEND = 12

# Color settings
COLOR_PALETTE = 'Set2'  # seaborn palette

# =============================================================================
# Experiment configuration dictionary (for report generation)
# =============================================================================

EXPERIMENT_CONFIG = {
    'data_generation': {
        'grid_size': f'{GRID_SIZE}×{GRID_SIZE} ({GRID_SIZE*GRID_SIZE} spatial cells)',
        'spatial_model': 'Y = (I - ρW)^(-1) * (X1 + X2 + X3 + ε)',
        'weight_matrix': f'{WEIGHT_MATRIX_TYPE} (rook + diagonals), {WEIGHT_NORMALIZATION}-normalized',
        'explanatory_vars': f'X1, X2, X3 ~ U({X_MIN}, {X_MAX}) i.i.d.',
        'error_term': f'ε ~ N({ERROR_MEAN}, {ERROR_STD})',
        'normalization': 'No normalization for Y',
        'rho_range': f'ρ ∈ [{RHO_START:.1f}, {RHO_VALUES[-1]:.1f}] with step {RHO_STEP}',
        'monte_carlo': f'{N_SEEDS} random seeds per rho value'
    },
    'sampling_process': {
        'train_ratio': f'{int(TRAIN_RATIO*100)}% (~{int(GRID_SIZE*GRID_SIZE*TRAIN_RATIO)} points for training)',
        'test_ratio': f'{int(TEST_RATIO*100)}% (~{int(GRID_SIZE*GRID_SIZE*TEST_RATIO)} points for testing)',
        'corner_constraint': f'Corner points (0,0), (0,{GRID_SIZE-1}), ({GRID_SIZE-1},0), ({GRID_SIZE-1},{GRID_SIZE-1}) forced into training set',
        'random_sampling': f'Remaining training points sampled from the other {GRID_SIZE*GRID_SIZE-4} points',
        'test_set': 'Test set contains all remaining points not selected for training'
    },
    'interpolation_methods': {
        'IDW': {
            'name': 'Inverse Distance Weighting',
            'parameters': f'power={IDW_POWER} (distance power)',
            'implementation': 'Standard IDW with handling for coincident points'
        },
        'Kriging': {
            'name': 'Ordinary Kriging',
            'parameters': f'{KRIGING_VARIOGRAM_MODEL} variogram model with auto fitting',
            'implementation': 'Empirical variogram + model fitting + kriging system'
        },
        'B-spline': {
            'name': 'B-spline interpolation',
            'parameters': f'kx=ky={BSPLINE_KX} (spline degree), s={BSPLINE_SMOOTHING} smoothing',
            'implementation': 'SmoothBivariateSpline with variance-based fallback'
        },
        'RBF': {
            'name': 'Radial Basis Function interpolation',
            'parameters': f'kernel={RBF_KERNEL}, neighbors≤{RBF_MAX_NEIGHBORS}, smoothing={RBF_SMOOTHING}',
            'implementation': 'RBFInterpolator with automatic epsilon'
        },
        'LPI': {
            'name': 'Local Polynomial Interpolation',
            'parameters': f'k={LPI_K_NEIGHBORS} neighbors, degree {LPI_POLYNOMIAL_DEGREE} polynomial basis',
            'implementation': 'Design matrix [1,x,y,x²,xy,y²] + cubic kernel + weighted least squares'
        },
        'MARS': {
            'name': 'Multivariate Adaptive Regression Splines',
            'parameters': f'max_terms={MARS_MAX_TERMS}, max_degree={MARS_MAX_DEGREE}',
            'implementation': 'pyearth implementation with automatic feature selection'
        },
        'Linear': {
            'name': 'Linear interpolation',
            'parameters': 'method=linear',
            'implementation': 'scipy.interpolate.griddata'
        },
        'Cubic': {
            'name': 'Cubic interpolation',
            'parameters': 'method=cubic',
            'implementation': 'scipy.interpolate.griddata'
        },
        'Chebyshev': {
            'name': 'Chebyshev polynomial fitting',
            'parameters': f'degree={CHEBYSHEV_DEGREE}',
            'implementation': '2D Chebyshev basis + least squares fitting'
        },
        'Bezier': {
            'name': 'Bezier surface fitting',
            'parameters': f'degree={BEZIER_DEGREE}',
            'implementation': '2D Bernstein basis + least squares fitting'
        }
    }
}

# =============================================================================
# Helper functions
# =============================================================================

def get_rho_values():
    """Get the list of rho values."""
    return RHO_VALUES.tolist()

def get_data_file_path(rho, seed):
    """Get the data file path."""
    import os
    filename = DATA_FILE_TEMPLATE.format(rho=rho, seed=seed)
    return os.path.join(DATA_DIR, filename)

def get_results_file_path(rho):
    """Get the results file path."""
    import os
    filename = RESULTS_FILE_TEMPLATE.format(rho=rho)
    return os.path.join(RESULTS_DIR, filename)

def print_config_summary():
    """Print a configuration summary."""
    print("=== Experiment Configuration Summary ===")
    print(f"Grid size: {GRID_SIZE}×{GRID_SIZE}")
    print(f"Rho range: {RHO_START:.1f} - {RHO_VALUES[-1]:.1f} (step: {RHO_STEP})")
    print(f"Seeds: {N_SEEDS}")
    print(f"Train/Test ratio: {TRAIN_RATIO:.1f}/{TEST_RATIO:.1f}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Results directory: {RESULTS_DIR}")
    print("==================")

if __name__ == "__main__":
    print_config_summary()
