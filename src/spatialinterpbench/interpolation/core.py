# Spatial interpolation method comparison
import numpy as np
import time
# Core scientific computing libraries
from scipy.spatial.distance import cdist
# Interpolation libraries
from scipy.interpolate import (
    RBFInterpolator,
    SmoothBivariateSpline,
)
# Machine learning libraries
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.neighbors import NearestNeighbors
# Visualization-related utilities
# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Import configuration
from spatialinterpbench.config import (
    GRID_SIZE,
    IDW_POWER, BSPLINE_KX, RBF_KERNEL,
    LPI_K_NEIGHBORS, MARS_MAX_TERMS, KRIGING_VARIOGRAM_MODEL,
    CHEBYSHEV_DEGREE, BEZIER_DEGREE,
)
from spatialinterpbench.utils import format_decimal
from spatialinterpbench.data.sampling import (
    prepare_spatial_data as prepare_spatial_data_fn,
)

class SpatialInterpolationComparison:
    """Spatial interpolation method comparison.

    Compares and evaluates methods such as IDW, Kriging, Spline, and Nearest Neighbor.
    """
    
    def __init__(self, grid_size=None):
        """Initialize the comparison class.

        Args:
            grid_size (int, optional): Grid size (grid_size x grid_size). Defaults to config.
        """
        if grid_size is None:
            grid_size = GRID_SIZE
        self.grid_size = grid_size
        self.methods = {
            'Linear': self.bilinear_interpolation,
            'Cubic': self.bicubic_interpolation,
            'Chebyshev': self.chebyshev_interpolation,
            'Bezier': self.bezier_interpolation,
            'B-spline': self.bspline_interpolation,
            'RBF': self.rbf_interpolation,
            'LPI': self.lpi_interpolation,
            'MARS': self.mars_interpolation,
            'IDW': self.idw_interpolation,
            'Kriging': self.kriging_interpolation,
        }
        

    
    
    def idw_interpolation(self, train_coords, train_values, test_coords, power=None, verbose=False):
        """Inverse Distance Weighting (IDW) interpolation.

        Uses a standard IDW algorithm for spatial interpolation.

        Args:
            train_coords (np.ndarray): Training coordinates (n_samples, 2).
            train_values (np.ndarray): Training observations (n_samples,).
            test_coords (np.ndarray): Test coordinates (n_test, 2).
            power (float, optional): Distance power. Defaults to config.
            verbose (bool): Whether to print verbose logs. Defaults to False.

        Returns:
            np.ndarray: Predicted values (n_test,).
        """
        if power is None:
            power = IDW_POWER
            
        try:
            predictions = []
            
            for test_point in test_coords:
                # Compute distances
                distances = cdist([test_point], train_coords)[0]
                
                # Check for coincident points
                if np.any(distances == 0):
                    # If a point coincides, return its observed value
                    zero_dist_idx = np.where(distances == 0)[0][0]
                    predictions.append(train_values[zero_dist_idx])
                else:
                    # Compute IDW weights
                    weights = 1.0 / (distances ** power)
                    weights = weights / np.sum(weights)
                    
                    # Weighted average
                    prediction = np.sum(weights * train_values)
                    predictions.append(prediction)
            
            return np.array(predictions)
        except Exception as e:
            if verbose:
                print(f"IDW interpolation failed: {e}")
            return np.full(len(test_coords), np.mean(train_values))

    def chebyshev_interpolation(self, train_coords, train_values, test_coords, degree=None, verbose=False):
        """Chebyshev polynomial interpolation/fitting.

        Fits a 2D Chebyshev basis to scattered data using least squares.

        Args:
            train_coords (np.ndarray): Training coordinates.
            train_values (np.ndarray): Training observations.
            test_coords (np.ndarray): Test coordinates.
            degree (tuple, optional): (x_degree, y_degree). Defaults to config.
            verbose (bool): Whether to print verbose logs.

        Returns:
            np.ndarray: Predicted values.
        """
        if degree is None:
            degree = CHEBYSHEV_DEGREE
            
        try:
            from numpy.polynomial.chebyshev import chebvander
            dx, dy = degree
            # Normalize coordinates to [-1, 1] based on training range
            x_min, x_max = np.min(train_coords[:, 0]), np.max(train_coords[:, 0])
            y_min, y_max = np.min(train_coords[:, 1]), np.max(train_coords[:, 1])
            def _norm(arr, min_v, max_v):
                denom = (max_v - min_v)
                if denom <= 1e-12:
                    return np.zeros_like(arr)
                return 2 * (arr - min_v) / denom - 1
            x_train_norm = _norm(train_coords[:, 0], x_min, x_max)
            y_train_norm = _norm(train_coords[:, 1], y_min, y_max)
            x_test_norm = _norm(test_coords[:, 0], x_min, x_max)
            y_test_norm = _norm(test_coords[:, 1], y_min, y_max)
            # Build 2D Chebyshev design matrix
            Xv = chebvander(x_train_norm, dx)
            Yv = chebvander(y_train_norm, dy)
            A = np.column_stack([Xv[:, i] * Yv[:, j] for i in range(dx + 1) for j in range(dy + 1)])
            # Robust least squares fit
            coeffs, *_ = np.linalg.lstsq(A, train_values, rcond=None)
            # Build test design matrix and predict
            Xv_test = chebvander(x_test_norm, dx)
            Yv_test = chebvander(y_test_norm, dy)
            B = np.column_stack([Xv_test[:, i] * Yv_test[:, j] for i in range(dx + 1) for j in range(dy + 1)])
            predictions = B @ coeffs
            return predictions
        except Exception as e:
            if verbose:
                print(f"Chebyshev interpolation failed: {e}")
            return np.full(len(test_coords), np.mean(train_values))

    def bezier_interpolation(self, train_coords, train_values, test_coords, degree=None, verbose=False):
        """Bezier surface fitting.

        Fits a 2D Bernstein polynomial basis to scattered data via least squares.

        Args:
            train_coords (np.ndarray): Training coordinates.
            train_values (np.ndarray): Training observations.
            test_coords (np.ndarray): Test coordinates.
            degree (int, optional): Bezier surface degree. Defaults to config.
            verbose (bool): Whether to print verbose logs.

        Returns:
            np.ndarray: Predicted values.
        """
        if degree is None:
            degree = BEZIER_DEGREE
            
        try:
            import scipy.special
            n = degree
            # Normalize coordinates to [0, 1] based on training range
            x_min, x_max = np.min(train_coords[:, 0]), np.max(train_coords[:, 0])
            y_min, y_max = np.min(train_coords[:, 1]), np.max(train_coords[:, 1])
            def _norm01(arr, min_v, max_v):
                denom = (max_v - min_v)
                if denom <= 1e-12:
                    return np.zeros_like(arr)
                return (arr - min_v) / denom
            u_train = _norm01(train_coords[:, 0], x_min, x_max)
            v_train = _norm01(train_coords[:, 1], y_min, y_max)
            u_test = _norm01(test_coords[:, 0], x_min, x_max)
            v_test = _norm01(test_coords[:, 1], y_min, y_max)
            
            # Bernstein Vandermonde
            def bern_vander(t, n):
                T = np.empty((len(t), n + 1))
                for i in range(n + 1):
                    T[:, i] = scipy.special.comb(n, i) * (t ** i) * ((1 - t) ** (n - i))
                return T
            
            Bu = bern_vander(u_train, n)
            Bv = bern_vander(v_train, n)
            A = np.column_stack([Bu[:, i] * Bv[:, j] for i in range(n + 1) for j in range(n + 1)])
            coeffs, *_ = np.linalg.lstsq(A, train_values, rcond=None)
            
            Bu_t = bern_vander(u_test, n)
            Bv_t = bern_vander(v_test, n)
            B = np.column_stack([Bu_t[:, i] * Bv_t[:, j] for i in range(n + 1) for j in range(n + 1)])
            predictions = B @ coeffs
            return predictions
        except Exception as e:
            if verbose:
                print(f"Bezier interpolation failed: {e}")
            return np.full(len(test_coords), np.mean(train_values))

    def bspline_interpolation(self, train_coords, train_values, test_coords, degree=None, verbose=False):
        """B-spline interpolation.

        Uses SmoothBivariateSpline to fit a 2D spline surface.
        Prefers adaptive smoothing (s=None), falling back to variance-based smoothing.

        Args:
            train_coords (np.ndarray): Training coordinates.
            train_values (np.ndarray): Training observations.
            test_coords (np.ndarray): Test coordinates.
            degree (int, optional): Spline degree (kx=ky). Defaults to config.
            verbose (bool): Whether to print verbose logs.

        Returns:
            np.ndarray: Predicted values.
        """
        if degree is None:
            degree = BSPLINE_KX
            
        try:
            # Ensure there is enough training data
            if len(train_coords) < 10:
                return np.full(len(test_coords), np.mean(train_values))
            
            # Preferred: adaptive smoothing (let the library choose s)
            spline = SmoothBivariateSpline(
                train_coords[:, 0],
                train_coords[:, 1],
                train_values,
                kx=degree,
                ky=degree,
                s=None
            )
            predictions = spline.ev(test_coords[:, 0], test_coords[:, 1])
            if np.any(np.isnan(predictions)):
                predictions = np.where(np.isnan(predictions), np.mean(train_values), predictions)
            return predictions
        except Exception as e:
            if verbose:
                print(f"B-spline interpolation failed: {e}")
            # Fallback: use a mild smoothing value based on variance and size
            try:
                var = float(np.var(train_values))
                s_fallback = max(1e-8, 0.01 * var * len(train_coords))
                spline = SmoothBivariateSpline(
                    train_coords[:, 0],
                    train_coords[:, 1],
                    train_values,
                    kx=degree,
                    ky=degree,
                    s=s_fallback
                )
                predictions = spline.ev(test_coords[:, 0], test_coords[:, 1])
                return predictions
            except Exception:
                return np.full(len(test_coords), np.mean(train_values))

    def kriging_interpolation(self, train_coords, train_values, test_coords, verbose=False):
        """Ordinary kriging interpolation.

        Uses PyKrige's OrdinaryKriging implementation.

        Args:
            train_coords (np.ndarray): Training coordinates.
            train_values (np.ndarray): Training observations.
            test_coords (np.ndarray): Test coordinates.
            verbose (bool): Whether to print verbose logs.

        Returns:
            np.ndarray: Predicted values.
        """
        try:
            from pykrige.ok import OrdinaryKriging

            train_coords = np.array(train_coords, dtype=float)
            train_values = np.array(train_values, dtype=float)
            test_coords = np.array(test_coords, dtype=float)

            n_train = len(train_coords)
            n_test = len(test_coords)

            if verbose:
                print(f"Kriging: n_train={n_train}, n_test={n_test}")

            model = KRIGING_VARIOGRAM_MODEL
            if model not in ['spherical', 'exponential', 'gaussian', 'linear', 'power']:
                model = 'spherical'

            ok = OrdinaryKriging(
                train_coords[:, 0],
                train_coords[:, 1],
                train_values,
                variogram_model=model,
                verbose=verbose,
                enable_plotting=False
            )

            z, _ = ok.execute(
                'points',
                test_coords[:, 0],
                test_coords[:, 1]
            )

            predictions = np.asarray(z, dtype=float).reshape(-1)
            if predictions.shape[0] != n_test:
                raise ValueError(f"len(pred)={len(predictions)} != len(test)={n_test}")
            if not np.isfinite(predictions).all():
                raise ValueError("pred contains NaN/Inf")

            if verbose:
                print(
                    f"Kriging interpolation complete. Range: [{format_decimal(predictions.min(), 4)}, {format_decimal(predictions.max(), 4)}]"
                )

            return predictions

        except Exception as e:
            if verbose:
                print(f"Kriging interpolation failed: {e}")
            mean_value = np.mean(train_values)
            return np.full(len(test_coords), mean_value)
    
    def rbf_interpolation(self, train_coords, train_values, test_coords, function=None, verbose=False):
        """Radial basis function interpolation.

        Uses scipy.interpolate.RBFInterpolator.

        Args:
            train_coords (np.ndarray): Training coordinates.
            train_values (np.ndarray): Training observations.
            test_coords (np.ndarray): Test coordinates.
            function (str, optional): Kernel name (e.g., 'multiquadric'). Defaults to config.
            verbose (bool): Whether to print verbose logs.

        Returns:
            np.ndarray: Predicted values.
        """
        if function is None:
            function = RBF_KERNEL
            
        try:
            # Limit neighborhood size for performance and robustness
            neighbors = min(len(train_coords), 50)
            # kernel options: 'linear', 'thin_plate_spline', 'cubic', 'quintic', 'multiquadric', 'inverse_multiquadric', 'gaussian'
            if function in ['multiquadric', 'inverse_multiquadric', 'gaussian']:
                # For kernels needing epsilon, use mean training distance as a reference
                from scipy.spatial.distance import pdist
                distances = pdist(train_coords)
                epsilon = np.mean(distances) if len(distances) > 0 else 1.0
                rbf = RBFInterpolator(train_coords, train_values, kernel=function,
                                      epsilon=epsilon, smoothing=0.0, neighbors=neighbors)
            else:
                rbf = RBFInterpolator(train_coords, train_values, kernel=function,
                                      smoothing=0.0, neighbors=neighbors)
            predictions = rbf(test_coords)
            return predictions
        except Exception as e:
            if verbose:
                print(f"RBF interpolation failed: {e}")
            return np.full(len(test_coords), np.mean(train_values))

    def bilinear_interpolation(self, train_coords, train_values, test_coords, verbose=False):
        """Bilinear interpolation.

        Uses scipy.interpolate.LinearNDInterpolator for 2D linear interpolation.
        Falls back to nearest-neighbor interpolation for points outside the hull.

        Args:
            train_coords (np.ndarray): Training coordinates.
            train_values (np.ndarray): Training observations.
            test_coords (np.ndarray): Test coordinates.
            verbose (bool): Whether to print verbose logs.

        Returns:
            np.ndarray: Predicted values.
        """
        try:
            from scipy.interpolate import LinearNDInterpolator
            
            # LinearNDInterpolator for 2D linear interpolation
            interpolator = LinearNDInterpolator(train_coords, train_values)
            predictions = interpolator(test_coords)
            
            # Handle NaN values (outside convex hull)
            nan_mask = np.isnan(predictions)
            if np.any(nan_mask):
                from scipy.interpolate import NearestNDInterpolator
                # Fill NaNs using nearest-neighbor interpolation
                nn_interpolator = NearestNDInterpolator(train_coords, train_values)
                predictions[nan_mask] = nn_interpolator(test_coords[nan_mask])
            
            return predictions
            
        except Exception as e:
            if verbose:
                print(f"Bilinear interpolation failed: {e}")
            mean_value = np.mean(train_values)
            return np.full(len(test_coords), mean_value)

    def bicubic_interpolation(self, train_coords, train_values, test_coords, verbose=False):
        """Bicubic interpolation.

        Uses scipy.interpolate.CloughTocher2DInterpolator (piecewise cubic).
        For points outside the hull, try linear interpolation then nearest neighbor.

        Args:
            train_coords (np.ndarray): Training coordinates.
            train_values (np.ndarray): Training observations.
            test_coords (np.ndarray): Test coordinates.
            verbose (bool): Whether to print verbose logs.

        Returns:
            np.ndarray: Predicted values.
        """
        try:
            from scipy.interpolate import CloughTocher2DInterpolator
            
            # CloughTocher2DInterpolator for piecewise cubic interpolation
            interpolator = CloughTocher2DInterpolator(train_coords, train_values)
            predictions = interpolator(test_coords)
            
            # Handle NaN values (outside convex hull)
            nan_mask = np.isnan(predictions)
            if np.any(nan_mask):
                from scipy.interpolate import LinearNDInterpolator
                # Fill NaNs using linear interpolation
                linear_interpolator = LinearNDInterpolator(train_coords, train_values)
                linear_predictions = linear_interpolator(test_coords[nan_mask])
                
                # If linear interpolation still yields NaN, use nearest neighbor
                linear_nan_mask = np.isnan(linear_predictions)
                if np.any(linear_nan_mask):
                    from scipy.interpolate import NearestNDInterpolator
                    nn_interpolator = NearestNDInterpolator(train_coords, train_values)
                    linear_predictions[linear_nan_mask] = nn_interpolator(
                        test_coords[nan_mask][linear_nan_mask]
                    )
                
                predictions[nan_mask] = linear_predictions
            
            return predictions
            
        except Exception as e:
            if verbose:
                print(f"Bicubic interpolation failed: {e}")
            mean_value = np.mean(train_values)
            return np.full(len(test_coords), mean_value)

    def lpi_interpolation(self, train_coords, train_values, test_coords, k=None, verbose=False):
        """Local polynomial interpolation.

        For each test point, fit a weighted local polynomial using k nearest neighbors.

        Args:
            train_coords (np.ndarray): Training coordinates.
            train_values (np.ndarray): Training observations.
            test_coords (np.ndarray): Test coordinates.
            k (int, optional): Number of neighbors. Defaults to config.
            verbose (bool): Whether to print verbose logs.

        Returns:
            np.ndarray: Predicted values.
        """
        if k is None:
            k = LPI_K_NEIGHBORS
            
        try:
            # Ensure inputs are NumPy arrays
            train_coords = np.asarray(train_coords, dtype=np.float64)
            train_values = np.asarray(train_values, dtype=np.float64)
            test_coords = np.asarray(test_coords, dtype=np.float64)
            
            # Use NearestNeighbors to find nearest points
            nbrs = NearestNeighbors(n_neighbors=min(k, len(train_coords)), algorithm='auto')
            nbrs.fit(train_coords)
            
            predictions = np.zeros(len(test_coords))
            
            for i, test_point in enumerate(test_coords):
                # Find k nearest neighbors
                distances, indices = nbrs.kneighbors([test_point])
                distances = distances[0]
                indices = indices[0]
                
                # Extract neighbor coordinates and values
                neighbor_coords = train_coords[indices]
                neighbor_values = train_values[indices]
                
                # Check for coincident points
                if distances[0] < 1e-10:
                    predictions[i] = neighbor_values[0]
                    continue
                
                # Check neighbor count
                # For a quadratic polynomial (6 coefficients), need at least 6 points
                if len(neighbor_coords) < 6:
                    # Too few neighbors, use distance-weighted average
                    weights = 1.0 / (distances + 1e-10)
                    predictions[i] = np.average(neighbor_values, weights=weights)
                    continue
                
                try:
                    # Build local polynomial design matrix (quadratic)
                    x_local = neighbor_coords[:, 0] - test_point[0]
                    y_local = neighbor_coords[:, 1] - test_point[1]
                    
                    # Design matrix: [1, x, y, x^2, xy, y^2]
                    X = np.column_stack([
                        np.ones(len(x_local)),
                        x_local,
                        y_local,
                        x_local**2,
                        x_local * y_local,
                        y_local**2
                    ])
                    
                    # Compute weights (cubic kernel)
                    max_dist = np.max(distances)
                    if max_dist > 0:
                        normalized_dist = distances / max_dist
                        weights = np.maximum(0, (1 - normalized_dist**3)**3)
                    else:
                        weights = np.ones(len(distances))
                    
                    # Try weighted least squares via statsmodels
                    try:
                        from statsmodels.regression.linear_model import WLS
                        wls_model = WLS(neighbor_values, X, weights=weights)
                        wls_results = wls_model.fit()
                        # Predict at the test point (local coords [0,0])
                        test_X = np.array([1, 0, 0, 0, 0, 0]).reshape(1, -1)
                        predictions[i] = wls_results.predict(test_X)[0]
                    except ImportError:
                        # If statsmodels is unavailable, use robust weighted least squares
                        sqrt_w = np.sqrt(weights)
                        Xw = X * sqrt_w[:, None]
                        yw = neighbor_values * sqrt_w
                        beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
                        # Predict at the test point (local coords [0,0])
                        test_X = np.array([1, 0, 0, 0, 0, 0])
                        predictions[i] = float(test_X @ beta)
                    
                except (np.linalg.LinAlgError, ValueError):
                    # Fitting failed, fall back to distance-weighted average
                    weights = 1.0 / (distances + 1e-10)
                    predictions[i] = np.average(neighbor_values, weights=weights)
            
            return predictions
            
        except Exception as e:
            if verbose:
                print(f"LPI interpolation failed: {e}")
            # On failure, return the mean of training values
            mean_value = np.mean(train_values)
            return np.full(len(test_coords), mean_value)

    def mars_interpolation(self, train_coords, train_values, test_coords, verbose=False):
        """Multivariate adaptive regression splines (MARS).

        Implemented using the pyearth library.

        Args:
            train_coords (np.ndarray): Training coordinates.
            train_values (np.ndarray): Training observations.
            test_coords (np.ndarray): Test coordinates.
            verbose (bool): Whether to print verbose logs.

        Returns:
            np.ndarray: Predicted values.
        """
        try:
            from pyearth import Earth
            
            # Use pyearth's Earth class for a true MARS implementation
            # MARS automatically selects basis functions and split points
            
            # Create MARS model
            mars_model = Earth(
                max_terms=MARS_MAX_TERMS,  # Max number of basis functions
                max_degree=2,  # Max interaction degree
                minspan_alpha=0.5,  # Minimum span parameter
                endspan_alpha=0.5,  # End span parameter
                allow_linear=True,  # Allow linear terms
                thresh=0.001,  # Threshold
                smooth=True,  # Smoothing
                enable_pruning=True  # Enable pruning
            )
            
            # Train the MARS model
            mars_model.fit(train_coords, train_values)
            
            # Predict
            predictions = mars_model.predict(test_coords)
            
            return predictions
            
        except (ImportError, Exception) as e:
            if verbose:
                print(f"MARS interpolation failed: {e}")
            # On failure, return the mean
            return np.full(len(test_coords), np.mean(train_values))
            
    def evaluate_interpolation(self, true_values, predicted_values):
        """Evaluate interpolation results.

        Computes RMSE, MAE, and ME (Mean Error).

        Args:
            true_values (array-like): Ground-truth values.
            predicted_values (array-like): Predicted values.

        Returns:
            dict: Dictionary with 'RMSE', 'MAE', and 'ME'.
        """
        mask = ~(np.isnan(true_values) | np.isnan(predicted_values) |
                 np.isinf(true_values) | np.isinf(predicted_values))
        y = np.asarray(true_values)[mask]
        yhat = np.asarray(predicted_values)[mask]
        if len(y) == 0:
            return {'RMSE': np.inf, 'MAE': np.inf, 'ME': np.nan}
        rmse = np.sqrt(mean_squared_error(y, yhat))
        mae = mean_absolute_error(y, yhat)
        me = float(np.mean(yhat - y))  # Positive means overestimation, negative means underestimation
        return {'RMSE': rmse, 'MAE': mae, 'ME': me}
    
    def compare_methods(self, data, sample_ratio=0.7, random_state=42, verbose=False):
        """Compare all interpolation methods.

        Args:
            data: DataFrame containing the target y column.
            sample_ratio: Sampling ratio for training interpolation models.
            random_state: Random seed.
            verbose: Whether to print verbose logs.
        """
        # Prepare data
        train_coords, train_values, test_coords, test_values = prepare_spatial_data_fn(
            data, self.grid_size, sample_ratio=sample_ratio, random_state=random_state
        )
        
        # Data pre-checks: validate data quality
        if verbose and len(train_coords) < 6:
            print(
                f"Warning: Training data too small ({len(train_coords)} points), interpolation quality may be affected."
            )
        
        # Check data ranges
        if verbose:
            coord_range = np.ptp(train_coords, axis=0)
            value_range = np.ptp(train_values)
            print(
                "Data Range: X={}, Y={}, Value={}".format(
                    format_decimal(coord_range[0], 2),
                    format_decimal(coord_range[1], 2),
                    format_decimal(value_range, 4),
                )
            )
        
        results = {}
        
        for method_name, method_func in self.methods.items():
            if verbose:
                print(f"Running {method_name} interpolation...")
            
            try:
                start_time = time.time()
                # Run interpolation
                predictions = method_func(train_coords, train_values, test_coords, verbose=verbose)
                end_time = time.time()
                
                # Validate predictions
                if predictions is None or len(predictions) != len(test_coords):
                    raise ValueError(f"Method {method_name} returned invalid results")
                
                # Evaluate results
                metrics = self.evaluate_interpolation(test_values, predictions)
                
                results[method_name] = {
                    'predictions': predictions,
                    'metrics': metrics,
                    'train_coords': train_coords,
                    'train_values': train_values,
                    'test_coords': test_coords,
                    'test_values': test_values,
                    'time': end_time - start_time
                }
                
                if verbose:
                    print(
                        f"{method_name} complete, RMSE: {format_decimal(metrics['RMSE'], 4)}, "
                        f"Time: {format_decimal(results[method_name]['time'], 4)}s"
                    )

            except Exception as e:
                if verbose:
                    print(f"{method_name} failed: {e}")
                results[method_name] = {
                    'predictions': np.full(len(test_coords), np.nan),
                    'metrics': {'RMSE': np.inf, 'MAE': np.inf, 'ME': np.nan},
                    'time': np.nan
                }
        
        return results
def run_rho_comparison_experiment(rho_values=None,
                                 n_seeds=None,
                                 data_dir=None,
                                 output_dir=None):
    from spatialinterpbench.benchmarking.runner import run_rho_comparison_experiment as _runner
    return _runner(rho_values=rho_values, n_seeds=n_seeds, data_dir=data_dir, output_dir=output_dir)

def plot_comparison_results(results_df, output_dir=None):
    from spatialinterpbench.visualization.plots import create_visualizations
    _ = output_dir
    create_visualizations(results_df)

def run_real_data_comparison(data_df, field_name, file_stem, n_repeats, output_dir):
    from spatialinterpbench.benchmarking.runner import run_real_data_comparison as _runner
    return _runner(data_df=data_df, field_name=field_name, file_stem=file_stem, n_repeats=n_repeats, output_dir=output_dir)
