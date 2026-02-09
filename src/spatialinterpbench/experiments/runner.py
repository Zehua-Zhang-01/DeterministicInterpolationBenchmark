"""
Experiment runner - unified entrypoints for interpolation method comparisons
"""

import os
import sys
from typing import Optional, List

# Ensure config is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spatialinterpbench.config import (
    RHO_VALUES, N_SEEDS, DATA_DIR, SIMULATION_RESULTS_DIR, REAL_CASE_RESULTS_DIR,
    GRID_SIZE, get_rho_values
)
from spatialinterpbench.utils import format_decimal


def run_experiments(quick_test: bool = False, rho_values: Optional[List[float]] = None):
    """Run interpolation method comparison experiments.

    Coordinates experiments across different spatial autocorrelation (rho) values.
    Supports a quick-test mode with a smaller parameter set.

    Args:
        quick_test (bool): Whether to run quick test (smaller parameter set, fewer seeds).
        rho_values (list, optional): Specific rho list. If None, use defaults from config.

    Returns:
        bool: Whether the experiment completed successfully.
    """
    # Import experiment function (avoid circular import)
    from spatialinterpbench.interpolation import run_rho_comparison_experiment

    if quick_test:
        print("\n⚡ Quick Mode: Using small parameters")
        # Quick test parameters - ensure representative rho values
        test_rho_values = [0.0, 0.5, 0.9]
        test_n_seeds = 3

        print(f"   - Rho Values: {test_rho_values}")
        print(f"   - Monte Carlo Samples (Seeds Count): {test_n_seeds}")
        print(f"   - Data Directory: {DATA_DIR}")
        print(f"   - Output Directory: {SIMULATION_RESULTS_DIR}")

        # Run quick experiment
        run_rho_comparison_experiment(
            rho_values=test_rho_values,
            n_seeds=test_n_seeds,
            data_dir=DATA_DIR,
            output_dir=SIMULATION_RESULTS_DIR
        )
    else:
        # Use full parameters
        if rho_values is None:
            rho_values = get_rho_values()

        print("\n📊 Running Full Experiment")
        print(f"   - Rho Count: {len(rho_values)}")
        print(f"   - Rho Range: {format_decimal(rho_values[0], 1)} - {format_decimal(rho_values[-1], 1)}")
        print(f"   - Monte Carlo Samples (Seeds Count): {N_SEEDS}")
        
        # Import config to obtain SIM_SPLIT_SEED
        from spatialinterpbench.config import SIM_SPLIT_SEED
        print(f"   - Simulation Split Seed: {SIM_SPLIT_SEED}")
        
        print(f"   - Grid Size: {GRID_SIZE}x{GRID_SIZE}")
        print(f"   - Data Directory: {DATA_DIR}")
        print(f"   - Output Directory: {SIMULATION_RESULTS_DIR}")

        # Run full experiment
        run_rho_comparison_experiment(
            rho_values=rho_values,
            n_seeds=N_SEEDS,
            data_dir=DATA_DIR,
            output_dir=SIMULATION_RESULTS_DIR
        )

    return True


def run_single_rho_experiment(rho: float, n_seeds: int = 10):
    """Run an experiment for a single rho value.

    Args:
        rho (float): Spatial autocorrelation parameter (0.0 to 0.9).
        n_seeds (int): Number of random seeds.

    Returns:
        bool: Whether the experiment completed successfully.
    """
    from spatialinterpbench.interpolation import run_rho_comparison_experiment

    print(f"\n=== Running Experiment for single rho = {format_decimal(rho, 1)} ===")

    run_rho_comparison_experiment(
        rho_values=[rho],
        n_seeds=n_seeds,
        data_dir=DATA_DIR,
        output_dir=SIMULATION_RESULTS_DIR
    )

    return True

def run_real_data_experiment(data_df, field_name, file_stem):
    """Run interpolation comparison on real-world data.

    Runs spatial interpolation on the provided DataFrame to evaluate method performance.
    Args:
        data_df (pd.DataFrame): Real-world data with 'x_coord', 'y_coord', 'y' columns.
        field_name (str): Target field name (e.g., 'NO2_2024').
        file_stem (str): Input file stem used for output naming.

    Returns:
        bool: Whether the experiment completed successfully (True).
    """
    from spatialinterpbench.interpolation import run_real_data_comparison

    print("=== Real Data Experiment ===")
    print(f"Field: {field_name}")
    print(f"Total points: {len(data_df)}")
    print("Repeats: 1000")

    results_df = run_real_data_comparison(
        data_df=data_df,
        field_name=field_name,
        file_stem=file_stem,
        n_repeats=1000,
        output_dir=REAL_CASE_RESULTS_DIR
    )

    try:
        from spatialinterpbench.visualization import create_real_data_plots
        create_real_data_plots(results_df, show_error_bars=False)
    except Exception as e:
        print(f"Plotting failed: {e}")

    return True

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SpatialInterpBench - Spatial Interpolation Methods Comparison")
    parser.add_argument("--quick", action="store_true",
                       help="Quick test mode (small parameters)")

    args = parser.parse_args()

    try:
        success = run_experiments(quick_test=args.quick)
        if success:
            print("\n✅ Experiment Run Complete!")
            sys.exit(0)
        else:
            print("\n❌ Experiment Run Failed")
            sys.exit(1)
    except Exception as e:
        print(f"\n❌ Execution Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
