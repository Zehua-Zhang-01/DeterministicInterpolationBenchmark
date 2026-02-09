"""Command Line Interface for SpatialInterpBench."""

import argparse
import os
import sys
from pathlib import Path

try:
    from .data.generation import main as generate_data_main
    from .interpolation import SpatialInterpolationComparison
    from .config import DATA_DIR, SIMULATION_RESULTS_DIR, REAL_CASE_RESULTS_DIR, FIGURE_DIR, REPORT_DIR, RHO_VALUES, N_SEEDS, GRID_SIZE
    from .data.io import load_real_data
except ImportError:
    # Allow direct execution
    sys.path.insert(0, 'src')
    from spatialinterpbench.data.generation import main as generate_data_main
    from spatialinterpbench.interpolation import SpatialInterpolationComparison
    from spatialinterpbench.config import DATA_DIR, SIMULATION_RESULTS_DIR, REAL_CASE_RESULTS_DIR, FIGURE_DIR, REPORT_DIR, RHO_VALUES, N_SEEDS, GRID_SIZE
    from spatialinterpbench.data.io import load_real_data

def cmd_run_real_data_experiment(args):
    """Run real data experiment.

    Loads the specified data file, runs spatial interpolation, and saves results.

    Args:
        args (argparse.Namespace): CLI arguments containing:
            - file_path (str): Data file path (supports CSV and others).
            - field_name (str): Field name to interpolate (e.g., 'temperature', 'value').

    Returns:
        int: Exit status code (0 success, 1 failure).
    """
    print("=" * 70)
    print("=== Real Data Experiment ===")
    print("=" * 70)

    file_path = args.file_path
    field_name = args.field_name

    if not Path(file_path).exists():
        print(f"Error: File not found: {file_path}")
        return 1

    print(f"Loading real data file: {file_path} (field: {field_name})")
    
    # Dynamic import of experiment runner
    try:
        from .experiments.runner import run_real_data_experiment
    except ImportError:
        sys.path.insert(0, 'src')
        from spatialinterpbench.experiments.runner import run_real_data_experiment

    # Load data
    data_df = load_real_data(file_path, field_name)
    if data_df is None:
        # Error message already printed in load_real_data
        return 1

    print(f"Loaded {len(data_df)} records.")
    print("Starting interpolation experiment...")

    # Run experiment
    run_real_data_experiment(data_df, field_name, Path(file_path).stem)

    print("Experiment complete!")
    print(f"Results saved to: {REAL_CASE_RESULTS_DIR}")

    return 0


def cmd_generate_data(args):
    """Generate simulated spatial data for experiments.

    Uses settings in settings.py to generate datasets with different spatial
    autocorrelation levels (rho). Supports quick mode for smaller test runs.

    Args:
        args (argparse.Namespace): CLI arguments, optionally:
            - quick (bool): Enable quick mode.
            - quick_test (bool): Enable quick test mode (same as quick).

    Returns:
        int: Exit status code (0 success).
    """
    print("=" * 70)
    print("=== Data Generation Module ===")
    print("=" * 70)

    # Check quick mode (supports --quick and --quick-test)
    quick_mode = getattr(args, 'quick', False) or getattr(args, 'quick_test', False)

    if quick_mode:
        print("Quick mode enabled (smaller parameters)")
        # Override config for quick tests
        import sys
        sys.path.insert(0, 'src')
        from spatialinterpbench import config
        config.GRID_SIZE = 5
        config.RHO_VALUES = [0.0, 0.5, 1.0]
        config.N_SEEDS = 3
    else:
        # Ensure config is available in non-quick mode
        from spatialinterpbench import config

    print("Current Configuration:")
    print(f"- Grid Size: {GRID_SIZE}x{GRID_SIZE}")
    print(f"- Rho Values: {len(RHO_VALUES)} levels ({RHO_VALUES[0]} to {RHO_VALUES[-1]})")
    print(f"- Monte Carlo Samples (Count): {N_SEEDS}")
    print(f"- Simulation Split Seed: {config.SIM_SPLIT_SEED}")

    print("Starting data generation...")
    generate_data_main()

    print("Data generation complete!")
    print("Output Directories:")
    print(f"   - Data: {DATA_DIR}")
    print(f"   - Figures: {FIGURE_DIR}")

    return 0


def cmd_run_experiment(args):
    """Run interpolation experiments on simulated data.

    Runs all configured interpolation methods on datasets in data/,
    comparing performance across spatial autocorrelation levels.

    Args:
        args (argparse.Namespace): CLI arguments, optionally:
            - quick (bool): Enable quick mode (fewer samples).
            - quick_test (bool): Same as quick.

    Returns:
        int: Exit status code (0 success, 1 missing data).
    """
    print("=" * 70)
    print("=== Interpolation Experiment Module ===")
    print("=" * 70)

    # Check data directory
    if not Path(DATA_DIR).exists():
        print(f"Error: Data directory not found: {DATA_DIR}")
        print("Please run 'generate' first.")
        print("   python -m spatialinterpbench generate")
        return 1

    # Check data files
    data_files = list(Path(DATA_DIR).glob("*.csv"))
    if not data_files:
        print(f"Error: No data files found in {DATA_DIR}")
        print("Please run 'generate' first.")
        return 1

    print(f"Found {len(data_files)} data files. Starting experiment...")
    print("Starting interpolation experiment...")

    # Import and run experiments
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from spatialinterpbench.experiments.runner import run_experiments
    from spatialinterpbench import config

    # Check quick mode (supports --quick and --quick-test)
    quick_mode = getattr(args, 'quick', False) or getattr(args, 'quick_test', False)

    # Allow overriding fixed split seed for simulated experiments
    if getattr(args, 'sim_split_seed', None) is not None:
        config.SIM_SPLIT_SEED = int(args.sim_split_seed)

    if quick_mode:
        print("Quick mode enabled (smaller parameters)")
        run_experiments(quick_test=True)
    else:
        run_experiments()

    print("Experiment complete!")
    print(f"Results saved to: {SIMULATION_RESULTS_DIR}")

    return 0


def cmd_analyze(args):
    """Analyze experiment results.

    Reads CSV results from results/, computes statistics, and generates plots.

    Args:
        args (argparse.Namespace): CLI arguments (unused placeholder).

    Returns:
        int: Exit status code (0 success, 1 missing results).
    """
    _ = args  # Unused placeholder
    print("=" * 70)
    print("=== Analysis Module ===")
    print("=" * 70)

    # Check results exist
    if not Path(SIMULATION_RESULTS_DIR).exists():
        print(f"Error: Results directory not found: {SIMULATION_RESULTS_DIR}")
        print("Please run 'experiment' first.")
        print("   python -m spatialinterpbench experiment")
        return 1

    results_file = Path(SIMULATION_RESULTS_DIR) / "interpolation_comparison_results.csv"
    if not results_file.exists():
        print(f"Error: Results file not found: {results_file}")
        print("Please run 'experiment' first.")
        return 1

    print("Starting analysis...")

    # Import and run analysis
    import sys
    sys.path.insert(0, 'src')
    from spatialinterpbench.analysis.statistics import analyze_interpolation_results

    _ = analyze_interpolation_results()

    print("Analysis complete!")
    print("Generated Outputs:")
    print(f"   - Figures: {FIGURE_DIR}")

    return 0

def cmd_analyze_real_data(args):
    """Analyze real data experiment results.

    Generates scatter plots and residual plots for real data interpolation.

    Args:
        args (argparse.Namespace): CLI arguments containing:
            - file_stem (str): Data file stem (without extension).
            - field_name (str): Interpolation field name.

    Returns:
        int: Exit status code (0 success, 1 missing results).
    """
    print("=" * 70)
    print("=== Real Data Analysis ===")
    print("=" * 70)

    file_stem = args.file_stem
    field_name = args.field_name

    results_filename = Path(REAL_CASE_RESULTS_DIR) / f"real_data_results_{file_stem}_{field_name}.csv"
    if not results_filename.exists():
        print(f"Error: Results file not found: {results_filename}")
        print("Please run 'real_data' first.")
        return 1

    print("Starting analysis...")

    try:
        from spatialinterpbench.analysis.statistics import analyze_real_data_results
    except ImportError:
        sys.path.insert(0, 'src')
        from spatialinterpbench.analysis.statistics import analyze_real_data_results

    results_df, _ = analyze_real_data_results(file_stem, field_name)
    try:
        from spatialinterpbench.visualization import create_real_data_plots
    except ImportError:
        sys.path.insert(0, 'src')
        from spatialinterpbench.visualization import create_real_data_plots
    if results_df is not None:
        create_real_data_plots(results_df)

    print("Analysis complete!")
    print("Generated Outputs:")
    print(f"   - Figures: {FIGURE_DIR}")

    return 0


def cmd_full(args):
    """Run the full experiment pipeline (generate -> experiment -> analyze).

    Executes data generation, model runs, and result analysis in order.
    Supports cleaning old data and skipping generation.

    Args:
        args (argparse.Namespace): CLI arguments, optionally:
            - clean (bool): Clean old data/results directories first.
            - skip_data (bool): Skip data generation step.
            - quick/quick_test (bool): Enable quick mode.

    Returns:
        int: Exit status code (0 success, non-zero on failure).
    """
    print("=" * 70)
    print("=== SpatialInterpBench Full Pipeline ===")
    print("=" * 70)

    print("Starting full experiment pipeline...")
    print("\n=== Step 1: Data Generation ===")
    print("-" * 70)

    if args.clean:
        print("Cleaning up old data...")
        import shutil
        if Path(DATA_DIR).exists():
            shutil.rmtree(DATA_DIR)
        if Path(RESULTS_DIR).exists():
            shutil.rmtree(RESULTS_DIR)
        if Path(FIGURE_DIR).exists():
            shutil.rmtree(FIGURE_DIR)
        if Path(REPORT_DIR).exists():
            shutil.rmtree(REPORT_DIR)
        print("Cleanup complete.")

    # Step 1: Generate data
    if args.skip_data:
        print("Skipping data generation (user requested).")
    else:
        ret = cmd_generate_data(args)
        if ret != 0:
            return ret

    # Step 2: Run experiments
    print("\n=== Step 2: Interpolation Experiment ===")
    print("-" * 70)
    ret = cmd_run_experiment(args)
    if ret != 0:
        return ret

    # Step 3: Analyze results
    print("\n=== Step 3: Analysis ===")
    print("-" * 70)
    ret = cmd_analyze(args)
    if ret != 0:
        return ret

    print("\n" + "=" * 70)
    print("Full experiment pipeline completed successfully!")
    print("=" * 70)

    return 0


def cmd_info(args):
    """Show project information.

    Prints project version, description, supported methods, and directory paths.

    Args:
        args (argparse.Namespace): CLI arguments (unused placeholder).

    Returns:
        int: Exit status code (0 success).
    """
    _ = args  # Unused placeholder
    print("=" * 70)
    print("=== Project Information ===")
    print("=" * 70)

    try:
        from .. import __version__, __description__
    except ImportError:
        sys.path.insert(0, 'src')
        from spatialinterpbench import __version__, __description__

    print(f"\nVersion: {__version__}")
    print(f"Description: {__description__}")

    print("\nSupported Methods:")
    interpolator = SpatialInterpolationComparison()
    for i, method in enumerate(interpolator.methods.keys(), 1):
        print(f"   {i:2d}. {method}")

    print("\nDirectory Structure:")
    print(f"   - Data: {DATA_DIR}")
    print(f"   - Results: {RESULTS_DIR}")
    print(f"   - Figures: {FIGURE_DIR}")
    print(f"   - Report: {REPORT_DIR}")

    return 0


def main():
    """CLI entry point.

    Configures argparse, registers subcommands, and dispatches handlers.

    Returns:
        int: Program exit status code.
    """
    parser = argparse.ArgumentParser(
        description="SpatialInterpBench - Spatial Interpolation Methods Comparison",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete experiment
  python -m spatialinterpbench full

  # Quick test
  python -m spatialinterpbench full --quick-test

  # Skip data generation (if data already exists)
  python -m spatialinterpbench full --skip-data

  # Clean start
  python -m spatialinterpbench full --clean

  # Individual steps
  python -m spatialinterpbench generate
  python -m spatialinterpbench experiment
  python -m spatialinterpbench analyze

  # Project info
  python -m spatialinterpbench info
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Generate data command
    parser_gen = subparsers.add_parser("generate", aliases=["gen", "g"],
                                       help="Generate spatial data")
    parser_gen.add_argument("--quick", action="store_true",
                            help="Quick test mode (small parameters)")
    parser_gen.set_defaults(func=cmd_generate_data)

    # Run experiment command
    parser_exp = subparsers.add_parser("experiment", aliases=["exp", "e"],
                                       help="Run interpolation experiments")

    parser_exp.add_argument("--quick", action="store_true",
                            help="Quick test mode (small parameters)")
    parser_exp.add_argument("--sim-split-seed", type=int, default=None,
                            help="Fixed split seed (simulated train/test split)")
    parser_exp.set_defaults(func=cmd_run_experiment)

    # Analyze command
    parser_anal = subparsers.add_parser("analyze", aliases=["an", "a"],
                                        help="Analyze results")
    parser_anal.set_defaults(func=cmd_analyze)

    # Full pipeline command
    parser_full = subparsers.add_parser("full", aliases=["f"],
                                        help="Run complete experiment")
    parser_full.add_argument("--quick-test", action="store_true",
                             help="Run quick test (small parameters)")
    parser_full.add_argument("--skip-data", action="store_true",
                             help="Skip data generation step")
    parser_full.add_argument("--clean", action="store_true",
                             help="Clean all old data before starting")
    parser_full.add_argument("--sim-split-seed", type=int, default=None,
                             help="Fixed split seed (simulated train/test split)")
    parser_full.set_defaults(func=cmd_full)

    # Info command
    parser_info = subparsers.add_parser("info", aliases=["i"],
                                        help="Show project information")
    parser_info.set_defaults(func=cmd_info)

    # Real data experiment command
    parser_real = subparsers.add_parser("real_data", aliases=["rd"],
                                        help="Run real data experiment")
    parser_real.add_argument("file_path", help="Path to the data file")
    parser_real.add_argument("field_name", help="Field name to interpolate")
    parser_real.set_defaults(func=cmd_run_real_data_experiment)

    # Real data analysis command
    parser_anal_real = subparsers.add_parser("analyze_real_data", aliases=["ard"],
                                           help="Analyze real data results")
    parser_anal_real.add_argument("file_stem", help="File stem (without extension)")
    parser_anal_real.add_argument("field_name", help="Field name to analyze")
    parser_anal_real.set_defaults(func=cmd_analyze_real_data)

    # Parse args
    args = parser.parse_args()

    if not args.command or not hasattr(args, 'func'):
        parser.print_help()
        return 1

    # Run command
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n\n⏹️  Operation cancelled by user")
        return 130
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
