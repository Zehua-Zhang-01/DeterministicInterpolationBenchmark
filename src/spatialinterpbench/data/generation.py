"""Data generation module.

Provides SAR data generation and visualization utilities."""

import numpy as np
import pandas as pd
from scipy.linalg import inv
import os
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import matplotlib.pyplot as plt

from spatialinterpbench.utils import configure_plotting_style, format_decimal
from spatialinterpbench.config import (
    GRID_SIZE, SEEDS_START, SEEDS_END,
    ERROR_MEAN, ERROR_STD, X_MIN, X_MAX,
    DATA_DIR, FIGURE_DIR, get_rho_values, get_data_file_path
)
from .weights import create_weights_matrix


def generate_data(rho, seed, n_rows=None, n_cols=None):
    """Generate SAR simulated data.

    Model: Y = (I - ρW)^(-1) (Xβ + ε)

    Args:
        rho (float): Spatial autocorrelation coefficient (0.0 - 0.9).
        seed (int): Random seed.
        n_rows (int, optional): Grid rows. Defaults to None (use global config).
        n_cols (int, optional): Grid cols. Defaults to None (use global config).

    Returns:
        pd.DataFrame: Simulated data with columns x_coord, y_coord, Y, x1, x2, x3.
    """
    if n_rows is None:
        n_rows = GRID_SIZE
    if n_cols is None:
        n_cols = GRID_SIZE

    np.random.seed(seed)
    n_total = n_rows * n_cols

    # Create spatial weights matrix
    wm_w = create_weights_matrix(n_rows, n_cols)
    # Ensure identity matrix for (I - ρW)^(-1)
    i_matrix = np.eye(n_total)

    # Generate explanatory variables
    x1 = np.random.uniform(X_MIN, X_MAX, n_total)
    x2 = np.random.uniform(X_MIN, X_MAX, n_total)
    x3 = np.random.uniform(X_MIN, X_MAX, n_total)

    # Generate error terms
    error = np.random.normal(ERROR_MEAN, ERROR_STD, n_total)

    # Compute dependent variable (no normalization)
    spatial_matrix = i_matrix - rho * wm_w
    Y = inv(spatial_matrix) @ (x1 + x2 + x3 + error)

    # Add coordinates
    coords = []
    for i in range(n_rows):
        for j in range(n_cols):
            coords.append([i, j])

    df = pd.DataFrame({
        'x_coord': [coord[1] for coord in coords],
        'y_coord': [coord[0] for coord in coords],
        'Y': Y,
        'x1': x1,
        'x2': x2,
        'x3': x3
    })

    return df


def visualize_data_distribution(rho_values=None, sample_n_row=None, sample_n_col=None, seed=42, save_path=None):
    """Visualize data distributions.

    Generates and saves spatial heatmaps and value histograms for different rho values.
    Also computes and plots Moran's I trend across rho.

    Args:
        rho_values (list, optional): List of rho values to visualize.
        sample_n_row (int, optional): Sample grid rows.
        sample_n_col (int, optional): Sample grid cols.
        seed (int, optional): Random seed. Defaults to 42.
        save_path (str, optional): Output path. Defaults to FIGURE_DIR.

    Returns:
        tuple: (fig1, fig2) containing matplotlib Figure objects.
    """
    if rho_values is None:
        rho_values = get_rho_values()
    if sample_n_row is None:
        sample_n_row = GRID_SIZE
    if sample_n_col is None:
        sample_n_col = GRID_SIZE
    if save_path is None:
        save_path = FIGURE_DIR

    os.makedirs(save_path, exist_ok=True)
    configure_plotting_style()

    n_pairs = int(np.ceil(len(rho_values) / 2))
    fig, axes = plt.subplots(n_pairs, 4, figsize=(12, 2.2 * n_pairs))
    if n_pairs == 1:
        axes = np.array([axes])

    for pair_idx in range(n_pairs):
        idx1 = pair_idx * 2
        idx2 = idx1 + 1

        rho_list = []
        if idx1 < len(rho_values):
            rho_list.append((0, rho_values[idx1]))
        if idx2 < len(rho_values):
            rho_list.append((2, rho_values[idx2]))

        for offset, rho in rho_list:
            df = generate_data(rho, seed, n_rows=sample_n_row, n_cols=sample_n_col)
            y_grid = df['Y'].values.reshape(sample_n_row, sample_n_col)
            ax_map = axes[pair_idx, offset]
            ax_hist = axes[pair_idx, offset + 1]

            im = ax_map.imshow(y_grid, cmap='RdYlBu_r', aspect='equal', origin='lower')
            title_map = f"Spatial Distribution (ρ={format_decimal(rho, 1)}, seed={seed})"
            title_hist = f"Value Distribution (ρ={format_decimal(rho, 1)}, seed={seed})"
            ax_map.set_title(title_map, fontsize=13)
            ax_map.set_xlabel("X Coordinate", fontsize=12)
            ax_map.set_ylabel("Y Coordinate", fontsize=12)
            ax_map.set_xticks(np.arange(0, sample_n_col, 2))
            ax_map.set_yticks(np.arange(0, sample_n_row, 2))
            cbar = plt.colorbar(im, ax=ax_map, shrink=0.6)
            cbar.set_label("Value", rotation=270, labelpad=15, fontsize=12)
            cbar.ax.tick_params(labelsize=12)

            ax_hist.hist(df['Y'], bins=20, alpha=0.6, color='skyblue', edgecolor='black')
            ax_hist.set_title(title_hist, fontsize=12)
            ax_hist.set_xlabel("Value", fontsize=12)
            ax_hist.set_ylabel("Frequency", fontsize=12)
            ax_hist.grid(True, alpha=0.1)
            mean_val = df['Y'].mean()
            ax_hist.axvline(mean_val, color='red', linestyle='--', alpha=0.8, linewidth=1)
            ax_hist.text(
                0.05, 0.95,
                f"Mean: {format_decimal(mean_val)}\nStd: {format_decimal(df['Y'].std())}",
                transform=ax_hist.transAxes,
                verticalalignment='top', fontsize=12,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )

        if len(rho_list) == 1:
            axes[pair_idx, 2].set_visible(False)
            axes[pair_idx, 3].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'data_distribution_overview.png'), bbox_inches='tight', dpi=300)
    # Create spatial autocorrelation comparison plot
    fig2, ax = plt.subplots(1, 1, figsize=(6, 6))

    # Compute Moran's I and significance across rho values
    moran_values = []
    p_values = []
    rho_range = np.arange(0, 0.95, 0.1)

    for rho in rho_range:
        df = generate_data(rho, seed, n_rows=sample_n_row, n_cols=sample_n_col)
        y_grid = df['Y'].values.reshape(sample_n_row, sample_n_col)

        # Compute Moran's I
        y_mean = np.mean(y_grid)
        y_dev = y_grid - y_mean

        # Create spatial weights matrix (row-normalized)
        n = sample_n_row * sample_n_col
        W = create_weights_matrix(sample_n_row, sample_n_col)

        # Compute Moran's I
        y_flat = y_grid.flatten()
        y_dev_flat = y_dev.flatten()
        moran_i = (n / np.sum(W)) * (y_dev_flat.T @ W @ y_dev_flat) / (y_dev_flat.T @ y_dev_flat)
        moran_values.append(moran_i)

        # Compute significance via Monte Carlo simulation
        n_permutations = 999
        simulated_i = np.zeros(n_permutations)
        for p in range(n_permutations):
            y_perm = np.random.permutation(y_flat)
            y_perm_dev = y_perm - np.mean(y_perm)
            simulated_i[p] = (n / np.sum(W)) * (y_perm_dev.T @ W @ y_perm_dev) / (y_perm_dev.T @ y_perm_dev)

        # Compute p-value
        p_value = (np.sum(simulated_i >= moran_i) + 1) / (n_permutations + 1)
        p_values.append(p_value)

    # Choose marker styles based on p-values
    markers = []
    for p in p_values:
        if p < 0.01:
            markers.append('o')  # p < 0.01, filled circle
        elif p < 0.05:
            markers.append('^')  # 0.01 <= p < 0.05, triangle
        else:
            markers.append('s')  # p >= 0.05, square

    # Draw scatter points and connecting lines
    for i, (rho, moran, marker) in enumerate(zip(rho_range, moran_values, markers)):
        if i > 0:
            ax.plot([rho_range[i - 1], rho], [moran_values[i - 1], moran],
                   '-', color='black', linewidth=1)
        ax.plot(rho, moran, marker, markersize=8,
                color='black', markerfacecolor='white' if marker != 'o' else 'black',
                markeredgewidth=1)

    # Add legend
    ax.plot([], [], 'o', color='black', label='p < 0.01', markersize=10)
    ax.plot([], [], '^', color='black', markerfacecolor='white', label='0.01 ≤ p < 0.05', markersize=10, markeredgewidth=1)
    ax.plot([], [], 's', color='black', markerfacecolor='white', label='p ≥ 0.05', markersize=10, markeredgewidth=1)
    ax.legend(frameon=True, edgecolor='black', fancybox=False)

    ax.set_xlabel("Spatial Autocorrelation (ρ)", fontsize=12)
    ax.set_ylabel("Moran's I", fontsize=12)
    ax.set_title("Spatial Autocorrelation Relationship", fontsize=13)
    ax.grid(True, alpha=0, linestyle='--', color='gray')
    ax.set_xlim(-0.05, 0.95)

    # Set x-axis ticks to one decimal
    ax.set_xticks(np.arange(0, 0.95, 0.1))
    ax.set_xticklabels([format_decimal(x, 1) for x in np.arange(0, 0.95, 0.1)])

    # Tick marks inward
    ax.tick_params(direction='in', which='both')

    # Add minor ticks
    ax.minorticks_on()

    # Set spine width
    for spine in ax.spines.values():
        spine.set_linewidth(1)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'spatial_autocorrelation_relationship.png'),
                bbox_inches='tight', dpi=300, facecolor='white')

    print(f"Visualization saved to: {save_path}")
    print("Visualization generated:")
    print("1. data_distribution_overview.png (Data distribution check)")
    print("2. spatial_autocorrelation_relationship.png (Moran's I verification)")

    return fig, fig2


def generate_and_save_data(rho, seeds_start=None, seeds_end=None):
    """Generate and save all datasets for a given rho."""
    if seeds_start is None:
        seeds_start = SEEDS_START
    if seeds_end is None:
        seeds_end = SEEDS_END

    # Ensure data directory exists
    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"Processing rho={format_decimal(rho, 1)}...")

    for seed in tqdm(range(seeds_start, seeds_end), desc=f"Rho={format_decimal(rho, 1)}"):
    # Generate data
        data = generate_data(rho, seed)

        # Save data
        file_path = get_data_file_path(rho, seed)
        data.to_csv(file_path, index=False)

    print(f"Finished rho={format_decimal(rho, 1)}. Generated {seeds_end - seeds_start} files.")


def check_data_exists(rho_values=None, seeds_start=None, seeds_end=None):
    """Check whether data files already exist."""
    if rho_values is None:
        rho_values = get_rho_values()
    if seeds_start is None:
        seeds_start = SEEDS_START
    if seeds_end is None:
        seeds_end = SEEDS_END

    missing_files = []
    for rho in rho_values:
        for seed in range(seeds_start, seeds_end):
            file_path = get_data_file_path(rho, seed)
            if not os.path.exists(file_path):
                missing_files.append((rho, seed))
    return missing_files


def generate_missing_data(missing_files, n_rows=None, n_cols=None):
    """Generate missing data files.

    Args:
        missing_files: List of missing (rho, seed) tuples.
        n_rows: Grid rows (defaults to GRID_SIZE).
        n_cols: Grid cols (defaults to GRID_SIZE).
    """
    if n_rows is None:
        n_rows = GRID_SIZE
    if n_cols is None:
        n_cols = GRID_SIZE

    if not missing_files:
        print("All data files exist. Skipping generation.")
        return

    print(f"Found {len(missing_files)} missing files. Generating...")

    # Group missing files by rho
    rho_groups = {}
    for rho, seed in missing_files:
        if rho not in rho_groups:
            rho_groups[rho] = []
        rho_groups[rho].append(seed)

    # Generate missing data for each rho
    for rho, seeds in rho_groups.items():
        print(f"Generating {len(seeds)} missing files for rho={format_decimal(rho, 1)}...")

        def generate_and_save(rho, seed, pbar, g_n_rows=n_rows, g_n_cols=n_cols):
            """Helper to generate and save a single dataset."""
            df = generate_data(rho, seed, n_rows=g_n_rows, n_cols=g_n_cols)
            file_path = get_data_file_path(rho, seed)

            # Ensure directory exists
            import os
            os.makedirs(os.path.dirname(file_path), exist_ok=True)

            df.to_csv(file_path, index=False)
            pbar.update(1)

        # Create progress bar with tqdm
        with tqdm(total=len(seeds), desc=f"Rho={format_decimal(rho, 1)}") as pbar:
            # Parallelize with thread pool
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = []
                for seed in seeds:
                    futures.append(executor.submit(generate_and_save, rho, seed, pbar))

                # Wait for all tasks
                for future in futures:
                    future.result()

    print(f"Generated {len(missing_files)} missing files.")


def main():
    """Data generation entry point.

    Executes the full data generation workflow:
    1. Check existing data files.
    2. Generate missing data files.
    3. Create distribution visualizations.

    Uses config.settings parameters:
    - GRID_SIZE: Spatial grid size.
    - RHO_VALUES: Spatial autocorrelation values.
    - N_SEEDS: Number of seeds per rho.

    Outputs:
        - CSV files: Saved in DATA_DIR, one per (rho, seed).
        - PNG files: Visualizations saved in FIGURE_DIR.
    """
    print("=== Data Generation Module ===")

    # Use parameters from config
    rho_values = get_rho_values()
    seeds_start = SEEDS_START
    seeds_end = SEEDS_END
    sample_n_row = GRID_SIZE
    sample_n_col = GRID_SIZE

    print("Current Configuration:")
    print(f"- Grid Size: {GRID_SIZE}x{GRID_SIZE}")
    print(f"- Rho Values: {len(rho_values)} levels ({format_decimal(rho_values[0], 1)} to {format_decimal(rho_values[-1], 1)})")
    print(f"- Seeds: {seeds_start} to {seeds_end - 1} ({seeds_end - seeds_start} per level)")

    # Check data files
    missing_files = check_data_exists(rho_values, seeds_start, seeds_end)

    # Generate missing data
    generate_missing_data(missing_files, sample_n_row, sample_n_col)

    # Check visualization files
    viz_files = [f'{FIGURE_DIR}/data_distribution_overview.png',
                 f'{FIGURE_DIR}/spatial_autocorrelation_relationship.png']
    viz_missing = any(not os.path.exists(f) for f in viz_files)

    if viz_missing:
        print("Generating visualization plots...")
        visualize_data_distribution(rho_values, sample_n_row, sample_n_col)
    else:
        print("Visualization plots already exist.")
        print(f"You can find them in: {FIGURE_DIR}")

    print("Data generation/verification complete.")
    print(f"- Data Location: {DATA_DIR} ({len(rho_values)} rho levels x {seeds_end - seeds_start} seeds)")
    print(f"- Visualization: {FIGURE_DIR}")


    # Generate data
if __name__ == "__main__":
    main()
