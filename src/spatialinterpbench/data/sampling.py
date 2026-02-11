"""Sampling module.

Provides data sampling utilities.
"""

import numpy as np


def prepare_spatial_data(data, grid_size, sample_ratio=None, random_state=42, train_ratio=None):
    """Prepare spatial data.

    Converts grid data into coordinates and values, then splits into train/test.
    Ensures the convex hull (four corner points) is included in the training set.

    Args:
        data (pd.DataFrame): DataFrame with 'x_coord', 'y_coord', 'Y' columns.
        grid_size (int): Grid size.
        sample_ratio (float, optional): Training ratio. Defaults to config.
        random_state (int): Random seed. Defaults to 42.
        train_ratio (float, optional): Same as sample_ratio (backward compatible).

    Returns:
        tuple: (train_coords, train_values, test_coords, test_values).
    """
    from spatialinterpbench.config import TRAIN_RATIO

    if sample_ratio is None:
        sample_ratio = train_ratio if train_ratio is not None else TRAIN_RATIO

    np.random.seed(random_state)

    # Extract coordinates and values directly from data
    coords = data[['x_coord', 'y_coord']].values
    values = data['Y'].values

    n_total = len(data)
    n_rows = n_cols = grid_size

    # Define indices for the four corner points (grid-based)
    corner_indices = [
        0,  # top-left
        n_cols - 1,  # top-right
        n_cols * (n_rows - 1),  # bottom-left
        n_cols * n_rows - 1  # bottom-right
    ]

    # Compute training set size
    n_train = int(sample_ratio * n_total)

    # Ensure corner points are in the training set
    train_indices = list(corner_indices)

    # Randomly select additional training points
    remaining_indices = [i for i in range(n_total) if i not in corner_indices]
    additional_train = np.random.choice(
        remaining_indices,
        size=n_train - len(corner_indices),
        replace=False
    )
    train_indices.extend(additional_train)
    train_indices = np.array(train_indices)

    # Select test indices from remaining points
    test_indices = np.array([i for i in range(n_total) if i not in train_indices])

    # Extract train/test data
    train_coords = coords[train_indices]
    train_values = values[train_indices]
    test_coords = coords[test_indices]
    test_values = values[test_indices]

    return train_coords, train_values, test_coords, test_values


def prepare_real_data(data_df, train_ratio=None, random_state=None):
    """Prepare real-world spatial data.

    Splits real-world data into training and testing sets.
    Supports the Mask-Hole sampling strategy:
    - mask == 1: Inner Pool (eligible for test sampling)
    - mask is NaN: Outer Ring (always training, never testing)

    Args:
        data_df (pd.DataFrame): DataFrame with 'x_coord', 'y_coord', 'Y' columns.
                                Optional 'mask' column for Mask-Hole strategy.
        train_ratio (float, optional): Training ratio. Defaults to config.
        random_state (int or np.random.Generator, optional): Seed or generator. Defaults to None.
                                        - int: Initialize a new generator.
                                        - Generator: Use provided generator (for repeated sampling).
                                        - None: Use default randomness.

    Returns:
        tuple: (train_coords, train_values, test_coords, test_values).
    """
    from spatialinterpbench.config import TRAIN_RATIO

    if train_ratio is None:
        train_ratio = TRAIN_RATIO

    # Only set a seed when random_state is provided
    rng = np.random.default_rng(random_state) if random_state is not None else np.random.default_rng()

    # Check whether Mask-Hole strategy is used
    if 'mask' in data_df.columns:
        mask = data_df['mask']
        # Inner Pool: mask == 1 (fillna(0) handling logic similar to reference)
        inner_idx = np.where(mask.fillna(0).astype(int).values == 1)[0]
        # Outer Ring: mask is NaN
        outer_idx = np.where(mask.isna().values)[0]

        if len(inner_idx) == 0:
        # Fallback to standard random split if no inner points
            pass 
        else:
            n_all = len(inner_idx) + len(outer_idx)
            test_fraction = 1.0 - train_ratio
            n_test_target = int(round(n_all * test_fraction))
            # Test set size limited by inner pool size
            n_test = max(1, min(len(inner_idx), n_test_target))

            # Sample test indices from Inner Pool
            test_idx = rng.choice(inner_idx, size=n_test, replace=False)
            
            # Remaining inner points for training
            train_inner_idx = np.setdiff1d(inner_idx, test_idx, assume_unique=False)
            
            # Combine with Outer Ring for full training set
            if len(outer_idx) > 0:
                train_idx = np.concatenate([outer_idx, train_inner_idx])
            else:
                train_idx = train_inner_idx
            
            # Extract data
            coords = data_df[['x_coord', 'y_coord']].values
            values = data_df['Y'].values

            train_coords = coords[train_idx]
            train_values = values[train_idx]
            test_coords = coords[test_idx]
            test_values = values[test_idx]

            return train_coords, train_values, test_coords, test_values

    # Standard random split (fallback or default)
    # Shuffle the data
    data_df_shuffled = data_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    n_total = len(data_df_shuffled)
    n_train = int(train_ratio * n_total)

    train_df = data_df_shuffled.iloc[:n_train]
    test_df = data_df_shuffled.iloc[n_train:]

    train_coords = train_df[['x_coord', 'y_coord']].values
    train_values = train_df['Y'].values
    test_coords = test_df[['x_coord', 'y_coord']].values
    test_values = test_df['Y'].values

    return train_coords, train_values, test_coords, test_values
