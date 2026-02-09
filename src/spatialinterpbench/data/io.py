"""Data I/O module.

Provides functionality for loading real-world data.
"""

import geopandas as gpd
import pandas as pd


def load_real_data(file_path, field_name):
    """Load and preprocess real-world GeoJSON data.

    Extracts coordinates and the target field into a DataFrame with (x_coord, y_coord, Y).
    Supports an optional 'mask' field.

    Args:
        file_path (str): Path to the GeoJSON file.
        field_name (str): Target field name (e.g., 'NO2_2024' or 'LST_2024').

    Returns:
        pd.DataFrame: DataFrame with 'x_coord', 'y_coord', 'Y' columns.
                      Returns None if loading fails or the field is missing.
    """
    try:
        gdf = gpd.read_file(file_path)
    except Exception as e:
        print(f"❌ Error reading file {file_path}: {e}")
        return None

    if gdf.crs is None:
        print(f"❌ Error reading file {file_path}: CRS is missing")
        return None

    gdf = gdf.to_crs(epsg=7850)

    # Check if the target field exists
    if field_name not in gdf.columns:
        print(f"❌ Field '{field_name}' not found in {file_path}")
        return None

    geom = gdf.geometry
    if geom.geom_type.isin(["Point"]).all():
        x = geom.x
        y = geom.y
    else:
        cent = geom.centroid
        x = cent.x
        y = cent.y

    # Extract coordinates and field values
    df = pd.DataFrame({
        'x_coord': x,
        'y_coord': y,
        'Y': gdf[field_name]
    })
    if 'mask' in gdf.columns:
        df['mask'] = gdf['mask']

    df = df.dropna(subset=['x_coord', 'y_coord', 'Y'])

    return df
