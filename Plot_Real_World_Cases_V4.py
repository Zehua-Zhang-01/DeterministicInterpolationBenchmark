from pathlib import Path
from textwrap import fill
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Input files in scenario order
folder = Path(r'C:\Numerical interpolation\Revision R1')
cases = [
    ('Case1_Global_Smooth_Trend.tif', 'Scenario 1: Air temperature in central Australia (°C)', 'viridis', 'Value'),
    ('Case2_Local_Peaks.tif', 'Scenario 2: Elevation at Uluru, Australia (m)', 'terrain', 'Value'),
    ('Case3_Abrupt_Boundary.tif', 'Scenario 3: Near-infrared reflectance at Lake Nasser, Egypt', 'RdYlBu_r', 'Value'),
    ('Case4_High_Frequency_Variation.tif', 'Scenario 4: Red reflectance at White Sands, USA', 'magma', 'Value'),
]

for filename, *_ in cases:
    if not (folder / filename).is_file():
        raise FileNotFoundError(folder / filename)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 11, 'axes.titlesize': 13,
    'axes.labelsize': 11, 'xtick.labelsize': 10,
    'ytick.labelsize': 10, 'axes.linewidth': 0.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout='constrained')
for ax, (filename, title, cmap, label) in zip(axes.flat, cases):
    with rasterio.open(folder / filename) as src:
        data = np.ma.masked_invalid(src.read(1, masked=True).astype(float))
        if data.count() == 0:
            raise ValueError(f'No valid pixels: {filename}')
        if src.transform.b != 0 or src.transform.d != 0:
            raise ValueError(f'Rotated raster requires reprojection: {filename}')
        b = src.bounds
        print(f'\n{title}\nFile: {filename}\nShape: {data.shape}\nPixel size: {src.res}\nCRS: {src.crs}\nBounds: {b}\nMin/max: {data.min():.6g}, {data.max():.6g}\nValid pixels: {data.count()}')
        palette = plt.get_cmap(cmap).copy()
        palette.set_bad('#eeeeee')
        im = ax.imshow(data, cmap=palette,
                       extent=[b.left, b.right, b.bottom, b.top],
                       origin='upper' if src.transform.e < 0 else 'lower',
                       interpolation='nearest', aspect='equal')
        ax.set_title(fill(title, width=39), loc='left', fontweight='bold', pad=10)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(style='plain', useOffset=False)
        if src.crs and src.crs.is_geographic:
            ax.set_xlabel('Longitude (°)')
            ax.set_ylabel('Latitude (°)')
        elif src.crs and src.crs.is_projected:
            unit = src.crs.linear_units
            ax.set_xlabel(f'Easting ({unit})')
            ax.set_ylabel(f'Northing ({unit})')
        else:
            ax.set_xlabel('X coordinate')
            ax.set_ylabel('Y coordinate')
        cbar = fig.colorbar(im, ax=ax, orientation='horizontal',
                            fraction=0.045, pad=0.12, aspect=30)
        cbar.set_label(label)
        cbar.locator = MaxNLocator(5)
        cbar.update_ticks()
        cbar.outline.set_linewidth(0.5)

output = folder / 'Figures'
output.mkdir(exist_ok=True)
for extension in ('png', 'pdf', 'tiff'):
    kwargs = {'pil_kwargs': {'compression': 'tiff_lzw'}} if extension == 'tiff' else {}
    fig.savefig(output / f'Real_world_cases.{extension}', dpi=600,
                bbox_inches='tight', facecolor='white', **kwargs)
print(f'\nFigures saved to: {output}')
plt.show()
