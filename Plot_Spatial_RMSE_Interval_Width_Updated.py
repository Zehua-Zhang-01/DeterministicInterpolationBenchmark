"""Redraw existing Monte Carlo spatial rasters; no interpolation is run.

Dependencies: numpy, matplotlib, rasterio.
Default: 4 scenario rows x 10 method columns, one colour scale per scenario.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import rasterio

ROOT = Path(r'C:\Numerical interpolation\Revision R1')
METHODS = ['Linear', 'Cubic', 'Chebyshev', 'Bezier', 'B-spline',
           'RBF', 'LPI', 'MARS', 'IDW', 'Kriging']
# Set explicitly only if directory names do not contain Case/Scenario 1–4.
SCENARIO_FOLDERS = {}  # e.g. {1: 'Case1_Global_Smooth_Trend', ...}
METRICS = {
    'rmse': ('Spatial holdout RMSE by scenarios by methods', 'Spatial_holdout_RMSE_by_scenarios_by_methods'),
    'width': ('95% empirical prediction interval width', '95_empirical_prediction_interval_width'),
}


def results_dir(root, explicit):
    if explicit is not None:
        folder = explicit
    elif any(root.glob('*/*_rmse.tif')):
        folder = root
    else:
        folder = next((root / name for name in ('Interpolation_Final_Results',
                       'Interpolation_Revision_Results') if (root / name).is_dir()), None)
    if folder is None or not folder.is_dir():
        raise FileNotFoundError(f'Cannot locate results in {root}. Specify --results-dir.')
    return folder


def scenario_dirs(folder):
    if SCENARIO_FOLDERS:
        found = {n: folder / s for n, s in SCENARIO_FOLDERS.items()}
    else:
        found = {}
        for p in sorted(folder.iterdir()):
            if not p.is_dir():
                continue
            m = re.search(r'(?:case|scenario)[\s_\-]*([1-4])(?!\d)', p.name, re.I)
            if m and any(p.glob('*_rmse.tif')):
                n = int(m.group(1))
                if n in found:
                    raise ValueError(f'Ambiguous Scenario {n}: {found[n]} and {p}')
                found[n] = p
    if set(found) != {1, 2, 3, 4}:
        raise ValueError(f'Expected Scenario 1–4; found {found}. Set SCENARIO_FOLDERS if needed.')
    return dict(sorted(found.items()))


def load_layers(folders, metric):
    layers = {}
    missing = []
    for n, folder in folders.items():
        reference = None
        for method in METHODS:
            p = folder / f'{method}_{metric}.tif'
            if not p.is_file():
                missing.append(str(p))
                continue
            with rasterio.open(p) as src:
                a = src.read(1, masked=True).astype('float64').filled(np.nan)
                geometry = (src.shape, src.transform, src.crs)
                if reference is None:
                    reference = geometry
                elif geometry != reference:
                    raise ValueError(f'Raster geometry differs within Scenario {n}: {p}')
            a[~np.isfinite(a)] = np.nan
            if np.any(a < 0):
                raise ValueError(f'Unexpected negative {metric} in {p}')
            if not np.isfinite(a).any():
                print(f'WARNING: No finite values in {p}')
            layers[n, method] = a
    if missing:
        raise FileNotFoundError('Missing required rasters; no figure produced for this metric:\n' + '\n'.join(missing))
    return layers


def plot_metric(layers, metric, output, layout):
    title, filename = METRICS[metric]
    scenario_columns = layout == 'scenario-columns'
    nr, nc = (len(METHODS), 4) if scenario_columns else (4, len(METHODS))
    fig = plt.figure(figsize=(10.5, 21) if scenario_columns else (23, 10.5))
    # Separate space for each scenario colour bar; no cross-scenario scaling.
    if scenario_columns:
        gs = fig.add_gridspec(nr+1, nc, height_ratios=[1]*nr+[.10],
                             left=.13, right=.97, top=.94, bottom=.045,
                             hspace=.12, wspace=.14)
    else:
        gs = fig.add_gridspec(nr, nc+1, width_ratios=[1]*nc+[.11],
                             left=.085, right=.94, top=.88, bottom=.05,
                             hspace=.15, wspace=.10)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#e0e0e0')
    for n in range(1, 5):
        finite = [a[np.isfinite(a)] for (s, _), a in layers.items()
                  if s == n and np.isfinite(a).any()]
        if not finite:
            raise ValueError(f'Scenario {n} has no finite {metric} values.')
        vmax = max(float(a.max()) for a in finite)
        norm = Normalize(vmin=0, vmax=vmax if vmax > 0 else 1e-12)
        print(f'{metric}: Scenario {n} colour scale 0–{vmax:g}')
        for j, method in enumerate(METHODS):
            r, c = (j, n-1) if scenario_columns else (n-1, j)
            ax = fig.add_subplot(gs[r,c])
            ax.imshow(layers[n, method], cmap=cmap, norm=norm,
                      origin='upper', interpolation='nearest', aspect='equal')
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(f'Scenario {n}' if scenario_columns else method,
                             fontsize=16, pad=9)
            if c == 0:
                ax.set_ylabel(method if scenario_columns else f'Scenario {n}',
                              fontsize=16, rotation=0, ha='right', va='center', labelpad=8)
            if not np.isfinite(layers[n, method]).any():
                ax.text(.5,.5,'No data',ha='center',va='center',transform=ax.transAxes,fontsize=9)
        cbax = fig.add_subplot(gs[-1,n-1] if scenario_columns else gs[n-1,-1])
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cbax,
                          orientation='horizontal' if scenario_columns else 'vertical')
        cb.ax.tick_params(labelsize=13)
    fig.suptitle(title, fontsize=24, fontweight='bold', y=.975)
    for ext in ('png', 'pdf'):
        path = output / f'{filename}.{ext}'
        fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f'Saved: {path}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--results-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--layout', choices=['scenario-rows','scenario-columns'], default='scenario-rows')
    args = parser.parse_args()
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
                         'pdf.fonttype':42, 'axes.unicode_minus':False})
    folder = results_dir(args.root, args.results_dir)
    folders = scenario_dirs(folder)
    print(f'Reading existing rasters from: {folder}')
    for n,p in folders.items(): print(f'Scenario {n}: {p.name}')
    # Validate both metrics before drawing anything.
    data = {metric: load_layers(folders, metric) for metric in METRICS}
    output = args.output_dir or folder / 'Combined_Spatial_Figures'
    output.mkdir(parents=True, exist_ok=True)
    for metric, layers in data.items():
        plot_metric(layers, metric, output, args.layout)


if __name__ == '__main__':
    main()
