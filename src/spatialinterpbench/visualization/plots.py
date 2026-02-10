"""Visualization plotting module.

Provides plotting functions to display interpolation results."""

import os
import math
import statistics
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter

from spatialinterpbench.utils import format_scientific_notation, configure_plotting_style
from spatialinterpbench.config import FIGURE_DIR, FIGURE_FORMAT, FIGURE_DPI, RESULTS_DIR
from .styles import CANONICAL_METHOD_ORDER


def _get_method_color_map(methods: list[str]) -> dict[str, tuple[float, float, float, float]]:
    cmap = plt.get_cmap("tab20" if len(methods) > 10 else "tab10")
    return {method: cmap(i % cmap.N) for i, method in enumerate(methods)}


def _get_pareto_front(points: list[tuple[float, float]]) -> set[int]:
    pareto = set()
    for i, (rmse_i, time_i) in enumerate(points):
        dominated = False
        for j, (rmse_j, time_j) in enumerate(points):
            if i == j:
                continue
            if rmse_j <= rmse_i and time_j <= time_i and (rmse_j < rmse_i or time_j < time_i):
                dominated = True
                break
        if not dominated:
            pareto.add(i)
    return pareto


def _apply_scientific_notation_to_axis(ax: plt.Axes, axis: str, threshold: float, decimals: int) -> None:
    if threshold <= 0:
        return
    power = int(round(math.log10(threshold)))
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((power, power))
    formatter.set_useOffset(False)
    if axis == "x":
        ax.xaxis.set_major_formatter(formatter)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(power, power))
    else:
        ax.yaxis.set_major_formatter(formatter)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(power, power))
    try:
        ax.figure.canvas.draw_idle()
    except Exception:
        pass


def create_visualizations(results_df):
    """Generate the three primary plots.

    Includes RMSE heatmap, performance–time trade-off plot, and time-cost heatmap.

    Args:
        results_df (pd.DataFrame): DataFrame containing experiment results.
    """
    configure_plotting_style()
    print("Starting case study plot generation.")

    os.makedirs(FIGURE_DIR, exist_ok=True)

    present = list(results_df['method'].unique())
    method_order = [m for m in CANONICAL_METHOD_ORDER if m in present] + \
                   [m for m in present if m not in CANONICAL_METHOD_ORDER]

    print("Generating plots...")

    # RMSE heatmap
    print("Generating RMSE Heatmap...")
    create_heatmap(results_df, metric='RMSE', method_order=method_order)

    # Performance–time trade-off plot
    print("Generating Tradeoff Plot...")
    if 'time_cost' in results_df.columns:
        create_tradeoff_plot(results_df)
    else:
        print("Skipping tradeoff plot (no time_cost column).")

    # Time-cost heatmap
    print("Generating Time Cost Heatmap...")
    create_heatmap(results_df, metric='time_cost', method_order=method_order, center_zero=False)

    print("Plots generation complete.")


def create_heatmap(results_df, metric='RMSE', method_order=None, center_zero=False):
    """Create a heatmap showing method performance across different ρ values.

    Args:
        results_df (pd.DataFrame): Experiment results DataFrame.
        metric (str): Metric to visualize. Defaults to 'RMSE'.
        method_order (list, optional): Display order of methods.
        center_zero (bool): Whether to center colormap at 0. Defaults to False.
    """
    if metric == 'time_cost':
        metric_display = "Time Cost (ms)"
        title = metric_display
    else:
        metric_upper = metric.upper()
        if metric_upper == 'RMSE':
            metric_display = "RMSE"
        elif metric_upper == 'MAE':
            metric_display = "MAE"
        elif metric_upper == 'ME':
            metric_display = "ME"
        else:
            metric_display = metric_upper
        title = metric_display

    plt.figure(figsize=(8, 5))
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12
    })

    if metric not in results_df.columns:
        plt.text(0.5, 0.5, f"Missing data for {metric_display}",
                 ha='center', va='center', fontsize=14)
        output_path = os.path.join(FIGURE_DIR, f'interpolation_heatmap_{"time" if metric == "time_cost" else metric}.{FIGURE_FORMAT}')
        plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close()
        print(f"Heatmap saved to: {output_path}")
        return

    pivot_data = results_df.dropna(subset=[metric]).groupby(['rho', 'method'])[metric].mean().reset_index()
    pivot_data = pivot_data.sort_values(['method', 'rho'])
    pivot_table = pivot_data.pivot(index='method', columns='rho', values=metric)
    if method_order is not None:
        pivot_table = pivot_table.reindex(method_order)

    # Build colormap and normalization
    cmap = None
    norm = None
    if center_zero:
        max_abs = float(np.nanmax(np.abs(pivot_table.values)))
        vmax = max_abs
        vmin = -max_abs
        cmap = 'RdBu_r'
        norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
    else:
        if metric == 'time_cost':
            pivot_table = pivot_table.replace(0, np.nan)
            min_positive = float(np.nanmin(pivot_table.values)) if np.isnan(pivot_table.values).sum() < pivot_table.size else 1e-6
            pivot_table = pivot_table.fillna(min_positive) * 1000.0
            cmap = 'YlOrRd'
            norm = None
        else:
            cmap = 'YlOrRd'

    if metric == 'time_cost':
        cbar_label = "Time Cost (ms)"
        ax = sns.heatmap(pivot_table, annot=True, fmt='.2f',
                        cmap=cmap, norm=norm,
                        linewidths=0.25, linecolor='black',
                        cbar_kws={'label': cbar_label},
                        annot_kws={'fontsize': 10})
    else:
        cbar_label = metric_display
        ax = sns.heatmap(pivot_table, annot=True, fmt='.2f',
                        cmap=cmap, norm=norm,
                        linewidths=0.25, linecolor='black',
                        cbar_kws={'label': cbar_label},
                        annot_kws={'fontsize': 10})

    def format_colorbar_ticks(tick_value, pos):
        return format_scientific_notation(tick_value, threshold=0.001, decimals=2)
    ax.figure.axes[-1].yaxis.set_major_formatter(plt.FuncFormatter(format_colorbar_ticks))

    plt.title(title, pad=15, fontsize=16)
    plt.xlabel("Spatial Autocorrelation (rho)", fontsize=14)
    # plt.grid(False) # Removed as requested to keep the outer grid/frame visible
    plt.ylabel("Method", fontsize=14)

    plt.tight_layout()

    output_path = os.path.join(FIGURE_DIR, f'interpolation_heatmap_{"time" if metric == "time_cost" else metric}.{FIGURE_FORMAT}')
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()

    print(f"Heatmap saved to: {output_path}")


def create_tradeoff_plot(results_df):
    """Performance–time trade-off plot.

    Shows each method’s mean RMSE and mean time cost, highlighting the Pareto frontier.
    Uses log-scale for time axis.

    Args:
        results_df (pd.DataFrame): Experiment results DataFrame.
    """
    plt.rcParams.update(
        {"axes.labelsize": 14, "axes.titlesize": 16, "font.family": "Times New Roman"}
    )

    if 'method' not in results_df.columns or 'RMSE' not in results_df.columns or 'time_cost' not in results_df.columns:
        print("Error: tradeoff plot requires columns 'method', 'RMSE', 'time_cost'.")
        return

    # Calculate stats
    stats = []
    grouped = results_df.groupby('method')
    for method, group in grouped:
        rmse_values = group['RMSE']
        time_values = group['time_cost']
        
        # Use simple mean/std
        mean_rmse = rmse_values.mean()
        mean_time = time_values.mean()
        std_rmse = rmse_values.std() if len(rmse_values) > 1 else 0.0
        std_time = time_values.std() if len(time_values) > 1 else 0.0
        
        stats.append({
            "method": method,
            "mean_rmse": mean_rmse,
            "std_rmse": std_rmse,
            "mean_time": mean_time,
            "std_time": std_time
        })
    
    stats.sort(key=lambda x: str(x["method"]).lower())
    
    methods = [str(item["method"]) for item in stats]
    color_map = _get_method_color_map(methods)
    
    pareto_idx = _get_pareto_front(
        [(float(item["mean_rmse"]), float(item["mean_time"])) for item in stats]
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, row in enumerate(stats):
        method = str(row["method"])
        color = color_map[method]
        ax.errorbar(
            float(row["mean_time"]),
            float(row["mean_rmse"]),
            xerr=float(row["std_time"]),
            yerr=float(row["std_rmse"]),
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.0,
            capsize=3,
            markersize=5,
            alpha=0.85 if i in pareto_idx else 0.65,
            zorder=3 if i in pareto_idx else 2,
            label=method,
        )
        if i in pareto_idx:
            ax.scatter(
                float(row["mean_time"]),
                float(row["mean_rmse"]),
                s=35,
                facecolors="none",
                edgecolors=color,
                linewidths=1.2,
                zorder=4,
            )

    ax.set_xlabel("Time (s, log10 scale, lower is better)", fontsize=14)
    ax.set_xscale("log")
    ax.set_ylabel("RMSE (Lower is Better)", fontsize=14)
    ax.set_title("Efficiency-Accuracy Tradeoff", fontsize=16, pad=15)
    
    # Use helper for Y axis scientific notation
    _apply_scientific_notation_to_axis(ax, axis="y", threshold=0.001, decimals=2)
    
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(loc="best", frameon=False, prop={"family": "Times New Roman", "size": 10})
    fig.tight_layout()
    
    output_path = os.path.join(FIGURE_DIR, f'interpolation_tradeoff.{FIGURE_FORMAT}')
    fig.savefig(output_path, dpi=FIGURE_DPI if 'FIGURE_DPI' in globals() else 300, bbox_inches="tight")
    plt.close(fig)
    print(f"Tradeoff plot saved to: {output_path}")

def create_real_data_plots(results_df, show_error_bars=False):
    configure_plotting_style()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    if 'method' not in results_df.columns or 'rmse' not in results_df.columns:
        return
    present = list(results_df['method'].unique())
    method_list, color_map = get_method_color_map(present)
    stats_df = results_df.groupby('method').agg(
        mean_rmse=('rmse', 'mean'),
        std_rmse=('rmse', 'std'),
        mean_time=('time', 'mean'),
        std_time=('time', 'std'),
    ).reset_index()
    stats_df['std_rmse'] = stats_df['std_rmse'].fillna(0.0)
    stats_df['std_time'] = stats_df['std_time'].fillna(0.0)
    stats_df = stats_df.set_index('method').reindex(method_list).reset_index()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stats_output_path = os.path.join(RESULTS_DIR, "real_data_rmse_ranking_stats.csv")
    stats_df.to_csv(stats_output_path, index=False)
    plt.figure(figsize=(6, 4))
    x = np.arange(len(method_list))
    colors = [color_map.get(m, '#4C72B0') for m in method_list]
    if show_error_bars:
        bars = plt.bar(x, stats_df['mean_rmse'], yerr=stats_df['std_rmse'], color=colors, alpha=0.85, capsize=3)
    else:
        bars = plt.bar(x, stats_df['mean_rmse'], color=colors, alpha=0.85)
    max_rmse = float(stats_df['mean_rmse'].max()) if len(stats_df) else 0.0
    y_offset = max_rmse * 0.05 if max_rmse > 0 else 0.01
    for idx, (bar, value) in enumerate(zip(bars, stats_df['mean_rmse'])):
        height = bar.get_height()
        label_y = height + (y_offset if idx in (1, 3) else 0.0)
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            format_scientific_notation(value, threshold=0.001, decimals=2),
            ha='center',
            va='bottom',
            fontsize=10
        )
    plt.ylabel("RMSE (Lower is Better)")
    plt.xticks(x, method_list, rotation=45)
    plt.title("Method Performance Ranking (RMSE)")
    plt.tight_layout()
    output_path = os.path.join(FIGURE_DIR, f'real_data_rmse_ranking.{FIGURE_FORMAT}')
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    plt.figure(figsize=(6, 4))
    data = [results_df[results_df['method'] == m]['rmse'].values for m in method_list]
    bp = plt.boxplot(data, labels=method_list, patch_artist=True, showfliers=False)
    for patch, m in zip(bp['boxes'], method_list):
        patch.set_facecolor(color_map.get(m, '#55A868'))
        patch.set_alpha(0.7)
    plt.ylabel("RMSE (Lower is Better)")
    plt.xticks(rotation=45)
    plt.title("Method Performance Ranking (RMSE)")
    plt.tight_layout()
    output_path = os.path.join(FIGURE_DIR, f'real_data_rmse_boxplot.{FIGURE_FORMAT}')
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
    plt.figure(figsize=(6, 4))
    for _, row in stats_df.iterrows():
        c = color_map.get(row['method'], '#8172B3')
        mt = row['mean_time'] * 1000.0
        st = row['std_time'] * 1000.0
        plt.errorbar(mt, row['mean_rmse'], xerr=st, yerr=row['std_rmse'], fmt='o', color=c, ecolor=c, elinewidth=1.0, capsize=3, alpha=0.85)
        plt.text(mt * 1.01, row['mean_rmse'], row['method'], color=c, fontsize=11)
    plt.xlabel("Time (ms, lower is better)")
    apply_scientific_notation_to_axis(plt.gca(), axis='x', threshold=0.001, decimals=3)
    plt.ylabel("RMSE (Lower is Better)")
    plt.title("Efficiency-Accuracy Tradeoff")
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.tight_layout()
    output_path = os.path.join(FIGURE_DIR, f'real_data_tradeoff.{FIGURE_FORMAT}')
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()
