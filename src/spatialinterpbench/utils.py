"""Utility functions module."""
from datetime import datetime
import matplotlib.pyplot as plt


def format_scientific_notation(value, threshold=0.001, decimals=2):
    """Adaptive scientific-notation formatter.

    Uses scientific notation when the absolute value is below the threshold
    and non-zero; otherwise uses fixed-point formatting.

    Args:
        value (float): Value to format.
        threshold (float): Threshold for scientific notation (default 0.001).
        decimals (int): Number of decimal places (default 2).

    Returns:
        str: Formatted string.
    """
    try:
        if value == 0:
            return "0"
        if abs(value) < threshold:
            return f"{value:.{decimals}e}"
        return f"{value:.{decimals}f}"
    except Exception:
        return str(value)


def apply_scientific_notation_to_axis(ax, axis='y', threshold=0.001, decimals=2):
    """Apply adaptive scientific notation to an axis.

    Args:
        ax (matplotlib.axes.Axes): Matplotlib axes object.
        axis (str): Axis to apply ('x', 'y', or 'both'). Default 'y'.
        threshold (float): Threshold for scientific notation. Default 0.001.
        decimals (int): Number of decimal places. Default 2.
    """
    def scientific_formatter(x, pos):
        return format_scientific_notation(x, threshold, decimals)

    if axis == 'y':
        ax.yaxis.set_major_formatter(plt.FuncFormatter(scientific_formatter))
    elif axis == 'x':
        ax.xaxis.set_major_formatter(plt.FuncFormatter(scientific_formatter))
    elif axis == 'both':
        ax.xaxis.set_major_formatter(plt.FuncFormatter(scientific_formatter))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(scientific_formatter))


def format_decimal(value, precision=2):
    try:
        return f"{value:,.{precision}f}"
    except (ValueError, TypeError):
        return str(value)


def format_date(dt=None):
    if dt is None:
        dt = datetime.now()
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def configure_plotting_style():
    try:
        plt.style.use(['nature'])
    except Exception:
        pass
    base_params = {
        'axes.unicode_minus': False,
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300
    }
    base_params['font.family'] = 'sans-serif'
    base_params['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif']
    plt.rcParams.update(base_params)


def get_pareto_front(stats):
    """Identify the Pareto front.

    Used to find optimal methods in performance–time trade-off plots.

    Args:
        stats (pd.DataFrame): DataFrame with performance metrics.

    Returns:
        list: Indices of methods on the Pareto front.
    """
    pareto_front_methods = []
    for i, row_i in stats.iterrows():
        is_dominated = False
        for j, row_j in stats.iterrows():
            if i == j:
                continue
            # Check dominance (both metrics are better or equal)
            values_i = list(row_i)
            values_j = list(row_j)
            if all(vj <= vi for vj, vi in zip(values_j, values_i)) and any(vj < vi for vj, vi in zip(values_j, values_i)):
                is_dominated = True
                break
        if not is_dominated:
            pareto_front_methods.append(i)
    return pareto_front_methods
