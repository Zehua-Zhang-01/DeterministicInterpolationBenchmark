"""Visualization style configuration module.

Provides color maps and style settings."""

import seaborn as sns

# Canonical method order for visual consistency
CANONICAL_METHOD_ORDER = ['Linear', 'Cubic', 'Chebyshev', 'Bezier', 'B-spline',
                           'RBF', 'LPI', 'MARS', 'IDW', 'Kriging']


def get_method_color_map(present_methods):
    """Generate a color map for methods.

    Ensures consistent colors across plots, prioritizing CANONICAL_METHOD_ORDER.

    Args:
        present_methods (list): Methods present in the data.

    Returns:
        tuple: (ordered method list, method-to-color map).
    """
    order = [m for m in CANONICAL_METHOD_ORDER if m in present_methods] + \
            [m for m in present_methods if m not in CANONICAL_METHOD_ORDER]
    base_n = min(8, len(order))
    base = sns.color_palette('Set2', n_colors=base_n)
    extra_n = max(0, len(order) - base_n)
    extras = sns.color_palette('tab10', n_colors=extra_n) if extra_n > 0 else []
    palette = list(base) + list(extras)
    return order, {m: c for m, c in zip(order, palette)}
