"""colors, palettes and linetypes shared by every plot (and the region catalog, which stores them per set)."""
import matplotlib
import met_brewer
import numpy as np

from .config import CATEGORY_ORDER
from .groups import parse_group

# metbrewer warm (human) / cool (macaque) palettes, in metbrewer's max-contrast discrete order
TAM = met_brewer.met_brew('Tam', n=len(met_brewer.MET_PALETTES['Tam']['colors']), brew_type='discrete')
PISSARO = met_brewer.met_brew('Pissaro', n=len(met_brewer.MET_PALETTES['Pissaro']['colors']), brew_type='discrete')


def cmap_colors(name, n=len(CATEGORY_ORDER), lo=0.0, hi=1.0, spread=True):
    """
    discretize a continuous matplotlib colormap: n hex colors sampled evenly over [lo, hi] of its range.
    spread=True reorders them farthest-first so neighbouring categories (e.g. conserved vs divergent) differ most.
    """
    cmap = matplotlib.colormaps[name]
    colors = [matplotlib.colors.to_hex(cmap(v)) for v in np.linspace(lo, hi, n)]
    if not spread:
        return colors
    # start at the low end, then keep taking the sample farthest from every one already picked
    order = [0]
    while len(order) < n:
        order.append(max(range(n), key=lambda i: min(abs(i - j) for j in order)))
    return [colors[i] for i in order]


# matplotlib sequential (2) colormaps; ends trimmed because pure cyan / yellow wash out on white
WINTER = cmap_colors('winter', lo=0.0, hi=0.8)
AUTUMN = cmap_colors('autumn', lo=0.0, hi=0.8)

# colorbrewer palettes straight from matplotlib
DARK2 = [matplotlib.colors.to_hex(c) for c in matplotlib.colormaps['Dark2'].colors]
SET2 = [matplotlib.colors.to_hex(c) for c in matplotlib.colormaps['Set2'].colors]

# color schemes (active/silent are always split by linetype):
PALETTES = {'species': {'HH': DARK2, 'MM': SET2},
            # 'species_met': {'HH': TAM, 'MM': PISSARO},
            # 'species_brewer': {'HH': DARK2, 'MM': SET2},
            'activity': {'active': DARK2, 'silent': SET2}}
COLOR_BY = 'species'
LINETYPES = {'active': 'solid', 'silent': 'dashed'}

# reference (non-region) tracks for chromosome plots; greys keep dark2/set2 free for region sets
REFERENCE_TRACKS = {
    'centromere': {'label': 'centromere', 'color': '#252525', 'metric': 'coverage'},
    'mappable': {'label': 'mappable 50bp tiles', 'color': '#969696', 'metric': 'coverage'},
    'tss': {'label': 'TSS', 'color': '#525252', 'metric': 'count'},
    'promoter': {'label': 'promoter cCRE (PLS)', 'color': '#525252', 'metric': 'count'},
    'enhancer': {'label': 'enhancer cCRE (ELS)', 'color': '#737373', 'metric': 'count'},
    'ctcf': {'label': 'CTCF cCRE (CA-CTCF)', 'color': '#404040', 'metric': 'count'},
    'tad_boundary': {'label': 'TAD boundary', 'color': '#000000', 'metric': 'count'},
}
ENHANCER_COLOR, SILENCER_COLOR = '#b2182b', '#2166ac'  # red / blue, as in the igv ratio tracks


def scheme_column(scheme):
    """catalog column a color scheme splits on, e.g. 'species_brewer' -> 'species'."""
    return next(c for c in ('species', 'activity', 'accessibility') if scheme.startswith(c))


def palette_color(palette, i):
    """i-th color of a palette, cycling when there are more categories than colors."""
    return palette[i % len(palette)]


def group_color(name, scheme=None):
    """
    the color a region group has in every other plot (PALETTES[scheme or COLOR_BY], picked by category); active and
    silent share a color per category (linetype / shade tells them apart), 'all' has its own color (the last palette slot).
    """
    species, activity, category = parse_group(name)
    exact = [i for i, c in enumerate(CATEGORY_ORDER) if category == c]
    index = exact[0] if exact else next((i for i, c in enumerate(CATEGORY_ORDER) if category == c.removeprefix('shared_')),
                                        len(CATEGORY_ORDER))
    scheme = scheme or COLOR_BY
    return palette_color(PALETTES[scheme][{'species': species, 'activity': activity}[scheme_column(scheme)]], index)
