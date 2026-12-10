"""plotnine plots of the TF footprint enrichment tables (atacstarr.motifs)."""
import numpy as np
import pandas as pd
import plotnine as pn
import polars as pl
from scipy.cluster.hierarchy import leaves_list, linkage

from ..genesets import term_label
from ..style import ENHANCER_COLOR, SILENCER_COLOR
from .genesets import LIBRARY_PALETTE


def plot_motif_heatmap(table, fdr=0.05, max_motifs=None, max_label=60, library_order=None, library_colors=None, contrast=None,
                       contrast_fdr=0.05, contrast_min_abs_nes=None, title=None, cap=6, sets_on='y', aspect=16 / 9, font_size=6):
    """
    TFs (columns) x gene sets (rows) of the footprint enrichment table, colored by log2 odds (the odds of a silencer footprint
    of the TF at the set's genes over its odds at the other genes; lighter = lower, < 0 the lightest; the color is capped at +-`cap`, a set with every
    footprinted gene of a TF has an enormous odds), a star where fdr <= `fdr`. rows are the gene sets with at least one pair passing
    `fdr` (odds > 1); columns are every motif with odds > 1 in at least one of those sets (`max_motifs`: only the
    that many with the smallest p among the passing pairs, and then only the sets with a passing pair among them); rows and
    columns are ordered by hierarchical clustering (R's hclust: euclidean distance of the log2 odds, complete linkage). left of the heatmap, two annotation columns of squares as large as the heatmap's: the library, colored as
    in `plot_gene_set_heatmap` (by position in `library_order`, pass `list(gene_sets)`; default: order of appearance; from LIBRARY_PALETTE,
    `library_colors` ({library: color}) overrides), and the direction of the set in the active-vs-silent GSEA (`contrast`, the
    `gsea` table; red enhancer-like, blue silencer-like if its fdr <= `contrast_fdr` and |NES| >= `contrast_min_abs_nes`, grey
    otherwise; no column without `contrast`). `sets_on`: the axis of the gene sets, 'y' (rows, annotation columns on the left) or 'x'
    (columns, annotation rows at the bottom, library lowest); the TFs go along the other axis. x axis text is rotated 90 degrees.
    `font_size`: points of the gene set and TF names (default 6; larger names need room, so the figure grows and with many rows / columns
    only every few names are shown). `aspect`: width / height of the figure (a number, or a string like '16:9'; default 16:9, as slides); the heatmap's tiles stretch to fill it, and the
    figure is as small as the data allows (squares up to 0.2 in, at most 24 in wide). None: square tiles, any aspect. returns a ggplot.
    """
    if sets_on not in ('x', 'y'):
        raise ValueError("sets_on must be 'x' or 'y'")
    passing = table.filter(pl.col('fdr') <= fdr, pl.col('odds') > 1)
    if passing.is_empty():
        raise ValueError(f'no (gene set, TF) pair with fdr <= {fdr}: raise `fdr`, or look at the table')
    if max_motifs is not None:
        best = passing.group_by('motif').agg(pl.col('p').min()).sort('p').head(max_motifs)['motif']
        passing = passing.filter(pl.col('motif').is_in(best))
    sets = passing.select('library', 'term').unique()
    shown = table.join(sets, on=['library', 'term'])
    motifs = shown.filter(pl.col('odds') > 1)['motif'].unique() if max_motifs is None else best  # every motif with odds > 1 in a shown set
    cells = (shown.filter(pl.col('motif').is_in(motifs))
             .with_columns(log2_odds=pl.col('odds').log(2).clip(-cap, cap), tf=pl.col('motif').str.split('_MA').list.get(0),
                           label=pl.col('term').map_elements(lambda t: term_label(t, max_label), return_dtype=pl.String),
                           set=pl.col('library') + pl.lit(' | ') + pl.col('term')))  # one row per (library, term); the row key is never shown
    row_label = dict(cells.unique('set').select('set', 'label').iter_rows())  # the name shown (a term in two libraries appears twice, the library color tells them apart)
    wide = cells.pivot(on='tf', index='set', values='log2_odds').fill_null(0.0)
    values = wide.drop('set').to_numpy()
    set_names = wide['set'].to_list()
    tf_names = wide.columns[1:]
    set_levels = [set_names[i] for i in (leaves_list(linkage(values, 'complete')) if values.shape[0] > 1 else [0])]
    tf_levels = [tf_names[i] for i in (leaves_list(linkage(values.T, 'complete')) if values.shape[1] > 1 else [0])]

    order = list(library_order) if library_order is not None else cells['library'].unique(maintain_order=True).to_list()
    palette = {**dict(zip(order, LIBRARY_PALETTE * (len(order) // len(LIBRARY_PALETTE) + 1))), **(library_colors or {})}
    rows = cells.unique('set').select('set', 'library', 'term')
    row_library = dict(zip(rows['set'], rows['library']))
    # the direction of each gene set in the contrast GSEA, with the same cutoffs as the gene-set heatmaps
    row_direction = {}
    if contrast is not None:
        keep = pl.col('fdr') <= contrast_fdr
        if contrast_min_abs_nes is not None:
            keep = keep & (pl.col('nes').abs() >= contrast_min_abs_nes)
        called = contrast.filter(keep).select('library', 'term', pl.when(pl.col('nes') > 0).then(pl.lit('enhancer-like')).otherwise(pl.lit('silencer-like')).alias('d'))
        lookup = {(l, t): d for l, t, d in called.iter_rows()}
        row_direction = {name: lookup.get((lib, term), 'not in cutoff') for name, lib, term in rows.iter_rows()}
    direction_colors = {'enhancer-like': ENHANCER_COLOR, 'silencer-like': SILENCER_COLOR, 'not in cutoff': '#d9d9d9'}
    libraries = [library for library in palette if library in set(row_library.values())]
    colors = {**{library: palette[library] for library in libraries}, **{d: direction_colors[d] for d in direction_colors if d in set(row_direction.values())}}

    # layout. the set axis has one unit per gene set; the TF axis is in inches, so that the annotation squares can be exactly as large as a gene
    # set's row (sets_on='y') / column (sets_on='x'): the library and direction squares are `side` x `side`, side = the size of one gene set along
    # its axis, filling it completely. sets_on='y': gene set i at y = n - i (first on top), annotation columns at the left, a gap of one square,
    # then the TFs. sets_on='x': gene set i at x = i + 1, annotation rows at the bottom (library lowest), a gap, then the TFs down (first on top)
    n_sets, n_tfs = len(set_levels), len(tf_levels)
    n_ann = 2 if row_direction else 1
    scale = font_size / 6  # room and spacing of the names grow with the font
    set_room = scale * 0.05 * max(len(row_label[name]) for name in set_levels) + 0.5  # room for the names (inches)
    tf_room = scale * 0.05 * max(len(tf) for tf in tf_levels) + 0.5
    room_x, room_y = (set_room, tf_room + 0.6) if sets_on == 'y' else (tf_room, set_room + 0.6)
    room_x += 2.5  # legends
    # size of the panel: with an aspect, the smallest figure of it that fits tiles of 0.2 in; without, tiles of at most 0.2 in
    n_units = n_tfs + 2 * (n_ann + 1)  # TF tiles of 0.2 in plus the annotation squares (up to 0.4 in = 2 tiles) and the gap
    nx, ny = (n_units, n_sets) if sets_on == 'y' else (n_sets, n_units)
    if aspect is None:
        cell_x, cell_y = min(0.2, (24 - room_x) / nx), min(0.2, (23 - room_y) / ny)
        width, height = cell_x * nx + room_x, cell_y * ny + room_y
    else:
        if isinstance(aspect, str):
            w, h = aspect.split(':')
            aspect = float(w) / float(h)
        width = min(24, max(0.2 * nx + room_x, aspect * (0.2 * ny + room_y)))  # the smallest figure of this aspect that fits squares of 0.2 in
        height = width / aspect
    panel_x, panel_y = width - room_x, height - room_y
    side = (panel_y / n_sets) if sets_on == 'y' else (panel_x / n_sets)  # one gene set along its axis, in inches
    if aspect is None:
        side = cell_y if sets_on == 'y' else cell_x
    panel_tf = (panel_x if sets_on == 'y' else panel_y)
    if aspect is None:
        panel_tf = (cell_x if sets_on == 'y' else cell_y) * n_units
        width, height = (panel_tf + room_x, side * n_sets + room_y) if sets_on == 'y' else (side * n_sets + room_x, panel_tf + room_y)
    side = min(side, 0.4)  # with a few gene sets the rows are tall: the squares stay at most 0.4 in
    tile = (panel_tf - (n_ann + 1) * side) / n_tfs  # a TF tile along the TF axis, in inches
    if tile <= 0:
        raise ValueError('too many TFs for the figure: use max_motifs')
    set_pos = {name: (n_sets - i if sets_on == 'y' else i + 1) for i, name in enumerate(set_levels)}
    ann_pos = [side * (i + 0.5) for i in range(n_ann)]
    tf_pos = {tf: ((n_ann + 1) * side + tile * (k + 0.5) if sets_on == 'y' else (n_ann + 1) * side + tile * (n_tfs - k - 0.5)) for k, tf in enumerate(tf_levels)}
    length = (n_ann + 1) * side + n_tfs * tile
    frame = cells.with_columns(s=pl.col('set').replace_strict(set_pos, return_dtype=pl.Int64), t=pl.col('tf').replace_strict(tf_pos, return_dtype=pl.Float64),
                               star=pl.when(pl.col('fdr') <= fdr).then(pl.lit('*')).otherwise(pl.lit('')))
    frame = frame.with_columns(x=pl.col('t') if sets_on == 'y' else pl.col('s'), y=pl.col('s') if sets_on == 'y' else pl.col('t'))
    tile_w, tile_h = (tile, 1) if sets_on == 'y' else (1, tile)
    legend_points = pl.DataFrame({'x': [ann_pos[0]] * len(colors) if sets_on == 'y' else [1.0] * len(colors),
                                  'y': [1.0] * len(colors) if sets_on == 'y' else [ann_pos[0]] * len(colors), 'value': list(colors)}).with_columns(pl.col('value').cast(pl.Enum(list(colors))))
    plot = (pn.ggplot()
            + pn.geom_tile(frame.to_pandas(), pn.aes(x='x', y='y', fill='log2_odds'), width=tile_w, height=tile_h, color='white', size=0.3)
            + pn.geom_text(frame.filter(pl.col('star') != '').to_pandas(), pn.aes(x='x', y='y', label='star'), size=7)
            + pn.geom_point(legend_points.to_pandas(), pn.aes(x='x', y='y', color='value'), alpha=0, shape='s'))
    # annotation tiles: one constant-fill layer per value (a plot has one fill scale, the heatmap's); squares of side x side
    for t, assignment in zip(ann_pos, [row_library] + ([row_direction] if row_direction else [])):
        for value in dict.fromkeys(assignment.values()):
            along = [set_pos[name] for name, v in assignment.items() if v == value]
            tiles = pd.DataFrame({'x': t, 'y': along} if sets_on == 'y' else {'x': along, 'y': t})
            plot += pn.geom_tile(tiles, pn.aes(x='x', y='y'), fill=colors[value], width=side if sets_on == 'y' else 1, height=1 if sets_on == 'y' else side,
                                 color='white', size=0.3)
    # labels need about 0.11 in of room at 6 pt (smaller text does not render at the notebook's resolution): with smaller tiles only every step-th is named
    step = lambda size: int(np.ceil(0.11 * scale / size))
    set_labels = [row_label[name] if i % step(side) == 0 else '' for i, name in enumerate(set_levels)]
    tf_labels = [tf if k % step(tile) == 0 else '' for k, tf in enumerate(tf_levels)]
    ann_labels = ['library'] + (['active vs silent GSEA'] if row_direction else [])
    if sets_on == 'y':
        x_breaks, x_labels, y_breaks, y_labels = ann_pos + list(tf_pos.values()), ann_labels + tf_labels, list(set_pos.values()), set_labels
        x_limits, y_limits = (0, length), (0.5, n_sets + 0.5)
    else:
        x_breaks, x_labels, y_breaks, y_labels = list(set_pos.values()), set_labels, ann_pos + list(tf_pos.values()), ann_labels + tf_labels
        x_limits, y_limits = (0.5, n_sets + 0.5), (0, length)
    return (plot
            + pn.scale_fill_distiller(type='seq', palette='RdPu', direction=1, name=f'log2 odds\n(capped at ±{cap})')
            + pn.scale_color_manual(values=colors, breaks=list(colors), name='library / direction')
            + pn.guides(color=pn.guide_legend(override_aes={'alpha': 1, 'size': 4}, order=1), fill=pn.guide_colorbar(order=2))
            + pn.scale_x_continuous(breaks=x_breaks, labels=x_labels, limits=x_limits, expand=(0, 0))
            + pn.scale_y_continuous(breaks=y_breaks, labels=y_labels, limits=y_limits, expand=(0, 0))
            + pn.labs(x='', y='', title=title, caption=f'* fdr <= {fdr}; TF footprints (footprinting + JASPAR) at silencers within 500 bp of the TSS')
            + pn.theme_minimal()
            + pn.theme(axis_text_x=pn.element_text(rotation=90, ha='center', va='top', size=font_size),
                       axis_text_y=pn.element_text(size=font_size), panel_grid=pn.element_blank(), figure_size=(width, height)))
