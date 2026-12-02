"""ecdf plots of per-region features (distance to TSS / cCREs / TAD boundaries) across region sets."""
import numpy as np
import plotnine as pn
import polars as pl

from ..config import FEATURES
from ..groups import pretty_category
from ..regions import region_table
from ..style import COLOR_BY, LINETYPES, scheme_column

FACET_COLUMNS = ['species', 'accessibility', 'activity', 'category']
LINETYPE_KEY_CORNERS = ('bottom_right', 'top_left')

# share of panel_size the drawn panel actually gets once titles / axis labels take their space
PANEL_FILL = 0.8


def ecdf_y_floor(table):
    """lowest y any ecdf starts at (its value at its own minimum x), i.e. the bottom of the plotted range."""
    return table.group_by('set_id').agg((pl.col('x') == pl.col('x').min()).mean().alias('f0'))['f0'].min()


def ecdf_label_positions(table, texts, facet_by, log_x, panel_size, text_size, y_lo=0.0, obstacles=(),
                         obstacle_panel=None, probs=np.linspace(0.06, 0.94, 45)):
    """
    one on-line label per color group. every ecdf converges at 0 and 1, so labels can't sit at line ends;
    each label goes on whichever of its group's curves (e.g. the active or silent one) is horizontally farthest
    from other groups' curves, skipping spots that overlap earlier labels, obstacles, or the panel edge.
    obstacles are (x 0-1, y data, width 0-1) boxes, applied only to the panel whose facet value is obstacle_panel.
    """
    to_axis = np.log10 if log_x else (lambda v: v)
    axis_x = to_axis(table['x'].to_numpy())
    lo, span = axis_x.min(), (axis_x.max() - axis_x.min()) or 1.0
    # rough label box size as a fraction of the panel (text_size is in points, panel_size in inches)
    char_w = 0.6 * text_size / 72 / (PANEL_FILL * panel_size)
    box_h = 2.0 * text_size / 72 / (PANEL_FILL * panel_size) * (1 - y_lo)
    probs = y_lo + (1 - y_lo) * probs

    rows = []
    panels = table.partition_by(facet_by, as_dict=True) if facet_by else {(None,): table}
    for key, panel in panels.items():
        sets = panel['set_id'].cast(pl.String).unique(maintain_order=True).to_list()
        group_of = dict(panel.select(pl.col('set_id').cast(pl.String), 'color_group').unique().iter_rows())
        groups = list(dict.fromkeys(group_of[s] for s in sets))
        # x where each curve reaches each cumulative fraction, rescaled to the 0-1 panel width
        quant = np.array([np.quantile(panel.filter(pl.col('set_id') == s)['x'].to_numpy(), probs,
                                      method='inverted_cdf') for s in sets])
        norm = (to_axis(quant) - lo) / span
        # separation only counts curves of other groups (a group's own active/silent pair can share a label)
        gaps = np.abs(norm[:, None, :] - norm[None, :, :])
        same = np.array([[group_of[a] == group_of[b] for b in sets] for a in sets])
        gaps[same] = np.inf
        sep = np.where(np.isinf(gaps), 1.0, gaps).min(axis=1) if len(groups) > 1 else np.ones_like(norm)

        placed = list(obstacles) if key[0] == obstacle_panel else []
        members = {g: [i for i, s in enumerate(sets) if group_of[s] == g] for g in groups}
        # most crowded groups pick first so they get their best spot
        for g in sorted(groups, key=lambda g: max(sep[i].max() for i in members[g])):
            width = len(texts[g]) * char_w
            best = None
            for i in members[g]:
                score = sep[i].copy()
                score[(norm[i] - width / 2 < 0) | (norm[i] + width / 2 > 1)] -= 5
                for px, py, pw in placed:
                    score[(np.abs(norm[i] - px) < (width + pw) / 2) & (np.abs(probs - py) < box_h)] -= 10
                j = int(np.argmax(score))
                if best is None or score[j] > best[0]:
                    best = (score[j], i, j)
            _, i, j = best
            placed.append((norm[i, j], probs[j], width))
            rows.append({'color_group': g, 'x': float(quant[i, j]), 'y': float(probs[j]), 'text': texts[g],
                         **({facet_by: key[0]} if facet_by else {})})
    return pl.DataFrame(rows)


def linetype_key(activities, corner, x_range, y_range, log_x, panel_size, text_size, facet=None):
    """
    in-panel solid/dashed key for activity: (segment table, text table, label-obstacle boxes).
    corner is 'bottom_right' or 'top_left'; facet=(column, value) pins it to a single panel.
    """
    to_data_x = (lambda v: 10 ** v) if log_x else (lambda v: v)
    (x_lo, x_hi), (y_lo, y_hi) = x_range, y_range
    char_w = 0.6 * text_size / 72 / (PANEL_FILL * panel_size)
    row_h = 2.0 * text_size / 72 / (PANEL_FILL * panel_size)
    seg_w, gap = 0.08, 0.015
    block_w = seg_w + gap + max(map(len, activities)) * char_w
    # panel-fraction layout: rows stacked from the chosen corner
    if corner == 'top_left':
        x0, ys = 0.03, [0.97 - k * row_h for k in range(len(activities))]
    else:
        x0, ys = 0.98 - block_w, [0.04 + (len(activities) - 1 - k) * row_h for k in range(len(activities))]
    to_x = lambda f: to_data_x(x_lo + f * (x_hi - x_lo))
    to_y = lambda f: y_lo + f * (y_hi - y_lo)
    extra = {facet[0]: facet[1]} if facet else {}
    segments = pl.DataFrame([{'x': to_x(x0), 'xend': to_x(x0 + seg_w), 'y': to_y(y), 'yend': to_y(y),
                              'activity': a, **extra} for a, y in zip(activities, ys)])
    texts = pl.DataFrame([{'x': to_x(x0 + seg_w + gap), 'y': to_y(y), 'text': a, **extra}
                          for a, y in zip(activities, ys)])
    obstacles = [(x0 + block_w / 2, to_y(y), block_w) for y in ys]
    return segments, texts, obstacles


def tighten_width(plot, pad=0.08, probe_dpi=100):
    """
    shrink figure width to the drawn content. 1:1 panels are sized by the figure height, so any extra width
    just becomes blank margin; a quick low-dpi render measures it and the width is cut to fit (+ pad inches).
    """
    from io import BytesIO
    from PIL import Image
    width, height = plot.theme.getp('figure_size')
    buf = BytesIO()
    plot.save(buf, format='png', dpi=probe_dpi, verbose=False)
    ink = np.asarray(Image.open(buf).convert('L')) < 250
    cols = np.flatnonzero(ink.any(axis=0))
    if cols.size == 0:
        return plot
    blank = (cols[0] + (ink.shape[1] - 1 - cols[-1])) / probe_dpi
    return plot + pn.theme(figure_size=(max(width - blank + 2 * pad, 1.0), height))


def plot_ecdf(store, feature, sets=None, facet_by=None, labels='legend', key_corner='bottom_right',
              color_by=None, log_x=True, pseudocount=None, title=None, panel_size=4.5, line_size=0.8, label_size=7,
              tight=True):
    """
    ecdf of one feature across chosen region sets (1:1 panels).
    color marks the group the palette splits on (e.g. 'HH conserved'); linetype marks activity (solid active,
    dashed silent). facet_by=None overlays everything in one panel; 'species', 'accessibility', 'activity' or
    'category' splits into side-by-side panels.
    labels='legend' shows a color key and a linetype key; labels='line' writes color groups on the curves and
    draws the linetype key inside the (first) panel at key_corner ('bottom_right' or 'top_left'; no key when
    facet_by='activity' since the panel strips already say it).
    color_by picks the scheme in PALETTES; defaults to COLOR_BY.
    distances get a +1 pseudocount by default so overlapping regions (distance 0) survive log10.
    tight=True trims the figure width to the content (no side margins around the y label / legend).
    """
    if facet_by is not None and facet_by not in FACET_COLUMNS:
        raise ValueError(f'facet_by must be None or one of {FACET_COLUMNS}')
    if labels not in ('legend', 'line'):
        raise ValueError("labels must be 'legend' or 'line'")
    if key_corner not in LINETYPE_KEY_CORNERS:
        raise ValueError(f'key_corner must be one of {LINETYPE_KEY_CORNERS}')
    scheme = color_by or COLOR_BY
    sets = store.catalog['set_id'].to_list() if sets is None else list(sets)
    pseudo = (1 if feature.startswith('dist_') else 0) if pseudocount is None else pseudocount
    table = (region_table(store, sets, [feature]).drop_nulls(feature)
             .with_columns((pl.col(feature) + pseudo).cast(pl.Float64).alias('x')))
    if log_x:
        table = table.filter(pl.col('x') > 0)

    # color group = the catalog column the palette splits on + category, e.g. 'HH shared conserved'
    meta = (store.catalog.filter(pl.col('set_id').is_in(table['set_id'].unique().to_list()))
            .with_columns(pl.col('set_id').cast(pl.Enum(sets))).sort('set_id')
            .with_columns(pl.concat_str(pl.col(scheme_column(scheme)), pl.lit(' '),
                                        pl.col('category').cast(pl.String).str.replace('cis_trans', 'cis+trans').str.replace_all('_', ' '))
                          .alias('color_group')))
    groups = meta['color_group'].unique(maintain_order=True).to_list()
    group_colors = dict(meta.select('color_group', f'color_{scheme}').unique('color_group').iter_rows())
    activities = [a for a in LINETYPES if a in set(meta['activity'])]
    table = (table.with_columns(pl.col('set_id').cast(pl.String))
             .join(meta.select(pl.col('set_id').cast(pl.String), 'color_group'), on='set_id'))

    facet_values = sorted(table[facet_by].unique().to_list()) if facet_by else [None]
    xlab = FEATURES.get(feature, feature) + (f' + {pseudo}' if pseudo else '')
    cols = ['set_id', 'x', 'color_group', 'activity', *([facet_by] if facet_by and facet_by != 'activity' else [])]
    # fixed factor levels keep legend / color order identical across layers
    enums = {'color_group': pl.Enum(groups), 'activity': pl.Enum(activities)}
    to_pd = lambda t: t.with_columns(pl.col(c).cast(e) for c, e in enums.items() if c in t.columns).to_pandas()

    plot = (pn.ggplot(to_pd(table.select(cols)), pn.aes(x='x', color='color_group', linetype='activity', group='set_id'))
            + pn.stat_ecdf(size=line_size, pad=False)
            + pn.scale_color_manual(values=group_colors, breaks=groups, name='region set')
            + pn.scale_linetype_manual(values={a: LINETYPES[a] for a in activities}, breaks=activities,
                                       name='activity')
            + pn.guides(color=pn.guide_legend(order=1), linetype=pn.guide_legend(order=2))
            + pn.labs(x=xlab, y='cumulative fraction of regions', 
                    #   title=title or FEATURES.get(feature, feature)
                        title=None
                      )
            + pn.theme_classic()
            + pn.theme(aspect_ratio=1, legend_key_width=30,
                       figure_size=(panel_size * len(facet_values) + (3 if labels == 'legend' else 0.6), panel_size)))

    if labels == 'line':
        y_lo = ecdf_y_floor(table)
        obstacles = []
        # linetype key drawn inside the first panel, in data coordinates (skipped when panels are already
        # split by activity, since the strips say it)
        if facet_by != 'activity':
            to_axis = np.log10 if log_x else (lambda v: v)
            x_axis = to_axis(table['x'].to_numpy())
            facet = (facet_by, facet_values[0]) if facet_by else None
            seg, txt, obstacles = linetype_key(activities, key_corner, (x_axis.min(), x_axis.max()), (y_lo, 1.0),
                                               log_x, panel_size, label_size, facet)
            plot += pn.geom_segment(to_pd(seg), pn.aes(x='x', xend='xend', y='y', yend='yend', linetype='activity'),
                                    inherit_aes=False, color='#333333', size=line_size, show_legend=False)
            plot += pn.geom_text(to_pd(txt), pn.aes(x='x', y='y', label='text'), inherit_aes=False,
                                 size=label_size, ha='left', va='center', color='#333333')

        # drop words shared by every group label (and the panel's own facet value) so labels stay short
        words = {g: g.split() for g in groups}
        common = set.intersection(*map(set, words.values())) if len(words) > 1 else set()
        facet_words = set()
        if facet_by in ('species', 'accessibility', 'category'):
            facet_words = {w for v in facet_values for w in pretty_category(str(v)).split()}
        texts = {g: ' '.join(w for w in ws if w not in common | facet_words) or ' '.join(ws)
                 for g, ws in words.items()}
        anchors = ecdf_label_positions(table, texts, facet_by, log_x, panel_size, label_size, y_lo=y_lo,
                                       obstacles=obstacles, obstacle_panel=facet_values[0])
        plot += pn.geom_label(to_pd(anchors), pn.aes(x='x', y='y', label='text', color='color_group'),
                              inherit_aes=False, size=label_size, fill='white', label_size=0, label_padding=0.15,
                              show_legend=False)
        plot += pn.theme(legend_position='none')
    if log_x:
        plot += pn.scale_x_log10()
    if facet_by:
        plot += pn.facet_wrap(facet_by, nrow=1)
    return tighten_width(plot) if tight else plot
