"""plots of the gene-set results (genesets.py): GSEA table, term bars, enrichment map and over-representation dots."""
import networkx as nx
import numpy as np
import pandas as pd
import plotnine as pn
import polars as pl
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from ..genesets import select_terms, term_label
from ..style import ENHANCER_COLOR, SILENCER_COLOR

DIRECTION_COLORS = {'enhancer-like': ENHANCER_COLOR, 'silencer-like': SILENCER_COLOR, 'enriched': '#d95f02', 'depleted': '#7570b3'}
LIBRARY_PALETTE = ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f', '#e5c494', '#b3b3b3']


def plot_term_bars(table, x, x_label, top=10, fdr=0.25, max_label=60, title=None):
    """
    horizontal bars of the top gene sets in each direction: table needs term, direction ('enhancer-like' red /
    'silencer-like' blue, the colors of the igv ratio tracks), fdr and the column x to draw (gene_set_gsea's nes, or a
    signed -log10 fdr for gene_set_ora). selection as in select_terms.
    """
    keep = select_terms(table, x, top, fdr)
    keep = (keep.with_columns(pl.Series('label', [term_label(t, max_label) for t in keep['term']]))
            .unique('label', keep='first', maintain_order=True).sort(x))
    return (pn.ggplot(keep.to_pandas(), pn.aes(x='label', y=x, fill='direction'))
            + pn.geom_hline(yintercept=0, color='#888888')
            + pn.geom_col(width=0.7)
            + pn.scale_x_discrete(limits=keep['label'].to_list())
            + pn.scale_fill_manual(values={'enhancer-like': ENHANCER_COLOR, 'silencer-like': SILENCER_COLOR},
                                   breaks=['enhancer-like', 'silencer-like'], name='')
            + pn.coord_flip()
            + pn.labs(x='', y=x_label, title=title)
            + pn.theme_classic()
            + pn.theme(axis_text_y=pn.element_text(size=8), figure_size=(8, max(3, 0.28 * keep.height + 1))))


def plot_gsea_table(gsea, ranked, gene_sets, top=10, bottom=10, fdr=0.25, max_label=48, title=None,
                    directions=('enhancer-like', 'silencer-like'), colors=None):
    """
    the layout of fgsea's plotGseaTable, in plotnine: one row per gene set, enhancer-like first (the label ends in the
    number of its genes in the ranking): the `top` enhancer-like (NES > 0) and the `bottom` silencer-like (NES < 0)
    sets with fdr <= `fdr`, each ranked by fdr, then |NES|; set either to 0 to leave that direction out. NES and FDR, and a barcode of where
    its genes fall along the ranking (x = gene rank, 1 = most enhancer-like). each gene is a tick from the row's center
    line whose height is its score: up and red for an enhancer-like gene (score > 0), down and blue for a silencer-like
    one; the tallest tick is the largest |score| in the ranking. `directions` names the positive and the negative side
    (the `direction` values of the table, e.g. ('enriched', 'depleted') for a single group) and `colors` ({direction:
    color}) colors them (default: red / blue).
    """
    passing = gsea.filter(pl.col('fdr') <= fdr).sort('fdr', pl.col('nes').abs(), descending=[False, True])
    rows = pl.concat([passing.filter(pl.col('direction') == direction).head(count)
                      for direction, count in zip(directions, (top, bottom))]).sort('nes', descending=True)
    if rows.is_empty():
        raise ValueError(f'no gene set with fdr <= {fdr} in the {top} top / {bottom} bottom: raise `fdr`, or look at the table')
    n_genes, n = ranked.height, rows.height
    position = {g: i + 1 for i, g in enumerate(ranked['gene'])}
    score = ranked['score'].to_numpy()
    reach = 0.42 / np.abs(score).max()  # row units per unit of score, so the tallest tick stays inside its row
    panels = [f'gene ranking (left: most {directions[0]}, right: most {directions[1]})', 'NES', 'FDR']
    side = 0.08 * n_genes  # x range of the NES / FDR columns, which sets their width next to the ranking
    ticks, stats, labels = [], [], {}
    for k, r in enumerate(rows.iter_rows(named=True)):
        y = n - k  # the first row at the top
        hits = sorted(position[g] for g in gene_sets[r['library']][r['term']] if g in position)
        label = f"{term_label(r['term'], max_label)} ({len(hits)})"
        labels[y] = label if label not in labels.values() else f"{label} [{r['library']}]"
        ticks += [{'y': y, 'rank': h, 'yend': y + reach * score[h - 1], 'gene': directions[0] if score[h - 1] > 0
                   else directions[1], 'panel': panels[0]} for h in hits]
        stats += [{'y': y, 'x': side / 2, 'label': f"{r['nes']:.2f}", 'direction': r['direction'], 'panel': panels[1]},
                  {'y': y, 'x': side / 2, 'label': '<1e-3' if r['fdr'] == 0 else f"{r['fdr']:.1e}",
                   'direction': r['direction'], 'panel': panels[2]}]
    # blank layers fix the x / y range of every panel (the text columns only need a range)
    blank = pl.DataFrame([{'x': x, 'y': y, 'panel': p} for p, width in zip(panels, [float(n_genes), side, side])
                          for x in (0.0, width) for y in (0.5, n + 0.5)])
    centers = pl.DataFrame({'y': list(labels), 'panel': panels[0]})  # the line each row's ticks grow from
    bands = pl.DataFrame({'y': [y for y in range(1, n + 1) if (n - y) % 2 == 0]})
    cat = lambda df: df.with_columns(pl.col('panel').cast(pl.Enum(panels))).to_pandas()
    colors = colors or {directions[0]: ENHANCER_COLOR, directions[1]: SILENCER_COLOR}
    return (pn.ggplot()
            # + pn.geom_rect(bands.to_pandas(), pn.aes(ymin='y - 0.5', ymax='y + 0.5'), xmin=-float('inf'), xmax=float('inf'),
            #                fill='#000000', alpha=0.06)
            + pn.geom_blank(cat(blank), pn.aes(x='x', y='y'))
            + pn.geom_segment(cat(centers), pn.aes(y='y', yend='y'), x=0, xend=n_genes, color='#999999', size=0.3)
            + pn.geom_segment(cat(pl.DataFrame(ticks)), pn.aes(x='rank', xend='rank', y='y', yend='yend', color='gene'),
                              size=0.3)
            + pn.geom_text(cat(pl.DataFrame(stats)), pn.aes(x='x', y='y', label='label', color='direction'), size=8)
            + pn.scale_color_manual(values=colors, guide=None)
            + pn.scale_y_continuous(breaks=list(labels), labels=list(labels.values()), limits=(0.5, n + 0.5), expand=(0, 0))
            # numeric ticks on the ranking only (the text columns have no meaningful x)
            + pn.scale_x_continuous(breaks=lambda lim: list(np.arange(0, lim[1], 2000)) if lim[1] > 2 * side else [],
                                    labels=lambda b: [f'{v:,.0f}' for v in b], expand=(0, 0))
            + pn.facet_grid('. ~ panel', scales='free_x', space='free_x')
            + pn.labs(x='gene rank', y='', title=title)
            + pn.theme_classic()
            + pn.theme(axis_line=pn.element_blank(), axis_ticks_y=pn.element_blank(), axis_ticks_x=pn.element_line(color='#666666'),
                       axis_text_y=pn.element_text(size=8), axis_text_x=pn.element_text(size=7),
                       strip_background=pn.element_blank(), strip_text=pn.element_text(weight='bold', size=8),
                       panel_spacing_x=0.01, figure_size=(11, 0.35 * n + 1.6)))


def plot_enrichment_map(gsea, gene_sets, genes, top=20, fdr=0.25, min_jaccard=0.25, max_label=34, seed=0, title=None,
                        color_by='nes'):
    """
    enrichment map, in plotnine: the top gene sets of each direction (select_terms) as nodes, joined when their genes
    overlap (Jaccard index of the sets restricted to `genes`, the scored genes, >= min_jaccard; darker edge = more
    overlap), filled from blue (silencer-like) to red (enhancer-like) by NES, sized by the number of genes. sets that share
    genes sit together, and each cluster is labelled once (its most significant set, '(+k)' = k more sets in it).
    `gsea` may hold several libraries (a 'library' column; each set is looked up in its own library), `top=None` keeps
    every set with fdr <= `fdr`. color_by='library' fills the nodes by library instead of NES (the direction is then the
    node shape: circle enhancer-like, triangle silencer-like) and adds '[n libraries]' to the label of a cluster that
    spans several: sets that several libraries agree on sit in the same cluster.
    """
    rows = select_terms(gsea, 'nes', top if top is not None else gsea.height, fdr)
    universe = set(genes)
    members = [set(gene_sets[r['library']][r['term']]) & universe for r in rows.iter_rows(named=True)]
    graph = nx.Graph()
    graph.add_nodes_from(range(rows.height))
    for a in range(rows.height):
        for b in range(a + 1, rows.height):
            jaccard = len(members[a] & members[b]) / len(members[a] | members[b])
            if jaccard >= min_jaccard:
                graph.add_edge(a, b, weight=jaccard)
    pos = nx.spring_layout(graph, weight='weight', seed=seed, k=2.5 / np.sqrt(max(rows.height, 1)), iterations=300)
    nodes = pl.DataFrame({'x': [pos[i][0] for i in graph.nodes], 'y': [pos[i][1] for i in graph.nodes],
                          'nes': rows['nes'], 'genes': [len(m) for m in members], 'library': rows['library'],
                          'direction': rows['direction']})
    edges = pl.DataFrame({'x': [pos[u][0] for u, v in graph.edges], 'y': [pos[u][1] for u, v in graph.edges],
                          'xend': [pos[v][0] for u, v in graph.edges], 'yend': [pos[v][1] for u, v in graph.edges],
                          'jaccard': [graph[u][v]['weight'] for u, v in graph.edges]},
                         schema={'x': pl.Float64, 'y': pl.Float64, 'xend': pl.Float64, 'yend': pl.Float64,
                                 'jaccard': pl.Float64})
    # one label per cluster (connected component), on its most significant gene set
    labels = []
    for cluster in nx.connected_components(graph):
        best = min(cluster, key=lambda i: (rows['fdr'][i], -abs(rows['nes'][i])))
        x, y = np.mean([pos[i] for i in cluster], axis=0)
        labels.append({'x': x, 'y': y, 'fdr': rows['fdr'][best],
                       'label': term_label(rows['term'][best], max_label) + (f' (+{len(cluster) - 1})' if len(cluster) > 1 else '')
                                + (f' [{n_libraries} libraries]' if color_by == 'library' and (n_libraries := len({rows['library'][i] for i in cluster})) > 1 else '')})
    labels = pl.DataFrame(labels).sort('fdr')
    span = nodes['y'].max() - nodes['y'].min()
    bound = float(np.abs(rows['nes']).max())
    if color_by == 'library':
        node_geom = pn.geom_point(nodes.to_pandas(), pn.aes(x='x', y='y', size='genes', fill='library', shape='direction'),
                                  color='#444444', stroke=0.4)
        node_scale = [pn.scale_fill_brewer(type='qual', palette='Set2', name='library'),
                      pn.scale_shape_manual(values={'enhancer-like': 'o', 'silencer-like': '^'}, name=''),
                      pn.guides(fill=pn.guide_legend(override_aes={'shape': 'o', 'size': 5}))]
    elif color_by == 'nes':
        node_geom = pn.geom_point(nodes.to_pandas(), pn.aes(x='x', y='y', size='genes', fill='nes'), shape='o',
                                  color='#444444', stroke=0.4)
        node_scale = [pn.scale_fill_gradient2(low=SILENCER_COLOR, mid='#ffffff', high=ENHANCER_COLOR, midpoint=0,
                                              limits=(-bound, bound), name='NES')]
    else:
        raise ValueError("color_by must be 'nes' or 'library'")
    return (pn.ggplot()
            + pn.geom_segment(edges.to_pandas(), pn.aes(x='x', y='y', xend='xend', yend='yend', alpha='jaccard'),
                              color='#777777', size=0.6)
            + node_geom
            + node_scale
            + pn.geom_text(labels.to_pandas(), pn.aes(x='x', y='y', label='label'), size=7, va='bottom',
                           nudge_y=0.03 * span)
            + pn.scale_size_continuous(range=(3, 11), name='genes in set')
            + pn.scale_alpha_continuous(range=(0.3, 0.9), name='shared genes (Jaccard)')
            + pn.scale_x_continuous(expand=(0.12, 0))
            + pn.scale_y_continuous(expand=(0.12, 0))
            + pn.labs(title=title or 'enrichment map')
            + pn.theme_void()
            + pn.theme(figure_size=(9, 7), plot_background=pn.element_rect(fill='white', color='white')))


def plot_gene_set_heatmap(gsea, gene_sets, genes, fdr=0.05, min_abs_nes=None, direction=None, method='average', max_label=55,
                          cmap='Blues', library_colors=None, direction_colors=None, title=None):
    """
    clustered heatmap of the overlap between gene sets, in plotnine: the gene sets of `gsea` with fdr <= `fdr` and, if
    `min_abs_nes` is given, |NES| > min_abs_nes (default None: all of them), and, if `direction` is given (a value of the
    table's `direction` column, e.g. 'silencer-like' or 'enriched'), only the sets of that direction (clustered on their own; several
    libraries allowed; each set is looked up in its own library), colored by the Jaccard index of their genes restricted
    to `genes` (the scored genes) and hierarchically clustered (distance = 1 - Jaccard, linkage `method`). left to right:
    the cluster tree, two annotation columns (library, direction: enhancer-like / silencer-like), the square matrix and the
    set names, so a block of similar sets that several libraries agree on shows up as a block with mixed library colors.
    a library has the same color in every call: by default its position in `gene_sets` (not in the filtered table) picks it
    from LIBRARY_PALETTE; `library_colors` ({library: color}) overrides it. `direction_colors` ({direction: color}) colors
    the direction column (default: enhancer-like red, silencer-like blue, enriched orange, depleted purple).
    returns the ggplot (.show(), .save(path, dpi=...)); it is one panel with a 1:1 aspect, laid out in inches.
    """
    rows = gsea.filter(pl.col('fdr') <= fdr)
    if direction is not None:
        rows = rows.filter(pl.col('direction') == direction)
    if min_abs_nes is not None:
        rows = rows.filter(pl.col('nes').abs() > min_abs_nes)
    rows = rows.sort('fdr', pl.col('nes').abs(), descending=[False, True])
    if rows.height < 2:
        raise ValueError(f'fewer than two {direction or ""} gene sets with fdr <= {fdr}' + ('' if min_abs_nes is None else f' and |NES| > {min_abs_nes}')
                         + ': relax the cutoffs, or look at the table')
    universe = set(genes)
    members = [set(gene_sets[r['library']][r['term']]) & universe for r in rows.iter_rows(named=True)]
    n = rows.height
    jaccard = np.eye(n)
    for a in range(n):
        for b in range(a + 1, n):
            union = len(members[a] | members[b])
            jaccard[a, b] = jaccard[b, a] = len(members[a] & members[b]) / union if union else 0.0
    labels = [term_label(t, max_label) for t in rows['term']]
    labels = [f'{label} ({library})' if labels.count(label) > 1 else label
              for label, library in zip(labels, rows['library'])]
    link = linkage(squareform(1 - jaccard, checks=False), method=method)
    tree = dendrogram(link, no_plot=True)
    order = tree['leaves']
    # everything is drawn in one panel with a 1:1 aspect, so the matrix is square: the matrix occupies x, y in (0, 10n), leaf
    # k (top to bottom) at y = 10 * (n - k) - 5. u = data units per inch, the left / right parts are laid out in inches
    side = float(np.clip(0.15 * n, 4, 10))  # inches: the square matrix
    u = 10 * n / side
    tree_in, strip_in, label_in, gap_in = 1.2, 0.3, 2.9, 0.06
    y_of = {leaf: 10 * (n - k) - 5 for k, leaf in enumerate(order)}
    root = max(d[1] for d in tree['dcoord']) or 1.0
    x_tree = lambda d: -(2 * strip_in + 2 * gap_in) * u - tree_in * u * d / root  # root at the far left, leaves at the strips
    segments = pl.DataFrame([{'x': x_tree(d[a]), 'xend': x_tree(d[a + 1]), 'y': 10 * n - i[a], 'yend': 10 * n - i[a + 1]}
                             for i, d in zip(tree['icoord'], tree['dcoord']) for a in range(3)])

    present = set(rows['library'])
    library_colors = {**dict(zip(gene_sets, LIBRARY_PALETTE * (len(gene_sets) // len(LIBRARY_PALETTE) + 1))), **(library_colors or {})}
    libraries = [library for library in library_colors if library in present]  # legend order = order of gene_sets
    direction_colors = {**DIRECTION_COLORS, **(direction_colors or {})}
    directions = [d for d in direction_colors if d in set(rows['direction'])]
    colors = {**{library: library_colors[library] for library in libraries},
              **{d: direction_colors[d] for d in directions}}
    levels = list(colors)
    x_of = {leaf: 10 * k + 5 for k, leaf in enumerate(order)}  # column of a set: same order as the rows
    cells = pl.DataFrame({'x': [x_of[c] for _ in range(n) for c in range(n)],
                          'y': [y_of[r] for r in range(n) for _ in range(n)], 'jaccard': jaccard.ravel()})
    text = pl.DataFrame({'x': [10 * n + 0.08 * u] * n, 'y': [y_of[i] for i in range(n)], 'label': labels})
    # an invisible point per annotation value gives the legend of the annotation columns (a plot has one fill scale, the matrix's)
    legend_points = pl.DataFrame({'x': [5.0] * len(levels), 'y': [5.0] * len(levels), 'value': levels}).with_columns(
        pl.col('value').cast(pl.Enum(levels)))
    plot = (pn.ggplot()
            + pn.geom_tile(cells.to_pandas(), pn.aes(x='x', y='y', fill='jaccard'), width=10, height=10)
            + pn.geom_segment(segments.to_pandas(), pn.aes(x='x', xend='xend', y='y', yend='yend'), color='#555555', size=0.4)
            + pn.geom_text(text.to_pandas(), pn.aes(x='x', y='y', label='label'), ha='left', size=7)
            + pn.geom_point(legend_points.to_pandas(), pn.aes(x='x', y='y', color='value'), alpha=0, shape='s'))
    # annotation columns, one constant-fill layer per value: library next to the tree, direction next to the matrix
    for column, key, centre in (('library', 'library', -(strip_in * 1.5 + gap_in) * u), ('direction', 'direction', -(strip_in * 0.5 + gap_in) * u)):
        for value in dict.fromkeys(rows[key]):
            sel = pl.DataFrame({'x': [centre] * n, 'y': [y_of[i] for i in range(n)]}).filter(
                pl.Series([v == value for v in rows[key]]))
            plot += pn.geom_tile(sel.to_pandas(), pn.aes(x='x', y='y'), fill=colors[value], width=strip_in * u * 0.92,
                                 height=10, color='white', size=0.1)
    x_left = -(2 * strip_in + 2 * gap_in + tree_in) * u
    return (plot
            + pn.scale_fill_cmap(cmap_name=cmap, limits=(0, 1), name='shared genes\n(Jaccard)')
            + pn.scale_color_manual(values=colors, breaks=levels, name='library / direction')
            + pn.guides(color=pn.guide_legend(override_aes={'alpha': 1, 'size': 4}, order=1), fill=pn.guide_colorbar(order=2))
            + pn.scale_x_continuous(limits=(x_left, 10 * n + label_in * u), expand=(0, 0))
            + pn.scale_y_continuous(limits=(0, 10 * n), expand=(0, 0))
            + pn.coord_fixed(ratio=1)
            + pn.labs(title=title or f'{direction or ""} gene sets with fdr <= {fdr}'.strip() + ('' if min_abs_nes is None else f' and |NES| > {min_abs_nes}') + ': gene overlap')
            + pn.theme_void()
            + pn.theme(figure_size=(tree_in + 2 * strip_in + side + label_in + 1.4, side + 0.8),
                       plot_title=pn.element_text(size=11), plot_background=pn.element_rect(fill='white', color='white')))


def plot_term_dots(ora, top=10, fdr=0.05, max_label=55, title=None):
    """
    dot plot of the over-representation results (gene_set_ora, both directions concatenated): per direction the top gene
    sets (select_terms by fdr), x = odds ratio (log scale), dot size = genes of the set in the list, color = -log10 fdr.
    """
    keep = select_terms(ora, 'odds_ratio', top, fdr)
    keep = keep.with_columns(pl.Series('label', [term_label(t, max_label) for t in keep['term']]),
                             (-pl.col('fdr').log10()).alias('neg_log10_fdr')).sort('odds_ratio')
    labels = keep['label'].unique(maintain_order=True).to_list()
    keep = keep.with_columns(pl.col('label').cast(pl.Enum(labels)),
                             pl.col('direction').cast(pl.Enum(['enhancer-like', 'silencer-like'])))
    return (pn.ggplot(keep.to_pandas(), pn.aes(x='odds_ratio', y='label', size='overlap', color='neg_log10_fdr'))
            + pn.geom_point()
            + pn.scale_x_log10()
            + pn.scale_color_gradient(low='#fdd0a2', high='#a63603', name='-log10 FDR')
            + pn.scale_size_continuous(name='genes in list')
            + pn.facet_grid('direction ~ .', scales='free_y', space='free_y')
            + pn.labs(x='odds ratio (over-representation)', y='', title=title)
            + pn.theme_bw()
            + pn.theme(axis_text_y=pn.element_text(size=8), figure_size=(8, max(3.5, 0.3 * keep.height + 1.5))))


NES_SCATTER_COLORS = {'both': '#7b3294', 'contrast only': ENHANCER_COLOR, 'enrichment only': SILENCER_COLOR, 'neither': '#d0d0d0'}


def _repel(table, x_range, y_range, panel_width, panel_height, size=6, steps=800, seed=0):
    """
    label positions (x, y of the label centers) for the rows of `table` (columns x, y, name, panel; the labeled points),
    like ggrepel: labels start next to their point, then are pushed apart from each other and from the labeled points
    until they no longer overlap, and pulled back toward their point. works per panel, in data units scaled by the panel's
    size in inches (`x_range`, `y_range`: the extent of the axes in data units); the box of a label is estimated from its length and font size.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((table.height, 2))
    x_all, y_all = table['x'].to_numpy(), table['y'].to_numpy()
    xr, yr = x_range * 1.1, y_range * 1.1  # the panel's extent in data units (with the axis expansion)
    for panel in table['panel'].unique():
        rows = np.flatnonzero((table['panel'] == panel).to_numpy())
        px, py = x_all[rows] / xr, y_all[rows] / yr  # normalized so that 1 = the panel width / height
        w = np.array([len(n) for n in table['name'].to_numpy()[rows]]) * size * 0.62 / 72 / panel_width
        h = np.full(len(rows), size * 1.8 / 72 / panel_height)
        lx, ly = px.copy(), py + h + rng.normal(0, 0.003, len(rows))
        for _ in range(steps):
            dx, dy = np.zeros(len(rows)), np.zeros(len(rows))
            for i in range(len(rows)):
                for j in range(len(rows)):
                    if i != j:
                        ox = (w[i] + w[j]) / 2 - abs(lx[i] - lx[j])  # overlap of the label boxes
                        oy = (h[i] + h[j]) / 2 - abs(ly[i] - ly[j])
                        if ox > 0 and oy > 0:  # push apart along the axis with the smaller overlap
                            if oy < ox:
                                dy[i] += np.sign(ly[i] - ly[j] + 1e-9) * oy * 0.55
                            else:
                                dx[i] += np.sign(lx[i] - lx[j] + 1e-9) * ox * 0.55
                    ox = (w[i] + 0.012) / 2 - abs(lx[i] - px[j])  # and away from every labeled point, its own included
                    oy = (h[i] + 0.012) / 2 - abs(ly[i] - py[j])
                    if ox > 0 and oy > 0:
                        if oy < ox:
                            dy[i] += np.sign(ly[i] - py[j] + 1e-9) * oy
                        else:
                            dx[i] += np.sign(lx[i] - px[j] + 1e-9) * ox
            lx += dx + 0.0015 * (px - lx)
            ly += dy + 0.0015 * (py - ly)
        out[rows, 0], out[rows, 1] = lx * xr, ly * yr
    return out


def plot_nes_scatter(contrast, enrichment, fdr=0.25, min_abs_nes=2.0, quadrant=(-1, 1), label=None, max_label=40, libraries=None,
                     ncol=2, combined=False, contrast_name='active vs silent', enrichment_name='silent vs genome-wide', title=None):
    """
    the NES of every gene set in two GSEA runs, to tell the sets that both explain from the ones only one does: x = NES of
    the active-vs-silent contrast (`contrast`, the `gsea` table: > 0 enhancer-like, < 0 silencer-like), y = NES of the single
    group against the genome-wide background (`enrichment`, e.g. the silent group: > 0 more silent regions than expected).
    top left (x < 0, y > 0): silencer-like and silent-enriched = silenced; bottom right: active-dominated and silent-depleted;
    a set on the y axis with x ~ 0 has silent regions near it but no net silencer-like preference over active ones. one panel
    per library (the sets tested in both runs), or `combined`: one panel for all libraries, the library shown by the point
    shape. color = which runs call a set significant (fdr <= `fdr` in each): both, only the contrast, only the enrichment,
    neither. the sets in `quadrant` ((sign of x, sign of y); default (-1, 1), the top left) with |NES| >= `min_abs_nes` on
    both axes (dashed lines) are named, the names pushed apart like ggrepel (the `label` farthest ones at most, None: all, 0: none).
    `label=0` names nothing. the number of sets in each quadrant: `nes_quadrant_counts`.
    returns a ggplot.
    """
    both = (contrast.select('library', 'term', pl.col('nes').alias('x'), pl.col('fdr').alias('fdr_x'))
            .join(enrichment.select('library', 'term', pl.col('nes').alias('y'), pl.col('fdr').alias('fdr_y')),
                  on=['library', 'term']).filter(pl.col('x').is_finite(), pl.col('y').is_finite()))
    if libraries is not None:
        both = both.filter(pl.col('library').is_in(libraries))
    if both.is_empty():
        raise ValueError('no gene set was tested in both runs')
    both = both.with_columns(
        sig_x=pl.col('fdr_x') <= fdr, sig_y=pl.col('fdr_y') <= fdr,
        distance=(pl.col('x') ** 2 + pl.col('y') ** 2).sqrt(),
        strong=(pl.col('x').abs() >= min_abs_nes) & (pl.col('y').abs() >= min_abs_nes)).with_columns(
        call=pl.when(pl.col('sig_x') & pl.col('sig_y')).then(pl.lit('both'))
        .when(pl.col('sig_x')).then(pl.lit('contrast only')).when(pl.col('sig_y')).then(pl.lit('enrichment only'))
        .otherwise(pl.lit('neither')))
    order = [library for library in (libraries or both['library'].unique(maintain_order=True))]
    counts = both.group_by('library').agg((pl.col('call') == 'both').sum().alias('n')).to_pandas().set_index('library')['n']
    panels = [f'{library} ({counts[library]} in both)' for library in order if library in counts.index]
    if combined:
        both = both.with_columns(panel=pl.lit('all libraries'))
        panels = ['all libraries']
    else:
        both = both.with_columns(panel=pl.col('library').map_elements(lambda l: f'{l} ({counts[l]} in both)', return_dtype=pl.String))

    named = both.filter(pl.col('strong'), pl.col('x').sign() == quadrant[0], pl.col('y').sign() == quadrant[1]).sort('distance', descending=True)
    if label is not None:
        named = named.group_by('panel', maintain_order=True).head(label) if label else named.head(0)
    named = named.with_columns(name=pl.Series([term_label(t, max_label) for t in named['term']], dtype=pl.String))
    panel_width = 7.0 if combined else 4.4
    panel_height = 6.0 if combined else 3.5
    if not named.is_empty():
        spots = _repel(named, float(both['x'].max() - both['x'].min()), float(both['y'].max() - both['y'].min()),
                       panel_width, panel_height)
        named = named.with_columns(lx=pl.Series(spots[:, 0]), ly=pl.Series(spots[:, 1]))

    def categorical(pdf):
        pdf['panel'] = pd.Categorical(pdf['panel'], categories=panels, ordered=True)
        if 'call' in pdf:
            pdf['call'] = pd.Categorical(pdf['call'], categories=list(NES_SCATTER_COLORS), ordered=True)
        return pdf

    points, names = categorical(both.to_pandas()), categorical(named.to_pandas())
    aes = pn.aes('x', 'y', color='call', shape='library') if combined else pn.aes('x', 'y', color='call')
    plot = (pn.ggplot(points, aes)
            + pn.geom_hline(yintercept=0, color='#888888', size=0.3) + pn.geom_vline(xintercept=0, color='#888888', size=0.3)
            + pn.geom_hline(yintercept=[-min_abs_nes, min_abs_nes], color='#888888', size=0.3, linetype='dashed')
            + pn.geom_vline(xintercept=[-min_abs_nes, min_abs_nes], color='#888888', size=0.3, linetype='dashed')
            + pn.geom_point(data=points[points['call'] == 'neither'], size=1.5, alpha=0.5)
            + pn.geom_point(data=points[points['call'] != 'neither'], size=2.6 if combined else 2, alpha=0.85))
    if not named.is_empty():
        plot += pn.geom_segment(pn.aes(x='x', y='y', xend='lx', yend='ly'), data=names, color='#555555', size=0.25, inherit_aes=False)
        plot += pn.geom_text(pn.aes('lx', 'ly', label='name'), data=names, size=6, color='#222222', inherit_aes=False, show_legend=False)
    plot += pn.scale_color_manual(values=NES_SCATTER_COLORS, name=f'fdr <= {fdr} in')
    if combined:
        plot += pn.scale_shape_manual(values=dict(zip(order, ['o', '^', 's', 'D', 'v', 'P', 'X', '*'])), name='library')
    else:
        plot += pn.facet_wrap('panel', ncol=ncol)
    plot += pn.labs(x=f'NES, {contrast_name}  (< 0 silencer-like, > 0 enhancer-like)',
                    y=f'NES, {enrichment_name}  (> 0 more regions than expected)', title=title,
                    caption=f'dashed lines: |NES| = {min_abs_nes}')
    plot += pn.theme_bw()
    plot += pn.theme(figure_size=(9, 7) if combined else (5.2 * ncol, 4.4 * -(-len(panels) // ncol)),
                     panel_grid_minor=pn.element_blank(), strip_background=pn.element_blank(),
                     strip_text=pn.element_text(size=8, ha='left'), legend_position='right' if combined else 'bottom')
    return plot
