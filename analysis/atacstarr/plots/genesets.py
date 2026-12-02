"""plots of the gene-set results (genesets.py): GSEA table, term bars, enrichment map and over-representation dots."""
import networkx as nx
import numpy as np
import plotnine as pn
import polars as pl

from ..genesets import select_terms, term_label
from ..style import ENHANCER_COLOR, SILENCER_COLOR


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


def plot_gsea_table(gsea, ranked, gene_sets, top=10, bottom=10, fdr=0.25, max_label=48, title=None):
    """
    the layout of fgsea's plotGseaTable, in plotnine: one row per gene set, enhancer-like first (the label ends in the
    number of its genes in the ranking): the `top` enhancer-like (NES > 0) and the `bottom` silencer-like (NES < 0)
    sets with fdr <= `fdr`, each ranked by fdr, then |NES|; set either to 0 to leave that direction out. NES and FDR, and a barcode of where
    its genes fall along the ranking (x = gene rank, 1 = most enhancer-like). each gene is a tick from the row's center
    line whose height is its score: up and red for an enhancer-like gene (score > 0), down and blue for a silencer-like
    one; the tallest tick is the largest |score| in the ranking.
    """
    passing = gsea.filter(pl.col('fdr') <= fdr).sort('fdr', pl.col('nes').abs(), descending=[False, True])
    rows = pl.concat([passing.filter(pl.col('direction') == direction).head(count)
                      for direction, count in (('enhancer-like', top), ('silencer-like', bottom))]).sort('nes', descending=True)
    if rows.is_empty():
        raise ValueError(f'no gene set with fdr <= {fdr} in the {top} top / {bottom} bottom: raise `fdr`, or look at the table')
    n_genes, n = ranked.height, rows.height
    position = {g: i + 1 for i, g in enumerate(ranked['gene'])}
    score = ranked['score'].to_numpy()
    reach = 0.42 / np.abs(score).max()  # row units per unit of score, so the tallest tick stays inside its row
    panels = ['gene ranking (left: most enhancer-like, right: most silencer-like)', 'NES', 'FDR']
    side = 0.08 * n_genes  # x range of the NES / FDR columns, which sets their width next to the ranking
    ticks, stats, labels = [], [], {}
    for k, r in enumerate(rows.iter_rows(named=True)):
        y = n - k  # the first row at the top
        hits = sorted(position[g] for g in gene_sets[r['library']][r['term']] if g in position)
        label = f"{term_label(r['term'], max_label)} ({len(hits)})"
        labels[y] = label if label not in labels.values() else f"{label} [{r['library']}]"
        ticks += [{'y': y, 'rank': h, 'yend': y + reach * score[h - 1], 'gene': 'enhancer-like' if score[h - 1] > 0
                   else 'silencer-like', 'panel': panels[0]} for h in hits]
        stats += [{'y': y, 'x': side / 2, 'label': f"{r['nes']:.2f}", 'direction': r['direction'], 'panel': panels[1]},
                  {'y': y, 'x': side / 2, 'label': '<1e-3' if r['fdr'] == 0 else f"{r['fdr']:.1e}",
                   'direction': r['direction'], 'panel': panels[2]}]
    # blank layers fix the x / y range of every panel (the text columns only need a range)
    blank = pl.DataFrame([{'x': x, 'y': y, 'panel': p} for p, width in zip(panels, [float(n_genes), side, side])
                          for x in (0.0, width) for y in (0.5, n + 0.5)])
    centers = pl.DataFrame({'y': list(labels), 'panel': panels[0]})  # the line each row's ticks grow from
    bands = pl.DataFrame({'y': [y for y in range(1, n + 1) if (n - y) % 2 == 0]})
    cat = lambda df: df.with_columns(pl.col('panel').cast(pl.Enum(panels))).to_pandas()
    colors = {'enhancer-like': ENHANCER_COLOR, 'silencer-like': SILENCER_COLOR}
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


def plot_enrichment_map(gsea, gene_sets, genes, top=20, fdr=0.25, min_jaccard=0.25, max_label=34, seed=0, title=None):
    """
    enrichment map, in plotnine: the top gene sets of each direction (select_terms) as nodes, joined when their genes
    overlap (Jaccard index of the sets restricted to `genes`, the scored genes, >= min_jaccard; darker edge = more
    overlap), filled from blue (silencer-like) to red (enhancer-like) by NES, sized by the number of genes. sets that share
    genes sit together, and each cluster is labelled once (its most significant set, '(+k)' = k more sets in it).
    """
    rows = select_terms(gsea, 'nes', top, fdr)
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
                          'nes': rows['nes'], 'genes': [len(m) for m in members]})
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
                       'label': term_label(rows['term'][best], max_label) + (f' (+{len(cluster) - 1})' if len(cluster) > 1 else '')})
    labels = pl.DataFrame(labels).sort('fdr')
    span = nodes['y'].max() - nodes['y'].min()
    bound = float(np.abs(rows['nes']).max())
    return (pn.ggplot()
            + pn.geom_segment(edges.to_pandas(), pn.aes(x='x', y='y', xend='xend', yend='yend', alpha='jaccard'),
                              color='#777777', size=0.6)
            + pn.geom_point(nodes.to_pandas(), pn.aes(x='x', y='y', size='genes', fill='nes'), shape='o', color='#444444',
                            stroke=0.4)
            + pn.geom_text(labels.to_pandas(), pn.aes(x='x', y='y', label='label'), size=7, va='bottom',
                           nudge_y=0.03 * span, check_overlap=True)
            + pn.scale_fill_gradient2(low=SILENCER_COLOR, mid='#ffffff', high=ENHANCER_COLOR, midpoint=0,
                                      limits=(-bound, bound), name='NES')
            + pn.scale_size_continuous(range=(3, 11), name='genes in set')
            + pn.scale_alpha_continuous(range=(0.3, 0.9), name='shared genes (Jaccard)')
            + pn.scale_x_continuous(expand=(0.12, 0))
            + pn.scale_y_continuous(expand=(0.12, 0))
            + pn.labs(title=title or 'enrichment map')
            + pn.theme_void()
            + pn.theme(figure_size=(9, 7), plot_background=pn.element_rect(fill='white', color='white')))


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
