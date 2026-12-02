"""plots of the per-chromosome / per-arm enrichment and active-vs-silent contrast (chromosomes.py)."""
import plotnine as pn
import polars as pl

from ..groups import group_label, parse_group
from ..style import LINETYPES, group_color


def plot_chromosome_enrichment(enrichment, x_label='chromosome', title=None, dodge=0.8):
    """
    log2 enrichment per chromosome (or arm) from chromosome_enrichment()[0], in chromosome order: color = region set
    (the same colors as the other plots), point shape = activity. the 95% block-bootstrap CI is drawn in grey unless it
    lies entirely above or entirely below 0, in which case it takes the region set's color. 0 (dotted) is the genome-wide
    rate of each group; units with a non-finite value (no covered bin) are not drawn.
    """
    data = enrichment.filter(pl.col('log2_enrichment').is_finite())
    groups = data['group'].unique(maintain_order=True).to_list()
    parsed = {g: parse_group(g) for g in groups}
    label_of = {g: group_label(g) for g in groups}
    sets = list(dict.fromkeys(label_of.values()))
    activities = [a for a in LINETYPES if a in {p[1] for p in parsed.values()}]
    units = data.sort('order')['unit'].unique(maintain_order=True).to_list()
    # dodge by hand (units on a numeric axis) so the grey and the colored CI layers can hold different rows and still line up
    step = dodge / len(groups)
    offset = {g: (k - (len(groups) - 1) / 2) * step for k, g in enumerate(groups)}
    data = data.with_columns(
        (pl.col('unit').replace_strict({u: k for k, u in enumerate(units)}) + pl.col('group').replace_strict(offset)).alias('x'),
        pl.col('group').replace_strict(label_of).cast(pl.Enum(sets)).alias('region_set'),
        pl.col('group').replace_strict({g: p[1] for g, p in parsed.items()}).cast(pl.Enum(activities)).alias('activity'),
        ((pl.col('ci_low') > 0) | (pl.col('ci_high') < 0)).fill_null(False).alias('clear_of_zero'))
    data = data.to_pandas()
    return (pn.ggplot(data, pn.aes(x='x', y='log2_enrichment'))
            + pn.geom_hline(yintercept=0, color='#888888', linetype='dotted')
            + pn.geom_linerange(data[~data['clear_of_zero']], pn.aes(ymin='ci_low', ymax='ci_high'), color='#bdbdbd', size=0.5)
            + pn.geom_linerange(data[data['clear_of_zero']], pn.aes(ymin='ci_low', ymax='ci_high', color='region_set'), size=0.7)
            + pn.geom_point(pn.aes(color='region_set', shape='activity'), size=1.8)
            + pn.scale_x_continuous(breaks=list(range(len(units))), labels=units, expand=(0.01, 0.5))
            + pn.scale_color_manual(values={label_of[g]: group_color(g) for g in groups}, breaks=sets, name='region set')
            + pn.scale_shape_manual(values={'active': 'o', 'silent': '^'}, breaks=activities, name='activity')
            + pn.guides(color=pn.guide_legend(order=1), shape=pn.guide_legend(order=2))
            + pn.labs(x=x_label, y='log2 enrichment over genome-wide rate', title=title)
            + pn.theme_classic()
            + pn.theme(axis_text_x=pn.element_text(rotation=90, ha='center', size=8),
                       figure_size=(max(8, 0.5 * len(units)), 4.2)))


def plot_chromosome_contrast(contrast, x_label='chromosome', title=None, dodge=0.8):
    """
    log2(active / silent) enrichment per chromosome (or arm) from chromosome_enrichment()[1], in chromosome order: one
    bar per region set (same colors as the other plots) with its 95% block-bootstrap CI; > 0 is more enhancer-like.
    """
    data = contrast.filter(pl.col('log2_ratio').is_finite())
    label_of = {g: group_label(g) for g in data['group_1'].unique(maintain_order=True)}
    sets = list(dict.fromkeys(label_of.values()))
    units = data.sort('order')['unit'].unique(maintain_order=True).to_list()
    data = data.with_columns(pl.col('unit').cast(pl.Enum(units)),
                             pl.col('group_1').replace_strict(label_of).cast(pl.Enum(sets)).alias('region_set'))
    position = pn.position_dodge(width=dodge)
    return (pn.ggplot(data.to_pandas(), pn.aes(x='unit', y='log2_ratio', fill='region_set', group='region_set'))
            + pn.geom_hline(yintercept=0, color='#888888')
            + pn.geom_col(position=position, width=dodge * 0.9)
            + pn.geom_errorbar(pn.aes(ymin='ci_low', ymax='ci_high'), position=position, width=0.25, size=0.4)
            + pn.scale_fill_manual(values={label_of[g]: group_color(g) for g in label_of}, breaks=sets, name='region set')
            + pn.labs(x=x_label, y='log2(active / silent) enrichment\n> 0 enhancer-like, < 0 silencer-like', title=title)
            + pn.theme_classic()
            + pn.theme(axis_text_x=pn.element_text(rotation=90, ha='center', size=8), legend_key_width=30,
                       figure_size=(max(8, 0.5 * len(units)), 4.2)))
