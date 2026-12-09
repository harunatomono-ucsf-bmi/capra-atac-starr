"""plots of the density-vs-distance profile around anchors (density.density_profile) and of the per-anchor log2ratio."""
import plotnine as pn
import polars as pl

from ..groups import group_label, parse_group, pretty_category
from ..style import ENHANCER_COLOR, LINETYPES, SILENCER_COLOR, group_color

NEUTRAL_COLOR = '#aaaaaa'
SIGN_COLORS = {'enhancer-like': ENHANCER_COLOR, 'neutral': NEUTRAL_COLOR, 'silencer-like': SILENCER_COLOR}


def _signed(table, col):
    """the finite values of `col`, renamed `value`, with a `sign` column: enhancer-like (> 0), silencer-like (< 0) or neutral (0)."""
    return (table.filter(pl.col(col).is_finite()).rename({col: 'value'})  # plotnine can't map a name like log2ratio:a/b
            .with_columns(pl.when(pl.col('value') > 0).then(pl.lit('enhancer-like'))
                          .when(pl.col('value') < 0).then(pl.lit('silencer-like')).otherwise(pl.lit('neutral'))
                          .cast(pl.Enum(list(SIGN_COLORS))).alias('sign')))


def plot_enrichment_distribution(table, groups, layout='overlay', binwidth=0.1, show_zero=False, title=None):
    """
    distribution over anchors of the log2 enrichment of each group in `groups` (the `log2enr:<group>` columns of
    density_table, e.g. ['HH_active_all', 'HH_silent_all']), active red and silent blue (the colors of the ratio plots;
    the project palette gives active and silent of a set the same color). layout='overlay' draws the histograms on top
    of each other in one panel, layout='facet' one row per group (own y axis). the dotted line at 0 is the genome-wide
    rate and each group's median is a dashed line. anchors with a non-finite value in a column are left out of that
    group; anchors with exactly 0 (nothing mappable around the TSS, so nothing to measure) form a spike that hides the
    rest, so they are not drawn unless show_zero=True (their number is in the subtitle; medians are of the drawn values).
    """
    if layout not in ('overlay', 'facet'):
        raise ValueError("layout must be 'overlay' or 'facet'")
    label = {g: f'{group_label(g)} {parse_group(g)[1]}' for g in groups}
    color = {label[g]: ENHANCER_COLOR if parse_group(g)[1] == 'active' else SILENCER_COLOR for g in groups}
    data = (pl.concat([table.select(pl.lit(label[g]).alias('group'), pl.col(f'log2enr:{g}').alias('value'))
                       .filter(pl.col('value').is_finite()) for g in groups])
            .with_columns(pl.col('group').cast(pl.Enum(list(color)))))
    zeros = {g: n for g, n in data.filter(pl.col('value') == 0).group_by('group').len().iter_rows()}
    if not show_zero:
        data = data.filter(pl.col('value') != 0)
    medians = data.group_by('group').agg(pl.col('value').median().alias('median')).sort('group')
    plot = (pn.ggplot(data.to_pandas(), pn.aes(x='value', fill='group'))
            + pn.geom_histogram(binwidth=binwidth, boundary=0, position='identity', alpha=0.55 if layout == 'overlay' else 0.9,
                                color='white', size=0.1)
            + pn.geom_vline(xintercept=0, color='#333333', size=0.4, linetype='dotted')
            + pn.geom_vline(medians.to_pandas(), pn.aes(xintercept='median', color='group'), size=0.6, linetype='dashed',
                            show_legend=False)
            + pn.scale_fill_manual(values=color, name='')
            + pn.scale_color_manual(values=color)
            + pn.scale_y_continuous(expand=(0, 0, 0.05, 0))
            + pn.labs(x='log2 enrichment around the TSS (0 = genome-wide rate)', y='anchors (TSSs)',
                      title=title or 'enrichment per TSS, median: ' + ', '.join(f'{g} {m:.2f}' for g, m in medians.iter_rows()),
                      subtitle=', '.join(f'{g}: {zeros.get(g, 0)} exactly 0' for g in color)
                               + ('' if show_zero else ' (not drawn)'))
            + pn.theme_classic())
    if layout == 'facet':
        return (plot + pn.facet_grid('group ~ .', scales='free_y') + pn.guides(fill=False)
                + pn.theme(figure_size=(8, 2.2 * len(groups) + 0.8), strip_background=pn.element_blank(),
                           strip_text=pn.element_text(size=9, weight='bold')))
    return plot + pn.theme(figure_size=(8, 3.5))


def plot_ratio_distribution(table, col, binwidth=0.1, show_neutral=False, title=None, xaxis_title=None):
    """
    histogram of the per-anchor log2ratio `col` (density_table: log2(active / silent), > 0 enhancer-like red, < 0
    silencer-like blue; anchors with a non-finite value are left out). the scores are discrete (counts of 10 bp bins), so
    many anchors have exactly 0 (nothing to tell the groups apart): that single spike would dwarf the two sides, so it is
    not drawn (show_neutral=False) and its count goes in the subtitle; show_neutral=True draws it in grey. the dashed line
    is the median of all anchors.
    """
    data = _signed(table, col)
    median, n_neutral = float(data['value'].median()), data.filter(pl.col('sign') == 'neutral').height
    colors = {k: v for k, v in SIGN_COLORS.items() if show_neutral or k != 'neutral'}
    drawn = data.filter(pl.col('sign').cast(pl.String).is_in(list(colors))).with_columns(pl.col('sign').cast(pl.String).cast(pl.Enum(list(colors))))
    counts = {s: data.filter(pl.col('sign') == s).height for s in ('enhancer-like', 'silencer-like')}
    return (pn.ggplot(drawn.to_pandas(), pn.aes(x='value', fill='sign'))
            + pn.geom_histogram(binwidth=binwidth, boundary=0, color='white', size=0.1)
            + pn.geom_vline(xintercept=0, color='#333333', size=0.4)
            + pn.geom_vline(xintercept=median, color='#333333', size=0.5, linetype='dashed')
            + pn.scale_fill_manual(values=colors, name='')
            + pn.scale_y_continuous(expand=(0, 0, 0.05, 0))
            + pn.labs(x=xaxis_title or col, y='anchors (TSSs)', title=title or f'{col}: n = {data.height}, median = {median:.2f}',
                      subtitle=f"{counts['enhancer-like']} enhancer-like, {counts['silencer-like']} silencer-like, "
                               f"{n_neutral} exactly 0" + ('' if show_neutral else ' (not drawn)'))
            + pn.theme_classic() + pn.theme(figure_size=(8, 3.5)))


def plot_ratio_genome(table, col, chrom_sizes, chroms=None, window=2_000_000, title=None):
    """
    the per-anchor log2ratio `col` along the genome, one panel per chromosome whose width is proportional to the chromosome
    size (`chrom_sizes`, {chrom: bp}; the panels span the whole chromosome, not just the anchors). each point is an anchor
    at its position `pos` (red enhancer-like, blue silencer-like, grey 0), the black line is the median in `window` bp
    windows and the dotted line is 0. `chroms` selects and orders the chromosomes (default: those of `chrom_sizes`).
    """
    chroms = [c for c in (chroms or chrom_sizes) if c in set(table['chrom'])]
    data = _signed(table.filter(pl.col('chrom').is_in(chroms)), col).with_columns(
        pl.col('chrom').cast(pl.Enum(chroms)), (pl.col('pos') / 1e6).alias('mb'))
    trend = (data.with_columns(((pl.col('pos') // window) * window + window / 2).alias('mid'))
             .group_by('chrom', 'mid').agg(pl.col('value').median().alias('median'), pl.len().alias('n'))
             .filter(pl.col('n') >= 3).with_columns((pl.col('mid') / 1e6).alias('mb')).sort('chrom', 'mb'))
    span = pl.DataFrame({'chrom': [c for c in chroms for _ in (0, 1)],
                         'mb': [v for c in chroms for v in (0.0, chrom_sizes[c] / 1e6)]}).with_columns(
        pl.col('chrom').cast(pl.Enum(chroms)))
    return (pn.ggplot(data.to_pandas(), pn.aes(x='mb', y='value'))
            + pn.geom_blank(span.to_pandas(), pn.aes(x='mb'), inherit_aes=False)
            + pn.geom_hline(yintercept=0, color='#333333', size=0.3, linetype='dotted')
            + pn.geom_point(pn.aes(color='sign'), size=0.8, alpha=0.4, stroke=0)
            + pn.geom_line(trend.to_pandas(), pn.aes(x='mb', y='median'), color='black', size=0.5)
            + pn.facet_grid('. ~ chrom', scales='free_x', space='free_x')
            + pn.scale_color_manual(values=SIGN_COLORS, name='')
            + pn.scale_x_continuous(expand=(0, 0), breaks=[])
            + pn.guides(color=pn.guide_legend(override_aes={'size': 3, 'alpha': 1}))
            + pn.labs(x='chromosome (panel width proportional to its size)', y=col,
                      title=title or f'{col} along the genome (line: median per {window // 1_000_000} Mb)')
            + pn.theme_classic()
            + pn.theme(figure_size=(14, 3.5), panel_spacing_x=0.02, strip_background=pn.element_blank(),
                       strip_text=pn.element_text(size=7, angle=90), axis_line_x=pn.element_blank()))


def plot_density_profile(profile, colors=None, title=None, line_size=0.8, ci=True, show_legend=True):
    """
    ring enrichment vs distance from density_profile(), styled like plot_ecdf: color = region set ('HH shared
    conserved', 'HH all', ...), linetype = activity (solid active, dashed silent), two legends. every other ring is
    shaded grey and labelled with its distance range, and each point sits at the middle (on the log axis) of its ring.
    colors maps group -> color (default: group_color, the same colors as the other plots). the dotted line at 1 is the
    genome-wide mappable-space null. ci=True draws the 95% block-bootstrap CI (ci_low / ci_high from density_profile)
    as a vertical bar with whiskers at each ring, in the line's color and linetype, when the profile has it.
    """
    # the first ring starts at 0, which a log axis can't show: draw it as wide as the ring after it, on the log scale
    data = profile.filter(pl.col('ring_mappable') > 0).with_columns(
        pl.when(pl.col('inner_bp') == 0).then(pl.col('distance_bp') / 3).otherwise(pl.col('inner_bp')).alias('left'))
    data = data.with_columns((pl.col('left') * pl.col('distance_bp')).sqrt().alias('x'))
    groups = data['group'].unique(maintain_order=True).to_list()
    colors = colors or {g: group_color(g) for g in groups}
    parsed = {g: parse_group(g) for g in groups}
    label_of = {g: f'{sp} {pretty_category(cat)}' for g, (sp, _, cat) in parsed.items()}  # same names as plot_ecdf
    sets = list(dict.fromkeys(label_of.values()))
    set_colors = {label_of[g]: colors[g] for g in groups}
    activities = [a for a in LINETYPES if a in {p[1] for p in parsed.values()}]
    data = data.with_columns(pl.col('group').replace_strict(label_of).cast(pl.Enum(sets)).alias('region_set'),
                             pl.col('group').replace_strict({g: p[1] for g, p in parsed.items()})
                             .cast(pl.Enum(activities)).alias('activity'))

    def span(a, b):  # '100–300 bp', '1–3 kb', '300 bp–1 kb'
        kb = lambda v: f'{v / 1000:g}'
        if b < 1000:
            return f'{a}–{b} bp'
        return f'{kb(a)}–{kb(b)} kb' if a == 0 or a >= 1000 else f'{a} bp–{kb(b)} kb'

    rings = data.select('inner_bp', 'distance_bp', 'left', 'x').unique().sort('distance_bp').with_row_index('i')
    rings = rings.with_columns(pl.struct('inner_bp', 'distance_bp').map_elements(
        lambda r: span(r['inner_bp'], r['distance_bp']), return_dtype=pl.String).alias('label')).to_pandas()
    ci_cap_width = 0.06  # whisker width, in log10 units of the distance axis
    top = data['ci_high'].max() if ci and 'ci_high' in data.columns else data['enrichment'].max()
    rings['y'] = float(top) * 1.04  # labels sit just above the highest point (or error bar)
    return (pn.ggplot(data.to_pandas(), pn.aes(x='x', y='enrichment', color='region_set', linetype='activity',
                                               group='group'))
            + pn.geom_rect(rings[rings['i'] % 2 == 0], pn.aes(xmin='left', xmax='distance_bp'), ymin=-float('inf'),
                           ymax=float('inf'), inherit_aes=False, fill='#000000', alpha=0.06)
            + pn.geom_text(rings, pn.aes(x='x', y='y', label='label'), size=7, color='#555555', va='bottom',
                           inherit_aes=False)
            + pn.geom_hline(yintercept=1, color='#888888', linetype='dotted')
            + (pn.geom_errorbar(pn.aes(ymin='ci_low', ymax='ci_high'), size=0.5, width=ci_cap_width)
               if ci and 'ci_low' in data.columns else pn.geom_blank())
            + pn.geom_line(size=line_size) + pn.geom_point(size=1.8)
            + pn.scale_color_manual(values=set_colors, breaks=sets, name='region set')
            + pn.scale_linetype_manual(values={a: LINETYPES[a] for a in activities}, breaks=activities, name='activity')
            + pn.guides(color=pn.guide_legend(order=1), linetype=pn.guide_legend(order=2))
            + pn.scale_x_log10(limits=(rings['left'].min(), rings['distance_bp'].max()), expand=(0, 0))
            + pn.scale_y_continuous(expand=(0.02, 0, 0.1, 0))
            + pn.labs(x='distance from anchor (bp)', y='fold enrichment over genome-wide rate',
                      title=title)
            + pn.theme_classic()
            + (pn.theme(legend_key_width=30, figure_size=(7, 4.2))
               if show_legend else pn.theme(legend_position='none', figure_size=(5, 4))))
