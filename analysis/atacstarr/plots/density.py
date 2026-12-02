"""plots of the density-vs-distance profile around anchors (density.density_profile)."""
import plotnine as pn
import polars as pl

from ..groups import parse_group, pretty_category
from ..style import LINETYPES, group_color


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
