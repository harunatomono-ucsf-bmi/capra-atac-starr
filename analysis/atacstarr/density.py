"""
mappability-aware density of region groups around anchor points (TSSs, promoter cCREs): covered / mappable 10bp bins
in nested windows, the genome-wide null, the density-vs-distance profile with block-bootstrap CIs, the active vs
silent contrast and the per-anchor score table. the same quantity over whole chromosomes is in chromosomes.py.
"""
from dataclasses import dataclass

import numpy as np
import polars as pl

from .config import CHROMS
from .intervals import DENSITY_BIN, merge_intervals, paint_track
from .references import ccre_subset

# distances (bp) from an anchor: 'within d' windows are nested (<=100, <=300, ...), and the rings between neighbouring
# distances give the density-vs-distance profile
DENSITY_DISTANCES = [100, 250, 500, 1_000, 2_000, 4_000, 8_000, 16_000, 32_000]

# the window used for per-anchor scores and the igv ratio tracks (one of DENSITY_DISTANCES)
SCORE_DISTANCE = 500

# per-anchor shrinkage: this many mappable bins of data at the genome-wide rate are added to every anchor
PRIOR_BINS = 10


@dataclass
class DensityResult:
    """
    anchors -> one row per anchor (anchor_id, chrom, pos, name, block)
    windows -> per anchor x group x distance d: covered and mappable 10bp bins within d of the anchor (both sides)
    totals  -> whole-genome covered and mappable bins per group; covered / mappable is the null density
    """
    anchors: pl.DataFrame
    windows: pl.DataFrame
    totals: pl.DataFrame


def make_anchors(table, chroms=CHROMS):
    """
    unique anchor points. 1bp rows (TSS) anchor at their position, wider rows (e.g. promoter cCREs) at their midpoint.
    'gene_name' / 'accession' (if present) are kept as the anchor name. block = 1Mb bin, used to bootstrap.
    """
    cols = table.columns
    name = next((pl.col(c) for c in ('gene_name', 'accession') if c in cols), pl.lit(None, dtype=pl.String))
    return (table.filter(pl.col('chrom').is_in(chroms))
            .select('chrom', ((pl.col('start') + pl.col('end') - 1) // 2).alias('pos'), name.alias('name'))
            .group_by('chrom', 'pos').agg(pl.col('name').drop_nulls().unique().sort().str.join(','))
            .sort('chrom', 'pos').with_row_index('anchor_id')
            .with_columns(pl.concat_str('chrom', pl.lit(':'), pl.col('pos') // 1_000_000).alias('block')))


def group_intervals(store, groups):
    """{group: merged hg38 intervals}; each group is the union of the listed region set_ids."""
    out = {}
    for name, set_ids in groups.items():
        missing = set(set_ids) - set(store.catalog['set_id'])
        if missing:
            raise KeyError(f'unknown sets in group {name!r}: {sorted(missing)}')
        uids = store.membership.filter(pl.col('set_id').is_in(set_ids)).select('region_uid').unique()
        out[name] = merge_intervals(uids.join(store.regions, on='region_uid').select('chrom', 'start', 'end'))
    return out


def count_windows(anchors, group_iv, mappable, chrom_sizes, distances=DENSITY_DISTANCES, bin_size=DENSITY_BIN):
    """
    for every anchor and group (group_iv from group_intervals): the number of covered and of mappable 10bp bins within
    each distance of the anchor. covered is only counted on mappable bins, so unmappable gaps never read as 'no regions'.
    window counts are differences of a running total, so every distance costs the same. chrom_sizes sets the
    chromosomes looped over (and so the genome-wide null); restrict it to test on a few chromosomes.
    """
    names = list(group_iv)
    covered_total, mappable_total, parts = dict.fromkeys(names, 0), 0, []
    running = lambda track: np.concatenate([[0], np.cumsum(track, dtype=np.int64)])
    for chrom, size in chrom_sizes.items():
        n_bins = size // bin_size + 1
        mapp = paint_track(mappable, chrom, n_bins, bin_size)
        cover = {g: paint_track(iv, chrom, n_bins, bin_size) & mapp for g, iv in group_iv.items()}
        mappable_total += int(mapp.sum())
        for g in names:
            covered_total[g] += int(cover[g].sum())
        part = anchors.filter(pl.col('chrom') == chrom)
        if part.is_empty():
            continue
        run_m, run_c = running(mapp), {g: running(cover[g]) for g in names}
        pos = part['pos'].to_numpy() // bin_size
        for d in distances:
            lo, hi = np.maximum(pos - d // bin_size, 0), np.minimum(pos + d // bin_size + 1, n_bins)
            for g in names:
                parts.append(pl.DataFrame({'anchor_id': part['anchor_id'], 'group': g, 'distance_bp': d,
                                           'covered': run_c[g][hi] - run_c[g][lo], 'mappable': run_m[hi] - run_m[lo]}))
    totals = pl.DataFrame({'group': names, 'covered': [covered_total[g] for g in names],
                           'mappable': [mappable_total] * len(names)})
    return DensityResult(anchors, pl.concat(parts), totals)


def genome_rates(result):
    """null density per group: covered fraction of all mappable bins in the genome."""
    return dict(result.totals.select('group', (pl.col('covered') / pl.col('mappable')).alias('rate')).iter_rows())


def density_profile(result, n_boot=2000, seed=0):
    """
    density vs distance, pooled over all anchors (sum of covered / sum of mappable, so anchors with little mappable
    sequence count for little). one row per group and ring: ring = bins farther than inner_bp and within distance_bp.
    enrichment        ring density / the group's genome-wide rate (1 = no more dense than expected)
    enrichment_within the same for everything within distance_bp (the mean enrichment of that window)
    ci_low, ci_high   95% CI of enrichment: the anchors are resampled with replacement in 1Mb blocks (n_boot times, as in
                      contrast_groups; neighbouring TSSs share regions, so blocks, not anchors, are the independent
                      units) and the ring enrichment recomputed; the genome-wide rate is held fixed. n_boot=0 skips it.
    """
    rates = genome_rates(result)
    order = {g: i for i, g in enumerate(result.totals['group'])}
    prev = lambda c: pl.col(c).shift(1).fill_null(0).over('group')
    profile = (result.windows.group_by('group', 'distance_bp').agg(pl.col('covered').sum(), pl.col('mappable').sum())
            .with_columns(pl.col('group').replace_strict(order).alias('_order'))
            .sort('_order', 'distance_bp')
            .with_columns(prev('distance_bp').alias('inner_bp'),
                          (pl.col('covered') - prev('covered')).alias('ring_covered'),
                          (pl.col('mappable') - prev('mappable')).alias('ring_mappable'),
                          pl.col('group').replace_strict(rates, return_dtype=pl.Float64).alias('rate'))
            .with_columns(((pl.col('ring_covered') / pl.col('ring_mappable')) / pl.col('rate')).alias('enrichment'),
                          ((pl.col('covered') / pl.col('mappable')) / pl.col('rate')).alias('enrichment_within'),
                          ((pl.col('inner_bp') + pl.col('distance_bp')) / 2).alias('mid_bp'))
            .select('group', 'inner_bp', 'distance_bp', 'mid_bp', 'ring_covered', 'ring_mappable', 'enrichment',
                    'enrichment_within'))
    if not n_boot:
        return profile

    # per 1Mb block, group and distance: covered and mappable bins summed over the block's anchors; ring counts are
    # differences of neighbouring windows, so they add up over blocks too
    per = (result.windows.join(result.anchors.select('anchor_id', 'block'), on='anchor_id')
           .group_by('block', 'group', 'distance_bp').agg(pl.col('covered').sum(), pl.col('mappable').sum())
           .sort('block', 'group', 'distance_bp'))
    groups, distances = sorted(per['group'].unique()), sorted(per['distance_bp'].unique())
    shape = (per['block'].n_unique(), len(groups), len(distances))
    ring = lambda a: np.diff(a, prepend=0, axis=-1)
    ring_c = ring(per['covered'].to_numpy().reshape(shape))
    ring_m = ring(per['mappable'].to_numpy().reshape(shape)[:, 0, :])  # the mappable bins do not depend on the group
    # each resample is a vector of how many times every block is drawn
    draws = np.random.default_rng(seed).multinomial(shape[0], np.full(shape[0], 1 / shape[0]), size=n_boot)
    rate = np.array([rates[g] for g in groups])[None, :, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        boot = np.einsum('rb,bgd->rgd', draws, ring_c) / (draws @ ring_m)[:, None, :] / rate
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    ci = pl.DataFrame({'group': np.repeat(groups, len(distances)), 'distance_bp': np.tile(distances, len(groups)),
                       'ci_low': lo.ravel(), 'ci_high': hi.ravel()})
    return profile.join(ci, on=['group', 'distance_bp'], how='left')


def contrast_groups(result, group_1, group_2, n_boot=2000, seed=0):
    """
    is group_1 more concentrated near the anchors than group_2 (e.g. group_1 = active, group_2 = silent)? per distance:
    each group's pooled enrichment within that distance and log2(enrichment_1 / enrichment_2), which is > 0 when group_1
    is more concentrated. 95% CI and p from a bootstrap that resamples anchors in 1Mb blocks (neighbouring TSSs
    share regions, so they are not independent). the mappable bins are the same for both groups and cancel out.
    """
    rates = genome_rates(result)
    rng, rows = np.random.default_rng(seed), []
    per = (result.windows.filter(pl.col('group').is_in([group_1, group_2]))
           .join(result.anchors.select('anchor_id', 'block'), on='anchor_id')
           .group_by('distance_bp', 'block')
           .agg(pl.col('covered').filter(pl.col('group') == group_1).sum().alias('c1'),
                pl.col('covered').filter(pl.col('group') == group_2).sum().alias('c2'),
                pl.col('mappable').filter(pl.col('group') == group_1).sum().alias('m')))
    for (distance,), table in per.partition_by('distance_bp', as_dict=True, maintain_order=True).items():
        c1, c2, m = (table[c].to_numpy() for c in ('c1', 'c2', 'm'))
        pick = rng.integers(0, len(m), (n_boot, len(m)))

        def stats(c1, c2, m):
            e1, e2 = c1 / m / rates[group_1], c2 / m / rates[group_2]
            return e1, e2, np.log2(e1 / e2)

        e1, e2, lfc = stats(c1.sum(), c2.sum(), m.sum())
        with np.errstate(divide='ignore', invalid='ignore'):
            boot = stats(c1[pick].sum(1), c2[pick].sum(1), m[pick].sum(1))[2]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        # two-sided p: how often the resampled effect lands on the other side of zero (floored at 1 / n_boot)
        p = min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)) or 1 / n_boot)
        rows.append({'distance_bp': distance, f'enrichment_{group_1}': e1, f'enrichment_{group_2}': e2,
                     'log2_ratio': lfc, 'ci_low': lo, 'ci_high': hi, 'p_boot': p, 'n_blocks': len(m)})
    return pl.DataFrame(rows).sort('distance_bp')


def density_table(result, pairs=None, distance=SCORE_DISTANCE, prior=PRIOR_BINS):
    """
    one row per anchor (TSS or PLS), at one distance; sort and filter it like any dataframe:
    mappable_bins       mappable 10bp bins within `distance` (0 = nothing to measure there)
    covered:<group>     covered bins within `distance`: the evidence behind the score
    log2enr:<group>     log2 of (covered + prior x rate) / (mappable + prior) / rate, where rate is the group's
                        genome-wide density; the prior pulls anchors with few mappable bins towards 0 (= the null)
    log2ratio:<a>/<b>   for each (a, b) in pairs, log2enr a - log2enr b; matched_pairs(...) gives (active, silent),
                        so > 0 means more enhancer-like than silencer-like density around that anchor
    """
    rates = genome_rates(result)
    names = list(rates)
    win = result.windows.filter(pl.col('distance_bp') == distance)
    if win.is_empty():
        raise ValueError(f'distance={distance} was not computed; available: {sorted(result.windows["distance_bp"].unique())}')
    rate = pl.col('group').replace_strict(rates, return_dtype=pl.Float64)
    win = win.with_columns(((((pl.col('covered') + prior * rate) / (pl.col('mappable') + prior)) / rate).log(2))
                           .alias('log2enr'))

    def wide(value):
        return win.pivot(on='group', index='anchor_id', values=value).rename({g: f'{value}:{g}' for g in names})

    table = (result.anchors.select('anchor_id', 'chrom', 'pos', 'name')
             .join(win.filter(pl.col('group') == names[0]).select('anchor_id', pl.col('mappable').alias('mappable_bins')),
                   on='anchor_id')
             .join(wide('log2enr'), on='anchor_id').join(wide('covered'), on='anchor_id'))
    for a, b in (pairs or []):
        table = table.with_columns((pl.col(f'log2enr:{a}') - pl.col(f'log2enr:{b}')).alias(f'log2ratio:{a}/{b}'))
    return table.sort('chrom', 'pos')


def promoter_anchors(ccres):
    """one anchor per promoter-like cCRE (PLS), at its midpoint, named by accession; pass to count_windows."""
    return make_anchors(ccre_subset(ccres, 'promoter'))
