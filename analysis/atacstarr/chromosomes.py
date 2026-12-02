r"""
density per chromosome and chromosome arm

The same quantity as the TSS windows, counted over a whole chromosome (or one arm) instead of a window around an anchor. For a group $g$ and a unit $u$ (a chromosome, or the p / q arm of one), with 10 bp bins as before:

$$\text{enrichment}^g_u=\frac{C^g_u/E_u}{r^g},\qquad r^g=\frac{\sum_{\text{genome}}C^g}{\sum_{\text{genome}}E}$$

$C^g_u$ is the number of bins covered by $g$ in $u$ (only on mappable bins) and $E_u$ the number of **mappable** bins in $u$. Dividing by $E_u$ is what normalizes for chromosome size and for mappability (a chromosome with a lot of unmappable sequence is not 'depleted'); dividing by the genome-wide rate $r^g$ makes 1 mean 'as dense as the genome overall', and every group is compared with its own rate, so groups of different sizes are comparable. The plots show $\log_2$ of this, so 0 is the null and +1 is twice as dense.

Arms are split at the cytoband 'acen' span (the centromere); bins inside it are left out of the arm tables but count toward the chromosome and the genome-wide rate. The centromere is not mappable in practice, so this changes almost nothing.

**Uncertainty.** Counts are summed per 1 Mb block and the CI comes from resampling the blocks of a unit with replacement (2000 times, the same blocks for every group, so active-vs-silent contrasts are paired). Adjacent regions share accessibility, so the blocks, not the bins, are the independent units. Units with fewer than `MIN_BOOT_BLOCKS` blocks (the acrocentric p arms, which are almost all unmappable) get no CI.

**Active vs silent.** $\log_2(\text{enrichment}^{\text{active}}_u/\text{enrichment}^{\text{silent}}_u)$; $>0$ means the chromosome is more enhancer-like than silencer-like. $E_u$ cancels, so it does not depend on mappability at all. Read this one for 'which chromosomes differ': gene-dense chromosomes (e.g. chr19, 17) tend to be enriched for both active and silent regions against the genome-wide rate, which the contrast removes.

**Not accounted for.** The null is genome-wide, so anything that differs between chromosomes (gene density, GC content, repeat content) shows up as enrichment; there is no local null. p-values (`p_boot`) are not corrected for the number of chromosomes and groups tested.
"""
import numpy as np
import polars as pl

from .intervals import DENSITY_BIN, paint_track

# per-chromosome density: the covered / mappable-bin null of the TSS windows, counted over whole chromosomes or arms
CHROM_BLOCK_BP = 1_000_000  # bootstrap block size, as in contrast_groups
MIN_BOOT_BLOCKS = 5  # a unit with fewer blocks than this gets no CI (resampling a handful of blocks says nothing)
ARMS = np.array(['p', 'q', 'cen'])


def chromosome_counts(group_iv, mappable, chrom_sizes, centromeres, bin_size=DENSITY_BIN, block_bp=CHROM_BLOCK_BP):
    """
    covered and mappable 10bp bins per chromosome arm and 1Mb block, for every group in group_iv (from group_intervals).
    covered is only counted on mappable bins. arm = 'p' / 'q' for bins before / after the centromere (the cytoband
    'acen' span, by bin midpoint) and 'cen' inside it. blocks with no mappable bin are left out (they hold nothing).
    returns one row per (chrom, arm, block, group): covered, mappable.
    """
    cen = {r['chrom']: (r['start'], r['end']) for r in centromeres.iter_rows(named=True)}
    per_block, parts = block_bp // bin_size, []
    for chrom, size in chrom_sizes.items():
        n_bins = size // bin_size + 1
        mid = np.arange(n_bins) * bin_size + bin_size // 2
        start, end = cen[chrom]
        # one id per (block, arm) so every count is a single bincount
        unit = (np.arange(n_bins) // per_block) * 3 + np.where(mid < start, 0, np.where(mid >= end, 1, 2))
        n_units = unit.max() + 1
        mapp = paint_track(mappable, chrom, n_bins, bin_size)
        mapp_sum = np.bincount(unit, weights=mapp.astype(float), minlength=n_units)
        keep = np.flatnonzero(mapp_sum > 0)
        for group, iv in group_iv.items():
            cov = paint_track(iv, chrom, n_bins, bin_size) & mapp
            cov_sum = np.bincount(unit, weights=cov.astype(float), minlength=n_units)
            parts.append(pl.DataFrame({'block': keep // 3, 'arm': ARMS[keep % 3], 'covered': cov_sum[keep].astype(np.int64),
                                       'mappable': mapp_sum[keep].astype(np.int64)})
                         .with_columns(pl.lit(chrom).alias('chrom'), pl.lit(group).alias('group')))
    return pl.concat(parts).select('chrom', 'arm', 'block', 'group', 'covered', 'mappable')


def chromosome_enrichment(counts, by='chrom', pairs=None, n_boot=2000, seed=0):
    """
    enrichment per chromosome (by='chrom') or chromosome arm (by='arm') from chromosome_counts: returns
    (enrichment, contrast), two tables sorted in chromosome order.
    enrichment: one row per unit and group: covered and mappable_bins (the evidence), enrichment = (covered / mappable) /
        the group's genome-wide rate, log2_enrichment with a 95% CI (ci_low, ci_high) from resampling the unit's 1Mb blocks.
    contrast: one row per unit and (active, silent) pair in pairs (matched_pairs gives them): log2_ratio = log2 of the
        active enrichment over the silent one (> 0: more enhancer-like), the CI and p_boot from the same resamples for both
        groups. the mappable bins cancel, so it does not depend on mappability.
    units with fewer than MIN_BOOT_BLOCKS blocks get no CI. the genome-wide rate counts every bin, centromere included.
    """
    num = pl.col('chrom').str.replace('chr', '').cast(pl.Int64)
    if by == 'chrom':
        units = counts.with_columns(pl.col('chrom').alias('unit'), (num * 2).alias('order'))
    elif by == 'arm':
        units = (counts.filter(pl.col('arm') != 'cen')
                 .with_columns(pl.format('{}{}', num, pl.col('arm')).alias('unit'),
                               (num * 2 + (pl.col('arm') == 'q').cast(pl.Int64)).alias('order')))
    else:
        raise ValueError("by must be 'chrom' or 'arm'")
    rates = dict(counts.group_by('group').agg((pl.col('covered').sum() / pl.col('mappable').sum()).alias('rate'))
                 .iter_rows())
    rng, enrichment, contrast = np.random.default_rng(seed), [], []
    no_ci = (float('nan'), float('nan'))
    for (unit, order), part in units.partition_by('unit', 'order', as_dict=True, maintain_order=True).items():
        # one row per 1Mb block (a block that straddles the centromere has an 'arm' row on each side: merge them)
        blocks = part.group_by('block', 'group').agg(pl.col('covered').sum(), pl.col('mappable').sum())
        cov = blocks.pivot(on='group', index='block', values='covered').sort('block')
        mapp = blocks.group_by('block').agg(pl.col('mappable').first()).sort('block')['mappable'].to_numpy()
        pick = rng.integers(0, len(mapp), (n_boot, len(mapp)))  # the same resamples for every group
        enough = len(mapp) >= MIN_BOOT_BLOCKS
        est, boot, covered = {}, {}, {}
        with np.errstate(divide='ignore', invalid='ignore'):
            for group, rate in rates.items():
                c = cov[group].to_numpy()
                covered[group] = int(c.sum())
                est[group] = np.log2(c.sum() / mapp.sum() / rate)
                boot[group] = np.log2(c[pick].sum(1) / mapp[pick].sum(1) / rate)
        for group in rates:
            lo, hi = np.percentile(boot[group], [2.5, 97.5]) if enough else no_ci
            enrichment.append({'unit': unit, 'order': order, 'group': group, 'covered': covered[group],
                               'mappable_bins': int(mapp.sum()), 'enrichment': 2 ** est[group],
                               'log2_enrichment': est[group], 'ci_low': lo, 'ci_high': hi, 'n_blocks': len(mapp)})
        for active, silent in (pairs or []):
            lfc, resampled = est[active] - est[silent], boot[active] - boot[silent]
            lo, hi = np.nanpercentile(resampled, [2.5, 97.5]) if enough else no_ci
            # two-sided p: how often the resampled effect lands on the other side of zero (floored at 1 / n_boot)
            p = min(1.0, 2 * min(np.mean(resampled <= 0), np.mean(resampled >= 0)) or 1 / n_boot) if enough else float('nan')
            contrast.append({'unit': unit, 'order': order, 'group_1': active, 'group_2': silent, 'log2_ratio': lfc,
                             'ci_low': lo, 'ci_high': hi, 'p_boot': p, 'n_blocks': len(mapp)})
    return (pl.DataFrame(enrichment).sort('order', 'group'),
            pl.DataFrame(contrast).sort('order', 'group_1') if contrast else pl.DataFrame())
