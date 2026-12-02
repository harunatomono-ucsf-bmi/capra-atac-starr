"""helpers for plotting reference tracks and region sets along a chromosome (per-bin counts or coverage)."""
import bioframe
import numpy as np
import polars as pl

from ..references import ccre_subset
from ..style import COLOR_BY, REFERENCE_TRACKS


def track_style(store, name, color_by=None):
    """label, color and density metric for a reference track or region set."""
    if name in REFERENCE_TRACKS:
        return REFERENCE_TRACKS[name]
    row = store.catalog.filter(pl.col('set_id') == name)
    if row.height == 0:
        raise KeyError(f'unknown track: {name}')
    return {'label': row['label'][0], 'color': row[f'color_{color_by or COLOR_BY}'][0], 'metric': 'count'}


def track_intervals(store, refs, name, chrom):
    """chrom/start/end intervals on one chromosome for a reference track or region set."""
    if name in ('promoter', 'enhancer', 'ctcf'):
        table = ccre_subset(refs['ccres'], name)
    elif name == 'centromere':
        table = refs['centromeres']
    elif name == 'tad_boundary':
        table = refs['boundaries']
    elif name in ('tss', 'mappable'):
        table = refs[name]
    else:
        table = store.membership.filter(pl.col('set_id') == name).join(store.regions, on='region_uid')
    return table.filter(pl.col('chrom') == chrom).select('chrom', 'start', 'end')


def bin_track(intervals, chrom, lo, hi, bin_size, metric):
    """per-bin interval counts or covered-bp fraction over [lo, hi)."""
    edges = np.arange(lo - lo % bin_size, hi + bin_size, bin_size)
    bins = pl.DataFrame({'chrom': chrom, 'start': edges[:-1], 'end': edges[1:]}).to_pandas()
    if intervals.height == 0:
        return pl.from_pandas(bins).with_columns(pl.lit(0.0).alias('value'))
    other = intervals.to_pandas()
    if metric == 'coverage':
        out = bioframe.coverage(bins, other)
        out['value'] = out['coverage'] / (out['end'] - out['start'])
    else:
        out = bioframe.count_overlaps(bins, other)
        out['value'] = out['count'].astype(float)
    return pl.from_pandas(out[['start', 'end', 'value']])
