"""
genomic interval utilities shared by every analysis: bed reading, merging, and painting intervals onto a
fixed-size bin track (the native resolution of the density analyses is 10 bp bins).
"""
import numpy as np
import polars as pl

from .config import CHROMS

# the atac-starr calls are 50bp tiles on a 10bp stride, so 10bp is the native resolution
DENSITY_BIN = 10


def read_bed3(path, chroms=CHROMS):
    """first three bed columns as chrom/start/end, restricted to the given chromosomes."""
    raw = pl.read_csv(path, separator='\t', has_header=False, infer_schema_length=0, comment_prefix='#')
    return (raw.select(pl.nth(0).alias('chrom'), pl.nth(1).cast(pl.Int64).alias('start'),
                       pl.nth(2).cast(pl.Int64).alias('end'))
            .filter(pl.col('chrom').is_in(chroms)))


def merge_intervals(table):
    """merge overlapping / book-ended intervals per chromosome (polars, no bedtools)."""
    return (table.lazy().sort('chrom', 'start')
            # a new group starts whenever an interval begins after every previous end on that chrom
            .with_columns((pl.col('start') > pl.col('end').cum_max().shift(1).over('chrom'))
                          .fill_null(True).cast(pl.UInt32).cum_sum().over('chrom').alias('_grp'))
            .group_by('chrom', '_grp').agg(pl.col('start').min(), pl.col('end').max())
            .drop('_grp').sort('chrom', 'start').collect())


def paint_track(intervals, chrom, n_bins, bin_size=DENSITY_BIN):
    """boolean track of the bins any interval touches on one chromosome (bin i = bases [i*bin, (i+1)*bin))."""
    part = intervals.filter(pl.col('chrom') == chrom)
    first = part['start'].to_numpy() // bin_size
    last = -(-part['end'].to_numpy() // bin_size)  # ceil
    delta = np.bincount(first, minlength=n_bins + 1) - np.bincount(last, minlength=n_bins + 1)
    return np.cumsum(delta[:n_bins]) > 0
