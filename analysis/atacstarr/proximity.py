"""
per-region proximity features: distance to the nearest TSS / promoter / enhancer / CTCF cCRE and the nearest TAD
boundary (with its strength), computed once per unique interval and cached.
"""
import bioframe
import polars as pl

from .cache import cache_key, cached_parquet, file_stamp
from .config import (CCRE_BED, CCRE_CLASSES, CHROMS, FEATURES, GTF, HIC_RES, HIC_WEIGHT, INS_WINDOW, MCOOL, OUT, ROOT,
                     TSS_GENE_TYPES)
from .references import ccre_subset
from .regions import region_table


def nearest_feature(regions, target, name, value_cols=()):
    """distance from each region to its nearest target interval (0 when overlapping or adjacent)."""
    hits = bioframe.closest(regions.select('region_uid', 'chrom', 'start', 'end').to_pandas(),
                            target.select('chrom', 'start', 'end', *value_cols).to_pandas(),
                            k=1, suffixes=('', '_t'), return_distance=True)
    keep = ['region_uid', 'distance', *[f'{c}_t' for c in value_cols]]
    return (pl.from_pandas(hits[keep]).rename({'distance': name, **{f'{c}_t': c for c in value_cols}})
            .with_columns(pl.col('region_uid').cast(pl.UInt32))
            .unique('region_uid', keep='first'))


def compute_features(store, refs, force=False):
    """per-region distances to TSS / promoter / enhancer / CTCF cCREs and the nearest TAD boundary (cached)."""
    def compute():
        feats = store.regions.select('region_uid', (pl.col('end') - pl.col('start')).alias('length'))
        parts = [
            nearest_feature(store.regions, refs['tss'], 'dist_tss'),
            nearest_feature(store.regions, ccre_subset(refs['ccres'], 'promoter'), 'dist_promoter'),
            nearest_feature(store.regions, ccre_subset(refs['ccres'], 'enhancer'), 'dist_enhancer'),
            nearest_feature(store.regions, ccre_subset(refs['ccres'], 'ctcf'), 'dist_ctcf'),
            nearest_feature(store.regions, refs['boundaries'], 'dist_boundary', ['boundary_strength']),
        ]
        for part in parts:
            feats = feats.join(part, on='region_uid', how='left')
        return feats

    beds = [ROOT / p for p in store.catalog.filter(pl.col('source') == 'bed')['path']]
    key = cache_key(beds=file_stamp(*beds), ccre=file_stamp(CCRE_BED), gtf=file_stamp(GTF), tss=TSS_GENE_TYPES,
                    ccre_classes=CCRE_CLASSES, mcool=file_stamp(MCOOL), res=HIC_RES, window=INS_WINDOW,
                    weight=HIC_WEIGHT, chroms=CHROMS, n=store.regions.height)
    store.features = cached_parquet(OUT / 'region_features_by_region_uid.parquet', key, compute, force)
    return store


def summarize_features(store, sets=None, features=tuple(FEATURES)):
    """median of each feature plus region counts per set."""
    table = region_table(store, sets, list(features))
    return (table.group_by('set_id', maintain_order=True)
            .agg(pl.len().alias('n_regions'), *[pl.col(f).median().alias(f'median_{f}') for f in features])
            .join(store.catalog.select('set_id', 'label'), on='set_id').sort('set_id'))
