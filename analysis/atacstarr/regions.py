"""
the region store: every atac-starr region set (bed files and aggregates) as a deduplicated interval table plus
set membership, with a styled catalog. aggregates and custom sets only add membership rows.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .config import AGGREGATES, CATEGORY_ORDER, REGION_DIR, ROOT, SHARED_TAGS
from .intervals import read_bed3
from .style import LINETYPES, PALETTES, palette_color, scheme_column


@dataclass
class RegionStore:
    """
    container for every region set, built so aggregates are cheap:
    catalog    -> one row per set (bed file or aggregate) with metadata, color and linetype
    regions    -> unique hg38 intervals (region_uid, chrom, start, end) shared by all sets
    membership -> (set_id, region_uid) pairs; aggregates only add index rows
    features   -> per-region proximity features keyed by region_uid (computed once per unique interval)
    """
    catalog: pl.DataFrame
    regions: pl.DataFrame
    membership: pl.DataFrame
    features: pl.DataFrame | None = None


def parse_region_file(path):
    """catalog metadata from a region bed filename, or None for skipped files (e.g. 'neither')."""
    name = Path(path).name
    if m := re.search(r'_(HH|MM)_spec_(active|silent)_accessible_regions\.bed$', name):
        species, activity = m.groups()
        accessibility, category = 'differential', 'diff_accessible'
    elif m := re.search(r'_(HH|MM)_(active|silent)_lfc[\d.]+_(\w+)\.bed$', name):
        species, activity, tag = m.groups()
        accessibility, category = 'shared', SHARED_TAGS.get(tag)
        if category is None:
            return None
    else:
        return None
    return {'set_id': f'{species}_{activity}_{category}', 'species': species, 'accessibility': accessibility,
            'activity': activity, 'category': category, 'source': 'bed', 'path': str(Path(path).relative_to(ROOT)),
            'members': None}


def style_catalog(catalog, membership):
    """add region counts, readable labels, linetypes and one color column per scheme in PALETTES."""
    # categories not in CATEGORY_ORDER get the next palette slots in order of appearance
    extra = [c for c in catalog['category'].unique(maintain_order=True) if c not in CATEGORY_ORDER]
    index = {c: i for i, c in enumerate(CATEGORY_ORDER + extra)}
    counts = membership.group_by('set_id').agg(pl.len().alias('n_regions'))
    color_cols = [f'color_{scheme}' for scheme in PALETTES]
    return (catalog.drop('n_regions', 'label', 'linetype', *color_cols, strict=False)
            .join(counts, on='set_id', how='left')
            .with_columns(
                pl.concat_str('species', pl.lit(' '), 'activity', pl.lit(' '),
                              pl.col('category').str.replace('cis_trans', 'cis+trans').str.replace_all('_', ' ')).alias('label'),
                # the palette is picked by the scheme's column (species or activity), the color by category
                *[pl.struct('category', scheme_column(scheme)).map_elements(
                    lambda r, s=scheme: palette_color(PALETTES[s][r[scheme_column(s)]], index[r['category']]),
                    return_dtype=pl.String).alias(f'color_{scheme}') for scheme in PALETTES],
                pl.col('activity').replace_strict(LINETYPES, default='solid').alias('linetype')))


def build_region_store(region_dir=REGION_DIR):
    """read every region bed once, deduplicate intervals and build the catalog/membership tables."""
    entries = [e for p in sorted(Path(region_dir).rglob('*.bed')) if (e := parse_region_file(p))]
    catalog = pl.DataFrame(entries, schema={k: pl.String for k in entries[0]})
    long = pl.concat([read_bed3(ROOT / e['path']).with_columns(pl.lit(e['set_id']).alias('set_id'))
                      for e in entries])
    # identical hg38 intervals (e.g. the same region in HH and MM sets) share one region_uid
    regions = (long.select('chrom', 'start', 'end').unique().sort('chrom', 'start', 'end')
               .with_row_index('region_uid'))
    membership = long.join(regions, on=['chrom', 'start', 'end']).select('set_id', 'region_uid').unique()
    return RegionStore(style_catalog(catalog, membership), regions, membership)


def add_custom_set(store, set_id, member_set_ids, species, activity, category, accessibility='shared'):
    """add (or replace) a set defined as the union of existing sets; only membership rows are added."""
    missing = set(member_set_ids) - set(store.catalog['set_id'])
    if missing:
        raise KeyError(f'unknown member sets: {sorted(missing)}')
    rows = (store.membership.filter(pl.col('set_id').is_in(member_set_ids)).select('region_uid').unique()
            .with_columns(pl.lit(set_id).alias('set_id')).select('set_id', 'region_uid'))
    store.membership = pl.concat([store.membership.filter(pl.col('set_id') != set_id), rows])
    entry = pl.DataFrame([{'set_id': set_id, 'species': species, 'accessibility': accessibility,
                           'activity': activity, 'category': category, 'source': 'aggregate', 'path': None,
                           'members': ','.join(member_set_ids)}], schema={k: pl.String for k in store.catalog.columns
                                                                        if k in ('set_id', 'species', 'accessibility', 'activity', 'category', 'source', 'path', 'members')})
    base = store.catalog.filter(pl.col('set_id') != set_id).select(entry.columns)
    store.catalog = style_catalog(pl.concat([base, entry]), store.membership)
    return store


def add_aggregates(store, aggregates=AGGREGATES):
    """for each species x activity, union member categories into a new aggregate category."""
    for category, members in aggregates.items():
        for (species, activity), group in store.catalog.group_by('species', 'activity', maintain_order=True):
            member_ids = group.filter(pl.col('category').is_in(members))['set_id'].to_list()
            if len(member_ids) == len(members):
                add_custom_set(store, f'{species}_{activity}_{category}', member_ids, species, activity, category)
    return store


def region_table(store, sets=None, columns=None):
    """long table (one row per set x region) joined to coordinates, features and set metadata."""
    sets = store.catalog['set_id'].to_list() if sets is None else list(sets)
    missing = set(sets) - set(store.catalog['set_id'])
    if missing:
        raise KeyError(f'unknown sets: {sorted(missing)}')
    table = store.membership.filter(pl.col('set_id').is_in(sets)).join(store.regions, on='region_uid')
    if store.features is not None:
        feats = store.features if columns is None else store.features.select('region_uid', *columns)
        table = table.join(feats, on='region_uid', how='left')
    meta = store.catalog.select('set_id', 'species', 'accessibility', 'activity', 'category', 'label', 'linetype')
    return table.join(meta, on='set_id')


FILTER_COLUMNS = ['species', 'accessibility', 'activity', 'category', 'source']


def set_filter_options(store, columns=FILTER_COLUMNS):
    """every value available to sets_where, per catalog column."""
    return {c: sorted(store.catalog[c].unique().to_list()) for c in columns}


def sets_where(store, **filters):
    """
    set_ids matching catalog column filters, e.g. sets_where(store, species='HH', category=['shared_conserved']).
    a value can be a string or a list (or); multiple columns combine with and. see set_filter_options(store).
    """
    cat = store.catalog
    for column, value in filters.items():
        if column not in cat.columns:
            raise KeyError(f'{column!r} is not a catalog column; options: {set_filter_options(store)}')
        cat = cat.filter(pl.col(column).is_in(value if isinstance(value, (list, tuple)) else [value]))
    return cat['set_id'].to_list()
