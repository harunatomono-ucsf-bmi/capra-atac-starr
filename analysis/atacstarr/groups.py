"""
names of region groups: parsing set ids / level names ('HH_active_shared_conserved', 'HH_active_all'), readable labels,
and the active / silent pairing. no dependencies on the data, so every module and plot can use it.
"""
import re

import polars as pl


def pretty_category(category):
    """readable category name, e.g. 'shared_cis_trans' -> 'shared cis+trans'."""
    return category.replace('cis_trans', 'cis+trans').replace('_', ' ')


def parse_group(name):
    """
    (species, activity, category) of a group name: a set_id ('HH_silent_shared_conserved'), a level ('HH_active_all') or a
    group like 'active diff accessible' (species defaults to HH). the category is the name without species and activity.
    """
    tokens = re.split(r'[\s_]+', name.strip())
    species = next((t for t in tokens if t in ('HH', 'MM')), 'HH')
    activity = next(t for t in tokens if t in ('active', 'silent'))
    return species, activity, '_'.join(t for t in tokens if t not in (species, activity))


def group_label(group):
    """'HH shared conserved' for 'HH_active_shared_conserved': the region-set names plot_ecdf uses."""
    species, _, category = parse_group(group)
    return f'{species} {pretty_category(category)}'


def matched_pairs(names):
    """(active, silent) pairs of names that differ only in 'active' vs 'silent', e.g. HH_active_all / HH_silent_all."""
    return [(n, n.replace('_active_', '_silent_')) for n in names
            if '_active_' in n and n.replace('_active_', '_silent_') in names]


def density_levels(store, species='HH'):
    """
    every level of specificity as {name: [set_ids]}: each region set of the species on its own (name = set_id). this
    includes '<species>_<activity>_all', the union of all tested regions, which is an aggregate set in the store.
    """
    cat = store.catalog.filter(pl.col('species') == species)
    return {s: [s] for s in cat['set_id']}
