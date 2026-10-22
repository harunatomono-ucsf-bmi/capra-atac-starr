from dataclasses import asdict, dataclass
from pathlib import Path
from importlib.metadata import version
import gzip
import hashlib
import json

import cooler
import cooltools
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl


PIPELINE = 2


@dataclass(frozen=True)
class Params:
    res: int = 10_000 # bp window for local enhancer loops
    comp_res: int = 100_000 # bp window for broad active/inactive compartments
    ins_window: int = 250_000 # bp window for sliding to find TAD borders
    boundary_threshold: str = 'Li' # method for calling TAD boundaries

    # window for considering "promoter" regions around the TSS
    prom_up: int = 2_000 # bp upstream of TSS
    prom_down: int = 500 # bp downstream of TSS
    
    local_radius: int = 100_000 # bp window around enhancers for local interactions
    
    ignore_diags: int = 2 # number of adjacent diagonals to ignore in Hi-C matrices
    nproc: int = 1 # number of parallel processes to use

    def __post_init__(self):
        # ensure our physical base-pair windows fit perfectly into our matrix bins
        if min(self.res, self.comp_res, self.ins_window) < 1:
            raise ValueError('resolutions and windows must be positive')
        if self.ins_window % self.res or self.local_radius % self.res:
            raise ValueError('insulation window and local radius must be multiples of res')
        if min(self.prom_up, self.prom_down, self.local_radius, self.ignore_diags) < 0:
            raise ValueError('invalid promoter or contact parameters')


def stamp(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def key(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def signature(paths=(), **params):
    return {'pipeline': PIPELINE, 'inputs': [stamp(path) for path in paths],
            'params': params,
            'versions': {name: version(name) for name in ('polars', 'cooler', 'cooltools')}}


def save_table(table, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.parquet')
    table.write_parquet(temporary, compression='zstd')
    temporary.replace(path)


def save_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def cache(path, sig, compute, force=False):
    path = Path(path)
    meta = path.with_suffix('.json')
    if not force and path.exists() and meta.exists() and json.loads(meta.read_text()) == sig:
        print(f'cache hit: {path.name}')
        return pl.read_parquet(path)
    print(f'cache build: {path.name}')
    table = compute()
    meta.unlink(missing_ok=True)
    save_table(table, path)
    save_json(sig, meta)
    return table


def to_pl(frame):
    return pl.DataFrame({name: frame[name].to_numpy() for name in frame.columns}, nan_to_null=True)


def read_bed(path):
    # read tabular text file -> extract chromosome, start, end -> drop invalid coords
    table = pl.read_csv(path, separator='\t', has_header=False, comment_prefix='#')
    if table.width < 3:
        raise ValueError(f'BED requires at least three columns: {path}')
    table = table.select(table.columns[:4])
    table.columns = ['chrom', 'start', 'end', 'bed_id'][:table.width]
    
    if 'bed_id' not in table.columns:
        table = table.with_columns(pl.lit(None, dtype=pl.String).alias('bed_id'))
        
    table = table.with_columns(pl.col('chrom', 'bed_id').cast(pl.String),
                               pl.col('start', 'end').cast(pl.Int64))
                               
    # dna coordinates cannot be negative, and a region must end after it starts
    if table.filter((pl.col('start') < 0) | (pl.col('end') <= pl.col('start'))).height:
        raise ValueError(f'invalid BED intervals: {path}')
        
    # generate a unique string id for every enhancer region
    return table.with_columns(pl.concat_str('chrom', pl.lit(':'), 'start', pl.lit('-'), 'end')
                              .alias('region_id')).unique(['chrom', 'start', 'end'], maintain_order=True)


def read_ctcf(path):
    table = pl.read_csv(path, separator='\t', has_header=False, comment_prefix='#')
    if table.width != 10:
        raise ValueError('expected 10-column narrowPeak')
        
    table.columns = ['chrom', 'start', 'end', 'peak_name', 'score', 'strand',
                     'signal', 'pvalue', 'qvalue', 'summit_offset']
                     
    # the "summit" is the exact base pair where the ctcf protein binds strongest
    # narrowpeak files store the summit as a relative offset from the start
    # absolute summit coordinate = peak start + relative summit offset
    return table.with_row_index('peak_id').with_columns(
        pl.when(pl.col('summit_offset') >= 0).then(pl.col('start') + pl.col('summit_offset'))
        .otherwise(None).alias('summit'))


def read_tss(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    rows = []
    with opener(path, 'rt') as stream:
        for line in stream:
            if line.startswith('#'):
                continue
            fields = line.rstrip('\n').split('\t')
            
            if fields[2] != 'transcript': # skip non-transcript features
                continue
                
            attrs = dict(item.strip().split(' ', 1) for item in fields[8].split(';') if item.strip())
            attrs = {name: value.strip('"') for name, value in attrs.items()}
            
            # correction to 0-based indexing in bed files
            tss = int(fields[3]) - 1 if fields[6] == '+' else int(fields[4]) - 1
            
            rows.append((fields[0], tss, fields[6], attrs['gene_id'],
                         attrs.get('gene_name', attrs['gene_id']), attrs['transcript_id']))
                         
    return pl.DataFrame(rows, schema={'chrom': pl.String, 'tss': pl.Int64, 'strand': pl.String,
                                     'gene_id': pl.String, 'gene_name': pl.String,
                                     'transcript_id': pl.String}, orient='row')


def open_clr(path, res):
    # normalize data and remove sequencing biases using balancing weights from the cooler file
    if f'/resolutions/{res}' not in cooler.fileops.list_coolers(str(path)):
        raise ValueError(f'resolution unavailable: {res}')
    obj = cooler.Cooler(f'{path}::/resolutions/{res}')
    if 'weight' not in obj.bins().columns:
        raise ValueError('cooler requires balancing weights')
    return obj


def load_data(root, beds, ctcf, gtf, sizes, mcool, cache_dir, res=10_000, comp_res=100_000,
              force=False, chromosomes=None):
    # load all datasets -> build standard coordinate grid -> map features to grid
    paths = {name: Path(path) for name, path in
             {'ctcf': ctcf, 'gtf': gtf, 'sizes': sizes, 'mcool': mcool}.items()}
    cache_dir = Path(cache_dir)
    members = pl.concat([read_bed(path).with_columns(pl.lit(name).alias('bed_set'))
                         for name, path in beds.items()])
    if chromosomes is not None:
        keep = pl.col('chrom').is_in(chromosomes)
        excluded = members.filter(~keep).group_by('bed_set').len().sort('bed_set')
        print(f'BED intervals excluded by chromosome filter:\n{excluded}')
        members = members.filter(keep)
        empty_sets = set(beds) - set(members['bed_set'])
        if empty_sets:
            raise ValueError(f'No BED intervals remain after chromosome filtering: {sorted(empty_sets)}')
    regions = members.select('region_id', 'chrom', 'start', 'end').unique().sort(['chrom', 'start', 'end'])
    sizes_table = pl.read_csv(sizes, separator='\t', has_header=False, new_columns=['chrom', 'size'])
    refs = cache_dir / 'reference'
    peaks = cache(refs / 'ctcf.parquet', signature([ctcf]), lambda: read_ctcf(ctcf), force)
    tss = cache(refs / 'tss.parquet', signature([gtf]), lambda: read_tss(gtf), force)
    tss = tss.join(sizes_table, on='chrom', how='inner')
    
    objects, bins = {}, {}
    for resolution in dict.fromkeys([res, comp_res]):
        objects[resolution] = open_clr(mcool, resolution)
        obj = objects[resolution]
        bins[resolution] = cache(refs / f'bins_{resolution}.parquet',
                                 signature([mcool], res=resolution),
                                 lambda obj=obj: to_pl(obj.bins()[:]).with_row_index('bin_id')
                                 .with_columns(pl.col('bin_id').cast(pl.Int64)), force)
    obj = objects[res]
    chroms = [chrom for chrom in obj.chromnames if chrom in regions['chrom'].unique()]
    
    # check we are not trying to analyze an enhancer on a chromosome that doesn't exist in the hi-c file
    if set(regions['chrom']) - set(chroms):
        raise ValueError('BED chromosomes absent from Hi-C')
        
    checked = regions.join(sizes_table, on='chrom', how='left')
    if checked.filter(pl.col('size').is_null() | (pl.col('end') > pl.col('size'))).height:
        raise ValueError('BED intervals outside reference chromosomes')
        
    for resolution, source in objects.items():
        for chrom in chroms:
            size = sizes_table.filter(pl.col('chrom') == chrom)['size'][0]
            if size != int(source.chromsizes[chrom]):
                raise ValueError(f'chromosome size mismatch: {chrom} at {resolution}')
                
    return {'root': Path(root), 'paths': paths, 'beds': {name: Path(path) for name, path in beds.items()},
            'cache': cache_dir, 'members': members, 'regions': regions, 'sizes': sizes_table,
            'ctcf': peaks, 'tss': tss, 'objects': objects, 'bins': bins, 'chroms': chroms,
            'loaded': {name: stamp(path) for name, path in paths.items()},
            'bed_loaded': {name: stamp(path) for name, path in beds.items()}}


def check_loaded(data, params):
    if params.res not in data['objects'] or params.comp_res not in data['objects']:
        raise ValueError('resolution changed; rerun the load-once cell')
    if any(stamp(path) != data['loaded'][name] for name, path in data['paths'].items()):
        raise ValueError('reference changed; rerun the load-once cell')
    if any(stamp(path) != data['bed_loaded'][name] for name, path in data['beds'].items()):
        raise ValueError('BED changed; rerun the load-once cell')


def promoters(data, params):
    """
    Compute promoter regions for each transcription start site (TSS) in the dataset.
    """
    # if strand is '+', subtract upstream and add downstream. flip if '-'
    # clip at 0 so a promoter doesn't have a negative coordinate if the gene is at the very edge of a chromosome
    return data['tss'].with_columns(
        pl.when(pl.col('strand') == '+').then(pl.col('tss') - params.prom_up)
        .otherwise(pl.col('tss') - params.prom_down).clip(lower_bound=0).alias('start'),
        pl.min_horizontal(
            pl.when(pl.col('strand') == '+').then(pl.col('tss') + params.prom_down + 1)
            .otherwise(pl.col('tss') + params.prom_up + 1), pl.col('size')).alias('end'))


def nearest(query, target, prefix, payload):
    """
    Find the nearest target region for each query region.

    Parameters:
    - query: DataFrame containing query regions with columns 'chrom', 'start', 'end', and 'region_id'.
    - target: DataFrame containing target regions with columns 'chrom', 'start', 'end', and additional payload columns.
    - prefix: String prefix to use for the output columns.
    - payload: List of column names from the target DataFrame to include in the output.

    Returns:
    - List of dictionaries, each containing the nearest target region information for a query region.
    """

    # for every enhancer, search the list of genes to find the closest one
    results = []
    for chrom, group in query.partition_by('chrom', as_dict=True).items():
        refs = target.filter(pl.col('chrom') == chrom[0]).sort(['start', 'end'])
        if refs.is_empty():
            results.extend({'region_id': region_id, f'{prefix}_distance_bp': None,
                            **{f'{prefix}_{name}': None for name in payload}}
                           for region_id in group['region_id'])
            continue
            
        starts, ends = refs['start'].to_numpy(), refs['end'].to_numpy()
        max_ends = np.maximum.accumulate(ends)
        max_indices = np.maximum.accumulate(np.where(ends == max_ends, np.arange(len(ends)), -1))
        
        for region in group.iter_rows(named=True):
            # binary search finds the index where the enhancer would fit in the sorted list of genes
            split = np.searchsorted(starts, region['start'], side='right')
            candidates = [int(max_indices[split - 1])] if split else []
            if split < len(starts):
                candidates.append(int(split))
                
            # calculate physical distance. if the enhancer overlaps the gene, distance is 0.
            index = min(candidates, key=lambda idx: (
                max(int(starts[idx]) - region['end'], region['start'] - int(ends[idx]), 0), idx))
            ref = refs.row(index, named=True)
            
            results.append({'region_id': region['region_id'],
                            f'{prefix}_distance_bp': max(ref['start'] - region['end'],
                                                        region['start'] - ref['end'], 0),
                            **{f'{prefix}_{name}': ref[name] for name in payload}})
                            
    schema = {'region_id': pl.String, f'{prefix}_distance_bp': pl.Int64,
              **{f'{prefix}_{name}': target.schema[name] for name in payload}}
    return pl.DataFrame(results, schema=schema)


def flank_tss(query, tss):
    """
    Find the nearest transcription start site (TSS) to the left and right of each query region.

    Parameters:
    - query: DataFrame containing query regions with columns 'chrom', 'start', 'end', and 'region_id'.
    - tss: DataFrame containing TSS information with columns 'chrom', 'tss', 'gene_id', 'gene_name', and 'strand'.

    Returns:
    - DataFrame with nearest left and right TSS information for each query region, including distances and gene details.
    """
    # enhancers often skip the linearly closest gene in favor of a 3d-looped gene.
    # checking the genes immediately to the left and right helps capture the local genetic neighborhood.
    rows = []
    for chrom, group in query.partition_by('chrom', as_dict=True).items():
        refs = tss.filter(pl.col('chrom') == chrom[0]).sort(['tss', 'gene_id', 'transcript_id'])
        points = refs['tss'].to_numpy()
        
        for region in group.iter_rows(named=True):
            row = {'region_id': region['region_id']}
            
            # binary search to find the nearest left point and nearest right point
            indices = {'left': np.searchsorted(points, region['start']) - 1,
                       'right': np.searchsorted(points, region['end'])}
                       
            for side, index in indices.items():
                ref = refs.row(int(index), named=True) if 0 <= index < refs.height else None
                row[f'{side}_tss_distance_bp'] = (region['start'] - ref['tss'] if side == 'left'
                                                else ref['tss'] - region['end']) if ref else None
                for name in ('gene_id', 'gene_name', 'tss', 'strand'):
                    row[f'{side}_{name}'] = ref[name] if ref else None
            rows.append(row)
            
    schema = {'region_id': pl.String}
    for side in ('left', 'right'):
        schema[f'{side}_tss_distance_bp'] = pl.Int64
        schema.update({f'{side}_{name}': tss.schema[name]
                       for name in ('gene_id', 'gene_name', 'tss', 'strand')})
    return pl.DataFrame(rows, schema=schema)


def region_sig(data, query=None, **params):
    """
    Compute a signature for the given set of genomic regions.

    Parameters:
    - data: Dictionary containing loaded genomic data.
    - query: DataFrame containing query regions with columns 'chrom', 'start', 'end', and 'region_id'.
    - **params: Additional parameters for the signature computation.

    Returns:
    - Signature object representing the query regions.
    """
    query = data['regions'] if query is None else query
    return signature(region_ids=query.sort('region_id')['region_id'].to_list(), **params)


def distances(data, params, force=False):
    """
    Compute distances between genomic regions and their nearest features (CTCF sites, TSS, promoters).

    Parameters:
    - data: Dictionary containing loaded genomic data.
    - params: Parameters for distance computation, including promoter upstream and downstream distances.
    - force: Boolean indicating whether to force recomputation even if cached results exist.

    Returns:
    - DataFrame containing distances between query regions and their nearest features.
    """

    # assumes linear genomic sequence distance is correlated with interaction probability.
    # for each enhancer bed -> find closest ctcf -> find closest tss -> compute distances
    check_loaded(data, params)
    sig = region_sig(data, refs=[data['loaded'][name] for name in ('gtf', 'ctcf', 'sizes')],
                     prom_up=params.prom_up, prom_down=params.prom_down)

    def compute():
        query = data['regions']
        tss = data['tss'].with_columns(pl.col('tss').alias('start'), pl.col('tss').alias('end'))
        result = query.join(nearest(query, data['ctcf'], 'ctcf',
                                   ['peak_id', 'start', 'end', 'summit', 'signal']), on='region_id')
        result = result.join(nearest(query, tss, 'tss',
                                     ['tss', 'gene_id', 'gene_name', 'transcript_id', 'strand']),
                             on='region_id')
        result = result.join(nearest(query, promoters(data, params), 'prom',
                                     ['gene_id', 'gene_name', 'transcript_id', 'start', 'end']),
                             on='region_id').join(flank_tss(query, tss), on='region_id')
        return result.with_columns((pl.col('tss_tss') - (pl.col('start') + pl.col('end')) / 2)
                                   .alias('tss_mid_delta_bp'))

    return cache(data['cache'] / 'distances.parquet', sig, compute, force)


def region_bins(query, data, res):
    """
    Map query regions to discrete genomic bins based on their coordinates.

    Parameters:
    - query: DataFrame containing query regions with columns 'chrom', 'start', 'end', and 'region_id'.
    - data: Dictionary containing loaded genomic data, including binning information.
    - res: Resolution of the genomic bins.

    Returns:
    - DataFrame containing the mapping of query regions to bins, including overlap in base pairs.
    """
    # converts continuous coordinates (like 10,432 to 10,600) into discrete matrix blocks
    # if an enhancer crosses a 10kb bin boundary, it technically exists in two matrix pixels at once
    obj, bins = data['objects'][res], data['bins'][res]
    rows = []
    for region in query.iter_rows(named=True):
        for bin_id in range(*obj.extent((region['chrom'], region['start'], region['end']))):
            source = bins.row(bin_id, named=True)
            overlap = min(region['end'], source['end']) - max(region['start'], source['start'])
            rows.append((region['region_id'], bin_id, overlap))
    return pl.DataFrame(rows, schema={'region_id': pl.String, 'bin_id': pl.Int64,
                                     'overlap_bp': pl.Int64}, orient='row').join(bins, on='bin_id')


def map_track(mapping, track, column, name):
    """
    Map a genomic track to query regions using a weighted average based on overlap.

    Parameters:
    - mapping: DataFrame containing the mapping of query regions to bins, including overlap in base pairs.
    - track: DataFrame containing the genomic track with columns 'chrom', 'start', 'end', and the specified column.
    - column: Name of the column in the track to be mapped.
    - name: Name for the resulting mapped column.

    Returns:
    - DataFrame containing the mapped values for each query region, including the fraction of valid overlap.
    """

    # weighted average. if an enhancer has 80% of its sequence in bin A and 20% in bin B, 
    # its final structural score is (bin_A_score * 0.8) + (bin_B_score * 0.2)
    joined = mapping.select('region_id', 'chrom', 'start', 'end', 'overlap_bp').join(
        track.select('chrom', 'start', 'end', column), on=['chrom', 'start', 'end'], how='left')
    valid = pl.col(column).is_finite().fill_null(False)
    denom = pl.when(valid).then(pl.col('overlap_bp')).otherwise(0).sum()
    return joined.group_by('region_id').agg(
        (pl.when(valid).then(pl.col(column) * pl.col('overlap_bp')).otherwise(0).sum() / denom)
        .fill_nan(None).alias(name),
        (denom / pl.col('overlap_bp').sum()).alias(f'{name}_valid_frac'))


def make_view(obj, chroms):
    return pd.DataFrame([(chrom, 0, int(obj.chromsizes[chrom]), chrom) for chrom in chroms],
                        columns=['chrom', 'start', 'end', 'name'])


def legacy(data, required_inputs, required_params):
    folder = data['root'] / 'analysis/results/conserved_active'
    path = folder / 'manifest.json'
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    names = {'sizes': 'chrom_sizes'}
    if any(manifest.get('inputs', {}).get(names.get(name, name)) != data['loaded'][name]
           for name in required_inputs):
        return None
    if any(manifest.get('parameters', {}).get(name) != value for name, value in required_params.items()):
        return None
    if any(manifest.get('versions', {}).get(name) != version(name)
           for name in ('cooler', 'cooltools')):
        return None
    return folder, manifest


def shared_track(data, name, sig, compute, old=None, force=False):
    memory = data.setdefault('tracks', {})
    memory_key = key(sig)
    if not force and name in memory and memory[name][0] == memory_key:
        print(f'memory hit: {name}')
        return memory[name][1]
    if not force and old is not None and old.exists():
        table = pl.read_parquet(old)
        if set(data['chroms']).issubset(set(table['chrom'])):
            print(f'reuse existing: {old.name}')
            memory[name] = (memory_key, table)
            return table
    table = cache(data['cache'] / 'tracks' / f'{name}.parquet', sig, compute, force)
    memory[name] = (memory_key, table)
    return table


def insulation(data, params, force=False):
    """
    Compute insulation scores and identify topologically associating domain (TAD) boundaries.

    Parameters:
    - data: Dictionary containing loaded genomic data.
    - params: Parameters for insulation score computation, including resolution, insulation window, boundary threshold, and number of processors.
    - force: Boolean indicating whether to force recomputation even if cached results exist.

    Returns:
    - DataFrame containing insulation scores and identified TAD boundaries.
    """
    # tads restrict enhancer-promoter communication. proteins like ctcf block interactions from crossing.
    # slide a square down the hi-c diagonal. count how many connections pass through the square.
    # areas with very few connections crossing through are flagged as "boundaries" (insulators).
    check_loaded(data, params)
    obj = data['objects'][params.res]
    sig = signature([data['paths']['mcool']], res=params.res, window=params.ins_window,
                    threshold=params.boundary_threshold, ignore_diags=params.ignore_diags,
                    chroms=data['chroms'])
    prior = legacy(data, ['mcool'], {'resolution': params.res, 'insulation_window': params.ins_window,
                                   'boundary_threshold': params.boundary_threshold,
                                   'ignore_diags': params.ignore_diags})
    old = (prior[0] / f"insulation_{prior[1]['tracks']['insulation_cache_key']}.parquet") if prior else None
    
    # generate the continuous insulation score along the whole genome
    track = shared_track(data, 'insulation', sig, lambda: to_pl(cooltools.insulation(
        obj, [params.ins_window], view_df=make_view(obj, data['chroms']),
        ignore_diags=params.ignore_diags, threshold=params.boundary_threshold,
        append_raw_scores=True, nproc=params.nproc)), old, force)
        
    # extract the local minima (the deepest dips in the score, which represent the physical boundaries)
    boundaries = track.filter(pl.col(f'is_boundary_{params.ins_window}').fill_null(False)).select(
        'chrom', pl.col('start').alias('bin_start'), pl.col('end').alias('bin_end'),
        ((pl.col('start') + pl.col('end')) // 2).alias('start'),
        pl.col(f'boundary_strength_{params.ins_window}').alias('strength'))
    boundaries = boundaries.with_columns(pl.col('start').alias('end'))
    
    # measure how insulated our specific enhancer regions are, and how far they are from the nearest wall
    scores = map_track(region_bins(data['regions'], data, params.res), track,
                       f'log2_insulation_score_{params.ins_window}', 'insulation_log2')
    scores = scores.join(nearest(data['regions'], boundaries, 'boundary',
                                ['start', 'bin_start', 'bin_end', 'strength']), on='region_id')
    return scores, track, boundaries


def gene_phase(data, res):
    """
    Compute the gene density phase for genomic bins.

    Parameters:
    - data: Dictionary containing loaded genomic data, including transcription start sites (TSS) and precomputed bins.
    - res: Resolution of the genomic bins.

    Returns:
    - DataFrame containing the gene density (genes per megabase) for each genomic bin.
    """

    # active euchromatin (compartment a) is typically gene-rich. inactive heterochromatin (compartment b) is gene-poor.
    # count the number of transcription start sites that fall into each 100kb bin.
    starts = data['tss'].group_by(['chrom', 'gene_id']).agg(pl.col('tss').min())
    counts = starts.with_columns(((pl.col('tss') // res) * res).alias('start'))
    counts = counts.group_by(['chrom', 'start']).len()
    
    return data['bins'][res].select('chrom', 'start', 'end').join(
        counts, on=['chrom', 'start'], how='left').with_columns(
        (pl.col('len').fill_null(0) / (pl.col('end') - pl.col('start')) * 1e6)
        .alias('genes_per_mb')).select('chrom', 'start', 'end', 'genes_per_mb')


def compartments(data, params, force=False):
    """
    Compute the A/B compartment scores for genomic bins based on Hi-C data.

    Parameters:
    - data: Dictionary containing loaded genomic data, including Hi-C contact matrices and precomputed bins.
    - params: Parameters for compartment computation, including resolution, ignored diagonals, and other relevant settings.
    - force: Boolean indicating whether to force recomputation even if cached results exist.

    Returns:
    - DataFrame containing the compartment scores (E1 eigenvector) for each genomic bin.
    """
    # chromosomes fold into two massive distinct liquid phases. enhancers are usually in the active 'A' phase.
    # compute the pearson correlation matrix of the hi-c map. perform principal component analysis. 
    # the first eigenvector (e1) splits the genome into two groups (positive values and negative values).
    check_loaded(data, params)
    obj = data['objects'][params.comp_res]
    sig = signature([data['paths'][name] for name in ('mcool', 'gtf', 'sizes')],
                    res=params.comp_res, ignore_diags=params.ignore_diags, chroms=data['chroms'],
                    phase='minimum_transcript_tss_per_gene')
    prior = legacy(data, ['mcool', 'gtf', 'sizes'], {'compartment_resolution': params.comp_res,
                                                 'ignore_diags': params.ignore_diags})
    old = (prior[0] / f"compartments_{prior[1]['tracks']['compartment_cache_key']}.parquet") if prior else None

    def compute():
        phase = gene_phase(data, params.comp_res)
        
        # because eigenvectors are mathematically arbitrary (could be flipped), we force the positive values 
        # to align with regions of high gene density using the phasing_track.
        _, vectors = cooltools.eigs_cis(obj, phasing_track=pd.DataFrame(phase.to_dict(as_series=False)),
                                       view_df=make_view(obj, data['chroms']), n_eigs=3,
                                       ignore_diags=params.ignore_diags)
        return to_pl(vectors).join(phase, on=['chrom', 'start', 'end'], how='left')

    track = shared_track(data, 'compartments', sig, compute, old, force)
    scores = map_track(region_bins(data['regions'], data, params.comp_res), track,
                       'E1', 'compartment_e1').with_columns(
        pl.when(pl.col('compartment_e1') > 0).then(pl.lit('A'))
        .when(pl.col('compartment_e1') < 0).then(pl.lit('B')).otherwise(None).alias('compartment'))
        
    qc = track.filter(pl.col('E1').is_finite()).group_by('chrom').agg(
        pl.corr('E1', 'genes_per_mb', method='spearman').alias('phase_spearman'),
        pl.len().alias('valid_bins')).sort('chrom')
    return scores, track, qc


def local_score(data, params, chrom, center):
    """Compute a local interaction score for a specific genomic region.

    Parameters:
    - data: Dictionary containing loaded genomic data, including Hi-C contact matrices.
    - params: Parameters for local score computation, including resolution, local radius, and ignored diagonals.
    - chrom: Chromosome name of the target region.
    - center: Center position of the target region in base pairs.

    Returns:
    - Dictionary containing local interaction statistics, including raw contacts, valid pixels, balanced mean, nonzero fraction, and local start and end positions.
    """
    # some enhancers form highly interactive "hubs" in 3d space, making contacts with many nearby regions simultaneously.
    # slice out a tiny sub-matrix from the hi-c map centered directly on the enhancer. 
    # sum all the pixel values in that local grid to get a total interaction frequency score.
    obj = data['objects'][params.res]
    
    # convert physical distance (base pairs) to matrix coordinates (bins)
    radius = params.local_radius // params.res
    chrom_lo, chrom_hi = obj.extent(chrom)
    midpoint = chrom_lo + center // params.res
    
    # define matrix slicing bounds, ensuring we don't try to read past the end of the chromosome
    lo, hi = max(chrom_lo, midpoint - radius), min(chrom_hi, midpoint + radius + 1)
    
    raw = obj.matrix(balance=False)[lo:hi, lo:hi]
    balanced = obj.matrix(balance=True)[lo:hi, lo:hi]
    
    # filter out matrix diagonals (artifacts) and bins with no mapped data
    indices = np.arange(hi - lo)
    eligible = np.triu(np.abs(indices[:, None] - indices[None, :]) >= params.ignore_diags)
    eligible &= np.isfinite(balanced)
    
    count = int(eligible.sum())
    
    # compute the final hub statistics. 'nonzero_frac' tells us if the enhancer contacts EVERYTHING in the radius, or just a few specific points.
    return {'local_raw_contacts': int(raw[eligible].sum()), 'local_valid_pixels': count,
            'local_balanced_mean': float(balanced[eligible].mean()) if count else None,
            'local_nonzero_frac': float((raw[eligible] > 0).mean()) if count else None,
            'local_start': (lo - chrom_lo) * params.res,
            'local_end': min((hi - chrom_lo) * params.res, int(obj.chromsizes[chrom]))}


def density(data, params, force=False):
    """
    Compute the local interaction density for all genomic regions.

    Parameters:
    - data: Dictionary containing loaded genomic data, including Hi-C contact matrices and regions of interest.
    - params: Parameters for local score computation, including resolution, local radius, and ignored diagonals.
    - force: Boolean indicating whether to force recomputation even if cached results exist.

    Returns:
    - DataFrame containing local interaction statistics for each genomic region.
    """
    # loop over every enhancer -> run local_score function -> compile into dataframe
    check_loaded(data, params)
    sig = region_sig(data, mcool=data['loaded']['mcool'], res=params.res,
                     radius=params.local_radius, ignore_diags=params.ignore_diags)

    def compute():
        memo, rows = {}, []
        prior = legacy(data, ['mcool'], {'resolution': params.res, 'local_radius': params.local_radius,
                                       'ignore_diags': params.ignore_diags})
        if prior and not force:
            old = pl.read_parquet(prior[0] / 'region_features.parquet')
            for row in old.iter_rows(named=True):
                midpoint = ((row['start'] + row['end']) // 2) // params.res
                memo[(row['chrom'], midpoint)] = {name: value for name, value in row.items()
                                                 if name.startswith('local_')}
                                                 
        for index, region in enumerate(data['regions'].iter_rows(named=True)):
            center = (region['start'] + region['end']) // 2
            location = (region['chrom'], center // params.res)
            
            if location not in memo:
                memo[location] = local_score(data, params, region['chrom'], center)
                
            rows.append({'region_id': region['region_id'], **memo[location]})
            
            if index % 3000 == 0:
                print(f'local density: {index}/{data["regions"].height}')
        return pl.DataFrame(rows)

    return cache(data['cache'] / 'density.parquet', sig, compute, force)


def combine(data, *tables):
    features = data['regions']
    for table in tables:
        values = table.drop([name for name in ('chrom', 'start', 'end') if name in table.columns])
        features = features.join(values, on='region_id', how='left', validate='1:1')
        
    result = data['members'].join(features.drop('chrom', 'start', 'end'), on='region_id',
                                  how='left', validate='m:1').sort(['bed_set', 'chrom', 'start'])
                                  
    if result.height != data['members'].height:
        raise AssertionError('lost or duplicated set membership')
    return result


METRICS = {
    'ctcf_distance_bp': ('nearest CTCF peak (bp)', True),
    'tss_distance_bp': ('nearest TSS (bp)', True),
    'prom_distance_bp': ('nearest promoter (bp)', True),
    'left_tss_distance_bp': ('left TSS (bp)', True),
    'right_tss_distance_bp': ('right TSS (bp)', True),
    'tss_mid_delta_bp': ('TSS minus enhancer midpoint (bp)', False),
    'insulation_log2': ('insulation log2', False),
    'boundary_distance_bp': ('nearest boundary (bp)', True),
    'boundary_strength': ('boundary strength', False),
    'compartment_e1': ('compartment E1', False),
    'local_balanced_mean': ('local balanced contact mean', False),
    'local_raw_contacts': ('local raw contacts', True),
    'local_nonzero_frac': ('local occupied-pixel fraction', False),
    'local_valid_pixels': ('local valid pixels', False),
    'insulation_log2_valid_frac': ('insulation valid coverage', False),
    'compartment_e1_valid_frac': ('compartment valid coverage', False),
}


def distribution(result, metric, order, mode='ecdf', log_counts=True, out=None):
    if mode not in ('ecdf', 'hist'):
        raise ValueError('mode must be ecdf or hist')
        
    label, count = METRICS[metric]
    transform = count and log_counts
    values = result[metric].cast(pl.Float64).to_numpy()
    
    # filter out missing data to prevent plot breakage
    all_valid = values[np.isfinite(values)]
    
    # biology counts (like distance in bp) span massive ranges (from 0 to 10,000,000). 
    # applying a log10 transformation compresses the scale so the plot is readable. 
    # we add 1 before taking the log to handle instances where the distance is exactly 0.
    if transform:
        all_valid = np.log10(1 + all_valid)
        label = f'log10(1 + {label})'
        
    edges = np.histogram_bin_edges(all_valid, bins=40) if len(all_valid) else np.linspace(0, 1, 41)
    if metric.endswith('_frac'):
        edges = np.linspace(0, 1, 41)
        
    fig, axes = plt.subplots(1, len(order), figsize=(14, 3.5), sharex=True, sharey=True,
                             squeeze=False, constrained_layout=True)
    colors = ['#248260', '#206d95', '#c67c23', '#b4344b']
    
    for index, (axis, name) in enumerate(zip(axes[0], order)):
        group = result.filter(pl.col('bed_set') == name)
        raw = group[metric].cast(pl.Float64).to_numpy()
        finite = raw[np.isfinite(raw)]
        data = np.log10(1 + finite) if transform else finite
        
        if len(data):
            if mode == 'ecdf':
                ordered = np.sort(data)
                axis.step(np.r_[edges[0], ordered, edges[-1]],
                          np.r_[0, np.arange(1, len(data) + 1) / len(data), 1],
                          where='post', color=colors[index % len(colors)], linewidth=1.5)
            else:
                axis.hist(data, bins=edges, weights=np.ones(len(data)) / len(data),
                          color=colors[index % len(colors)], alpha=0.8)
                          
        axis.set_title(name)
        axis.text(0.03, 0.97, f'n={len(data):,}\nmissing={len(raw)-len(data):,}\nzero={int((finite == 0).sum()):,}',
                  transform=axis.transAxes, va='top', fontsize=8,
                  bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.85, 'pad': 2})
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_xlim(edges[0], edges[-1])
        
        if metric == 'tss_mid_delta_bp':
            axis.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
            
    axes[0, 0].set_ylabel('cumulative fraction' if mode == 'ecdf' else 'fraction of valid regions')
    if mode == 'ecdf':
        axes[0, 0].set_ylim(0, 1.02)
        
    fig.supxlabel(label)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f'{metric}_{mode}.png', dpi=140)
    return fig


def compartment_plot(result, order, out=None):
    fig, axes = plt.subplots(1, len(order), figsize=(14, 3.5), sharey=True,
                             squeeze=False, constrained_layout=True)
    for axis, name in zip(axes[0], order):
        group = result.filter(pl.col('bed_set') == name)
        labels = group['compartment'].fill_null('unassigned')
        counts = np.array([(labels == label).sum() for label in ('A', 'B', 'unassigned')])
        axis.bar(['A', 'B', 'unassigned'], counts / max(group.height, 1),
                 color=['#248260', '#b4344b', '#999999'])
        axis.set_title(f'{name} (n={group.height:,})')
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_ylim(0, 1)
        
    axes[0, 0].set_ylabel('fraction of all regions')
    fig.supxlabel('putative compartment; gene-density phasing')
    
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(out) / 'compartment_labels.png', dpi=140)
    return fig


def describe(result, order):
    rows = []
    for name in order:
        subset = result.filter(pl.col('bed_set') == name)
        for metric in METRICS:
            values = subset[metric].cast(pl.Float64).to_numpy()
            valid = values[np.isfinite(values)]
            
            # pull out the 25th percentile, median (50th), and 75th percentile of the distribution
            quantiles = np.quantile(valid, [0.25, 0.5, 0.75]) if len(valid) else [None] * 3
            rows.append({'bed_set': name, 'statistic': metric, 'n_total': subset.height,
                         'n_valid': len(valid), 'n_missing': subset.height - len(valid),
                         'n_zero': int((valid == 0).sum()),
                         'mean': float(valid.mean()) if len(valid) else None,
                         'q25': quantiles[0], 'median': quantiles[1], 'q75': quantiles[2]})
    return pl.DataFrame(rows)


def storage(root):
    paths = list(Path(root).rglob('*'))
    rows = [{'directory': str(folder),
             'files': sum(path.is_file() for path in folder.rglob('*')),
             'size_mb': sum(path.stat().st_size for path in folder.rglob('*') if path.is_file()) / 1e6}
            for folder in sorted({path for path in paths if path.parent == Path(root) and path.is_dir()})]
    return pl.DataFrame(rows)


def prime(data, params):
    _, ins_track, _ = insulation(data, params)
    _, comp_track, _ = compartments(data, params)
    return {'insulation_bins': ins_track.height, 'compartment_bins': comp_track.height}