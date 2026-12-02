"""
reference tracks (hg38, autosomes): chromosome sizes, centromeres, ENCODE cCREs, GENCODE TSSs, the mappable
space and the GM12878 hi-c insulation / TAD boundaries. slow ones are cached as parquet (see cache.py).
"""
import bioframe
import cooler
import cooltools
import polars as pl

from .cache import cache_key, cached_parquet, file_stamp
from .config import (CACHE_HIC, CACHE_REF, CCRE_BED, CCRE_CLASSES, CHROM_SIZES, CHROMS, CYTOBAND, GTF, HIC_RES,
                     HIC_WEIGHT, INS_WINDOW, MAPPABLE_BED, MCOOL, NPROC, TSS_GENE_TYPES)
from .intervals import merge_intervals


def load_chrom_sizes(path=CHROM_SIZES, chroms=CHROMS):
    """chromosome lengths as a {chrom: size} dict."""
    sizes = pl.read_csv(path, separator='\t', has_header=False, new_columns=['chrom', 'size'])
    return dict(sizes.filter(pl.col('chrom').is_in(chroms)).iter_rows())


def load_centromeres(path=CYTOBAND, chroms=CHROMS):
    """centromere span per chromosome from the ucsc cytoband 'acen' bands."""
    bands = pl.read_csv(path, separator='\t', has_header=False,
                        new_columns=['chrom', 'start', 'end', 'band', 'stain'])
    return (bands.filter(pl.col('stain') == 'acen', pl.col('chrom').is_in(chroms))
            .group_by('chrom').agg(pl.col('start').min(), pl.col('end').max()).sort('chrom'))


def load_ccres(path=CCRE_BED, chroms=CHROMS):
    """encode cCREs with accession and classification (PLS, pELS, dELS, CA-CTCF, ...)."""
    raw = pl.read_csv(path, separator='\t', has_header=False, infer_schema_length=0)
    return (raw.select(pl.nth(0).alias('chrom'), pl.nth(1).cast(pl.Int64).alias('start'),
                       pl.nth(2).cast(pl.Int64).alias('end'), pl.nth(3).alias('accession'),
                       pl.nth(9).alias('ccre_class'))
            .filter(pl.col('chrom').is_in(chroms)))


def ccre_subset(ccres, feature):
    """cCREs belonging to one feature in CCRE_CLASSES (e.g. 'promoter' -> PLS)."""
    return ccres.filter(pl.col('ccre_class').is_in(CCRE_CLASSES[feature]))


def load_tss(path=GTF, gene_types=TSS_GENE_TYPES, chroms=CHROMS, force=False):
    """1bp transcript TSS intervals from the gencode gtf (cached); canonical = the TSS of a gene's Ensembl_canonical transcript."""
    def compute():
        gtf = pl.read_csv(path, separator='\t', has_header=False, comment_prefix='#', quote_char=None,
                          new_columns=['chrom', 'source', 'feature', 'start', 'end', 'score', 'strand',
                                       'frame', 'attr'])
        tx = (gtf.filter(pl.col('feature') == 'transcript', pl.col('chrom').is_in(chroms))
              .with_columns(pl.col('attr').str.extract(r'gene_type "([^"]+)"').alias('gene_type'),
                            pl.col('attr').str.extract(r'gene_name "([^"]+)"').alias('gene_name'),
                            pl.col('attr').str.contains('tag "Ensembl_canonical"').alias('canonical')))
        if gene_types:
            tx = tx.filter(pl.col('gene_type').is_in(gene_types))
        # gtf is 1-based closed; tss is 'start' on + and 'end' on -, converted to 0-based
        tss = pl.when(pl.col('strand') == '+').then(pl.col('start')).otherwise(pl.col('end')) - 1
        # canonical transcripts first, so a TSS shared by several transcripts keeps the canonical one's gene and flag
        return (tx.select('chrom', tss.alias('start'), (tss + 1).alias('end'), 'strand', 'gene_name', 'gene_type', 'canonical')
                .sort('canonical', descending=True, maintain_order=True)
                .unique(['chrom', 'start', 'strand'], keep='first', maintain_order=True).sort('chrom', 'start'))

    tag = 'all' if not gene_types else '_'.join(gene_types)
    key = cache_key(gtf=file_stamp(path), gene_types=gene_types, chroms=chroms, columns='with_canonical')
    return cached_parquet(CACHE_REF / f'gencode_v38_transcript_tss_{tag}.parquet', key, compute, force)


def load_mappable(path=MAPPABLE_BED, chroms=CHROMS, force=False):
    """merged mappable space from the overlapping 50bp tiling bins (cached)."""
    def compute():
        tiles = (pl.scan_csv(path, separator='\t', has_header=False, new_columns=['chrom', 'start', 'end', 'name'])
                 .select('chrom', 'start', 'end').filter(pl.col('chrom').is_in(chroms)).collect())
        return merge_intervals(tiles)

    key = cache_key(bed=file_stamp(path), chroms=chroms)
    return cached_parquet(CACHE_REF / 'mappable_50bp_tiling_bins_map_filt_3bp_merged.parquet', key, compute, force)


def load_insulation(mcool=MCOOL, res=HIC_RES, window=INS_WINDOW, weight=HIC_WEIGHT, chroms=CHROMS,
                    nproc=NPROC, force=False):
    """genome-wide cooltools insulation track with boundary calls and strengths (cached)."""
    def compute():
        clr = cooler.Cooler(f'{mcool}::resolutions/{res}')
        view = bioframe.make_viewframe({c: int(clr.chromsizes[c]) for c in chroms})
        ins = cooltools.insulation(clr, [window], view_df=view, clr_weight_name=weight, nproc=nproc, verbose=False)
        return (pl.from_pandas(ins[['chrom', 'start', 'end', 'is_bad_bin', f'log2_insulation_score_{window}',
                                    f'boundary_strength_{window}', f'is_boundary_{window}']])
                .rename({f'log2_insulation_score_{window}': 'log2_insulation',
                         f'boundary_strength_{window}': 'boundary_strength',
                         f'is_boundary_{window}': 'is_boundary'})
                .with_columns(pl.col('chrom').cast(pl.String), pl.col('start', 'end').cast(pl.Int64)))

    key = cache_key(mcool=file_stamp(mcool), res=res, window=window, weight=weight, chroms=chroms)
    name = f'insulation_res{res // 1000}kb_window{window // 1000}kb_{weight}.parquet'
    return cached_parquet(CACHE_HIC / name, key, compute, force)


def load_references(force=False):
    """all genome reference tracks in one dict, reusing caches where available."""
    insulation = load_insulation(force=force)
    return {
        'chrom_sizes': load_chrom_sizes(),
        'centromeres': load_centromeres(),
        'ccres': load_ccres(),
        'tss': load_tss(force=force),
        'mappable': load_mappable(force=force),
        'insulation': insulation,
        'boundaries': insulation.filter(pl.col('is_boundary')).select('chrom', 'start', 'end', 'boundary_strength'),
    }
