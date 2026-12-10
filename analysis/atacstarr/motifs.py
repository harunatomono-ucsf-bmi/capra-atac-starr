"""
TF footprints at the silencers near the genes of a gene set: a Fisher's exact test per (gene set, TF).

**The question.** For one TF and one gene set: among the genes that have a silencer next to their TSS, do more of the set's
genes have a silencer with the TF's footprint than the genes outside the set?

**The table.** The universe is the genes with at least one silencer (an ATAC-STARR silent region) within `WINDOW` bp up or
downstream of the canonical TSS (a silencer partly inside counts). One axis of the 2 x 2 table is the gene set (in / not in
the set). The other axis is the TF: yes if any of the gene's proximal silencers overlaps a footprinted region with a footprint
of the TF. The footprints are the calls of `data/tf-footprinting/*-pval.bed` (ATAC footprinting scanned with the JASPAR
motifs, one row per (footprinted region, TF)); the shuffled-sequence background only decided which footprints were called,
so each (gene, TF) is a plain yes / no. This is footprinting, not de novo motif finding: a footprint is a protected
(bound-looking) stretch whose sequence matches the TF's motif.

**The test.** For a gene set of n genes (among the universe) and a TF with the footprint at K of the N genes, a genes of the
set have it. The one-sided Fisher's exact (hypergeometric) p-value is the probability that a random set of n genes would have
a or more of them with the footprint; `odds` is the odds of the footprint in the set over its odds in the other genes. The
FDR is Benjamini-Hochberg across all the tests of one call.

**Read with care.**
- A footprinted region must overlap a silencer to count, and the footprinted regions are mostly active-type (about 2% overlap
  an HH silent region), so a gene without a footprint mostly has no footprint data at its silencers rather than a
  footprint-free silencer: the footprints are a sparse sample of the TFs at the silencers.
- A silencer that is longer / overlaps more footprinted sequence has more chances of a footprint, whatever the TF, and a
  gene with several silencers has more chances too. `footprints_per_gene` (the mean number of TFs footprinted at the genes of
  the set) against the mean of all genes tells whether a set is like that.
- ~5,500 genes are in a set at best, nested GO terms share genes, and JASPAR motifs of one family (ETS, KLF/SP, IRF, FOS/JUN)
  share footprints: count a family once. Test a short list of sets chosen beforehand.
"""
import numpy as np
import polars as pl
from scipy import stats

from .config import DATA
from .genesets import _canonical_tss

MOTIF_HITS = DATA / 'tf-footprinting' / 'GM12878_1.8-JASPAR_0.05-pval.bed'
WINDOW = 500  # bp up and downstream of the TSS (as the density scores)
PSEUDOCOUNT = 1e-4  # added to each cell of the 2 x 2 table for the odds, only so that a zero cell does not divide by zero


def load_motif_hits(path=MOTIF_HITS):
    """(regions, hits): the footprinted regions (region_id, chrom, start, end) and their motif hits (region_id, motif; the TF, e.g. 'IRF1_MA0050.2')."""
    table = pl.read_csv(path, separator='\t').filter(~pl.col('shuf'))  # the file only holds the real sequences
    parts = pl.col('region_id').str.split(':')
    regions = (table.select('region_id').unique(maintain_order=True)
               .with_columns(chrom=parts.list.get(0), start=parts.list.get(1).str.split('-').list.get(0).cast(pl.Int64),
                             end=parts.list.get(1).str.split('-').list.get(1).cast(pl.Int64)))
    return regions, table.select('region_id', pl.col('TF').alias('motif')).unique()


def gene_footprint_matrix(silencers, regions, hits, tss, window=WINDOW):
    """
    (genes, motifs, matrix, near): the boolean gene x TF table of the silencers near the genes' TSSs. a gene is a canonical
    TSS; its proximal silencers are the silencer intervals (chrom, start, end) within `window` bp of it (partly inside
    counts). the gene is in the table if it has at least one, and has the footprint of a TF if a footprinted region that
    overlaps one of its proximal silencers has a hit for it (any of the silencers is enough). a gene name with several
    canonical TSSs has a footprint if any of them does. `near` = (gene, silencer) pairs, for counting.
    """
    sites = _canonical_tss(tss)
    near = (sites.join(silencers.select('chrom', pl.col('start').alias('s_start'), pl.col('end').alias('s_end')), on='chrom')
            .filter((pl.col('s_start') < pl.col('pos') + window) & (pl.col('s_end') > pl.col('pos') - window))
            .select('gene', 'chrom', 's_start', 's_end').unique())
    overlap = (near.select('chrom', 's_start', 's_end').unique().join(regions, on='chrom')
               .filter((pl.col('start') < pl.col('s_end')) & (pl.col('end') > pl.col('s_start')))
               .select('chrom', 's_start', 's_end', 'region_id').unique())
    genes = sorted(near['gene'].unique().to_list())
    motifs = sorted(hits['motif'].unique().to_list())
    gene_index = {g: i for i, g in enumerate(genes)}
    motif_index = {m: j for j, m in enumerate(motifs)}
    pairs = near.join(overlap, on=['chrom', 's_start', 's_end']).join(hits, on='region_id').select('gene', 'motif').unique()
    matrix = np.zeros((len(genes), len(motifs)), dtype=bool)
    matrix[[gene_index[g] for g in pairs['gene']], [motif_index[m] for m in pairs['motif']]] = True
    return genes, motifs, matrix, near


def gene_sets_from_table(table, gene_sets):
    """{library: {term: genes}} of the rows (library, term) of a GSEA table, e.g. the significant sets of a heatmap, to test only those."""
    out = {}
    for library, term in table.select('library', 'term').unique(maintain_order=True).iter_rows():
        out.setdefault(library, {})[term] = gene_sets[library][term]
    return out


def motif_set_enrichment(gene_sets, genes, motifs, matrix, min_genes=15, max_genes=500, min_hits=3):
    """
    Fisher's exact test (one-sided: more genes with the TF footprint than the other genes) of every TF motif in every gene set
    ({library: {term: genes}}, genes outside the universe `genes` ignored, sets of min_genes to max_genes kept). one row per (library,
    term, motif) with: genes (in the set), with_hit (of them with the motif), set_rate (with_hit / genes), background_rate
    (all genes of the universe with the footprint), odds (set odds / other genes' odds, PSEUDOCOUNT added to each count), p, fdr
    (Benjamini-Hochberg over all the rows), footprints_per_gene (the mean number of TFs footprinted at the set's genes). only the pairs with at
    least `min_hits` genes with the motif are tested. sorted by fdr.
    """
    index = {g: i for i, g in enumerate(genes)}
    labels, columns = [], []
    for library, terms in gene_sets.items():
        for term, members in terms.items():
            rows = sorted({index[g] for g in members if g in index})
            if min_genes <= len(rows) <= max_genes:
                column = np.zeros(len(genes), dtype=bool)
                column[rows] = True
                labels.append((library, term))
                columns.append(column)
    if not labels:
        raise ValueError('no gene set of the right size among the genes with a proximal silencer')
    members = np.column_stack(columns).astype(float)
    hit = matrix.astype(float)
    with_hit = members.T @ hit  # (sets x motifs)
    size = members.sum(axis=0)
    total = hit.sum(axis=0)  # genes with the motif, per motif
    n_genes = len(genes)
    footprints_per_gene = members.T @ matrix.sum(axis=1).astype(float) / size
    rows = []
    for s, (library, term) in enumerate(labels):
        keep = np.flatnonzero(with_hit[s] >= min_hits)
        if not len(keep):
            continue
        a, k, n = with_hit[s, keep], total[keep], size[s]
        p = stats.hypergeom.sf(a - 1, n_genes, k, n)
        e = PSEUDOCOUNT
        odds = ((a + e) * (n_genes - n - k + a + e)) / ((n - a + e) * (k - a + e))
        rows.append(pl.DataFrame({'library': library, 'term': term, 'motif': [motifs[j] for j in keep], 'genes': int(n),
                                  'with_hit': a.astype(int), 'set_rate': a / n, 'background_rate': k / n_genes, 'odds': odds, 'p': p,
                                  'footprints_per_gene': footprints_per_gene[s]}, schema_overrides={'library': pl.String, 'term': pl.String}))
    if not rows:
        raise ValueError(f'no (gene set, TF) pair with at least {min_hits} genes with the footprint: lower min_hits')
    table = pl.concat(rows).sort('p', descending=True)
    # Benjamini-Hochberg: p * tests / rank, made monotone from the largest p down
    tests = table.height
    table = table.with_columns(q=pl.col('p') * tests / (tests - pl.int_range(pl.len())))
    return table.with_columns(fdr=pl.col('q').cum_min().clip(upper_bound=1.0)).drop('q').sort('fdr', 'p')
