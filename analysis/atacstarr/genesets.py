r"""
gene-set analysis (GO / MSigDB)

Gene-set methods work on **genes**, not TSSs, so every gene gets one score: the active-vs-silent `log2ratio` (`density_table`, window `SCORE_DISTANCE`) at the TSS of its canonical transcript (GENCODE `Ensembl_canonical`). $>0$: more enhancer-like density around the gene's TSS, $<0$ more silencer-like. A gene name that has two different canonical TSSs keeps the one with the larger $|\text{score}|$.

**Which genes are scored.** Genes with no covered bin (active or silent) within the scoring window have nothing to compare; they would all sit at the same score and be ranked arbitrarily, so they are left out (`min_covered=1`). The genes that remain are the *universe* of the analysis: GSEA ranks only them, and the over-representation test uses them as the background, so a term is not 'enriched' just because its genes are more likely to have a region nearby.

**Gene sets** (`GENE_SET_LIBRARIES`, loaded by `load_gene_sets` as `{library: {term: [genes]}}`). Each entry can be an Enrichr library name (`gseapy.get_library_name()` lists the 230 of them: GO biological process / molecular function / cellular component, KEGG, Reactome, WikiPathways, MSigDB Hallmark, ...; downloaded on first use, needs internet), the path of a `.gmt` file (e.g. MSigDB collections downloaded from gsea-msigdb.org), or a dict `{term: [genes]}`. Every library is analysed on its own, so FDRs are within a library.

**GSEA (`gene_set_gsea`, gseapy `prerank`).** Ranks every scored gene by score (`rank_genes`), no cutoff. For each gene set the running-sum statistic walks down the ranking, up (weighted by $|\text{score}|$) at members and down at non-members; ES is its largest excursion. The NES is the ES normalized by permuting gene labels (1000 permutations) and the FDR is across the sets of a library. $\text{NES}>0$: the set's genes sit at the enhancer-like end of the ranking, $\text{NES}<0$ at the silencer-like end. Sets of 15 to 500 genes (after intersecting with the scored genes) are tested.

**Ties.** The scores come from counts of 10 bp bins, so many genes share exactly the same score (about 74% of them: e.g. every gene whose 101 bins are all covered by one group, and none by the other, gets the same extreme value). GSEA needs an order, and an arbitrary one (the order of the input table is chromosomal) could put clustered gene families together. `rank_genes` therefore breaks ties **at random** (seeded), and subtracts $10^{-9}$ per rank so that tools that re-sort by score keep exactly this order; the weights change by less than $10^{-5}$. Change `seed` to see how much the results depend on the tie order.

**Over-representation (`gene_set_ora`, gseapy `enrich`).** Needs a list: the genes with score $\ge$ `min_abs` (enhancer-like) or $\le -$`min_abs` (silencer-like), tested separately against the background above with a one-sided Fisher exact test and Benjamini-Hochberg FDR per library. The cutoff (default 1 = a two-fold difference) is arbitrary, which is why GSEA is the primary result and this is a cross-check.

**Visualizations** (they only read the tables, so they can be re-run without re-running the analysis): `plot_term_bars` (NES / FDR bars), `plot_gsea_table` (the fgsea `plotGseaTable` layout: one row per gene set with a barcode of its genes along the ranking, NES and FDR), `plot_enrichment_map` (gene sets as nodes, linked when they share genes, colored by NES), `plot_term_dots` (dot plot of over-representation).

**Read with care.** The score is a local density difference at one TSS, driven by few bins for many genes, and by how promoter-like the region is: housekeeping genes have open promoters, so gene sets such as translation or mitochondrial genes can rank high for reasons unrelated to silencing.
"""
import re
from pathlib import Path

import gseapy as gp
import polars as pl

# gene-set analysis of the per-gene active-vs-silent score
# Enrichr library names, .gmt paths or {term: [genes]} dicts, or a {label: source} dict; see load_gene_sets
GENE_SET_LIBRARIES = ['GO_Biological_Process_2023', 'GO_Molecular_Function_2023', 'KEGG_2021_Human', 'MSigDB_Hallmark_2020']


def canonical_gene_scores(tss_table, tss, pair, min_covered=1):
    """
    one score per gene: the log2ratio of pair = (active, silent) from density_table at the TSS of the gene's canonical
    transcript (tss = refs['tss'], which flags canonical TSSs). genes with fewer than min_covered covered bins (active +
    silent) within the scoring window are dropped: with nothing to compare they would all tie. a gene name with two
    canonical TSSs keeps the one with the larger |score|. returns gene, chrom, pos, score, covered_active,
    covered_silent, mappable_bins, sorted from most enhancer-like (score > 0) to most silencer-like.
    """
    active, silent = pair
    canonical = (tss.filter(pl.col('canonical'), pl.col('gene_name').is_not_null())
                 .select('chrom', pl.col('start').alias('pos'), pl.col('gene_name').alias('gene'))
                 .unique(['chrom', 'pos'], keep='first', maintain_order=True))
    return (tss_table.join(canonical, on=['chrom', 'pos'])
            .select('gene', 'chrom', 'pos', pl.col(f'log2ratio:{active}/{silent}').alias('score'),
                    pl.col(f'covered:{active}').alias('covered_active'), pl.col(f'covered:{silent}').alias('covered_silent'),
                    'mappable_bins')
            .filter(pl.col('covered_active') + pl.col('covered_silent') >= min_covered)
            .sort(pl.col('score').abs(), descending=True).unique('gene', keep='first', maintain_order=True)
            .sort('score', descending=True))


def load_gene_sets(sources=GENE_SET_LIBRARIES):
    """
    {library: {term: [genes]}} from a list of sources (labelled by their name / file name) or a {label: source} dict.
    a source is an Enrichr library name (gseapy.get_library_name() lists them; downloaded), the path of a .gmt file, or
    an already loaded {term: [genes]} dict.
    """
    if not isinstance(sources, dict):
        sources = {Path(s).stem if str(s).endswith('.gmt') else s: s for s in sources}
    return {label: source if isinstance(source, dict)
            else gp.read_gmt(source) if str(source).endswith('.gmt') else gp.get_library(source)
            for label, source in sources.items()}


def rank_genes(scores, seed=0):
    """
    the gene ranking GSEA uses, from the highest score (most enhancer-like) to the lowest: gene, score, rank_score.
    the scores are discrete (counts of 10bp bins), so most genes tie: ties are broken at random (seeded), not in the
    chromosomal order of the table. rank_score is score minus 1e-9 per position, so a tool that re-sorts by it keeps
    exactly this order (the weights change by < 1e-5).
    """
    return (scores.select('gene', 'score').sample(fraction=1.0, shuffle=True, seed=seed)
            .sort('score', descending=True, maintain_order=True)
            .with_columns((pl.col('score') - pl.int_range(pl.len()) * 1e-9).alias('rank_score')))


def gene_set_gsea(ranked, gene_sets, permutations=1000, min_size=15, max_size=500, seed=0, threads=4):
    """
    preranked GSEA (gseapy) of rank_genes(...) against load_gene_sets(...), one library at a time: every gene ranked by
    its score, no cutoff. one row per gene set: library, term, es, nes (> 0: the set's genes are at the enhancer-like end,
    < 0 at the silencer-like end), p, fdr (across the sets of the library), size and hits (genes of the set in the ranking /
    in its leading edge), lead_genes, direction. sorted by fdr, then |nes|.
    """
    series = ranked.to_pandas().set_index('gene')['rank_score']
    num = lambda c: pl.col(c).cast(pl.Float64)
    parts = []
    for library, sets in gene_sets.items():
        res = gp.prerank(rnk=series, gene_sets=sets, permutation_num=permutations, min_size=min_size, max_size=max_size,
                         seed=seed, threads=threads, outdir=None, no_plot=True, verbose=False).res2d
        parts.append(pl.from_pandas(res).select(
            pl.lit(library).alias('library'), pl.col('Term').alias('term'), num('ES').alias('es'), num('NES').alias('nes'),
            num('NOM p-val').alias('p'), num('FDR q-val').alias('fdr'),
            pl.col('Tag %').str.split('/').list.get(1).cast(pl.Int64).alias('size'),
            pl.col('Tag %').str.split('/').list.get(0).cast(pl.Int64).alias('hits'), pl.col('Lead_genes').alias('lead_genes')))
    return (pl.concat(parts)
            .with_columns(pl.when(pl.col('nes') > 0).then(pl.lit('enhancer-like')).otherwise(pl.lit('silencer-like'))
                          .alias('direction'))
            .sort('fdr', pl.col('nes').abs(), descending=[False, True]))


def gene_set_ora(scores, gene_sets, direction='enhancer-like', min_abs=1.0):
    """
    over-representation test (gseapy enrich, one-sided Fisher exact + Benjamini-Hochberg per library) of the genes with
    score >= min_abs (direction='enhancer-like') or <= -min_abs ('silencer-like'). the background is every gene in
    `scores`, so a term is not enriched merely because its genes tend to have a region nearby. one row per gene set:
    library, term, overlap (genes of the set in the list), set_size (in the background), p, fdr, odds_ratio, genes;
    sorted by fdr, then p.
    """
    if direction not in ('enhancer-like', 'silencer-like'):
        raise ValueError("direction must be 'enhancer-like' or 'silencer-like'")
    chosen = scores.filter(pl.col('score') >= min_abs if direction == 'enhancer-like' else pl.col('score') <= -min_abs)
    genes, background = chosen['gene'].to_list(), scores['gene'].to_list()
    parts = []
    for library, sets in gene_sets.items():
        res = gp.enrich(gene_list=genes, gene_sets=sets, background=background, outdir=None, no_plot=True,
                        verbose=False).results
        parts.append(pl.from_pandas(res).with_columns(pl.lit(library).alias('library')))
    return (pl.concat(parts)
            .select('library', pl.col('Term').alias('term'),
                    pl.col('Overlap').str.split('/').list.get(0).cast(pl.Int64).alias('overlap'),
                    pl.col('Overlap').str.split('/').list.get(1).cast(pl.Int64).alias('set_size'),
                    pl.col('P-value').cast(pl.Float64).alias('p'), pl.col('Adjusted P-value').cast(pl.Float64).alias('fdr'),
                    pl.col('Odds Ratio').cast(pl.Float64).alias('odds_ratio'), pl.col('Genes').alias('genes'))
            .with_columns(pl.lit(direction).alias('direction'))
            .sort('fdr', 'p'))


def select_terms(table, x, top=10, fdr=0.25):
    """the gene sets with fdr <= `fdr`, then the `top` of each direction ranked by fdr, then |x| (the term plots share this)."""
    keep = (table.filter(pl.col('fdr') <= fdr).sort('fdr', pl.col(x).abs(), descending=[False, True])
            .group_by('direction', maintain_order=True).head(top))
    if keep.is_empty():
        raise ValueError(f'no gene set with fdr <= {fdr}: raise `fdr`, or look at the table')
    return keep


def term_label(term, max_label=60):
    """term without its trailing GO id, shortened to max_label characters."""
    term = re.sub(r'\s*\(GO:\d+\)$', '', term)
    return term if len(term) <= max_label else term[:max_label - 1] + '…'
