r"""
gene-set analysis (GO / MSigDB)

Gene-set methods work on **genes**, not TSSs, so every gene gets one score: the active-vs-silent `log2ratio` (`density_table`, window `SCORE_DISTANCE`) at the TSS of its canonical transcript (GENCODE `Ensembl_canonical`). $>0$: more enhancer-like density around the gene's TSS, $<0$ more silencer-like. A gene name that has two different canonical TSSs keeps the one with the larger $|\text{score}|$.

**Which genes are scored.** Genes with no covered bin (active or silent) within the scoring window have nothing to compare; they would all sit at the same score and be ranked arbitrarily, so they are left out (`min_covered=1`). The genes that remain are the *universe* of the analysis: GSEA ranks only them, and the over-representation test uses them as the background, so a term is not 'enriched' just because its genes are more likely to have a region nearby.

**Gene sets** (`GENE_SET_LIBRARIES`, loaded by `load_gene_sets` as `{library: {term: [genes]}}`). Each entry can be an Enrichr library name (`gseapy.get_library_name()` lists the 230 of them: GO biological process / molecular function / cellular component, KEGG, Reactome, WikiPathways, MSigDB Hallmark, ...; downloaded on first use, needs internet), the path of a `.gmt` file (e.g. MSigDB collections downloaded from gsea-msigdb.org), or a dict `{term: [genes]}`. Every library is analysed on its own, so FDRs are within a library.

**GSEA (`gene_set_gsea`, gseapy `prerank`).** Ranks every scored gene by score (`rank_genes`), no cutoff. For each gene set the running-sum statistic walks down the ranking, up (weighted by $|\text{score}|$) at members and down at non-members; ES is its largest excursion. The NES is the ES normalized by permuting gene labels (1000 permutations) and the FDR is across the sets of a library. $\text{NES}>0$: the set's genes sit at the enhancer-like end of the ranking, $\text{NES}<0$ at the silencer-like end. Sets of 15 to 500 genes (after intersecting with the scored genes) are tested.

**Ties.** The scores come from counts of 10 bp bins, so many genes share exactly the same score (about 74% of them: e.g. every gene whose 101 bins are all covered by one group, and none by the other, gets the same extreme value). GSEA needs an order, and an arbitrary one (the order of the input table is chromosomal) could put clustered gene families together. `rank_genes` therefore breaks ties **at random** (seeded), and subtracts $10^{-9}$ per rank so that tools that re-sort by score keep exactly this order; the weights change by less than $10^{-5}$. Change `seed` to see how much the results depend on the tie order.

**Nested libraries (`collapse_gene_sets`, fgsea's `collapsePathways`).** GO terms form a hierarchy, so a term and its parents share most of their genes and all come up together. For GO, the significant sets of each direction (fdr <= 0.25) are visited from the smallest p; a set not yet explained is a *main pathway*, and every other candidate is re-tested with the main pathway's genes removed from it: if its enrichment disappears (p >= 0.05) it is explained by (collapsed into) the main pathway, listed in the `parent` column, otherwise it is an independent signal and stays a candidate. `main` is False for the explained sets; the plots show the main ones.\n\n**Most specific sets (`most_specific_gene_sets`).** The opposite choice to collapsing, for maps and summaries: among the significant sets of a nested library and direction, drop every set that has a significant descendant (a smaller set whose genes, >= 90%, lie inside it), so only the deepest term of each branch remains.\n\n**One group against the genome (`canonical_group_scores`).** The same pipeline for one region group instead of the active-vs-silent contrast: the score is the group's own log2 enrichment around the canonical TSS (0 = the density expected from a uniform genome-wide distribution), and `gene_set_gsea(..., labels=('enriched', 'depleted'))` asks which gene sets have more (NES > 0) or fewer (NES < 0) of the group's regions near their TSSs than expected. Unlike the contrast, genes without any region of the group nearby are kept (they are the depleted end), so the universe is every gene with mappable bins in the window.\n\n**Over-representation (`gene_set_ora`, gseapy `enrich`).** Needs a list: the genes with score $\ge$ `min_abs` (enhancer-like) or $\le -$`min_abs` (silencer-like), tested separately against the background above with a one-sided Fisher exact test and Benjamini-Hochberg FDR per library. The cutoff (default 1 = a two-fold difference) is arbitrary, which is why GSEA is the primary result and this is a cross-check.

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


def _canonical_tss(tss):
    """the canonical TSS of each named gene: chrom, pos, gene."""
    return (tss.filter(pl.col('canonical'), pl.col('gene_name').is_not_null())
            .select('chrom', pl.col('start').alias('pos'), pl.col('gene_name').alias('gene'))
            .unique(['chrom', 'pos'], keep='first', maintain_order=True))


def canonical_group_scores(tss_table, tss, group, min_covered=0):
    """
    one score per gene for ONE region group (not a contrast): the `log2enr:<group>` of density_table at the TSS of the
    gene's canonical transcript, i.e. log2 of the group's density within the scoring window relative to its genome-wide
    rate. 0 = as dense as expected for a uniform genome-wide distribution, > 0 more regions than expected around the TSS,
    < 0 fewer. the genes scored are those with mappable bins in the window (and >= min_covered covered bins of the group,
    default 0): a gene with no region of the group nearby is kept (it is depleted, which is information), unlike in
    canonical_gene_scores where a gene with nothing to compare is dropped. a gene name with two canonical TSSs keeps the
    one with the larger |score|. returns gene, chrom, pos, score, covered, mappable_bins, sorted from the most enriched.
    """
    return (tss_table.join(_canonical_tss(tss), on=['chrom', 'pos'])
            .select('gene', 'chrom', 'pos', pl.col(f'log2enr:{group}').alias('score'),
                    pl.col(f'covered:{group}').alias('covered'), 'mappable_bins')
            .filter(pl.col('mappable_bins') > 0, pl.col('covered') >= min_covered, pl.col('score').is_finite())
            .sort(pl.col('score').abs(), descending=True).unique('gene', keep='first', maintain_order=True)
            .sort('score', descending=True))


def canonical_gene_scores(tss_table, tss, pair, min_covered=1):
    """
    one score per gene: the log2ratio of pair = (active, silent) from density_table at the TSS of the gene's canonical
    transcript (tss = refs['tss'], which flags canonical TSSs). genes with fewer than min_covered covered bins (active +
    silent) within the scoring window are dropped: with nothing to compare they would all tie. a gene name with two
    canonical TSSs keeps the one with the larger |score|. returns gene, chrom, pos, score, covered_active,
    covered_silent, mappable_bins, sorted from most enhancer-like (score > 0) to most silencer-like.
    """
    active, silent = pair
    return (tss_table.join(_canonical_tss(tss), on=['chrom', 'pos'])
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


def gene_set_gsea(ranked, gene_sets, permutations=1000, min_size=15, max_size=500, seed=0, threads=4,
                  labels=('enhancer-like', 'silencer-like')):
    """
    preranked GSEA (gseapy) of rank_genes(...) against load_gene_sets(...), one library at a time: every gene ranked by
    its score, no cutoff. one row per gene set: library, term, es, nes (> 0: the set's genes are at the enhancer-like end,
    < 0 at the silencer-like end), p, fdr (across the sets of the library), size and hits (genes of the set in the ranking /
    in its leading edge), lead_genes, direction. sorted by fdr, then |nes|. `labels` names the direction of NES > 0 and
    NES < 0 (default enhancer-like / silencer-like for the active-vs-silent contrast; ('enriched', 'depleted') for the
    score of a single group, canonical_group_scores).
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
            .with_columns(pl.when(pl.col('nes') > 0).then(pl.lit(labels[0])).otherwise(pl.lit(labels[1]))
                          .alias('direction'))
            .sort('fdr', pl.col('nes').abs(), descending=[False, True]))


def collapse_gene_sets(gsea, ranked, gene_sets, libraries=None, fdr=0.25, pval_threshold=0.05, permutations=1000,
                       seed=0, threads=4):
    """
    fgsea's collapsePathways, for libraries whose terms are nested (GO: a term and its parents share most genes, so they
    all come up together). within a library and a direction (the sign of the NES), the gene sets with fdr <= `fdr` are
    visited from the smallest p: a set that is still unassigned is a main pathway, and every other unassigned set is
    re-tested (preranked GSEA on the full ranking) with the main pathway's genes removed from it; a set that is no longer
    significant (p >= pval_threshold) is explained by the main pathway and gets it as its `parent`. the rest of the sets
    stay unassigned and are visited in turn, so an explained set never absorbs others.
    returns `gsea` with two more columns: main (False for an explained set) and parent (the term that explains it,
    else null). `libraries` (default: all) chooses the libraries collapsed; the others are all main.
    """
    series = ranked.to_pandas().set_index('gene')['rank_score']
    ranked_genes = set(series.index)
    libraries = list(gene_sets) if libraries is None else list(libraries)
    parents = {}  # (library, term) -> the main pathway that explains it
    for library in libraries:
        for sign in (1, -1):
            hits = (gsea.filter(pl.col('library') == library, pl.col('fdr') <= fdr, pl.col('nes') * sign > 0)
                    .sort('p', pl.col('nes').abs(), descending=[False, True])['term'].to_list())
            open_terms = list(hits)
            while open_terms:
                main, open_terms = open_terms[0], open_terms[1:]
                if not open_terms:
                    break
                removed = set(gene_sets[library][main])
                rest = {t: [g for g in gene_sets[library][t] if g not in removed and g in ranked_genes] for t in open_terms}
                rest = {t: genes for t, genes in rest.items() if genes}  # a set with no gene left (e.g. a child entirely inside the main pathway) has nothing to test
                p_after = {}
                if rest:
                    res = gp.prerank(rnk=series, gene_sets=rest, permutation_num=permutations, min_size=1, max_size=10 ** 6,
                                     seed=seed, threads=threads, outdir=None, no_plot=True, verbose=False).res2d
                    p_after = dict(zip(res['Term'], res['NOM p-val'].astype(float)))
                # a set with no gene left is not tested: nothing remains of it, so it is explained
                explained = [t for t in open_terms if p_after.get(t, 1.0) >= pval_threshold]
                parents.update({(library, t): main for t in explained})
                open_terms = [t for t in open_terms if t not in explained]
    return gsea.with_columns(
        pl.struct('library', 'term').map_elements(lambda r: parents.get((r['library'], r['term'])), return_dtype=pl.String)
        .alias('parent')).with_columns(pl.col('parent').is_null().alias('main'))


def most_specific_gene_sets(gsea, gene_sets, genes, libraries=None, fdr=0.05, containment=0.9, min_abs_nes=None):
    """
    for nested libraries (GO), keep only the most specific significant gene sets. a GO term's genes include those of all
    its descendants, so set B is a descendant of set A when (nearly) all of B's genes (restricted to `genes`, the scored
    genes) are in A and B is smaller (or identical, and more significant). within a library and a direction (the sign of
    the NES), the sets with fdr <= `fdr` (and |NES| > `min_abs_nes`, if given) that have no such descendant are kept: a parent is
    dropped when a child of it is also significant. `containment` is the fraction of B's genes that must lie in A (1.0: strict subset; lower
    tolerates incomplete annotation). unlike collapse_gene_sets this keeps the deepest set rather than the most significant
    one. rows of other libraries, and of nested ones that do not pass `fdr`, are returned unchanged.
    """
    universe = set(genes)
    libraries = list(gene_sets) if libraries is None else list(libraries)
    drop = set()  # (library, term) of the sets with a significant descendant
    for library in libraries:
        for sign in (1, -1):
            hits = (gsea.filter(pl.col('library') == library, pl.col('fdr') <= fdr, pl.col('nes') * sign > 0,
                                pl.col('nes').abs() > (0 if min_abs_nes is None else min_abs_nes))
                    .sort('p', pl.col('nes').abs(), descending=[False, True])['term'].to_list())
            members = {t: set(gene_sets[library][t]) & universe for t in hits}
            for rank_a, a in enumerate(hits):
                for rank_b, b in enumerate(hits):
                    if a == b or not members[b]:
                        continue
                    smaller = len(members[b]) < len(members[a]) or (len(members[b]) == len(members[a]) and rank_b < rank_a)
                    if smaller and len(members[a] & members[b]) / len(members[b]) >= containment:
                        drop.add((library, a))
                        break
    return gsea.filter(~pl.struct('library', 'term').map_elements(lambda r: (r['library'], r['term']) in drop,
                                                                   return_dtype=pl.Boolean))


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


def nes_comparison(contrast, enrichment, min_abs_nes=2.0, fdr=0.25, contrast_name='contrast', enrichment_name='enrichment'):
    """
    one row per gene set tested in both GSEA runs (library, term): its NES and fdr in `contrast` (the active-vs-silent
    `gsea`) and in `enrichment` (a single group against the genome, e.g. `silent_gsea`; columns suffixed with the names),
    the `quadrant` of the NES scatter (x = contrast NES, y = enrichment NES: 'top left' = silencer-like and enriched),
    `strong` (|NES| >= min_abs_nes in both) and `significant` (fdr <= fdr in both), the number of genes (`size`) and the
    leading-edge genes of the enrichment run. sorted by the distance from the origin, so the most extreme sets come first.
    """
    keep = ['library', 'term', 'nes', 'fdr']
    return (contrast.select(*keep).rename({'nes': f'nes_{contrast_name}', 'fdr': f'fdr_{contrast_name}'})
            .join(enrichment.select(*keep, *(c for c in ('size', 'lead_genes') if c in enrichment.columns)).rename({'nes': f'nes_{enrichment_name}', 'fdr': f'fdr_{enrichment_name}'}),
                  on=['library', 'term'])
            .filter(pl.col(f'nes_{contrast_name}').is_finite(), pl.col(f'nes_{enrichment_name}').is_finite())
            .with_columns(x=pl.col(f'nes_{contrast_name}'), y=pl.col(f'nes_{enrichment_name}'))
            .with_columns(quadrant=pl.concat_str(pl.when(pl.col('y') > 0).then(pl.lit('top')).otherwise(pl.lit('bottom')),
                                                 pl.when(pl.col('x') < 0).then(pl.lit('left')).otherwise(pl.lit('right')), separator=' '),
                          strong=(pl.col('x').abs() >= min_abs_nes) & (pl.col('y').abs() >= min_abs_nes),
                          significant=(pl.col(f'fdr_{contrast_name}') <= fdr) & (pl.col(f'fdr_{enrichment_name}') <= fdr),
                          distance=(pl.col('x') ** 2 + pl.col('y') ** 2).sqrt())
            .drop('x', 'y').sort('distance', descending=True))


def nes_quadrant_counts(contrast, enrichment, min_abs_nes=2.0, fdr=0.25):
    """
    the number of gene sets in each quadrant of the NES scatter (x = NES of `contrast`, y = NES of `enrichment`; sets tested
    in both): one row per library and quadrant (top left = silencer-like and enriched, ...), with `sets` (all tested),
    `strong` (|NES| >= min_abs_nes on both axes) and `significant` (fdr <= fdr in both runs); a total row per quadrant.
    """
    both = nes_comparison(contrast, enrichment, min_abs_nes, fdr)
    return (pl.concat([both.with_columns(library=pl.lit('all libraries')), both])
            .group_by('library', 'quadrant', maintain_order=True)
            .agg(sets=pl.len(), strong=pl.col('strong').sum(), significant=pl.col('significant').sum())
            .sort(pl.col('library') != 'all libraries', 'library', 'quadrant'))
