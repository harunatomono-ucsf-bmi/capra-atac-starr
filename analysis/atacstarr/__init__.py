"""
helpers for the atac-starr analysis notebooks (hg38, human / macaque active and silent regions). import what a
notebook needs from the module that owns it, e.g. `from atacstarr.density import count_windows`.

data and setup
    config       paths, input files, chromosomes, region categories, hi-c parameters
    cache        parquet caching keyed by input fingerprints
    intervals    bed reading, interval merging, painting intervals onto a bin track
    references   reference tracks: chrom sizes, centromeres, cCREs, TSSs, mappable space, hi-c insulation
    regions      the region store (sets, membership, catalog) and set selection
    groups       names of region groups (parsing, labels, active / silent pairs)
    style        colors, palettes, linetypes

analyses
    proximity    per-region distance to TSSs / cCREs / TAD boundaries
    density      density of region groups around anchors (TSS windows, profile, contrast, per-anchor scores)
    chromosomes  density per chromosome and chromosome arm
    genesets     per-gene score, GSEA and over-representation

output
    plots        plotnine plots: ecdf, density, chromosomes, genesets, tracks
    igv          igv.js view and its bed / bigwig exports
"""
