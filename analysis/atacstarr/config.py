"""
paths, input files and project-wide definitions (chromosomes, region categories, hi-c parameters).
everything here is plain data (no heavy imports), so any other module can import it.
edit this file to point the analysis at other inputs; module-specific tuning parameters (density windows,
bootstrap block size, gene-set libraries, igv options) sit at the top of the module that uses them.
"""
from pathlib import Path

# project paths (independent of where the kernel starts: this file lives in <root>/analysis/atacstarr/)
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
REF = DATA / 'ref'

# inputs
REGION_DIR = DATA / 'accessibility_regions_files'
MAPPABLE_BED = DATA / '50bp-tiling-bins.map-filt-3bp.hg38.bed'
CCRE_BED = DATA / 'ENCFF428XFI_ENCFF280PUF_ENCFF469WVA_ENCFF644EEX.bed'  # GM12878 cCREs
MCOOL = DATA / '4DNFITRVKRPA.mcool'  # GM12878 hi-c
GTF = REF / 'gencode.v38.annotation.gtf.gz'
CHROM_SIZES = REF / 'hg38.chrom.sizes'
CYTOBAND = REF / 'cytoBand.hg38.txt.gz'  # ucsc cytoband, 'acen' bands = centromeres

# outputs and caches
RESULTS = ROOT / 'analysis' / 'results'
CACHE_REF = RESULTS / 'cache' / 'hg38_reference_tracks_autosomes'
CACHE_HIC = RESULTS / 'cache' / 'gm12878_hic_4DNFITRVKRPA_insulation'
OUT = RESULTS / 'atac_starr_hh_mm_region_proximity_gm12878_ccre_hic'
PLOTS_ECDF = OUT / 'plots_ecdf_by_feature'
PLOTS_CHROM = OUT / 'plots_chromosome_tracks'

# canonical autosomes only (no chrX / chrY / alt / random contigs)
CHROMS = [f'chr{i}' for i in range(1, 23)]

# hi-c insulation parameters
HIC_RES = 10_000
INS_WINDOW = 250_000
HIC_WEIGHT = 'weight'
NPROC = 8

# transcript-level TSSs restricted to these gene types (None keeps every gene type)
TSS_GENE_TYPES = ['protein_coding']

# encode cCRE classes behind each linear-genome feature
# note: CA-CTCF only marks CTCF sites that are not also PLS/ELS; data/ENCFF797SDL.bed.gz holds raw CTCF chip peaks if needed
CCRE_CLASSES = {'promoter': ['PLS'], 'enhancer': ['pELS', 'dELS'], 'ctcf': ['CA-CTCF']}

# shared-accessible filename tag -> category; tags not listed here (e.g. 'neither') are skipped
SHARED_TAGS = {'regions': 'shared_all', 'conserved': 'shared_conserved', 'cis_only': 'shared_cis_only',
               'trans_only': 'shared_trans_only', 'cistrans': 'shared_cis_trans'}

# aggregates built within each species x activity: new category -> member categories
# 'all' = every tested region of that species and activity, whatever its conservation or accessibility
AGGREGATES = {'shared_divergent': ['shared_cis_only', 'shared_trans_only', 'shared_cis_trans'],
              'all': ['shared_all', 'diff_accessible']}

# category order fixes the palette index: category i gets color i of each palette (cycling if needed)
# the main comparison (conserved vs divergent) comes first so it gets the highest-contrast colors
CATEGORY_ORDER = ['shared_conserved', 'shared_divergent', 'shared_all', 'diff_accessible',
                  'shared_cis_only', 'shared_trans_only', 'shared_cis_trans', 'all']

# per-region features and their axis labels
FEATURES = {
    'dist_tss': 'distance to nearest TSS (bp)',
    'dist_promoter': 'distance to nearest promoter cCRE, PLS (bp)',
    'dist_enhancer': 'distance to nearest enhancer cCRE, pELS/dELS (bp)',
    'dist_ctcf': 'distance to nearest CTCF cCRE, CA-CTCF (bp)',
    'dist_boundary': 'distance to nearest TAD boundary (bp)',
    'boundary_strength': 'boundary strength of nearest TAD boundary',
}
