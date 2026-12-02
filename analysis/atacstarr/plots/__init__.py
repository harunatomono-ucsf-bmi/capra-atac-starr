"""
plots (plotnine), one module per kind of analysis: ecdf (region proximity), density (profile around anchors),
chromosomes, genesets (gene-set results) and tracks (reference-track helpers). importing the package sets the
shared plotnine options.
"""
import plotnine as pn

pn.options.dpi = 150
pn.options.figure_format = 'retina'
