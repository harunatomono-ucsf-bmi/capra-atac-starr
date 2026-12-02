"""
interactive igv.js view of the region sets, density tracks and per-anchor ratio tracks: export beds / bigwigs
to IGV_DIR, serve them over http on localhost and write a page with a checkbox per track.
"""
import functools
import http.server
import json
import re as _re
import shutil
import threading
import webbrowser
from pathlib import Path

import igv_notebook  # only used for its bundled igv.js; the view itself is a standalone page
import numpy as np
import polars as pl
import pyBigWig

from .config import CCRE_BED, CHROMS, OUT
from .density import genome_rates, group_intervals
from .intervals import DENSITY_BIN, paint_track
from .style import COLOR_BY, REFERENCE_TRACKS, group_color

# width (bp) of the density tiles shown in igv (a multiple of DENSITY_BIN)
TILE_BP = 200
IGV_DIR = OUT / 'igv_tracks'

# the igv page is served from IGV_DIR over http://127.0.0.1; cCRE classes other than Low-DNase are drawn by default
# (the 2.2M Low-DNase rows make igv.js sluggish; set to True to include them)
IGV_INCLUDE_LOW_DNASE = False


def rgb_hex_to_str(color):
    """'#e7298a' -> '231,41,138' (bed itemRgb)."""
    return ','.join(str(int(color[i:i + 2], 16)) for i in (1, 3, 5))


def write_igv_bed(table, path, name=None, color=None):
    """
    write a bed9 file (chrom, start, end, name, score, strand, thickStart, thickEnd, itemRgb).
    table needs chrom/start/end; optional name / score / rgb columns; color is a single '#hex' fallback.
    """
    cols = table.columns
    out = table.sort('chrom', 'start', 'end').select(
        'chrom', 'start', 'end',
        (pl.col('name') if 'name' in cols else pl.lit(name or '.')).alias('name'),
        (pl.col('score') if 'score' in cols else pl.lit(0)).cast(pl.Int64).alias('score'),
        pl.lit('.').alias('strand'), pl.col('start').alias('thick_start'), pl.col('end').alias('thick_end'),
        (pl.col('rgb') if 'rgb' in cols else pl.lit(rgb_hex_to_str(color or '#000000'))).alias('rgb'))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(path, separator='\t', include_header=False)
    return Path(path)


def export_igv_tracks(store, refs, include_low_dnase=IGV_INCLUDE_LOW_DNASE):
    """write one bed per reference track and per region set; returns {track name: path}."""
    paths = {}
    paths['mappable'] = write_igv_bed(refs['mappable'], IGV_DIR / 'mappable.bed', 'mappable',
                                      REFERENCE_TRACKS['mappable']['color'])
    # cCREs keep the colors encoded in the encode file (column 9, itemRgb)
    ccres = (pl.read_csv(CCRE_BED, separator='\t', has_header=False, infer_schema_length=0)
             .select(pl.nth(0).alias('chrom'), pl.nth(1).cast(pl.Int64).alias('start'),
                     pl.nth(2).cast(pl.Int64).alias('end'),
                     # class first, ':' separated (igv splits names on whitespace); the page colors by this class
                     pl.concat_str(pl.nth(9), pl.nth(3), separator=':').alias('name'),
                     pl.nth(8).alias('rgb'), pl.nth(9).alias('ccre_class'))
             .filter(pl.col('chrom').is_in(CHROMS)))
    if not include_low_dnase:
        ccres = ccres.filter(pl.col('ccre_class') != 'Low-DNase')
    paths['ccre'] = write_igv_bed(ccres, IGV_DIR / 'ccre.bed')
    # strength is the cooltools boundary score; rounded x100 into the bed score column so igv can shade by it
    boundaries = refs['boundaries'].with_columns(
        pl.format('TAD boundary (strength {})', pl.col('boundary_strength').round(2)).alias('name'),
        (pl.col('boundary_strength') * 100).round(0).alias('score'))
    paths['tad_boundary'] = write_igv_bed(boundaries, IGV_DIR / 'tad_boundary.bed', color=REFERENCE_TRACKS['tad_boundary']['color'])
    for set_id, color in store.catalog.select('set_id', f'color_{COLOR_BY}').iter_rows():
        regions = store.membership.filter(pl.col('set_id') == set_id).join(store.regions, on='region_uid')
        paths[set_id] = write_igv_bed(regions, IGV_DIR / f'{set_id}.bed', set_id, color)
    return paths


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """static file handler with single-range support (igv.js asks for byte ranges) and no request logging."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        rng = _re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range', ''))
        path = Path(self.translate_path(self.path))
        if not rng or not path.is_file():
            return super().do_GET()
        size = path.stat().st_size
        a, b = rng.groups()
        start, end = (size - int(b), size - 1) if not a else (int(a), int(b) if b else size - 1)
        end = min(end, size - 1)
        self.send_response(206)
        self.send_header('Content-Type', self.guess_type(str(path)))
        self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            self.wfile.write(f.read(end - start + 1))


class IgvServer(http.server.ThreadingHTTPServer):
    """threaded server with a long connection queue: igv opens dozens of connections at once (one per track request),
    and the default queue of 5 drops most of them, which igv reports as 'Error accessing resource ... Status: 0'."""
    request_queue_size = 256

    def handle_error(self, request, client_address):
        pass  # browsers cancel requests mid-transfer; that is not an error


_IGV_SERVER = {}


def igv_server(port=8765):
    """start (once per kernel) a background http server on IGV_DIR; returns its base url."""
    if not isinstance(_IGV_SERVER.get('server'), IgvServer):
        handler = functools.partial(RangeHandler, directory=str(IGV_DIR))
        for p in (port, 0):  # fall back to any free port when `port` is taken
            try:
                server = IgvServer(('127.0.0.1', p), handler)
                break
            except OSError:
                continue
        threading.Thread(target=server.serve_forever, daemon=True).start()
        _IGV_SERVER['server'] = server
    return f'http://127.0.0.1:{_IGV_SERVER["server"].server_address[1]}'


IGV_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>igv - atac-starr regions</title>
<style>
 body { background: #fff; color: #222; font-family: sans-serif; margin: 12px 16px; }
 #sets { margin-bottom: 8px; font-size: 13px; }
 #sets .grp { display: flex; flex-wrap: wrap; gap: 4px 16px; margin-bottom: 6px; }
 #sets .grp b { width: 100%; font-weight: 600; }
 #sets label { display: flex; align-items: center; gap: 5px; cursor: pointer; }
 #sets i { width: 12px; height: 12px; display: inline-block; border-radius: 2px; }
</style></head>
<body>
<div id="sets"></div>
<div id="igv"></div>
<script src="igv.iife.js"></script>
<script>
const cfg = __CONFIG__;
// ratio tracks: red (positive, enhancer-like) - white (0) - blue (negative, silencer-like); clipped at +-clip
const ratioColor = (v, clip) => {
  const t = Math.max(-1, Math.min(1, v / clip)), end = t >= 0 ? [178, 24, 43] : [33, 102, 172], mid = [255, 255, 255];
  return `rgb(${mid.map((m, i) => Math.round(m + (end[i] - m) * Math.abs(t)))})`;
};
// classColors: color by the class before ':' in the feature name; ratioClip: color by the number after the last ':'
// (igv ignores a bed's own color column when a track color is set, so both are done with a color function)
const trackConfig = t => ({type: 'annotation', format: 'bed', displayMode: 'COLLAPSED', height: 50, ...t,
  ...(t.classColors ? {color: f => t.classColors[f.name.split(':')[0]] || '#888888'} : {}),
  ...(t.ratioClip ? {color: f => ratioColor(parseFloat(f.name.split(':').pop()), t.ratioClip)} : {})});
const initial = [...cfg.fixed, ...cfg.groups.flatMap(g => g.tracks.filter(t => t.on))];
// the checkboxes are built right away, not after the tracks have loaded, so they show even while a track is slow
const ready = igv.createBrowser(document.getElementById('igv'), {genome: cfg.genome, locus: cfg.locus,
  tracks: initial.map(trackConfig)});
ready.catch(err => console.error(err));
const box = document.getElementById('sets');
for (const grp of cfg.groups) {
  const row = document.createElement('div');
  row.className = 'grp';
  row.innerHTML = `<b>${grp.title}</b>`;
  for (const s of grp.tracks) {
    const label = document.createElement('label');
    label.innerHTML = `<input type="checkbox" ${s.on ? 'checked' : ''}><i style="background:${s.swatch || s.color}"></i>${s.label}`;
    label.querySelector('input').addEventListener('change', e => ready.then(browser => {
      if (e.target.checked) browser.loadTrack(trackConfig(s));
      else browser.findTracks(t => t.name === s.name).forEach(t => browser.removeTrack(t));
    }));
    row.appendChild(label);
  }
  box.appendChild(row);
}
</script></body></html>
"""


def write_ratio_bed(table, column, path, half_width=50):
    """
    bed6 of the anchors in a density_table that have a value in `column`; name = 'GENE:+0.85' (gene, then the
    log2 ratio, which the igv page parses to color the feature). drawn half_width bp either side of the anchor so the
    feature is visible; that width is display only.
    """
    sub = table.filter(pl.col(column).is_not_null())
    names = [f'{(n or "TSS").replace(":", "_")}:{v:+.2f}' for n, v in zip(sub['name'], sub[column])]
    out = pl.DataFrame({'chrom': sub['chrom'], 'start': (sub['pos'] - half_width).clip(lower_bound=0),
                        'end': sub['pos'] + half_width, 'name': names, 'score': 0,
                        'strand': '.'})
    IGV_DIR.mkdir(parents=True, exist_ok=True)
    out.sort('chrom', 'start').write_csv(path, separator='\t', include_header=False)
    return Path(path)


def write_density_bigwigs(group_iv, mappable, chrom_sizes, rates, out_dir, tile_bp=TILE_BP, bin_size=DENSITY_BIN):
    """
    one genome-wide bigwig per group (for igv): non-overlapping tiles of tile_bp, value = covered bins / mappable bins
    in the tile / the group's genome-wide rate (rates = genome_rates(result)). nothing is spread past a tile, tiles
    with no mappable bin are left blank, and a mappable tile with no region is a real 0. returns {group: path}.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per = tile_bp // bin_size
    paths = {g: out_dir / f'density_{g}.bw' for g in group_iv}
    handles = {}
    for g, path in paths.items():
        handles[g] = pyBigWig.open(str(path), 'w')
        handles[g].addHeader([(c, int(s)) for c, s in chrom_sizes.items()])
    try:
        for chrom, size in chrom_sizes.items():
            n_bins = size // bin_size + 1
            n_tiles = -(-n_bins // per)
            tile = lambda a: np.pad(a.astype(np.float32), (0, n_tiles * per - n_bins)).reshape(n_tiles, per).sum(1)
            mapp = paint_track(mappable, chrom, n_bins, bin_size)
            starts, mapp_tile = np.arange(n_tiles) * tile_bp, tile(mapp)
            for g, iv in group_iv.items():
                cov_tile = tile(paint_track(iv, chrom, n_bins, bin_size) & mapp)
                keep = (mapp_tile > 0) & (starts < size)
                handles[g].addEntries([chrom] * int(keep.sum()), starts[keep].astype(np.int64),
                                      ends=np.minimum(starts + tile_bp, size)[keep].astype(np.int64),
                                      values=(cov_tile[keep] / mapp_tile[keep] / rates[g]).astype(np.float64))
    finally:
        for bw in handles.values():
            bw.close()
    return paths


def export_density_tracks(store, refs, result, levels, tile_bp=TILE_BP):
    """genome-wide density bigwig per level (levels from density_levels; tiles of tile_bp); returns {'density:<level>': path}."""
    paths = write_density_bigwigs(group_intervals(store, levels), refs['mappable'], refs['chrom_sizes'],
                                  genome_rates(result), IGV_DIR, tile_bp)
    return {f'density:{level}': path for level, path in paths.items()}


def export_ratio_tracks(table, pairs, label='TSS', half_width=50):
    """one bed per (active, silent) pair from a density_table, colored by log2(active / silent); {'ratio:<label>:<a>/<s>': path}."""
    return {f'ratio:{label}:{a}/{b}': write_ratio_bed(table, f'log2ratio:{a}/{b}',
                                                      IGV_DIR / f'ratio_{label}_{a}_vs_{b}.bed', half_width)
            for a, b in pairs}


def igv_view(store, paths, locus='chr1:1,000,000-3,000,000', sets='all', species='HH', genome='hg38', port=8765,
             open_browser=True):
    """
    interactive igv.js page served at http://127.0.0.1:<port>: mappable regions, ENCODE cCREs (encode colors) and TAD
    boundaries, then a checkbox (all start checked) for every track relevant to `sets`, in three groups:
    region sets (bed, from export_igv_tracks), density of each set / level (bigwig, from export_density_tracks), and
    per-anchor log2(active / silent) ratios (bed, from export_ratio_tracks; red = enhancer-like, white = 0,
    blue = silencer-like). region and density tracks use the category colors of the other plots (group_color).
    paths merges the dicts those functions return.
    sets = 'all' shows every track in paths; a list of names (set_ids like 'HH_active_shared_conserved', or levels like
    'HH_active_all') shows only the region sets and density tracks with those names, and the ratio tracks of every
    active / silent pair that has one of them. returns the url (and opens it unless open_browser=False).
    """
    all_sets = store.catalog.filter(pl.col('species') == species)['set_id'].to_list()
    density = [k.split(':', 1)[1] for k in paths if k.startswith('density:')]
    ratio = [k.split(':', 1)[1] for k in paths if k.startswith('ratio:')]  # '<label>:<active>/<silent>'
    pair_of = lambda r: r.split(':', 1)[1].split('/')

    if sets == 'all':
        shown = [*all_sets, *[n for n in density if n not in all_sets]]
    else:
        shown = [sets] if isinstance(sets, str) else list(sets)
        unknown = set(shown) - set(all_sets) - set(density) - {n for r in ratio for n in pair_of(r)}
        if unknown:
            raise KeyError(f'no exported track for: {sorted(unknown)}')
    region_sets = [s for s in all_sets if s in shown] if sets == 'all' else [s for s in shown if s in all_sets]
    missing = [s for s in region_sets if s not in paths]
    if missing:
        raise KeyError(f'no exported track for: {missing}')

    labels = dict(store.catalog.select('set_id', 'label').iter_rows())
    colors = dict(store.catalog.select('set_id', f'color_{COLOR_BY}').iter_rows())
    pretty = lambda name: labels.get(name, name.replace('_', ' '))

    ccre_class_colors = {cls: f'rgb({rgb})' for cls, rgb in
                         pl.read_csv(paths['ccre'], separator='\t', has_header=False, infer_schema_length=0)
                         .select(pl.nth(3).str.split(':').list.first(), pl.nth(8)).unique().iter_rows()}
    shutil.copy(Path(igv_notebook.__file__).parent / 'js' / 'igv.iife.js', IGV_DIR / 'igv.iife.js')
    rel = lambda name: Path(paths[name]).name  # every file sits next to index.html

    groups = []
    if region_sets:
        groups.append({'title': 'region sets (bed)', 'tracks': [
            {'name': labels[s], 'label': labels[s], 'url': rel(s), 'color': colors[s], 'on': True} for s in region_sets]})

    density_shown = [n for n in density if n in shown]
    if density_shown:
        groups.append({'title': 'density (fold over genome-wide rate in mappable sequence; tiles, blank where unmappable, bigwig)',
                       'tracks': [{'name': f'{pretty(n)} density', 'label': pretty(n), 'url': rel(f'density:{n}'),
                                   'type': 'wig', 'format': 'bigwig', 'color': colors.get(n) or group_color(n),
                                   'autoscale': True, 'min': 0, 'on': True} for n in density_shown]})

    tracks = []
    for r in ratio:
        if sets != 'all' and not set(pair_of(r)) & set(shown):
            continue
        label, pair = r.split(':', 1)
        category = pair_of(r)[0].split('_', 2)[2].replace('_', ' ')
        tracks.append({'name': f'{label} log2(active/silent) {category}', 'label': f'{label} {category}',
                       'url': rel(f'ratio:{r}'), 'displayMode': 'EXPANDED', 'ratioClip': 2, 'color': '#b2182b',
                       'swatch': 'linear-gradient(90deg, #2166ac, #ffffff, #b2182b)', 'on': True})
    if tracks:
        groups.append({'title': 'per-anchor log2(active / silent) (red: more enhancer-like, blue: more silencer-like; '
                                'label = gene:log2 ratio)', 'tracks': tracks})

    config = {
        'genome': genome, 'locus': locus,
        'fixed': [
            {'name': 'mappable 50bp tiles', 'url': rel('mappable'), 'color': REFERENCE_TRACKS['mappable']['color']},
            # per-class colors straight from the encode file's itemRgb column (igv ignores it when a track color exists)
            {'name': 'ENCODE cCREs (GM12878)', 'url': rel('ccre'), 'classColors': ccre_class_colors},
            {'name': 'TAD boundary', 'url': rel('tad_boundary'), 'color': REFERENCE_TRACKS['tad_boundary']['color'],
             'displayMode': 'EXPANDED'},
        ],
        'groups': groups,
    }
    (IGV_DIR / 'index.html').write_text(IGV_PAGE.replace('__CONFIG__', json.dumps(config)))
    url = igv_server(port) + '/index.html'
    if open_browser:
        webbrowser.open(url)
    print(f'igv view: {url}  (served while this kernel is running)')
    return url
