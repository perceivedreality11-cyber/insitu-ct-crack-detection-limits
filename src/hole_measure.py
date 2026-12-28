"""Measure the diameter of the central through-thickness hole from the in-situ window volumes.

The hole axis runs along the volume rows (thickness direction). For every window volume:
  1. the specimen rows (thickness extent) are found and a margin next to each face is excluded;
  2. the x-z sections of the central rows are averaged to locate the hole (darkest compact blob
     inside the specimen near the expected slice range);
  3. for every row, a slab of +-slab rows is averaged and a radial profile around the hole centre
     is computed; the hole edge is where the profile crosses the level midway between the hole
     interior and the surrounding material (half-level, sub-pixel). Diameter d = 2 r50.
     The blob's second moments give the two principal diameters (ovality check).
Outputs (--out): hole_summary.csv (one line per volume), hole_rows_<tag>.csv (d per row),
hole_summary.json, hole_vs_load.png, hole_section_<tag>.png (first volume and the last
pre-fracture window).
Only pre-fracture windows are used by default (the hole is cut by the crack afterwards).
"""
import argparse, json, re
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

PAT = re.compile(r'^(\d{4}_\d+)_(w\d{2})_p(\d{4})-(\d{4})$')


def log(m):
    import time
    print(time.strftime('[%H:%M:%S] ') + str(m), flush=True)


def load(folder, tag):
    import tifffile
    v = tifffile.imread(str(Path(folder) / f'{tag}.tif')).astype(np.float32)
    info = json.loads((Path(folder) / f'{tag}.json').read_text(encoding='utf-8'))
    lo, hi = None, None
    s = info.get('uint16_to_mu', '')
    m = re.match(r'mu = ([-\d.eE]+) \+ value/65535\*\(([-\d.eE]+)-([-\d.eE]+)\)', s.replace('--', '-'))
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
    else:
        cfg = json.loads((Path(folder) / 'recon_config.json').read_text(encoding='utf-8'))
        lo, hi = cfg['mu_range']
    return lo + v / 65535.0 * (hi - lo), info


def specimen_rows(v, zr):
    prof = v[zr[0]:zr[1]].mean(axis=(0, 2))
    lvl = 0.5 * (np.percentile(prof, 5) + np.percentile(prof, 95))
    rows = np.nonzero(prof > lvl)[0]
    return int(rows.min()), int(rows.max())


def find_hole(A, x_margin=10):
    """A: averaged x-z section (z, x). Returns centre (z, x), radius, interior and material levels."""
    S = ndi.gaussian_filter(A, 2.0)
    colprof = S.mean(0)
    lvl = 0.5 * (np.percentile(colprof, 5) + np.percentile(colprof, 95))
    xs = np.nonzero(colprof > lvl)[0]
    x0, x1 = xs.min() + x_margin, xs.max() - x_margin
    mat = float(np.median(S[:, x0:x1]))
    sub = S[:, x0:x1]
    iz, ix = np.unravel_index(np.argmin(sub), sub.shape); ix += x0
    hole = float(np.median(S[max(iz - 2, 0):iz + 3, max(ix - 2, 0):ix + 3]))
    m = S < 0.5 * (hole + mat)
    lab, _ = ndi.label(m)
    blob = ndi.binary_fill_holes(lab == lab[iz, ix])
    zz, xx = np.nonzero(blob)
    r0 = np.sqrt(blob.sum() / np.pi)
    return (float(zz.mean()), float(xx.mean())), float(r0), hole, mat, (int(x0), int(x1))


def measure_section(S, c, r0, rmax_f=2.0, bin_px=0.25):
    """Half-level radius from the radial profile around centre c=(z,x); returns r50, levels, moments."""
    zc, xc = c
    zz, xx = np.mgrid[:S.shape[0], :S.shape[1]]
    # refine centre: centroid of the dark pixels within 1.5 r0
    near = (zz - zc) ** 2 + (xx - xc) ** 2 < (1.5 * r0) ** 2
    inner = float(np.median(S[(zz - zc) ** 2 + (xx - xc) ** 2 < (0.5 * r0) ** 2]))
    ring = ((zz - zc) ** 2 + (xx - xc) ** 2 > (1.4 * r0) ** 2) & ((zz - zc) ** 2 + (xx - xc) ** 2 < (rmax_f * r0) ** 2)
    outer = float(np.median(S[ring]))
    mid = 0.5 * (inner + outer)
    dark = near & (S < mid)
    if dark.sum() > 10:
        zc, xc = float(zz[dark].mean()), float(xx[dark].mean())
    r = np.sqrt((zz - zc) ** 2 + (xx - xc) ** 2)
    sel = r < rmax_f * r0
    bins = np.arange(0, rmax_f * r0 + bin_px, bin_px)
    idx = np.digitize(r[sel], bins)
    prof = np.array([S[sel][idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(bins))])
    rc = 0.5 * (bins[:-1] + bins[1:])
    ok = np.isfinite(prof)
    rc, prof = rc[ok], prof[ok]
    prof_s = ndi.uniform_filter1d(prof, 5)
    above = np.nonzero((prof_s[:-1] < mid) & (prof_s[1:] >= mid) & (rc[:-1] > 0.4 * r0))[0]
    if len(above) == 0:
        return None
    i = above[0]
    r50 = rc[i] + (mid - prof_s[i]) / (prof_s[i + 1] - prof_s[i]) * (rc[i + 1] - rc[i])
    # principal diameters from the second moments of the thresholded disc (uniform disc: var = R^2/4)
    m = (r < 1.5 * r50) & (S < mid)
    lab, _ = ndi.label(m)
    k = lab[int(round(zc)), int(round(xc))]
    if k > 0:
        m = ndi.binary_fill_holes(lab == k)
    dz, dx = zz[m] - zz[m].mean(), xx[m] - xx[m].mean()
    cov = np.cov(np.vstack([dz, dx]))
    ev, evec = np.linalg.eigh(cov)
    d_minor, d_major = 4 * np.sqrt(ev[0]), 4 * np.sqrt(ev[1])
    ang = float(np.degrees(np.arctan2(evec[0, 1], evec[1, 1])))  # major-axis angle from x toward z
    return dict(r50=float(r50), zc=zc, xc=xc, inner=inner, outer=outer,
                area_eq_d=float(2 * np.sqrt(m.sum() / np.pi)), d_major=float(d_major), d_minor=float(d_minor),
                major_angle_deg_from_x=ang, rc=rc, prof=prof)


def edge_extent(p, vx, search_frac=0.45, out_px=(6, 16), in_px=6):
    """Outer extent of a 1-D profile (outside - specimen - outside), sub-pixel.
    Each edge is located at the steepest rise from the outside (searched in the outer 45 % of the
    profile on that side) and refined to the level midway between the local outside value (6-16 px
    outside) and the local maximum just inside (0-6 px). Local levels make the edge insensitive to
    a bright surface layer and to shading/streaks that raise the apparent 'air' level on one side."""
    q = ndi.gaussian_filter1d(np.asarray(p, float), 1.0)
    n = len(q); m = int(search_frac * n)

    def left_edge(q):
        g = np.gradient(q)
        lo = out_px[1]
        i = lo + int(np.argmax(g[lo:m]))
        outside = np.median(q[i - out_px[1]: i - out_px[0]])
        inside = q[i: i + in_px + 1].max()
        mid = 0.5 * (outside + inside)
        seg = q[i - out_px[0]: i + in_px + 1]
        k = int(np.argmax(seg > mid))
        if k == 0:
            return np.nan
        j = i - out_px[0] + k
        return j - 1 + (mid - q[j - 1]) / (q[j] - q[j - 1])

    xl = left_edge(q)
    xr = (n - 1) - left_edge(q[::-1])
    return (xr - xl) * vx


def section_dims(v, zc_idx, r_px, y0, y1, vx, offsets_mm=(0.5, 1.0)):
    """Gauge width (x) and thickness (y) in slices above and below the hole (hole excluded)."""
    W, T = [], []
    lo, hi = int(round(offsets_mm[0] / vx)), int(round(offsets_mm[1] / vx))
    zs = [z for z in list(range(int(zc_idx - hi), int(zc_idx - lo))) + list(range(int(zc_idx + lo), int(zc_idx + hi)))
          if 0 <= z < v.shape[0]]
    ym = (y0 + y1) // 2; yq = (y1 - y0) // 4
    for z in zs:
        px = v[z, ym - yq: ym + yq + 1, :].mean(axis=0)
        W.append(edge_extent(px, vx))
        xs = np.nonzero(px > 0.5 * (np.median(px[:5]) + np.median(px[len(px)//4:3*len(px)//4])))[0]
        xm = (xs.min() + xs.max()) // 2; xq = (xs.max() - xs.min()) // 4
        py = v[z, :, xm - xq: xm + xq + 1].mean(axis=1)
        T.append(edge_extent(py, vx))
    W, T = np.array(W), np.array(T)
    return dict(width_mm=float(np.nanmedian(W)), width_p25_mm=float(np.nanpercentile(W, 25)),
                width_p75_mm=float(np.nanpercentile(W, 75)), thickness_mm=float(np.nanmedian(T)),
                thickness_p25_mm=float(np.nanpercentile(T, 25)), thickness_p75_mm=float(np.nanpercentile(T, 75)),
                n_slices=len(zs), offsets_mm=list(offsets_mm))


def measure_volume(v, info, args, z_first):
    vx = float(info['voxel_mm'])
    zr = (max(args.z_from - z_first, 0), min(args.z_to - z_first, v.shape[0]))
    y0, y1 = specimen_rows(v, zr)
    marg = int(round(args.face_margin_mm / vx))
    ya, yb = y0 + marg, y1 - marg
    A = v[zr[0]:zr[1], ya:yb + 1, :].mean(axis=1)
    c, r0, hole, mat, xr = find_hole(A)
    full = measure_section(ndi.gaussian_filter(A, 0.7), c, r0)
    rows = []
    for y in range(ya, yb + 1, args.row_step):
        S = v[zr[0]:zr[1], max(y - args.slab, 0):y + args.slab + 1, :].mean(axis=1)
        res = measure_section(ndi.gaussian_filter(S, 0.7), (full['zc'], full['xc']), full['r50'])
        if res is None:
            continue
        rows.append(dict(row=y, y_mm=(y - y0) * vx, d_mm=2 * res['r50'] * vx, area_eq_d_mm=res['area_eq_d'] * vx,
                         d_major_mm=res['d_major'] * vx, d_minor_mm=res['d_minor'] * vx,
                         centre_slice=res['zc'] + zr[0] + z_first, centre_col=res['xc'],
                         contrast=res['outer'] - res['inner']))
    zc_idx = full['zc'] + zr[0]
    dims = section_dims(v, zc_idx, full['r50'], y0, y1, vx)
    return dict(y0=y0, y1=y1, thickness_mm=(y1 - y0 + 1) * vx, rows_used=(ya, yb), zr=zr, A=A, full=full, rows=rows, vx=vx,
                dims=dims)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', required=True, help='folder with the window volumes (results_v3)')
    p.add_argument('--out', required=True)
    p.add_argument('--tags', nargs='*', help='window tags; default: all pre-fracture windows')
    p.add_argument('--last-prefracture', default='0007_0_w02_p0295-0851',
                   help='windows of the fracture scan after this one are skipped')
    p.add_argument('--z-from', type=int, default=360, help='vendor slice range searched for the hole')
    p.add_argument('--z-to', type=int, default=550)
    p.add_argument('--face-margin-mm', type=float, default=0.3, help='excluded next to each thickness face')
    p.add_argument('--slab', type=int, default=2, help='rows averaged on each side of a measured row')
    p.add_argument('--row-step', type=int, default=5)
    p.add_argument('--peak-load-n', type=float, default=None, help='peak load for the net-section stress (N)')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = Path(a.dir)
    if a.tags:
        tags = a.tags
    else:
        tags = sorted(f.stem for f in d.glob('*.tif') if PAT.match(f.stem))
        scan_frac = a.last_prefracture.split('_w')[0]
        tags = [t for t in tags if t[:6] < scan_frac[:6] or (t.startswith(scan_frac) and t <= a.last_prefracture)]
    log(f'{len(tags)} window volumes: {tags[0]} ... {tags[-1]}')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = []
    for n, tag in enumerate(tags):
        v, info = load(d, tag)
        z_first = int(info.get('slices', [46, 914])[0])
        R = measure_volume(v, info, a, z_first)
        dd = np.array([r['d_mm'] for r in R['rows']])
        ae = np.array([r['area_eq_d_mm'] for r in R['rows']])
        dM = np.array([r['d_major_mm'] for r in R['rows']]); dm = np.array([r['d_minor_mm'] for r in R['rows']])
        load_mid = None
        if info.get('load_start_N') is not None:
            load_mid = 0.5 * (info['load_start_N'] + info['load_end_N'])
        row = dict(tag=tag, time_mid=info.get('time_mid'), load_start_N=info.get('load_start_N'),
                   load_end_N=info.get('load_end_N'), load_mid_N=load_mid,
                   thickness_mm=R['thickness_mm'], n_rows=len(dd),
                   d_median_mm=float(np.median(dd)), d_p25_mm=float(np.percentile(dd, 25)),
                   d_p75_mm=float(np.percentile(dd, 75)), d_min_mm=float(dd.min()), d_max_mm=float(dd.max()),
                   d_avg_section_mm=2 * R['full']['r50'] * R['vx'],
                   area_eq_d_median_mm=float(np.median(ae)),
                   d_major_median_mm=float(np.median(dM)), d_minor_median_mm=float(np.median(dm)),
                   centre_slice=float(np.median([r['centre_slice'] for r in R['rows']])),
                   centre_col=float(np.median([r['centre_col'] for r in R['rows']])),
                   contrast_median=float(np.median([r['contrast'] for r in R['rows']])),
                   width_mm=R['dims']['width_mm'], width_iqr_mm=[R['dims']['width_p25_mm'], R['dims']['width_p75_mm']],
                   section_thickness_mm=R['dims']['thickness_mm'],
                   section_thickness_iqr_mm=[R['dims']['thickness_p25_mm'], R['dims']['thickness_p75_mm']])
        summary.append(row)
        log(f'{tag}: d = {row["d_median_mm"]*1e3:.0f} um (IQR {row["d_p25_mm"]*1e3:.0f}-{row["d_p75_mm"]*1e3:.0f}, '
            f'range {row["d_min_mm"]*1e3:.0f}-{row["d_max_mm"]*1e3:.0f}) over {len(dd)} rows; '
            f'principal {row["d_major_median_mm"]*1e3:.0f}/{row["d_minor_median_mm"]*1e3:.0f} um; '
            f'centre slice {row["centre_slice"]:.0f}; width {row["width_mm"]:.3f} mm, thickness {row["section_thickness_mm"]:.3f} mm '
            f'(0.5-1.0 mm above/below the hole)')
        with open(out / f'hole_rows_{tag}.csv', 'w', encoding='utf-8') as fh:
            keys = list(R['rows'][0].keys()); fh.write(','.join(keys) + '\n')
            for r in R['rows']: fh.write(','.join(f'{r[k]:.5g}' for k in keys) + '\n')
        if n == 0 or tag == tags[-1]:
            f = R['full']; vx = R['vx']
            fig, ax = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
            A = R['A']; w = int(3 * f['r50'])
            zc, xc = int(round(f['zc'])), int(round(f['xc']))
            crop = A[max(zc - w, 0):zc + w, max(xc - w, 0):xc + w]
            ax[0].imshow(crop, cmap='gray', extent=[0, crop.shape[1] * vx, crop.shape[0] * vx, 0])
            t = np.linspace(0, 2 * np.pi, 200)
            ax[0].plot((f['xc'] - max(xc - w, 0) + f['r50'] * np.cos(t)) * vx,
                       (f['zc'] - max(zc - w, 0) + f['r50'] * np.sin(t)) * vx, 'r-', lw=1)
            ax[0].set_title(f'{tag}\nmean x-z section, half-level circle d = {2*f["r50"]*vx*1e3:.0f} µm', fontsize=8)
            ax[0].set_xlabel('x (mm)'); ax[0].set_ylabel('z (mm)')
            ax[1].plot(f['rc'] * vx * 1e3, f['prof'], '-')
            ax[1].axhline(0.5 * (f['inner'] + f['outer']), color='r', lw=0.8)
            ax[1].axvline(f['r50'] * vx * 1e3, color='r', lw=0.8)
            ax[1].set_xlabel('radius (µm)'); ax[1].set_ylabel('µ (1/mm)'); ax[1].set_title('radial profile', fontsize=9)
            ax[2].plot([r['y_mm'] for r in R['rows']], dd * 1e3, 'o-', ms=3, label='half-level')
            ax[2].plot([r['y_mm'] for r in R['rows']], ae * 1e3, 's-', ms=2, label='area-equivalent')
            ax[2].set_xlabel('position through thickness (mm)'); ax[2].set_ylabel('d (µm)')
            ax[2].legend(fontsize=8); ax[2].set_title('diameter along the hole axis', fontsize=9)
            fig.savefig(out / f'hole_section_{tag}.png', dpi=180); plt.close(fig)
    keys = list(summary[0].keys())
    with open(out / 'hole_summary.csv', 'w', encoding='utf-8') as fh:
        fh.write(','.join(keys) + '\n')
        for r in summary: fh.write(','.join(str(r[k]) for k in keys) + '\n')
    allmed = np.array([r['d_median_mm'] for r in summary])
    Wm = float(np.median([r['width_mm'] for r in summary])); Tm = float(np.median([r['section_thickness_mm'] for r in summary]))
    dm = float(np.median(allmed))
    sec = dict(width_mm=Wm, thickness_mm=Tm, hole_d_mm=dm, gross_area_mm2=Wm * Tm, net_area_mm2=(Wm - dm) * Tm,
               note='medians over all volumes; width/thickness measured 0.5-1.0 mm above and below the hole centre')
    if a.peak_load_n:
        sec.update(peak_load_N=a.peak_load_n, gross_stress_MPa=a.peak_load_n / (Wm * Tm),
                   net_section_stress_MPa=a.peak_load_n / ((Wm - dm) * Tm))
    log(f'section: W = {Wm:.3f} mm, t = {Tm:.3f} mm, d = {dm*1e3:.0f} um, net area {(Wm-dm)*Tm:.2f} mm2'
        + (f', net-section stress at {a.peak_load_n} N = {sec["net_section_stress_MPa"]:.1f} MPa' if a.peak_load_n else ''))
    js = dict(n_volumes=len(summary), d_median_of_volume_medians_mm=float(np.median(allmed)),
              d_range_of_volume_medians_mm=[float(allmed.min()), float(allmed.max())], section=sec,
              method='half-level radius of the radial profile (midway between hole interior and surrounding material), '
                     f'per row with +-{a.slab}-row slabs, {a.face_margin_mm} mm excluded next to each face',
              volumes=summary)
    (out / 'hole_summary.json').write_text(json.dumps(js, indent=1, ensure_ascii=False), encoding='utf-8')
    if any(r['load_mid_N'] is not None for r in summary):
        fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
        L = [r['load_mid_N'] for r in summary]
        ax.errorbar(L, [r['d_median_mm'] * 1e3 for r in summary],
                    yerr=[[ (r['d_median_mm'] - r['d_p25_mm']) * 1e3 for r in summary],
                          [ (r['d_p75_mm'] - r['d_median_mm']) * 1e3 for r in summary]], fmt='o', ms=4, capsize=2)
        ax.set_xlabel('load during window (N, mid)'); ax.set_ylabel('hole diameter (µm, median ± IQR)')
        fig.savefig(out / 'hole_vs_load.png', dpi=180); plt.close(fig)
    log(f'done -> {out}; median of volume medians {np.median(allmed)*1e3:.0f} um')


if __name__ == '__main__':
    main()
