"""Register the two fracture halves as a mating pair and test how well they match.

Inputs : the outputs of fracture_surface.py (v2) for both halves
         ({label}_height_mm.npy, {label}_footprint_bin2.npy, {label}_stats.json).
Method : half B is mirrored (left-right or up-down), rotated in steps and shifted;
         for each case the masked normalised cross-correlation (NCC) between the
         height map of A and the negated height map of B is computed by FFT.
         The best case defines the registration. The match is then checked at
         several length scales (Gaussian high-pass), and the sensitivity of the
         fine-scale correlation to small extra shifts is reported.
Outputs: mate_summary.json, mate_maps.png, mate_scale.png, mate_gap_mm.npy
Observation only: a local mismatch is NOT interpreted as missing material unless
the fine-scale correlation shows that the registration is that precise.
"""
import argparse, json, os
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(d, label, erode):
    H = np.load(os.path.join(d, f'{label}_height_mm.npy'))
    F = np.load(os.path.join(d, f'{label}_footprint_bin2.npy')).astype(bool)
    st = json.load(open(os.path.join(d, f'{label}_stats.json'), encoding='utf-8'))
    F = F & np.isfinite(H)
    if erode > 0:
        F = ndi.binary_erosion(F, iterations=erode)
    return H, F, float(st['height_map_grid_mm'])


def find_groove(H, F, vb, search_mm=0.35):
    """Half-hole groove: a straight valley running along x. Returns (slope, intercept) of its
    centreline in pixel coordinates (row = slope*col + intercept) and the per-column minima."""
    yy, xx = np.nonzero(F)
    A = np.c_[xx, yy, np.ones(len(xx))]
    c, *_ = np.linalg.lstsq(A, H[F], rcond=None)
    D = np.full(H.shape, np.nan); D[F] = H[F] - A @ c
    rowmed = np.array([np.nanmedian(D[i]) if F[i].sum() > 50 else np.nan for i in range(H.shape[0])])
    r0 = int(np.nanargmin(rowmed)); w = int(round(search_mm / vb))
    Ds = ndi.gaussian_filter(np.where(F, D, 0.0), 2) / np.maximum(ndi.gaussian_filter(F.astype(float), 2), 1e-6)
    cols, rows = [], []
    for j in range(H.shape[1]):
        lo, hi = max(r0 - w, 0), min(r0 + w + 1, H.shape[0])
        m = F[lo:hi, j]
        if m.sum() < 0.8 * (hi - lo):
            continue
        cols.append(j); rows.append(lo + int(np.argmin(np.where(m, Ds[lo:hi, j], np.inf))))
    cols, rows = np.array(cols, float), np.array(rows, float)
    keep = np.ones(len(cols), bool)
    for _ in range(3):  # robust line fit
        k, b = np.polyfit(cols[keep], rows[keep], 1)
        res = rows - (k * cols + b); s = 1.4826 * np.median(np.abs(res[keep]))
        keep = np.abs(res) < max(3 * s, 2)
    return float(k), float(b), float(rowmed[r0])


def groove_mask(shape, k, b, half_px):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.abs(yy - (k * xx + b)) / np.sqrt(1 + k * k) <= half_px


def transform(H, F, flip, theta):
    Hf = np.where(F, H, 0.0); Ff = F.astype(float)
    if flip == 'lr': Hf, Ff = Hf[:, ::-1], Ff[:, ::-1]
    if flip == 'ud': Hf, Ff = Hf[::-1, :], Ff[::-1, :]
    if theta != 0:
        Hf = ndi.rotate(Hf, theta, reshape=False, order=1)
        Ff = ndi.rotate(Ff, theta, reshape=False, order=1)
    return Hf, Ff > 0.99


def pad(a, S, fill=0.0):
    o = np.full(S, fill, dtype=a.dtype); o[:a.shape[0], :a.shape[1]] = a; return o


def ncc_map(a, ma, b, mb, S, min_frac):
    """Masked NCC of a with -b over the overlap, for all integer shifts of b (FFT)."""
    A = pad(np.where(ma, a, 0.0), S); MA = pad(ma.astype(float), S)
    B = pad(np.where(mb, -b, 0.0), S); MB = pad(mb.astype(float), S)
    f = np.fft.rfft2
    fA, fMA, fB, fMB = f(A), f(MA), f(B), f(MB)
    cc = lambda X, Y: np.fft.irfft2(X * np.conj(Y), s=S)
    n = cc(fMA, fMB); sab = cc(fA, fB); sa = cc(fA, fMB); sb = cc(fMA, fB)
    saa = cc(f(A * A), fMB); sbb = cc(fMA, f(B * B))
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (sab - sa * sb / n) / np.sqrt((saa - sa ** 2 / n) * (sbb - sb ** 2 / n))
    r[~np.isfinite(r)] = -np.inf
    r[n < min_frac * min(ma.sum(), mb.sum())] = -np.inf
    return r


def apply_shift(X, sh, S, shape, fill):
    return np.roll(np.roll(pad(X, S, fill), sh[0], 0), sh[1], 1)[:shape[0], :shape[1]]


def plane_resid(Z, M, vb):
    yy, xx = np.nonzero(M)
    A = np.c_[xx * vb, yy * vb, np.ones(len(xx))]
    c, *_ = np.linalg.lstsq(A, Z[M], rcond=None)
    R = np.full(Z.shape, np.nan); R[M] = Z[M] - A @ c
    return R


def highpass(Z, M, s_px):
    Z0 = np.where(M, Z, 0.0)
    w = ndi.gaussian_filter(M.astype(float), s_px)
    return np.where(M, Z - ndi.gaussian_filter(Z0, s_px) / np.maximum(w, 1e-6), np.nan)


def corr(a, b, m):
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', required=True, help='folder with the fracture_surface.py outputs')
    p.add_argument('--a', default='301-110kV'); p.add_argument('--b', default='302-110kV')
    p.add_argument('--out', required=True)
    p.add_argument('--erode', type=int, default=15, help='extra footprint erosion, bin2 px')
    p.add_argument('--theta-max', type=float, default=12.0)
    p.add_argument('--theta-step', type=float, default=0.5)
    p.add_argument('--no-groove-constraint', dest='groove_constraint', action='store_false',
                   help='use the best NCC anywhere instead of requiring the two hole grooves to coincide')
    p.add_argument('--groove-offset-tol-um', type=float, default=50.0)
    p.add_argument('--groove-angle-tol-deg', type=float, default=1.0)
    p.add_argument('--min-overlap', type=float, default=0.6)
    p.add_argument('--groove-halfwidth-mm', type=float, default=0.3,
                   help='half-width of the band around the half-hole groove excluded from matching (0 = no exclusion)')
    p.add_argument('--scales-mm', default='0.1,0.3,1.0')
    p.add_argument('--shifts-px', default='2,5,10,20')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    H1, F1, vb = load(a.dir, a.a, a.erode)
    H2, F2, vb2 = load(a.dir, a.b, a.erode)
    assert abs(vb - vb2) < 1e-9, 'different grids'
    S = (2 * max(H1.shape[0], H2.shape[0]), 2 * max(H1.shape[1], H2.shape[1]))
    # The hole is a void cut in half: its two grooves are concave on BOTH halves, so they
    # anti-correlate under the mating model (A = -B) and would push the registration away.
    # They are excluded from matching and used afterwards as an independent check.
    g1 = find_groove(H1, F1, vb); g2 = find_groove(H2, F2, vb)
    half = a.groove_halfwidth_mm / vb
    F1_all, F2_all = F1.copy(), F2.copy()
    if a.groove_halfwidth_mm > 0:
        F1 = F1 & ~groove_mask(H1.shape, g1[0], g1[1], half)
        F2 = F2 & ~groove_mask(H2.shape, g2[0], g2[1], half)
    print(f'groove A: row = {g1[0]:.4f}*col + {g1[1]:.1f}, depth {g1[2]*1e3:.0f} um; '
          f'groove B: row = {g2[0]:.4f}*col + {g2[1]:.1f}, depth {g2[2]*1e3:.0f} um', flush=True)

    line = np.zeros(H2.shape, float)
    for j in range(H2.shape[1]):
        i = int(round(g2[0] * j + g2[1]))
        if 0 <= i < H2.shape[0]: line[i, j] = 1.0
    colsA = np.nonzero(F1_all.any(0))[0]; jm = colsA.mean()
    dyv = (np.arange(S[0]) + S[0] // 2) % S[0] - S[0] // 2
    dxv = (np.arange(S[1]) + S[1] // 2) % S[1] - S[1] // 2

    def groove_after(flip, th):
        Lr, _ = transform(line, np.ones_like(F2), flip, th)
        cj, ci = [], []
        for j in range(Lr.shape[1]):
            c = Lr[:, j]
            if c.sum() > 0.3: cj.append(j); ci.append((np.arange(len(c)) * c).sum() / c.sum())
        return np.polyfit(cj, ci, 1)

    # Search every mirror x rotation; for each, the full NCC map over integer shifts.
    # unconstrained = best NCC anywhere; groove-constrained = best NCC among registrations that put
    # the two groove centrelines on top of each other (angle and mean offset within tolerance).
    rows = []
    for flip in ('lr', 'ud'):
        for th in np.arange(-a.theta_max, a.theta_max + 1e-9, a.theta_step):
            Hr, Fr = transform(H2, F2, flip, th)
            r = ncc_map(H1, F1, Hr, Fr, S, a.min_overlap)
            kb, bb = groove_after(flip, th)
            dang = float(np.degrees(np.arctan(kb) - np.arctan(g1[0])))
            off_um = ((kb * (jm - dxv[None, :]) + bb + dyv[:, None]) - (g1[0] * jm + g1[1])) * vb * 1e3
            iu = np.unravel_index(np.argmax(r), r.shape)
            rc = np.where(np.abs(off_um) <= a.groove_offset_tol_um, r, -np.inf)
            ic = np.unravel_index(np.argmax(rc), rc.shape)
            rows.append(dict(mirror=flip, rotation_deg=float(th), groove_angle_diff_deg=dang,
                             ncc_free=float(r[iu]), shift_free=(int(dyv[iu[0]]), int(dxv[iu[1]])),
                             groove_offset_free_um=float(off_um[iu]),
                             ncc_groove=float(rc[ic]), shift_groove=(int(dyv[ic[0]]), int(dxv[ic[1]]))))
        print(f'mirror {flip}: done', flush=True)
    free = max(rows, key=lambda x: x['ncc_free'])
    cand = [x for x in rows if abs(x['groove_angle_diff_deg']) <= a.groove_angle_tol_deg]
    if a.groove_constraint and cand:
        best = max(cand, key=lambda x: x['ncc_groove'])
        flip, th, r, sh = best['mirror'], best['rotation_deg'], best['ncc_groove'], best['shift_groove']
        mode = 'groove-constrained'
    else:
        best = free
        flip, th, r, sh = free['mirror'], free['rotation_deg'], free['ncc_free'], free['shift_free']
        mode = 'unconstrained'
    per_flip = {f: max(x['ncc_free'] for x in rows if x['mirror'] == f) for f in ('lr', 'ud')}
    print(f'unconstrained best: mirror {free["mirror"]}, rot {free["rotation_deg"]:.1f}, NCC {free["ncc_free"]:.3f}, '
          f'groove offset {free["groove_offset_free_um"]:.0f} um', flush=True)
    print(f'used ({mode}): mirror {flip}, rot {th:.1f}, NCC {r:.3f}, shift {sh}, '
          f'groove angle diff {best["groove_angle_diff_deg"]:.2f} deg', flush=True)

    kb, bb = groove_after(flip, th)
    offs = np.array([(kb * (j - sh[1]) + bb + sh[0]) - (g1[0] * j + g1[1]) for j in colsA]) * vb * 1e3
    groove_check = {'mean_offset_um': float(offs.mean()), 'max_abs_offset_um': float(np.abs(offs).max()),
                    'angle_diff_deg': float(best['groove_angle_diff_deg'])}
    print(f'groove alignment: mean offset {groove_check["mean_offset_um"]:.0f} um, '
          f'max |offset| {groove_check["max_abs_offset_um"]:.0f} um', flush=True)

    Hr, Fr = transform(H2, F2, flip, th)
    H2r = apply_shift(Hr, sh, S, H1.shape, 0.0)
    M = F1 & apply_shift(Fr, sh, S, H1.shape, False)
    H2r = np.where(M, H2r, np.nan)
    # maps over the full footprint (groove included) for display
    Hra, Fra = transform(H2, F2_all, flip, th)
    Mall = F1_all & apply_shift(Fra, sh, S, H1.shape, False)
    H2all = np.where(Mall, apply_shift(Hra, sh, S, H1.shape, 0.0), np.nan)
    A1 = plane_resid(H1, M, vb); A2 = plane_resid(H2r, M, vb)
    gap = plane_resid(-(H1 + H2r), M, vb)   # + = more separated than the best-fit plane
    # display versions on the full footprint, using the plane fitted outside the groove
    def resid_with(Z, Mfit, Mshow):
        yy, xx = np.nonzero(Mfit); Am = np.c_[xx * vb, yy * vb, np.ones(len(xx))]
        c, *_ = np.linalg.lstsq(Am, Z[Mfit], rcond=None)
        yy, xx = np.nonzero(Mshow); R = np.full(Z.shape, np.nan)
        R[Mshow] = Z[Mshow] - np.c_[xx * vb, yy * vb, np.ones(len(xx))] @ c; return R
    A1d = resid_with(H1, M, Mall); A2d = resid_with(H2all, M, Mall)
    gapd = resid_with(-(H1 + H2all), M, Mall)
    np.save(os.path.join(a.out, 'mate_gap_mm.npy'), gapd)

    scales = [float(s) for s in a.scales_mm.split(',')]
    shifts = [int(s) for s in a.shifts_px.split(',')]
    scale_rows = []
    for s_mm in scales:
        ha = highpass(H1, M, s_mm / vb); hb = -highpass(H2r, M, s_mm / vb)
        m = M & np.isfinite(ha) & np.isfinite(hb)
        row = {'highpass_sigma_mm': s_mm, 'r': corr(ha, hb, m), 'r_after_extra_shift': {}}
        for d in shifts:
            bb = np.roll(hb, d, 1); mm = m & np.roll(m, d, 1)
            row['r_after_extra_shift'][f'{d}px_{d * vb * 1e3:.0f}um'] = corr(ha, bb, mm)
        scale_rows.append(row)
        print(f'high-pass {s_mm} mm: r = {row["r"]:.3f}  after shifts {row["r_after_extra_shift"]}', flush=True)

    g = gap[M]
    out = {
        'halves': [a.a, a.b], 'grid_mm': vb, 'extra_erosion_px': a.erode,
        'registration_mode': mode,
        'best_mirror': flip, 'rotation_deg': th, 'shift_px_yx': list(sh),
        'ncc': r, 'ncc_best_by_mirror_unconstrained': per_flip,
        'unconstrained_best': free,
        'overlap_mm2': float(M.sum() * vb * vb),
        'Sq_a_um': float(np.nanstd(A1[M]) * 1e3), 'Sq_b_um': float(np.nanstd(A2[M]) * 1e3),
        'groove_A': {'slope': g1[0], 'intercept_px': g1[1], 'row_median_depth_um': g1[2] * 1e3},
        'groove_B': {'slope': g2[0], 'intercept_px': g2[1], 'row_median_depth_um': g2[2] * 1e3},
        'groove_halfwidth_mm_excluded': a.groove_halfwidth_mm,
        'groove_alignment_check': groove_check,
        'gap_std_um': float(g.std() * 1e3),
        'gap_percentiles_um': {str(q): float(np.percentile(g, q) * 1e3) for q in (1, 5, 25, 50, 75, 95, 99)},
        'scale_check': scale_rows,
        'note': 'The gap map is meaningful only at length scales where the high-pass correlation is high '
                'and drops with extra shift. Do not interpret fine-scale gap values as missing material.'
    }
    json.dump(out, open(os.path.join(a.out, 'mate_summary.json'), 'w', encoding='utf-8'), indent=1, default=float)
    with open(os.path.join(a.out, 'mate_search.csv'), 'w', encoding='utf-8') as fh:
        keys = list(rows[0].keys()); fh.write(','.join(keys) + '\n')
        for x in rows: fh.write(','.join(str(x[k]).replace(',', ';') for k in keys) + '\n')

    # figures
    ys, xs = np.nonzero(Mall); sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    ext = [0, (xs.max() - xs.min() + 1) * vb, (ys.max() - ys.min() + 1) * vb, 0]
    lim = np.nanpercentile(np.abs(np.r_[A1[M], A2[M]]), 99) * 1e3
    glim = np.nanpercentile(np.abs(g), 99) * 1e3
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
    for k, (Z, t) in enumerate([(A1d, f'{a.a}: height (plane removed)'),
                                (-A2d, f'{a.b}: mirrored, registered, negated'),
                                (gapd, 'separation map (A + B, plane removed)')]):
        L = glim if k == 2 else lim
        im = ax[k].imshow(Z[sl] * 1e3, cmap='RdBu_r' if k == 2 else 'viridis', vmin=-L, vmax=L, extent=ext)
        ax[k].set_title(t, fontsize=9); ax[k].set_xlabel('mm'); ax[k].set_ylabel('mm')
        fig.colorbar(im, ax=ax[k], label='µm', shrink=0.8)
        if a.groove_halfwidth_mm > 0:
            xx = np.array([xs.min(), xs.max()])
            for d in (-half, half):
                yl = g1[0] * xx + g1[1] + d * np.sqrt(1 + g1[0] ** 2)
                ax[k].plot((xx - xs.min()) * vb, (yl - ys.min()) * vb, 'w--', lw=0.8)
    fig.suptitle(f'Mating of the two fracture halves: mirror {flip}, rotation {th:.1f}°, NCC {r:.2f} '
                 f'(other mirror ≤ {per_flip["lr" if flip == "ud" else "ud"]:.2f}); '
                 f'groove offset {groove_check["mean_offset_um"]:.0f} µm (dashed: excluded band)', fontsize=10)
    fig.savefig(os.path.join(a.out, 'mate_maps.png'), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    for row in scale_rows:
        xs_um = [0] + [d * vb * 1e3 for d in shifts]
        ys_r = [row['r']] + list(row['r_after_extra_shift'].values())
        ax.plot(xs_um, ys_r, 'o-', label=f'high-pass σ = {row["highpass_sigma_mm"]} mm')
    ax.set_xlabel('extra shift after registration (µm)'); ax.set_ylabel('correlation A vs −B')
    ax.axhline(0, color='0.6', lw=0.8); ax.legend(fontsize=8)
    ax.set_title('Scale dependence of the match', fontsize=10)
    fig.savefig(os.path.join(a.out, 'mate_scale.png'), dpi=200); plt.close(fig)
    print('done ->', a.out)


if __name__ == '__main__':
    main()
