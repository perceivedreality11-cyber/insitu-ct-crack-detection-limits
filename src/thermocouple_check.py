"""
tc_test.py - does the thermocouple in the projections produce the fixed artefact at slices 344-348?

1. In the projections of one scan where the thermocouple is visible (near passage ~318-393, far passage
   ~818-948), the thermocouple footprint is found as the excess over a temporal running median, and the
   specimen-only signal under it is estimated by linear interpolation in projection angle, pixel by pixel.
   P_tc = P - P_specimen (zero outside the footprint).
2. P_tc is reconstructed with the window geometry (same filter, Parker weights, backprojector as insitu_recon)
   for windows w00 (0-556), w01 (245-801) and w02 (490-1046).
3. The predicted thermocouple contribution to a comparison D = target - reference is R_target - R_reference;
   its in-mask slice mean is compared with the measured slice-mean profiles of the comparisons
   (done separately from tc_volumes.npz and the series *_slices.csv files).
Runs on the CPU in a few minutes. Projection numbers of the passages are those of scan 0004.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, pandas as pd
import insitu_recon as ir
import torch
from scipy.ndimage import median_filter, binary_dilation

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scan", default="data/insitu_scans/0004_0", help="raw scan folder")
ap.add_argument("--dir", default="results_v3", help="folder with the window JSON files")
ap.add_argument("--near", type=int, nargs=2, default=(318, 393), help="first/last projection of the near passage")
ap.add_argument("--far", type=int, nargs=2, default=(818, 948), help="first/last projection of the far passage")
ap.add_argument("--slices", type=int, nargs=2, default=(250, 520))
ap.add_argument("--out", default="results_thermocouple")
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
scan = ir.Scan(Path(args.scan))
flat, dark = scan.flat_dark()
den = np.clip(flat - dark, 1, None)
def P(i):
    raw = ir.read_tif(scan.proj[i]).astype(np.float32)
    return -np.log(np.clip((raw - dark) / den, 1e-4, None))

ROWMAX = {"near": 280, "far": 420}
blocks = {"near": list(range(args.near[0], args.near[1] + 1)), "far": list(range(args.far[0], args.far[1] + 1))}
out = {}
for name, idx in blocks.items():
    A = np.stack([P(i) for i in idx])                      # (T, rows, cols)
    med = median_filter(A, size=(41, 1, 1), mode="nearest")
    H = A - med
    m = H > 0.5                                           # thermocouple ~1, specimen changes <= 0.3
    m[:, ROWMAX[name]:] = False                           # thermocouple only in the upper part
    m = binary_dilation(m, structure=np.ones((3, 9, 9), bool))
    # no thermocouple in the first/last 3 projections of each block (checked visually)
    m[:3] = False; m[-3:] = False
    T, R, C = A.shape
    flatA = A.reshape(T, -1).copy(); fm = m.reshape(T, -1)
    cols = np.where(fm.any(0))[0]
    sub = flatA[:, cols]; sub[fm[:, cols]] = np.nan
    sub = pd.DataFrame(sub).interpolate(axis=0, limit_direction="both").to_numpy(np.float32)
    est = A.reshape(T, -1).copy(); est[:, cols] = sub
    Ptc = (A.reshape(T, -1) - est).reshape(T, R, C)
    Ptc[~m] = 0.0
    out[name] = (idx, Ptc, m)
    print(name, "footprint pixels per projection (max)", int(m.reshape(T, -1).sum(1).max()),
          "P_tc max", float(Ptc.max()), "rows with footprint", np.where(m.any((0, 2)))[0][[0, -1]])
np.savez_compressed(OUT / "tc_projections.npz", **{f"{k}_idx": np.array(v[0]) for k, v in out.items()},
                    **{f"{k}_Ptc": v[1].astype(np.float16) for k, v in out.items()})

def recon_subset(win, idx_sub, Psub, z_list, crop, geo, pad=256, zchunk=8, batch=16, device=torch.device("cpu")):
    """insitu_recon.reconstruct restricted to the projections idx_sub of the window win=(first,last):
    the weights (cosine, Parker, angular step) are those of the full window, so the result equals the
    reconstruction of the window with all other projections set to zero."""
    idx = np.arange(win[0], win[1] + 1)
    beta_all = idx * math.radians(scan.angle_step_deg())
    sel = np.searchsorted(idx, idx_sub)
    nrows, nc = flat.shape
    r0, r1 = geo.rows_needed(min(z_list), max(z_list), crop, nrows)
    Pw = Psub[:, r0:r1].astype(np.float32).copy()
    beta = beta_all[sel]
    u = (np.arange(nc) - geo.cor) * scan.du
    v = (np.arange(r0, r1) - scan.cv) * scan.du
    Pw *= (scan.sdd / np.sqrt(scan.sdd ** 2 + u[None, :] ** 2 + v[:, None] ** 2)).astype(np.float32)[None]
    brel_all = beta_all - beta_all[0]
    delta = (brel_all[-1] - math.pi) / 2
    gamma = geo.psign * np.arctan(u / scan.sdd)
    Pw *= ir.parker_weights(brel_all, gamma, delta)[sel][:, None, :]
    wts = np.gradient(beta_all)[sel]
    F = ir.ramp_filter(Pw, scan.du * scan.sod / scan.sdd, pad, torch, device)
    X, Y = geo.xy(crop)
    Xt = torch.tensor(X, dtype=torch.float32); Yt = torch.tensor(Y, dtype=torch.float32)
    Hh, W = X.shape; nb, nr, _ = F.shape
    vol = np.empty((len(z_list), Hh, W), np.float32)
    beta_t = torch.tensor(geo.rot * beta, dtype=torch.float32); w_t = torch.tensor(wts, dtype=torch.float32)
    Fi = F[:, None]
    for z0 in range(0, len(z_list), zchunk):
        zz = torch.tensor(np.asarray(z_list[z0:z0 + zchunk], float), dtype=torch.float32); Zc = zz.numel()
        acc = torch.zeros((Zc, Hh, W))
        for b0 in range(0, nb, batch):
            c = torch.cos(beta_t[b0:b0 + batch])[:, None, None]; s = torch.sin(beta_t[b0:b0 + batch])[:, None, None]
            B = c.shape[0]
            tt = Xt[None] * c + Yt[None] * s; ss = -Xt[None] * s + Yt[None] * c
            M = scan.sod / (scan.sod + ss)
            col = geo.cor + tt * M * (scan.sdd / scan.sod) / scan.du
            row = scan.cv - r0 + (zz[None, :, None, None] - scan.cv) * geo.kz * M[:, None]
            gx = (2 * col / (nc - 1) - 1)[:, None].expand(B, Zc, Hh, W); gy = 2 * row / (nr - 1) - 1
            grid = torch.stack([gx, gy], -1).reshape(B, Zc * Hh, W, 2)
            smp = torch.nn.functional.grid_sample(Fi[b0:b0 + B], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            acc += (smp.view(B, Zc, Hh, W) * (M * M * w_t[b0:b0 + B, None, None])[:, None]).sum(0)
        vol[z0:z0 + Zc] = acc.numpy()
    return vol

wj = {w: json.loads((Path(args.dir) / f"{scan.name}_{w}.json").read_text()) for w in ("w00_p0000-0556", "w01_p0245-0801", "w02_p0490-1046")}
z_list = list(range(args.slices[0], args.slices[1] + 1))
res = {}
torch.set_num_threads(max(1, torch.get_num_threads()))
for w, j in wj.items():
    win = (j["first_projection"], j["last_projection"])
    geo = ir.Geometry(scan, j["rotation_centre_px"], j["rot_sign"], j["parker_sign"], tuple(j["grid_shift_px"]))
    crop = tuple(j["crop_rows_cols"])
    vol = np.zeros((len(z_list),) + (crop[1] - crop[0], crop[3] - crop[2]), np.float32)
    for name, (idx, Ptc, m) in out.items():
        keep = [k for k, i in enumerate(idx) if win[0] <= i <= win[1]]
        if not keep:
            continue
        t = time.time()
        vol += recon_subset(win, [idx[k] for k in keep], Ptc[keep], z_list, crop, geo)
        print(w, name, len(keep), "projections", f"{time.time() - t:.0f} s", flush=True)
    res[w] = vol
np.savez_compressed(OUT / "tc_volumes.npz", z=np.array(z_list), **{k: v.astype(np.float16) for k, v in res.items()})
print("done")
