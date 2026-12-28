# Retrospective time-resolved analysis of continuous-loading in situ X-ray CT

Analysis code for the manuscript "Retrospective time-resolved analysis of continuous-loading in situ X-ray computed tomography with quantified crack detection limits: application to an open-hole SiC/SiC composite at 1000 °C" (Y. Xu and B. Ao, submitted).

The code works on laboratory in situ CT scans acquired while the specimen is loaded continuously. It

1. assigns a time to every projection and detects an abrupt event (e.g. fracture) directly in the projections;
2. reconstructs each 360° scan as sliding short-scan windows (FDK with Parker weights) so that a window can end just before the event;
3. registers windows of consecutive scans and forms difference volumes inside a geometric analysis mask;
4. inserts synthetic cracks of known opening in the projection domain, reconstructs them with the same code and derives the probability of detection (POD);
5. converts measured difference signals into equivalent-opening upper bounds;
6. measures the hole and section geometry, and the fracture-surface topography of the broken halves.

No measured data are included. The processed data (decision statistics, slice profiles and results of the synthetic-crack trials) are published as supplementary data of the article; `control_sets.py` and `matched_null.py` run on them without the images. The raw projections and volumes are subject to confidentiality restrictions and are available from the corresponding author on reasonable request (see the Data availability statement of the article).

## Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`, `tifffile` and `torch` (`pip install -r requirements.txt`). Reconstruction and synthetic-crack insertion use PyTorch and run much faster on a CUDA GPU; `python src/insitu_recon.py check` reports the PyTorch / CUDA status.

`insitu_recon.py` reads the TESCAN UniTOM HR (Acquila) file layout of the in situ scans; `fracture_surface.py` reads headerless 16-bit raw volumes with a `Reconstruct.txt` file (post-fracture scans). Other layouts need an adapted reader.

## Pipeline

All scripts take `--help`. Default paths are relative to the working directory: raw scans in `data/insitu_scans`, results in folders named `results_...`. Run from the repository root with `src` on the path (or from inside `src`).

| Step | Command | Output |
|---|---|---|
| Time base and event detection | `python src/insitu_recon.py timeline --data data/insitu_scans --out results_v3` | `timeline.json`, `timeline_scans.csv` |
| Short-scan window reconstruction | `python src/insitu_recon.py recon --data data/insitu_scans --out results_v3` | window volumes `<scan>_<window>_p<first>-<last>.tif` + `.json` |
| Hole and section geometry | `python src/hole_measure.py --dir results_v3 --out results_hole` | `hole_summary.csv`, `hole_summary.json`, `hole_rows_<window>.csv` |
| Analysis mask (check figures) | `python src/specimen_mask.py --dir results_v3 --out results_mask` | mask QC figures |
| Difference series (steps, controls, post-fracture) | `python src/series_analysis.py --dir results_v3 --out results_v3/series_v5` | per-comparison slice profiles, `series_summary.csv` |
| Hole-wall check of the registration | `python src/hole_wall_change.py --dir results_v3 --out results_holewall_v3 --kinds step-matched control` | wall-displacement terms per comparison |
| Self-test of projector and reconstruction | `python src/crack_pod.py selftest` | console report |
| Probability of detection | `python src/crack_pod.py pod --dir results_v3 --data data/insitu_scans --out results_pod_v5 --surfaces planar measured --fracture-dir results_fracture_v2 --control-orientation step` | `pod_summary.json`, `pod_trials.csv`, `pairs/`, `kernels/` |
| POD with detector and focal-spot blur | `python src/blur_estimate.py --scan data/insitu_scans/0004_0 --out results_blur`, then the POD command above with `--out results_pod_v6 --kernel-dir results_pod_v6/kernels --blur-sigma-px 0.8` | `blur_estimate.json`, `edge_spread.png`; `results_pod_v6` |
| a50, a90 and nominal binomial bounds (the bounds assume independent trials and are not used in the article) | `python src/pod_ci.py --trials results_pod_v5/pod_trials.csv --out results_pod_v5/pod_ci.csv` | `pod_ci.csv` (a50, a90, a90/95, Clopper–Pearson intervals) |
| Window length vs detectability | `python src/crack_pod.py tradeoff --dir results_v3 --data data/insitu_scans --out results_tradeoff_v4` | `tradeoff.json`, `tradeoff.csv` |
| Equivalent-opening upper bounds | `python src/bound_response.py --dir results_v3 --kernels results_pod_v5/kernels --series results_v3/series_v5 --out results_bounds` | `response.json`, `bounds.csv` |
| Upper bounds with blurred kernels | `python src/bound_response.py --dir results_v3 --kernels results_pod_v6/kernels --kernel-tag _blur0.80x0.80 --series results_v3/series_v5 --out results_bounds_blur` | `response.json`, `bounds.csv` |
| Thermocouple contribution to mismatched comparisons (check) | `python src/thermocouple_check.py --scan data/insitu_scans/0004_0 --dir results_v3 --out results_thermocouple` | `tc_projections.npz`, `tc_volumes.npz` |
| Hole voxels in the mask (check) | `python src/hole_mask_check.py --dir results_v3 --hole-dir results_hole --out results_holemask` | `hole_mask_check.csv` |
| Additional matched comparisons and no-crack statistics of all steps | the POD command above with `--out results_pod_v7 --kernel-dir results_pod_v3/kernels --extra-matched --step-nulls` | `pairs/step__*.json` (with `null` and `profile`), `step_nulls.csv` |
| Pooled controls against controls by window type: false-call limits, thresholds and POD | `python src/control_sets.py --pairs results_pod_v7/pairs --summary results_pod_v7/pod_summary.json --out results_control_sets` | `control_maxima.csv`, `step_baselines.csv`, `trials.csv`, `pod_by_control_set.csv`, `a90_leave_out.csv` |
| Crack responses for the other window ranges | `python src/bound_response.py --kernels results_pod_v3/kernels --window p0000-0556 --out results_bounds_w00` (and `--window p0245-0801 --out results_bounds_w01`) | `response.json` |
| Matched comparisons as their own reference; bounds of all matched comparisons | `python src/matched_null.py --pairs results_pod_v7/pairs --summary results_pod_v7/pod_summary.json --response w00=results_bounds_w00/response.json --response w01=results_bounds_w01/response.json --response w02=results_bounds/response.json --out results_matched` | `matched_nulls.csv`, `matched_pod_*.csv`, `matched_bounds.csv` |
| Sensitivity: uniform crack contrast | the POD command above with `--out results_pod_v8 --kernel-dir results_pod_v8/kernels --contrast-mode uniform` | as for the POD |
| Sensitivity: 101-slice running median | the POD command above with `--out results_pod_v9 --kernel-dir results_pod_v3/kernels --median-window 101` | as for the POD |
| Location of the largest dark regions (check) | `python src/crack_pod.py regions --dir results_v3 --out results_regions --pairs <ref_tag>:<target_tag> ...` | `regions.csv`, `region__*.png` |
| Lateral, thickness and slice distribution of a difference (check) | `python src/crack_pod.py zonemap --dir results_v3 --out results_zonemap --pairs <ref_tag>:<target_tag> ...` | `zonemap__*.npz`, `zonemap__*.png` |
| Zone integrals, noise and bounds of the zonemap comparisons; ligament means, ring-type arc, block-shift strain | `python src/zonemap_stats.py bounds --dir results_zonemap --response w00=results_bounds_w00/response.json --response w01=results_bounds_w01/response.json --response w02=results_bounds/response.json` (sub-commands `ligaments`, `arc` and `strain` take `--dir`) | console tables |
| Comparisons over several load steps | the zonemap command above with pairs several scans apart and `--out results_zonemap_multistep`, then `zonemap_stats.py bounds` | `zonemap__*.npz`; console table |
| Reconstruction variants (common rotation centre, common or no ring correction) | `python src/insitu_recon.py recon --data data/insitu_scans --out results_v4_ringcommon --cor 352.876 --ring-from 0004_0` (or `--no-ring` in place of `--ring-from`), then zonemap and `zonemap_stats.py` | window volumes |
| Vendor full-scan reconstructions on the same grid | `python src/vendor_volume.py --data data/insitu_scans --ref-dir results_v3 --out results_vendor --scans 0000_0 0001_0 ...` | volumes for zonemap |
| Crack response per crack plane | `python src/plane_response.py --dir results_v3 --kernels results_pod_v3/kernels --out results_plane_response` | `plane_response.csv` |
| Row profiles of the projections (detector check) | `python src/detector_rows.py --data data/insitu_scans --out results_detector_rows` | `rows.npz`, `rows_diff.png` |
| Force decreases during loading and axial tracking of the specimen in the projections | `python src/force_decreases.py --data data/insitu_scans --timeline results_v3 --out results_force` | `decreases.csv`, `rise_onsets.csv`, `tracking.csv`, `tracking_fit.csv` |
| Orientation of the fracture halves and fracture height per ligament | `python src/fracture_orientation.py --dir results_v3 --fracture-dir results_fracture_v2 --out results_post_fracture` | `fracture_orientation.json` |
| Voids below the fracture surface per ligament (post-fracture CT) | `python src/post_fracture_damage.py --vol <half volume .raw> --label 301-110kV --fracture-dir results_fracture_v2 --width-sign -1 --out results_post_fracture` | `<label>_depth_profile.csv`, `.png` |
| Fracture surfaces of both halves | `python src/fracture_pair.py --root data/post_fracture --kv 110 --out results_fracture_v2` | height maps, roughness statistics |
| Mating of the halves | `python src/fracture_mate.py --dir results_fracture_v2 --out results_fracture_mate` | `mate_summary.json` |

Notes

- `crack_pod.py pod --control-orientation step` builds the controls in the same subtraction order and angular offset as the step comparisons (window j of scan k minus the last window of scan k). This is the setting used in the article; the default `within` reproduces earlier runs. The two windows of a control belong to one scan, but loading continued during the scan, so the controls are assumed, not known, to contain no new damage.
- The controls are of two types (target window w00 or w01), whose statistics do not overlap. The article therefore limits the false-call probability to 3/8 = 0.375 per comparison (seven controls of the same type, exchangeability assumed within the type) and gives 3/15 = 0.20 (all 14 controls pooled) only for comparison.
- a90 is an empirical value over the tested crack planes, not a general detection limit of CT.
- `crack_pod.py pod --blur-sigma-px` blurs the crack-only projections with a Gaussian (detector pixels) before reconstruction. The value 0.8 px is the upper estimate from `blur_estimate.py`. Control comparisons carry no crack and are re-used from an unblurred run if their cache files are copied into the new `pairs/` folder.
- All synthetic cracks are inserted into copies of the data in memory; measured projections and volumes are never modified.
- `mask_diag.py` and `export_slab.py` are diagnostic tools used during development; `specimen_drawing.py` draws the specimen figure.

## Citing

Please cite the archived version listed on Zenodo; the metadata are in `CITATION.cff`.

## Licence

MIT, see `LICENSE`.
