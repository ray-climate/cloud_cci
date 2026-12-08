# SLSTR × EarthCARE collocation

ORAC SLSTR pixels matched to EarthCARE ACM-CAP (cloud properties) and A-CTH
(cloud-top height). The CSVs are on JASMIN only:
`/gws/pw/j07/nceo_aerosolfire/slstr_v5.1_new_snowice_val/`

One file per day, 91 columns:

| Folder | Files | Pixels |
|---|---|---|
| `2025-12/` | `slstra_acmcap_pixels_2025-12-DD.csv` (Sentinel-3A) | 1,785,588 |
| `2026-04/` | `slstra_acmcap_pixels_2026-04-DD.csv` (Sentinel-3A) | 1,571,167 |
| `2026-04/` | `slstrb_acmcap_pixels_2026-04-DD.csv` (Sentinel-3B) | 1,254,493 |

- `slstr_acmcap_pixels_2025-12-15.csv` — the original one-day pilot (identical
  to the 15 December file above)
- `quicklook.png` — the pilot day: where the matches are, plus a first ORAC vs
  EarthCARE look

## Collocation strategy

- **One row = one SLSTR pixel** (Sentinel-3A or 3B, ORAC `v5.1_new_snowice`) that
  EarthCARE flew over. Each ACM-CAP profile (~1 km apart) goes to its nearest
  pixel centre, within 1.5 km.
- If two profiles fall in the same pixel (11% of rows) they are averaged;
  `n_profiles` says how many.
- A-CTH is on a slightly different along-track grid, so each ACM-CAP profile
  takes the A-CTH profile nearest in time (same frame, within 0.15 s).
- **Time window is ±60 min**, and the time difference is saved as `dt_s`
  (EarthCARE − SLSTR, seconds), so you can pick your own threshold.
  ±10 min leaves 287,441 pixels in December 2025 and 449,136 in April 2026
  (3A + 3B).
- If two SLSTR orbits see the same place inside the window, both are kept.
  Likewise, a pixel crossed by two consecutive EarthCARE orbits inside the
  window gets one row per orbit (a few hundred rows in April), so the unique
  key is pixel + `ec_frame`.
- **Nothing is filtered**: night, clear sky and poor-quality retrievals are all
  in there, with flags.
- All matches are polar (poleward of 70.6° latitude), because that is where the two orbits
  cross close in time. Daytime pixels are Antarctic only in December and
  Arctic only in April.

## Output format

Empty cell = missing.

**Keys and match quality**

| Column | Meaning |
|---|---|
| `slstr_granule`, `slstr_along_track`, `slstr_across_track` | ORAC primary file and 0-based pixel indices — use these to join to another ORAC version |
| `slstr_time`, `slstr_lat`, `slstr_lon` | Pixel scan time and position |
| `ec_frame`, `ec_file`, `ec_index_nearest` | ACM-CAP frame, file and nearest profile index |
| `ec_time`, `ec_lat`, `ec_lon` | Nearest profile time and position |
| `n_profiles`, `distance_km`, `dt_s` | Profiles in the pixel, distance to pixel centre, time difference |

**ORAC — `orac_*`**

Copied straight from the primary file with the same names: `cot`, `cer`, `cwp`,
`cth`, `ctt`, `ctp` (plus `_corrected` and `_uncertainty`), `phase`,
`ann_phase`, `cldtype`, `cldmask`, `qcflag`, `costja`, `costjm`, `niter`,
`illum`, `lsflag`, `dem`, `stemp`, and the solar/satellite angles.
`orac_cot_3x3_*` and `orac_cth_3x3_*` are the mean/std over the surrounding
3×3 pixels.

**ACM-CAP — `acmcap_*`**

ACM-CAP is a profile, so each one is reduced to column values:

| Column | Meaning |
|---|---|
| `cot_liquid`, `cot_ice`, `cot_total` | Optical depth (ice = integrated ice extinction) |
| `cer_liquid_col`, `cer_ice_col` | Effective radius (µm), extinction-weighted over the column |
| `lwp`, `iwp`, `rwp` | Liquid, ice and rain water path (g m⁻²) |
| `phase_col` | 0 clear, 1 liquid only, 2 ice only, 3 both (a phase counts if its optical depth ≥ 0.01) |
| `quality_status`, `convergence_status`, `synergy_status`, `*_assim_status` | ACM-CAP flags as in the product (0 = good) |
| `cot_liquid_lnerr`, `iwp_lnerr`, `aod`, `cost_function`, `elevation_m`, `tropopause_m` | Straight from the product |

**A-CTH — `acth_*`**

Cloud-top height comes from the A-CTH product (ACM-CAP has none):

| Column | Meaning |
|---|---|
| `acth_cth_thick_km` | `ATLID_thick_cloud_top_height` — top of the uppermost optically thick layer (km) |
| `acth_cth_km` | `ATLID_cloud_top_height` — lidar-detected top, including thin cirrus (km) |
| `acth_tropopause_km` | `tropopause_height_wmo` (km) |
| `acth_quality_status` | −1 no cloud, 0 good, 1 low confidence, 2–3 warnings, 4 bad |
| `acth_confidence`, `acth_cloud_class` | As in the product (class: 1 thick, 2 thin, 3 thin over thick, 4 thick over thick, 5 thin over thin) |

## Worth knowing

- `acth_cth_thick_km` has spurious values far above the tropopause (up to
  39 km, 40% of its values on the pilot day). Screen with
  `acth_cth_thick_km <= acth_tropopause_km + 2`.
- Three EarthCARE frames (08595C, 08724G, 08931C; 7,808 pixels on 2, 10 and
  23 December) have no A-CTH file at ESA, so their `acth_*` columns are empty.
- ACM-CAP has no files from 15 April 08:45 to 17 April 09:09 UTC, so there is
  no 16 April file and 15 and 17 April are partial.
- Sentinel-3B has fewer ORAC granules than 3A in April (11,185 vs 14,016).
- No parallax correction.

Made with `python -m validation slstr-pixel-collocate` (code in
`validation/collocate_slstr_pixel.py`), one day per Slurm task via
`scripts/slstr_pixel_collocate.sbatch`.
