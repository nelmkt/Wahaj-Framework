"""Leverage shares and the own-only/joint slope identity, recomputed from the saved cell data (no bootstrap).

Table 1, leverage_share_check_v11.csv
    share(G) = sum of d^2 over the cells in G / sum of d^2 over all matched outside cells,
    where d is the number of greened 30 m pixels in the cell and G is the dominant 0.05-degree block or a dose class.
    Compared with tables/headline_block_v8.csv.

Table 2, own_only_vs_joint_identity_v11.csv
    For the outside cells with 1-2 greened pixels and five joint models of own dose d and external counts x_k:
        b_own_only = beta_own + sum_k beta_k * gamma_k,   gamma_k = sum(d * x_k) / sum(d^2).
    This is exact algebra for zero-intercept least squares, so the residual must vanish up to rounding.
    Compared with tables/ring_reduced_coefficients_v8_followup6.csv and tables/pixel_subring_regression_v8_followup6.csv.

usage: python leverage_and_identity_v11.py <package_root>            write both tables (refuses to overwrite)
       python leverage_and_identity_v11.py <package_root> --check    compare with the saved tables, write nothing
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_exposure_rings_v8_followup3 import wls_no_intercept
from analyze_isolation_reweighting_v8 import ROOT as PACKAGE
from analyze_pixel_subrings_v8_followup6 import DEFAULT_RAW, TERMS_COARSE, TERMS_FINE, load_new, subring_design
from fw_config import SETTINGS, Config

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
ROOT = Path(sys.argv[1]).resolve()
CHECK = "--check" in sys.argv[2:]
if ROOT != PACKAGE:
    raise SystemExit(f"Run the copy of this script inside {ROOT}; this one reads {PACKAGE}")
OUT = {name: ROOT / "tables/revision_v11" / f"{name}_v11.csv"
       for name in ("leverage_share_check", "own_only_vs_joint_identity")}
if not CHECK and any(p.exists() for p in OUT.values()):
    raise SystemExit(f"Refusing to overwrite the tables in {OUT['leverage_share_check'].parent}; use --check to compare")

HEADLINE = "tables/headline_block_v8.csv"
RINGS = "tables/ring_reduced_coefficients_v8_followup6.csv"
SUBRINGS = "tables/pixel_subring_regression_v8_followup6.csv"
PRINTED = {"block": 0.5566, "1–2": 0.0328, "3–4": 0.0817, "5–8": 0.3881, "9/9": 0.4974}   # printed in the paper with fewer digits
CLASSES = (("1–2", 1, 2), ("3–4", 3, 4), ("5–8", 5, 8), ("9/9", 9, 9))
TOLERANCE = 1e-10

cfg = Config()
df = load_new(DEFAULT_RAW, cfg)

# Matched contrast: change in the greened cell minus the mean change of the eligible controls in its stratum.
control = (df.cls.eq(3) & df.setting.eq(SETTINGS[0]) & df.d_own_built.abs().lt(cfg.stable_surface_max)).to_numpy()
stratum, strata = pd.factorize(df.key)
n_control = np.bincount(stratum, control.astype(float), minlength=len(strata))
total = np.bincount(stratum, control * df.d_lst.to_numpy(float), minlength=len(strata))
mean = np.divide(total, n_control, out=np.full(len(strata), np.nan), where=n_control > 0)
contrast = df.d_lst.to_numpy(float) - mean[stratum]
matched = (df.cls.eq(1) & df.setting.eq(SETTINGS[0])).to_numpy() & (n_control >= cfg.min_controls)[stratum]
dose = df.n_greened_px.to_numpy(float)

# Leverage shares
headline = pd.read_csv(ROOT / HEADLINE).set_index("dose_class")
n_all, denominator = int(matched.sum()), float((dose[matched] ** 2).sum())


def share_row(quantity, label, n_cells, group, numerator, saved, source, saved_label, printed, n_saved):
    value = numerator / denominator
    return dict(quantity=quantity, label=label, n_cells=n_cells,
                formula=f"sum_{{i in {group}}} d_i^2 / sum_{{i in {n_all} matched outside cells}} d_i^2",
                numerator=numerator, denominator=denominator, recomputed=value, saved=saved, saved_source=source,
                saved_label=saved_label, expected_printed=printed, abs_diff_vs_saved=abs(value - saved),
                matches_expected_at_4dp=round(value, 4) == printed, label_matches=label == saved_label,
                n_cells_matches_saved=n_cells == n_saved)


by_block = (df.loc[matched, "n_greened_px"] ** 2).groupby(df.loc[matched, "block"]).sum()
row_all = headline.loc["all"]
shares = [share_row("dominant block share", by_block.idxmax(), n_all, "block", float(by_block.max()),
                    float(row_all.dominant_pooled_block_leverage_share),
                    f"{HEADLINE} row 2, dominant_pooled_block_leverage_share",
                    row_all.dominant_pooled_block, PRINTED["block"], int(row_all.n_matched))]
for label, lo, hi in CLASSES:
    take = matched & (dose >= lo) & (dose <= hi)
    row = headline.loc[label]
    shares.append(share_row("class share", label, int(take.sum()), "class", float((dose[take] ** 2).sum()),
                            float(row.dose_squared_leverage_share),
                            f"{HEADLINE} dose_class {label}, dose_squared_leverage_share",
                            label, PRINTED[label], int(row.n_matched)))

# Own-only slope against five joint models, on the same 1-2 pixel cells
small = matched & (dose <= 2)
d, tau = dose[small], contrast[small]
e30, e60, e90, e180, e300 = (df.loc[small, f"external_green_px_{r}m"].to_numpy(float) for r in (30, 60, 90, 180, 300))
fine = subring_design(d, e30, e60, e90, e180, e300)
designs = (
    ("full_four_terms", RINGS, ("own", "external_0_90m", "external_90_180m", "external_180_300m"),
     np.column_stack((d, e90, e180 - e90, e300 - e180))),
    ("drop_180_300m", RINGS, ("own", "external_0_90m", "external_90_180m"), np.column_stack((d, e90, e180 - e90))),
    ("merge_90_300m", RINGS, ("own", "external_0_90m", "external_90_300m"), np.column_stack((d, e90, e300 - e90))),
    ("fine_three_inner_rings", SUBRINGS, TERMS_FINE, fine["fine_three_inner_rings"]),
    ("coarse_two_inner_rings", SUBRINGS, TERMS_COARSE, fine["coarse_two_inner_rings"]),
)
n_cells, n_blocks = int(small.sum()), int(df.loc[small, "block"].nunique())
b_own_only, saved_own_only = float(d @ tau / (d @ d)), float(headline.loc["1–2", "point_C_per_pixel"])
identity = []
for model, source, terms, x in designs:
    beta = wls_no_intercept(x, tau, np.ones(n_cells))
    saved = pd.read_csv(ROOT / source).query("model == @model").set_index("term").beta_C_per_pixel.loc[list(terms)]
    gamma = d @ x[:, 1:] / (d @ d)
    external = float((beta[1:] * gamma).sum())
    residual = b_own_only - (float(beta[0]) + external)
    for k, term in enumerate(terms[1:]):
        identity.append(dict(
            model=model, n_cells=n_cells, n_blocks=n_blocks, b_own_only=b_own_only, saved_own_only=saved_own_only,
            own_only_abs_diff_vs_saved=abs(b_own_only - saved_own_only), beta_own=float(beta[0]),
            sum_beta_ext_times_gamma=external, rhs_beta_own_plus_sum=float(beta[0]) + external, residual=residual,
            tolerance=TOLERANCE, identity_holds=abs(residual) < TOLERANCE,
            max_abs_beta_diff_vs_saved_table=float(np.abs(beta - saved.to_numpy()).max()), saved_beta_source=source,
            term=term, beta_ext=float(beta[k + 1]), gamma=float(gamma[k]), beta_ext_times_gamma=float(beta[k + 1] * gamma[k])))

tables = {"leverage_share_check": pd.DataFrame(shares), "own_only_vs_joint_identity": pd.DataFrame(identity)}
flags = tables["leverage_share_check"][["matches_expected_at_4dp", "label_matches", "n_cells_matches_saved"]]
if not flags.all().all() or not tables["own_only_vs_joint_identity"].identity_holds.all():
    raise SystemExit("A leverage share or the slope identity does not reproduce")

for name, table in tables.items():
    if not CHECK:
        table.to_csv(OUT[name], index=False)
        print("wrote", OUT[name].relative_to(ROOT).as_posix())
        continue
    saved = pd.read_csv(OUT[name])
    if list(saved) != list(table) or len(saved) != len(table):
        raise SystemExit(f"{name}: columns or rows differ from the saved table")
    numeric = saved.select_dtypes("number").columns
    gap = float((saved[numeric] - table[numeric].astype(float)).abs().max().max())
    same_text = all((saved[c].astype(str) == table[c].astype(str)).all() for c in saved if c not in numeric)
    print(f"{name}: {len(table)} rows, largest numeric difference {gap:.1e}, text columns {'identical' if same_text else 'DIFFER'}")
    if gap > 1e-9 or not same_text:
        raise SystemExit(f"{name}: does not reproduce the saved table")
