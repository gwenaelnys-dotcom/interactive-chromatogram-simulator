"""
simulation_engine.py
====================

* :func:`simulate` - one chromatogram on demand (interactive explorer).
* :func:`predefined_scenarios` - the 27 scenario grid.
* :func:`width_sweep` - peak-width / resolution investigation.
* :func:`run_monte_carlo` - batched Monte Carlo (default 1,000,000
  chromatograms) that never keeps signals in memory and writes CSV files.
* Traceability report builders.

The Monte Carlo and the interactive explorer are independent: the explorer
always generates a single chromatogram from the selected parameters.

Command line::

    python simulation_engine.py --n 1000000 --seed 20261211 --out mc_results
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from itertools import product
from typing import Callable, Optional

import numpy as np
import pandas as pd

from chromatogram_engine import (ChromatogramParameters, Chromatogram, generate_chromatogram,
                                 generate_batch, separation_for_resolution, time_axis,
                                 measure_peak, actual_resolution, RT_MODE_TARGET, RT_MODE_FIXED,
                                 SQRT_2LN2, effective_fwhm, MIN_SYMMETRY, MAX_SYMMETRY,
                                 TAILING_CONSTANT_FWHM)
from integration_engine import (IntegrationSettings, IntegrationResult, integrate, integrate_batch,
                                STATUS_LABELS, STATUS_NON_INTEGRABLE, STATUS_VALLEY,
                                STATUS_SHOULDER, STATUS_MANUAL, REASON_TEXT, METHOD_DROPLINE,
                                METHOD_TANGENT, METHOD_EXPONENTIAL, METHOD_LABELS, skim_split,
                                skim_from_integration, SkimResult)
from analysis_engine import (AreaBalance, compute_area_balance, batch_area_balance,
                             profile_measurements, overlap_metrics, zero_bias_partition_time,
                             results_table, manual_balance, rel_bias)

DEFAULT_MC_SEED = 20261211
APP_VERSION = "1.5.0"
BIAS_CONVENTION = "integrated - theoretical"     # sign of every % area bias (pp)
_BIAS_COLS = ("bias1", "bias2", "transfer_bias_pp")


# ---------------------------------------------------------------------------
# Single chromatogram
# ---------------------------------------------------------------------------
@dataclass
class SimulationResult:
    params: ChromatogramParameters
    settings: IntegrationSettings
    chrom: Chromatogram
    integ: IntegrationResult
    balance: AreaBalance
    meas: dict
    overlap: dict
    zero_bias_time: float
    label: str = ""

    @property
    def actual_rs(self) -> float:
        return self.meas["rs_half_height"]

    def table(self) -> pd.DataFrame:
        return results_table(self.params, self.integ, self.balance, self.meas)


def simulate(params: ChromatogramParameters, settings: Optional[IntegrationSettings] = None,
             label: str = "") -> SimulationResult:
    settings = settings or IntegrationSettings()
    problems = params.validate()
    if problems:
        raise ValueError(" ".join(problems))
    chrom = generate_chromatogram(params)
    integ = integrate(chrom.t, chrom.signal, settings)
    bal = compute_area_balance(chrom, integ)
    meas = profile_measurements(chrom)
    ov = overlap_metrics(chrom.t, chrom.p1, chrom.p2)
    zb = zero_bias_partition_time(chrom.t, chrom.p1, chrom.p2)
    return SimulationResult(params, settings, chrom, integ, bal, meas, ov, zb, label)


def chromatogram_dataframe(r: SimulationResult, skims: Optional[dict] = None) -> pd.DataFrame:
    """Point-by-point export of the current chromatogram (with the skim
    lines, baseline-corrected + integration baseline, if given)."""
    c, ig = r.chrom, r.integ
    t = c.t
    assign = np.zeros(t.size, dtype=int)
    if ig.integrable:
        assign[(t >= ig.start_time) & (t < ig.drop_time)] = 1
        assign[(t >= ig.drop_time) & (t <= ig.end_time)] = 2
    nearest = np.zeros(t.size, dtype=int)
    if ig.integrable:
        nearest[int(np.argmin(np.abs(t - ig.drop_time)))] = 1
    extra = {}
    for m, sk in (skims or {}).items():
        if sk is None:
            continue
        col = np.full(t.size, np.nan)
        inside = (t >= sk.curve_t[0]) & (t <= sk.curve_t[-1])
        col[inside] = np.interp(t[inside], sk.curve_t, sk.curve_y) + ig.raw["baseline"][inside]
        extra[f"{m}_skim_line_mAU"] = col
    df = pd.DataFrame({
        "time_min": t,
        "peak1_theoretical_mAU": c.p1,
        "peak2_theoretical_mAU": c.p2,
        "combined_noise_free_mAU": c.combined_true,
        "recorded_signal_mAU": c.signal,
        "true_baseline_mAU": c.baseline_true,
        "integration_baseline_mAU": ig.raw["baseline"],
        "baseline_corrected_signal_mAU": ig.raw["corrected"],
        "smoothed_signal_mAU": ig.raw["smoothed"],
        "first_derivative_mAU_per_min": ig.raw["d1"],
        "second_derivative_mAU_per_min2": ig.raw["d2"],
        "assigned_component": assign,          # 0 = not integrated, 1 = peak 1, 2 = peak 2
        "integration_boundary_time_min": ig.drop_time if ig.integrable else np.nan,
        "is_nearest_boundary_point": nearest,
    })
    for k, v in extra.items():
        df[k] = v
    return df


def with_dropline(r: SimulationResult, drop_time: float) -> SimulationResult:
    """The same chromatogram with a user-placed perpendicular dropline.

    Baseline and integration limits are those of the automatic integration
    (for a non-integrable chromatogram, the cluster limits it found).  Only
    the boundary moves; the result is clearly labelled 'Manual dropline'.
    """
    from dataclasses import replace as dc_replace
    res, bal = manual_balance(r.chrom, r.integ, drop_time)
    x = float(res["drop_idx"][0])
    td = float(r.chrom.t[0] + x * r.chrom.dt)
    a1, a2 = float(res["area1"][0]), float(res["area2"][0])
    auto = (f"automatic dropline at {r.integ.drop_time:.4f} min ({r.integ.status_label})"
            if r.integ.integrable else "automatic integration: non-integrable")
    raw = dict(r.integ.raw)
    raw.update(status=STATUS_MANUAL, drop_idx=x, drop_time=td, area1=a1, area2=a2)
    integ = dc_replace(r.integ, status=STATUS_MANUAL, status_label=STATUS_LABELS[STATUS_MANUAL],
                       explanation=(f"Manual dropline placed by the user at {td:.4f} min ({auto}). "
                                    f"Baseline and integration limits are those of the automatic "
                                    f"integration. This is a what-if result, not an integrator decision."),
                       drop_time=td, area1=a1, area2=a2, raw=raw)
    return dc_replace(r, integ=integ, balance=bal)


def skim_results(r: SimulationResult) -> dict:
    """Tangent and exponential skim splits of an integrated chromatogram."""
    if not r.integ.integrable:
        return {}
    base = r.integ
    if base.status == STATUS_MANUAL:
        return {}
    return {m: skim_from_integration(r.chrom.t, base, m) for m in (METHOD_TANGENT, METHOD_EXPONENTIAL)}


def method_comparison(r: SimulationResult, skims: Optional[dict] = None,
                      manual: Optional[SimulationResult] = None) -> pd.DataFrame:
    """Peak 1 / peak 2 % area and bias for every split method."""
    th1 = r.balance.theo_pct1
    rows = []

    def add(method, split, pct1, note=""):
        rows.append({"Method": method, "Split": split, "P1 reported (%)": pct1,
                     "P2 reported (%)": 100.0 - pct1 if np.isfinite(pct1) else np.nan,
                     "P1 bias (pp)": pct1 - th1 if np.isfinite(pct1) else np.nan,
                     "P1 bias (% of P1)": rel_bias(pct1 - th1, th1) if np.isfinite(pct1) else np.nan,
                     "Note": note})

    if r.integ.integrable:
        add(METHOD_LABELS[METHOD_DROPLINE], f"{r.integ.status_label} at {r.integ.drop_time:.4f} min",
            r.balance.int_pct1)
        skims = skim_results(r) if skims is None else skims
        for m, sk in skims.items():
            if sk is None:
                continue
            who = f"rider = peak {sk.rider} ({sk.side})"
            add(METHOD_LABELS[m], f"{sk.t_from:.4f} → {sk.t_to:.4f} min", sk.pct1,
                who + (f"; {sk.note}" if sk.note else ""))
    else:
        add(METHOD_LABELS[METHOD_DROPLINE], "non-integrable", np.nan, "no separation point → no skim either")
    if manual is not None:
        add("Manual dropline", f"user at {manual.integ.drop_time:.4f} min", manual.balance.int_pct1,
            "what-if")
    if np.isfinite(r.zero_bias_time) and r.integ.integrable:
        add("Zero-bias dropline (reference)", f"at {r.zero_bias_time:.4f} min",
            with_dropline(r, r.zero_bias_time).balance.int_pct1,
            "needs the true profiles: not achievable by an integrator")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
SCENARIO_AREAS = (2.0, 5.0, 10.0)
SCENARIO_SYMMETRIES = (0.8, 1.0, 1.2)
SCENARIO_RESOLUTIONS = (0.8, 1.0, 1.5)


def predefined_scenarios() -> list:
    out = []
    for n, (a, s, rs) in enumerate(product(SCENARIO_AREAS, SCENARIO_SYMMETRIES, SCENARIO_RESOLUTIONS), 1):
        out.append({"id": f"S{n:02d}", "p1_area_pct": a, "symmetry2": s, "target_resolution": rs,
                    "label": f"S{n:02d} · P1 {a:g} % · As₂ {s:.1f} · Rs {rs:.1f}"})
    return out


def scenario_parameters(base: ChromatogramParameters, scenario: dict) -> ChromatogramParameters:
    return base.copy(p1_area_pct=scenario["p1_area_pct"], symmetry2=scenario["symmetry2"],
                     target_resolution=scenario["target_resolution"], rt_mode=RT_MODE_TARGET)


# ---------------------------------------------------------------------------
# User scenarios ("My scenarios"): saved parameter sets + split method
# ---------------------------------------------------------------------------
SCENARIO_FILE_FORMAT = "chromatogram-simulator/user-scenarios"
SCENARIO_FILE_VERSION = 1
SPLIT_AUTO, SPLIT_MANUAL = "auto", "manual"
SPLIT_CHOICES = (SPLIT_AUTO, SPLIT_MANUAL, METHOD_TANGENT, METHOD_EXPONENTIAL)
SPLIT_LABELS = {SPLIT_AUTO: "Automatic dropline", SPLIT_MANUAL: "Manual dropline",
                METHOD_TANGENT: METHOD_LABELS[METHOD_TANGENT], METHOD_EXPONENTIAL: METHOD_LABELS[METHOD_EXPONENTIAL]}


def scenario_auto_name(params: ChromatogramParameters, split: str = SPLIT_AUTO, manual_time=None) -> str:
    rs = params.nominal_resolution()
    name = (f"P1 {params.p1_area_pct:g} % · " + (f"As₁ {params.symmetry1:g} · " if params.symmetry1 != 1 else "")
            + f"As₂ {params.symmetry2:g} · Rs {rs:.2f} · FWHM {params.fwhm1:g}/{params.fwhm2:g}")
    if split == SPLIT_MANUAL and manual_time is not None:
        name += f" · manual {manual_time:.3f}"
    elif split in (METHOD_TANGENT, METHOD_EXPONENTIAL):
        name += f" · {SPLIT_LABELS[split].split()[0].lower()} skim"
    return name


def scenario_record(params: ChromatogramParameters, settings: IntegrationSettings, split: str = SPLIT_AUTO,
                    manual_time: Optional[float] = None, name: str = "") -> dict:
    """A user scenario: complete inputs plus the split method (and manual dropline position)."""
    if split not in SPLIT_CHOICES:
        raise ValueError(f"Unknown split method '{split}'")
    if split == SPLIT_MANUAL and (manual_time is None or not np.isfinite(manual_time)):
        raise ValueError("A manual-dropline scenario needs a dropline time.")
    return {"name": name.strip() or scenario_auto_name(params, split, manual_time),
            "params": params.to_dict(), "settings": settings.to_dict(), "split": split,
            "manual_time": float(manual_time) if split == SPLIT_MANUAL else None}


def simulate_scenario(rec: dict):
    """Simulate a user scenario. Returns (result, skim) with result.label = scenario name;
    for a manual split the result carries the manual dropline, for a skim ``skim`` is set."""
    p = ChromatogramParameters.from_dict(rec["params"])
    st = IntegrationSettings(**{k: v for k, v in rec.get("settings", {}).items()
                                if k in IntegrationSettings.__dataclass_fields__})
    r = simulate(p, st, label=rec["name"])
    split = rec.get("split", SPLIT_AUTO)
    if split == SPLIT_MANUAL:
        lo = r.integ.start_time if np.isfinite(r.integ.start_time) else r.chrom.t[0]
        hi = r.integ.end_time if np.isfinite(r.integ.end_time) else r.chrom.t[-1]
        td = float(np.clip(rec["manual_time"], lo, hi))
        m = with_dropline(r, td)
        m.label = rec["name"]
        return m, None
    if split in (METHOD_TANGENT, METHOD_EXPONENTIAL) and r.integ.integrable:
        return r, skim_from_integration(r.chrom.t, r.integ, split)
    return r, None


def scenario_row(rec: dict, r: SimulationResult, skim=None) -> dict:
    """One comparison-table row for a simulated user scenario."""
    b = r.balance
    pct1 = skim.pct1 if skim is not None else b.int_pct1
    ok = np.isfinite(pct1)
    return {"Chromatogram": rec["name"], "Split method": SPLIT_LABELS[rec.get("split", SPLIT_AUTO)],
            "Integration": r.integ.status_label, "P1 true (%)": b.theo_pct1, "P1 reported (%)": pct1,
            "P2 true (%)": b.theo_pct2, "P2 reported (%)": 100.0 - pct1 if ok else np.nan,
            "P1 bias (pp)": pct1 - b.theo_pct1 if ok else np.nan,
            "P1 bias (% of P1)": rel_bias(pct1 - b.theo_pct1, b.theo_pct1) if ok else np.nan,
            "Actual Rs": r.actual_rs,
            "FWHM1": r.params.fwhm1, "FWHM2": r.params.fwhm2, "As₁": r.params.symmetry1, "As₂": r.params.symmetry2,
            "Dropline (min)": (r.integ.drop_time if (r.integ.integrable and skim is None) else np.nan),
            "P1→P2 (%)": b.pct_of_total(b.lost1) if skim is None else np.nan,
            "P2→P1 (%)": b.pct_of_total(b.gained1) if skim is None else np.nan}


_DIFF_FIELDS = [("p1_area_pct", "P1 area (%)"), ("symmetry1", "As₁"), ("symmetry2", "As₂"), ("tailing_mode", "Tailing convention"),
                ("fwhm1", "FWHM₁ (min)"), ("fwhm2", "FWHM₂ (min)"), ("t1", "t₁ (min)"),
                ("rt_mode", "Retention mode"), ("target_resolution", "Target Rs"), ("t2", "t₂ (min, fixed mode)"),
                ("dt", "Sampling interval (min)"), ("baseline_offset", "Baseline offset"),
                ("noise_sd", "Noise SD"), ("noise_seed", "Noise seed"), ("total_area", "Total area"),
                ("auto_range", "Automatic window")]


def scenario_differences(recs: Sequence[dict]) -> pd.DataFrame:
    """Inputs that differ between scenarios (rows) for each scenario (columns).

    Always includes t₂ and nominal Rs as obtained, and the split method if it differs."""
    if not recs:
        return pd.DataFrame()
    ps = [ChromatogramParameters.from_dict(r["params"]) for r in recs]
    rows = {}
    for key, lab in _DIFF_FIELDS:
        vals = [getattr(p, key) for p in ps]
        if key == "t2":
            continue
        if len({json.dumps(v, default=str) for v in vals}) > 1:
            rows[lab] = vals
    derived = {"t₂ obtained (min)": [round(p.effective_t2(), 4) for p in ps],
               "Nominal Rs": [round(p.nominal_resolution(), 4) for p in ps]}
    rows.update({k: v for k, v in derived.items() if len(set(v)) > 1})
    splits = [SPLIT_LABELS[r.get("split", SPLIT_AUTO)] + (f" @ {r['manual_time']:.4f}" if r.get("split") == SPLIT_MANUAL
                                                          else "") for r in recs]
    if len(set(splits)) > 1:
        rows["Split method"] = splits
    setts = [json.dumps(r.get("settings", {}), sort_keys=True, default=str) for r in recs]
    if len(set(setts)) > 1:
        rows["Integration thresholds"] = ["set " + str(sorted(set(setts)).index(x) + 1) for x in setts]
    names = [r["name"] for r in recs]
    cols = [n if names.count(n) == 1 else f"{n} ({i + 1})" for i, n in enumerate(names)]
    return pd.DataFrame(rows, index=cols).T if rows else pd.DataFrame(index=["(no differences)"], columns=cols)


def scenarios_to_json(recs: Sequence[dict]) -> str:
    return json.dumps({"format": SCENARIO_FILE_FORMAT, "version": SCENARIO_FILE_VERSION, "app_version": APP_VERSION,
                       "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "scenarios": list(recs)}, indent=2, default=str)


def scenarios_from_json(text) -> list:
    """Parse and check a scenario file. Raises ValueError with a readable message."""
    try:
        d = json.loads(text)
    except Exception as exc:
        raise ValueError(f"Not a valid JSON file ({exc}).")
    if not isinstance(d, dict) or d.get("format") != SCENARIO_FILE_FORMAT:
        raise ValueError("This is not a scenario file of this application.")
    if int(d.get("version", 0)) > SCENARIO_FILE_VERSION:
        raise ValueError("The file was written by a newer version of the application.")
    out = []
    for i, r in enumerate(d.get("scenarios", [])):
        try:
            p = ChromatogramParameters.from_dict(r["params"])
            probs = p.validate()
            if probs:
                raise ValueError(" ".join(probs))
            st = IntegrationSettings(**{k: v for k, v in r.get("settings", {}).items()
                                        if k in IntegrationSettings.__dataclass_fields__})
            out.append(scenario_record(p, st, r.get("split", SPLIT_AUTO), r.get("manual_time"),
                                       str(r.get("name", ""))))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Scenario {i + 1} ({r.get('name', '?') if isinstance(r, dict) else '?'}): {exc}")
    return out


# ---------------------------------------------------------------------------
# Peak width / resolution investigation
# ---------------------------------------------------------------------------
def width_sweep(base: ChromatogramParameters, settings: IntegrationSettings, scales,
                mode: str, which: str = "both") -> pd.DataFrame:
    """Scale peak widths and record resolution, overlap and integration.

    mode = RT_MODE_FIXED  (Mode A): retention times fixed at the base values.
    mode = RT_MODE_TARGET (Mode B): t2 re-computed to keep the target Rs.
    which = 'p1', 'p2' or 'both'.
    """
    t2_base = base.effective_t2()
    rows = []
    for sc in scales:
        f1 = base.fwhm1 * (sc if which in ("p1", "both") else 1.0)
        f2 = base.fwhm2 * (sc if which in ("p2", "both") else 1.0)
        p = base.copy(fwhm1=f1, fwhm2=f2, rt_mode=mode, t2=t2_base,
                      target_resolution=base.nominal_resolution() if mode == RT_MODE_TARGET else base.target_resolution,
                      auto_range=True)
        # keep the sampling density (points per FWHM) constant
        p.dt = base.dt * min(1.0, f1 / base.fwhm1, f2 / base.fwhm2)
        r = simulate(p, settings)
        rows.append({
            "width_scale": sc, "fwhm1": f1, "fwhm2": f2, "t2": p.effective_t2(),
            "target_rs": p.nominal_resolution() if mode == RT_MODE_TARGET else np.nan,
            "nominal_rs": p.nominal_resolution(), "actual_rs": r.actual_rs,
            "overlap_pct_of_p1": r.overlap["overlap_pct_of_p1"],
            "integration_type": r.integ.status_label,
            "int_pct1": r.balance.int_pct1, "bias1": r.balance.bias1, "rel_bias1": r.balance.rel_bias1,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Animation: one variable changes, everything else fixed
# ---------------------------------------------------------------------------
ANIM_VARIABLES = {
    # key: (label, unit, default range relative to nothing -> absolute defaults set by the UI)
    "width_scale": ("Both peak widths (scale factor)", "×"),
    "fwhm1": ("Peak 1 FWHM", "min"),
    "fwhm2": ("Peak 2 FWHM", "min"),
    "symmetry2": ("Peak 2 symmetry As₂", ""),
    "symmetry1": ("Peak 1 symmetry As₁", ""),
    "target_resolution": ("Target resolution Rs", ""),
    "t2": ("Retention time t₂", "min"),
    "p1_area_pct": ("Peak 1 theoretical area", "%"),
}
ANIM_FRAME_METHODS = (METHOD_DROPLINE, METHOD_TANGENT, METHOD_EXPONENTIAL)


@dataclass
class AnimationFrames:
    variable: str
    values: np.ndarray
    results: list            # SimulationResult per frame
    splits: list             # per frame: None (dropline) or SkimResult
    method: str
    table: pd.DataFrame
    x_range: tuple
    y_max: float
    y_minor: float           # 1.6 x the largest smaller-peak apex (minor-peak detail view)

    @property
    def label(self) -> str:
        return ANIM_VARIABLES[self.variable][0]

    @property
    def unit(self) -> str:
        return ANIM_VARIABLES[self.variable][1]


def animation_parameters(base: ChromatogramParameters, variable: str, value: float,
                         rt_mode: Optional[str] = None, tailing_mode: Optional[str] = None
                         ) -> ChromatogramParameters:
    """Parameters of one animation frame.

    ``rt_mode`` (width and symmetry variables): RT_MODE_FIXED keeps t2 at the base
    value, RT_MODE_TARGET keeps the base resolution (t2 moves).  None keeps the
    base mode.  ``tailing_mode`` overrides the base tailing convention."""
    p = base.copy()
    if tailing_mode is not None:
        p.tailing_mode = tailing_mode
    if rt_mode is not None and variable in ("width_scale", "fwhm1", "fwhm2", "symmetry2", "symmetry1"):
        if rt_mode == RT_MODE_FIXED:
            p.rt_mode, p.t2 = RT_MODE_FIXED, base.effective_t2()
        else:
            p.rt_mode, p.target_resolution = RT_MODE_TARGET, base.nominal_resolution()
    v = float(value)
    if variable == "width_scale":
        p.fwhm1, p.fwhm2 = base.fwhm1 * v, base.fwhm2 * v
    elif variable == "fwhm1":
        p.fwhm1 = v
    elif variable == "fwhm2":
        p.fwhm2 = v
    elif variable == "symmetry2":
        p.symmetry2 = v
    elif variable == "symmetry1":
        p.symmetry1 = v
    elif variable == "target_resolution":
        p.rt_mode, p.target_resolution = RT_MODE_TARGET, v
    elif variable == "t2":
        p.rt_mode, p.t2 = RT_MODE_FIXED, v
    elif variable == "p1_area_pct":
        p.p1_area_pct = v
    else:
        raise ValueError(f"Unknown animation variable '{variable}'")
    return p


def animation_frames(base: ChromatogramParameters, settings: IntegrationSettings, variable: str, values,
                     rt_mode: Optional[str] = None, tailing_mode: Optional[str] = None,
                     method: str = METHOD_DROPLINE) -> AnimationFrames:
    """Simulate and integrate every frame of an animation on one common time axis.

    All frames share the time window and sampling interval (so the axes do not
    jump), chosen to contain every frame's automatic window; the sampling
    interval is reduced if needed to keep at least 25 points per FWHM."""
    values = np.asarray(values, dtype=float)
    plist = [animation_parameters(base, variable, v, rt_mode, tailing_mode) for v in values]
    for v, p in zip(values, plist):
        probs = p.validate()
        if probs:
            raise ValueError(f"{ANIM_VARIABLES[variable][0]} = {v:g}: " + " ".join(probs))
    min_fw = min(min(p.fwhm1_actual, p.fwhm2_actual) for p in plist)
    dt = min(base.dt, min_fw / 25.0)
    if base.auto_range:
        wins = [p.window() for p in plist]
        lo, hi = min(w[0] for w in wins), max(w[1] for w in wins)
    else:
        lo, hi = base.t_start, base.t_end
    if (hi - lo) / dt > 400_000:
        dt = (hi - lo) / 400_000
    results, splits, rows = [], [], []
    for v, p in zip(values, plist):
        p = p.copy(auto_range=False, t_start=lo, t_end=hi, dt=dt)
        r = simulate(p, settings)
        split = None
        pct1 = r.balance.int_pct1 if r.integ.integrable else np.nan
        if method != METHOD_DROPLINE and r.integ.integrable:
            split = skim_from_integration(r.chrom.t, r.integ, method)
            pct1 = split.pct1
        results.append(r)
        splits.append(split)
        rows.append({"value": v, "fwhm1": p.fwhm1, "fwhm1_actual": p.fwhm1_actual, "fwhm2_entered": p.fwhm2,
                     "fwhm2_actual": p.fwhm2_actual, "symmetry1": p.symmetry1, "symmetry2": p.symmetry2, "t2": p.effective_t2(), "nominal_rs": p.nominal_resolution(),
                     "actual_rs": r.actual_rs, "integration_type": r.integ.status_label,
                     "drop_time": r.integ.drop_time if r.integ.integrable else np.nan,
                     "theo_pct1": r.balance.theo_pct1, "int_pct1": pct1,
                     "bias1": pct1 - r.balance.theo_pct1 if np.isfinite(pct1) else np.nan,
                     "rel_bias1": rel_bias(pct1 - r.balance.theo_pct1, r.balance.theo_pct1)
                     if np.isfinite(pct1) else np.nan})
    tab = pd.DataFrame(rows)
    # display window: the peak cluster of every frame
    fws = [max(r.params.fwhm1_actual, r.params.fwhm2_actual) for r in results]
    x0 = min(min(r.params.t1, r.params.effective_t2()) - 3.5 * f for r, f in zip(results, fws))
    x1 = max(max(r.params.t1, r.params.effective_t2()) + 5.0 * f for r, f in zip(results, fws))
    x0, x1 = max(x0, lo), min(x1, hi)
    off = base.baseline_offset
    y_max = max(float(np.max(r.chrom.signal)) for r in results) - off
    y_minor = 1.6 * max(min(r.chrom.peak1.height, r.chrom.peak2.height) for r in results)
    return AnimationFrames(variable, values, results, splits, method, tab, (x0, x1), y_max, y_minor)


# ---------------------------------------------------------------------------
# Teaching helpers: swap peaks, sensitivity curve, two-variable map, share token
# ---------------------------------------------------------------------------
def swap_peaks(p: ChromatogramParameters) -> ChromatogramParameters:
    """Exchange the two peaks' area, width and symmetry; retention times stay.

    The first-eluting peak takes the second peak's properties and vice versa,
    e.g. turn 'small impurity before a large peak' into 'large peak before a
    small impurity'.  Swapping twice gives the original parameters."""
    return p.copy(p1_area_pct=100.0 - p.p1_area_pct, fwhm1=p.fwhm2, fwhm2=p.fwhm1,
                  symmetry1=p.symmetry2, symmetry2=p.symmetry1)


SENS_VARIABLES = ("target_resolution", "p1_area_pct", "symmetry2", "symmetry1", "width_scale", "fwhm1", "fwhm2")


def sensitivity_table(base: ChromatogramParameters, settings: IntegrationSettings, variable: str, values,
                      rt_mode: Optional[str] = None, method: str = METHOD_DROPLINE) -> pd.DataFrame:
    """Integrated % and bias of peak 1 and actual Rs while one variable changes.

    Each point is an ordinary single chromatogram (own automatic window), so a
    point equals what the explorer shows for those parameters."""
    rows = []
    for v in np.asarray(values, dtype=float):
        p = animation_parameters(base, variable, v, rt_mode)
        if p.validate():
            continue
        r = simulate(p, settings)
        pct = r.balance.int_pct1 if r.integ.integrable else np.nan
        if method != METHOD_DROPLINE and r.integ.integrable:
            pct = skim_from_integration(r.chrom.t, r.integ, method).pct1
        rows.append({"value": float(v), "actual_rs": r.actual_rs, "status_code": int(r.integ.status),
                     "integration_type": r.integ.status_label, "theo_pct1": r.balance.theo_pct1,
                     "int_pct1": pct, "bias1": pct - r.balance.theo_pct1 if np.isfinite(pct) else np.nan,
                     "rel_bias1": rel_bias(pct - r.balance.theo_pct1, r.balance.theo_pct1)
                     if np.isfinite(pct) else np.nan,
                     "drop_time": r.integ.drop_time if r.integ.integrable else np.nan})
    return pd.DataFrame(rows)


GRID_VARIABLES = {
    "resolution": ("Resolution Rs", ""),
    "p1_area_pct": ("Peak 1 area", "%"),
    "symmetry2": ("Peak 2 symmetry As₂", ""),
    "symmetry1": ("Peak 1 symmetry As₁", ""),
    "width_ratio": ("Width ratio FWHM₂/FWHM₁", ""),
}


def grid_scan(base: ChromatogramParameters, settings: IntegrationSettings, xvar: str, xvals, yvar: str, yvals,
              method: str = METHOD_DROPLINE, chunk: int = 300) -> pd.DataFrame:
    """Integrate a grid of two variables; everything else from ``base``.

    Resolution is held at the base (nominal) value unless it is one of the two
    variables (peak 2 is placed for that Rs); widths follow the base tailing
    convention.  Noise-free, flat baseline (as the other scans).  Returns one
    row per grid point with x, y, integration type, integrated % and bias of P1."""
    if xvar == yvar:
        raise ValueError("Choose two different variables.")
    X, Y = np.meshgrid(np.asarray(xvals, float), np.asarray(yvals, float))
    n = X.size
    cols = {k: np.full(n, np.nan) for k in GRID_VARIABLES}
    cols["resolution"][:] = base.nominal_resolution()
    cols["p1_area_pct"][:] = base.p1_area_pct
    cols["symmetry2"][:] = base.symmetry2
    cols["symmetry1"][:] = base.symmetry1
    cols["width_ratio"][:] = base.fwhm2 / base.fwhm1
    cols[xvar] = X.ravel()
    cols[yvar] = Y.ravel()
    area, rs, s1, s2 = cols["p1_area_pct"], cols["resolution"], cols["symmetry1"], cols["symmetry2"]
    f1n = np.full(n, base.fwhm1)
    f2n = base.fwhm1 * cols["width_ratio"]
    f1 = effective_fwhm(f1n, s1, base.tailing_mode)
    f2 = effective_fwhm(f2n, s2, base.tailing_mode)
    t2 = base.t1 + separation_for_resolution(rs, f1, f2)
    fmax = float(max(f1.max(), f2.max()))
    dt = min(base.dt, float(min(f1.min(), f2.min())) / 20.0)
    t = time_axis(base.t1 - 10 * fmax, float(t2.max()) + 12 * fmax, dt)
    T1 = base.total_area * area / 100.0
    T2 = base.total_area - T1
    pct = np.full(n, np.nan)
    status = np.zeros(n, dtype=int)
    for a in range(0, n, chunk):
        sl = slice(a, min(a + chunk, n))
        P1, P2 = generate_batch(t, base.t1, f1[sl], T1[sl], s1[sl], t2[sl], f2[sl], T2[sl], s2[sl])
        res = integrate_batch(t, P1 + P2, settings, return_diagnostics=True)
        status[sl] = res["status"]
        ok = res["status"] != STATUS_NON_INTEGRABLE
        with np.errstate(divide="ignore", invalid="ignore"):
            pdrop = 100.0 * res["area1"] / (res["area1"] + res["area2"])
        if method == METHOD_DROPLINE:
            pct[sl] = np.where(ok, pdrop, np.nan)
        else:
            vals = np.full(ok.size, np.nan)
            for i in np.flatnonzero(ok):
                vals[i] = skim_split(t, res["corrected"][i], res["smoothed"][i], res["start_idx"][i],
                                     res["end_idx"][i], res["drop_idx"][i], res["main_apex_idx"][i],
                                     res["second_idx"][i], method, eps=float(res["thr_lim"][i])).pct1
            pct[sl] = vals
    return pd.DataFrame({"x": X.ravel(), "y": Y.ravel(), "xvar": xvar, "yvar": yvar, "method": method,
                         "p1_area_pct": area, "resolution": rs, "symmetry1": s1, "symmetry2": s2,
                         "width_ratio": cols["width_ratio"], "status_code": status,
                         "integration_type": [STATUS_LABELS[int(c)] for c in status],
                         "int_pct1": pct, "bias1": pct - area, "rel_bias1": rel_bias(pct - area, area)})


TORNADO_STEPS = {"resolution": 0.1, "true_amount_rel": 10.0, "symmetry1": 0.1, "symmetry2": 0.1,
                 "fwhm1_rel": 10.0, "fwhm2_rel": 10.0, "width_scale_rel": 10.0}


def _reported_pct1(p: ChromatogramParameters, settings: IntegrationSettings, method: str):
    r = simulate(p, settings)
    if not r.integ.integrable:
        return r, np.nan
    if method == METHOD_DROPLINE:
        return r, r.balance.int_pct1
    return r, skim_from_integration(r.chrom.t, r.integ, method).pct1


def tornado_table(base: ChromatogramParameters, settings: IntegrationSettings, method: str = METHOD_DROPLINE,
                  steps: Optional[dict] = None, peak: int = 1, scale: float = 1.0,
                  include_amount: bool = True) -> pd.DataFrame:
    """How much the reported % of ``peak`` moves when each input moves by a small step.

    Each input is moved down and up by its step (``TORNADO_STEPS``: Rs +/-0.1, the
    smaller peak's true amount +/-10 %, As +/-0.1, widths +/-10 %) with everything else
    unchanged; retention times follow the base mode (fixed tR: widths change Rs;
    target Rs: t2 moves).  Rs itself is moved by placing peak 2 for the new Rs.
    Values in report units (pair % x ``scale``).  One row per input, sorted by
    the largest change of the reported value."""
    st = dict(TORNADO_STEPS)
    st.update(steps or {})
    r0, pct0 = _reported_pct1(base, settings, method)

    def k_of(pct1):
        return pct1 if peak == 1 else (100.0 - pct1 if np.isfinite(pct1) else np.nan)

    true0 = base.p1_area_pct if peak == 1 else 100.0 - base.p1_area_pct
    rep0 = k_of(pct0)
    variants = []
    rs0 = base.nominal_resolution()
    d = st["resolution"]
    variants.append(("Resolution Rs", f"±{d:g}", f"{rs0 - d:.2f}", f"{rs0 + d:.2f}",
                     base.copy(rt_mode=RT_MODE_TARGET, target_resolution=max(0.05, rs0 - d)),
                     base.copy(rt_mode=RT_MODE_TARGET, target_resolution=rs0 + d)))
    if include_amount:
        # the smaller peak's amount moves by +/- the step (the other peak takes the rest),
        # so the step stays meaningful for a main peak of 95-99 %
        f = st["true_amount_rel"] / 100.0
        small = 1 if base.p1_area_pct <= 50.0 else 2
        a_s = base.p1_area_pct if small == 1 else 100.0 - base.p1_area_pct
        lo, hi = a_s * (1 - f), a_s * (1 + f)
        conv = (lambda a: a) if small == 1 else (lambda a: 100.0 - a)
        variants.append((f"True amount of peak {small}" + (" (the smaller peak)" if small != peak else ""),
                         f"±{st['true_amount_rel']:g} %", f"{lo * scale:.3g} %", f"{hi * scale:.3g} %",
                         base.copy(p1_area_pct=float(np.clip(conv(lo), 0, 100))),
                         base.copy(p1_area_pct=float(np.clip(conv(hi), 0, 100)))))
    for key, lab in (("symmetry1", "Peak 1 symmetry As₁"), ("symmetry2", "Peak 2 symmetry As₂")):
        v0, dv = getattr(base, key), st[key]
        lo, hi = max(MIN_SYMMETRY, v0 - dv), min(MAX_SYMMETRY, v0 + dv)
        variants.append((lab, f"±{dv:g}", f"{lo:.2f}", f"{hi:.2f}",
                         base.copy(**{key: lo}), base.copy(**{key: hi})))
    for key, lab in (("fwhm1", "Peak 1 width FWHM₁"), ("fwhm2", "Peak 2 width FWHM₂")):
        v0, f = getattr(base, key), st[key + "_rel"] / 100.0
        variants.append((lab, f"±{st[key + '_rel']:g} %", f"{v0 * (1 - f):.3g} min", f"{v0 * (1 + f):.3g} min",
                         base.copy(**{key: v0 * (1 - f)}), base.copy(**{key: v0 * (1 + f)})))
    rows = []
    for lab, step, lo_txt, hi_txt, plo, phi in variants:
        vals = []
        for pv in (plo, phi):
            if pv.validate():
                vals.append((np.nan, np.nan, ""))
                continue
            r, pct = _reported_pct1(pv, settings, method)
            tk = pv.p1_area_pct if peak == 1 else 100.0 - pv.p1_area_pct
            vals.append((k_of(pct), tk, r.integ.status_label))
        (rl, tl, sl), (rh, th, sh) = vals
        rows.append({"input": lab, "step": step, "low_value": lo_txt, "high_value": hi_txt,
                     "reported_low": rl * scale, "reported_high": rh * scale,
                     "true_low": tl * scale, "true_high": th * scale,
                     "delta_low": (rl - rep0) * scale, "delta_high": (rh - rep0) * scale,
                     "bias_low": (rl - tl) * scale, "bias_high": (rh - th) * scale,
                     "rel_bias_low": rel_bias(rl - tl, tl), "rel_bias_high": rel_bias(rh - th, th),
                     "type_low": sl, "type_high": sh})
    df = pd.DataFrame(rows)
    sw = np.nanmax(np.abs(df[["delta_low", "delta_high"]].to_numpy(float)), axis=1, initial=0.0)
    df["swing"] = np.where(np.isfinite(df["reported_low"]) & np.isfinite(df["reported_high"]), sw, np.inf)
    df = df.sort_values("swing", ascending=False, kind="stable").reset_index(drop=True)
    df.attrs.update(reported=rep0 * scale, true=true0 * scale, peak=peak, scale=scale,
                    base_type=r0.integ.status_label)
    return df


# --- entering the peaks measured on a real chromatogram ----------------------
WIDTH_FWHM = "fwhm"          # width at half height W0.5
WIDTH_TANGENT = "tangent"    # tangent (base) width, USP W
WIDTH_PLATES = "plates"      # plate number N = 5.54 (tR/W0.5)^2
SHAPE_AS = "as"              # Ph. Eur. symmetry factor / USP tailing factor (at 5 % height)
SHAPE_BA = "ba"              # asymmetry factor b/a (at 10 % height)
WIDTH_KINDS = {WIDTH_FWHM: "Width at half height W0.5 (min)", WIDTH_TANGENT: "Tangent base width W (min)",
               WIDTH_PLATES: "Plate number N (half height)"}
SHAPE_KINDS = {SHAPE_AS: "Symmetry / tailing factor As (5 % height)", SHAPE_BA: "Asymmetry factor b/a (10 % height)"}


def fwhm_from_observation(kind: str, value: float, t_r: float) -> float:
    """FWHM from what a data system reports.  For a bi-Gaussian peak the tangent
    width is 2(sL + sR) and FWHM = sqrt(2 ln 2)(sL + sR), so FWHM = 0.5887 W
    whatever the symmetry; N = 5.54 (tR/W0.5)^2 (Ph. Eur. / USP half-height)."""
    if kind == WIDTH_FWHM:
        return float(value)
    if kind == WIDTH_TANGENT:
        return float(value) * np.sqrt(2.0 * np.log(2.0)) / 2.0
    if kind == WIDTH_PLATES:
        return float(t_r) * np.sqrt(5.54 / float(value))
    raise ValueError(f"Unknown width kind '{kind}'")


def symmetry_from_observation(kind: str, value: float) -> float:
    """As from a symmetry/tailing factor or from b/a (for this model b/a = sR/sL = 2 As - 1 at any height)."""
    if kind == SHAPE_AS:
        return float(value)
    if kind == SHAPE_BA:
        return (float(value) + 1.0) / 2.0
    raise ValueError(f"Unknown shape kind '{kind}'")


def true_pct_for_reported(base: ChromatogramParameters, settings: IntegrationSettings, reported_pct1: float,
                          method: str = METHOD_DROPLINE, xtol: float = 1e-7) -> dict:
    """True % of peak 1 (of the pair) for which the model reports ``reported_pct1``.

    Scans candidate true values around the reported one (geometrically, from
    both the small-peak and the large-peak side), then refines the bracketing
    pair closest to the reported value with Brent's method.  Returns
    {'true_pct1', 'reported_pct1', 'ok', 'message', 'n_roots'}."""
    from scipy.optimize import brentq
    target = float(reported_pct1)
    f = np.geomspace(0.2, 20.0, 30)
    cand = np.concatenate([[target], target * f, 100.0 - (100.0 - target) * f, np.geomspace(1e-3, 99.99, 40)])
    cand = np.unique(np.clip(cand, 1e-6, 100.0 - 1e-6))
    cache = {}

    def g(x):
        if x not in cache:
            cache[x] = _reported_pct1(base.copy(p1_area_pct=float(x)), settings, method)[1] - target
        return cache[x]

    vals = np.array([g(x) for x in cand])
    brackets = []
    for i in range(len(cand) - 1):
        a, b = vals[i], vals[i + 1]
        if np.isfinite(a) and np.isfinite(b):
            if a == 0:
                brackets.append((cand[i], cand[i]))
            elif a * b < 0:
                brackets.append((cand[i], cand[i + 1]))
    if not brackets:
        fin = np.isfinite(vals)
        if not fin.any():
            msg = "The model cannot integrate these peaks for any peak 1 amount."
        else:
            reps = vals[fin] + target
            msg = (f"No peak 1 amount reproduces the reported {target:.4g} % with this model and split method: it "
                   f"integrates these peaks only for a true peak 1 of {cand[fin].min():.3g}–{cand[fin].max():.3g} % "
                   f"and then reports {reps.min():.3g}–{reps.max():.3g} %. Your data system detects the split "
                   "with different thresholds (Full mode: integration thresholds).")
        return {"true_pct1": np.nan, "reported_pct1": target, "ok": False, "message": msg, "n_roots": 0}
    lo, hi = min(brackets, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - target))
    x = lo if lo == hi else brentq(g, lo, hi, xtol=xtol * max(1e-3, target), rtol=1e-10, maxiter=100)
    return {"true_pct1": float(x), "reported_pct1": target, "ok": True, "n_roots": len(brackets),
            "message": ("" if len(brackets) == 1 else
                        f"{len(brackets)} peak 1 amounts reproduce the reported value; the one closest to it is used.")}


def parameters_from_observation(obs: dict, base: Optional[ChromatogramParameters] = None) -> tuple:
    """Model parameters from the values read on a real chromatogram.

    ``obs``: t1, t2 (min); width_kind, w1, w2; shape_kind, s1, s2.  Retention
    times are kept fixed, the measured width is the actual FWHM (constant-FWHM
    convention), sampling is 1/50 of the narrower FWHM, no noise, flat baseline.
    Returns (parameters, warnings)."""
    base = base or ChromatogramParameters()
    warn = []
    t1, t2 = float(obs["t1"]), float(obs["t2"])
    f1 = fwhm_from_observation(obs["width_kind"], obs["w1"], t1)
    f2 = fwhm_from_observation(obs["width_kind"], obs["w2"], t2)
    s = []
    for k in ("s1", "s2"):
        a = symmetry_from_observation(obs["shape_kind"], obs[k])
        ac = float(np.clip(a, 0.6, 2.5))
        if abs(ac - a) > 1e-9:
            warn.append(f"As of peak {k[1]} ({a:.2f}) is outside the model range 0.6–2.5 and was set to {ac:.2f}.")
        s.append(ac)
    if t2 <= t1:
        warn.append("Peak 2 must elute after peak 1.")
    p = base.copy(t1=t1, t2=t2, rt_mode=RT_MODE_FIXED, fwhm1=f1, fwhm2=f2, symmetry1=s[0], symmetry2=s[1],
                  tailing_mode=TAILING_CONSTANT_FWHM, dt=float(min(f1, f2)) / 50.0, auto_range=True,
                  noise_sd=0.0, baseline_offset=0.0)
    return p, warn


def state_token(rec: dict) -> str:
    """Compact URL-safe token of a scenario record (only values that differ from the defaults)."""
    import base64
    import zlib
    dp = ChromatogramParameters().to_dict()
    ds = IntegrationSettings().to_dict()
    d = {"p": {k: v for k, v in rec["params"].items() if dp.get(k) != v},
         "s": {k: v for k, v in rec.get("settings", {}).items() if ds.get(k) != v}}
    if rec.get("split", SPLIT_AUTO) != SPLIT_AUTO:
        d["m"] = rec["split"]
    if rec.get("manual_time") is not None:
        d["t"] = round(float(rec["manual_time"]), 6)
    raw = json.dumps(d, separators=(",", ":"), default=str).encode()
    return base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode().rstrip("=")


def token_to_record(token: str) -> dict:
    """Inverse of :func:`state_token`; validated like a scenario file (ValueError if invalid)."""
    import base64
    import zlib
    try:
        raw = zlib.decompress(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
        d = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"The link does not contain valid parameters ({exc}).")
    p = ChromatogramParameters().to_dict()
    p.update(d.get("p", {}))
    s = IntegrationSettings().to_dict()
    s.update(d.get("s", {}))
    rec = {"name": "Shared link", "params": p, "settings": s, "split": d.get("m", SPLIT_AUTO),
           "manual_time": d.get("t")}
    return scenarios_from_json(scenarios_to_json([rec]))[0]


# ---------------------------------------------------------------------------
# Method development: Rs x area x symmetry scans (minimum Rs, design space)
# ---------------------------------------------------------------------------
SCAN_METHODS = (METHOD_DROPLINE, METHOD_TANGENT, METHOD_EXPONENTIAL)


def scan_grid_axis(base: ChromatogramParameters, rs_max: float, margin_fwhm: float = 10.0,
                   sym_max: float = 1.0):
    """Common time axis for a scan (sampling interval of the explorer)."""
    f2 = max(base.fwhm2, base.fwhm2_actual, float(effective_fwhm(base.fwhm2, sym_max, base.tailing_mode)))
    fw = max(base.fwhm1_actual, f2)
    dmax = float(separation_for_resolution(rs_max, base.fwhm1_actual, f2))
    return time_axis(base.t1 - margin_fwhm * fw, base.t1 + dmax + margin_fwhm * fw, base.dt)


def scan(base: ChromatogramParameters, settings: IntegrationSettings, rs_values, areas, syms,
         methods=SCAN_METHODS, chunk: int = 400, progress: Optional[Callable] = None) -> pd.DataFrame:
    """Integrate every combination of resolution x P1 area x As2.

    Noise-free, flat baseline, widths and t1 from ``base``; the same
    integrator as the explorer and the Monte Carlo.  One row per
    combination and method with integrated % P1 and bias.
    """
    rs_values = np.asarray(rs_values, dtype=float)
    combos = np.array(list(product(np.asarray(areas, float), np.asarray(syms, float), rs_values)))
    area, sym, rs = combos[:, 0], combos[:, 1], combos[:, 2]
    t = scan_grid_axis(base, float(rs_values.max()), sym_max=float(np.max(syms)))
    dt = float(t[1] - t[0])
    T1 = base.total_area * area / 100.0
    T2 = base.total_area - T1
    f2 = effective_fwhm(base.fwhm2, sym, base.tailing_mode)      # actual FWHM of peak 2 per row
    f1 = base.fwhm1_actual
    t2 = base.t1 + separation_for_resolution(rs, f1, f2)
    out = {m: np.full(area.size, np.nan) for m in methods}
    status = np.zeros(area.size, dtype=int)
    for a in range(0, area.size, chunk):
        sl = slice(a, min(a + chunk, area.size))
        P1, P2 = generate_batch(t, base.t1, f1, T1[sl], base.symmetry1, t2[sl], f2[sl], T2[sl],
                                sym[sl])
        res = integrate_batch(t, P1 + P2, settings, return_diagnostics=True)
        status[sl] = res["status"]
        ok = res["status"] != STATUS_NON_INTEGRABLE
        with np.errstate(divide="ignore", invalid="ignore"):
            pct = 100.0 * res["area1"] / (res["area1"] + res["area2"])
        if METHOD_DROPLINE in out:
            out[METHOD_DROPLINE][sl] = np.where(ok, pct, np.nan)
        for m in methods:
            if m == METHOD_DROPLINE:
                continue
            vals = np.full(ok.size, np.nan)
            for i in np.flatnonzero(ok):
                sk = skim_split(t, res["corrected"][i], res["smoothed"][i], res["start_idx"][i],
                                res["end_idx"][i], res["drop_idx"][i], res["main_apex_idx"][i],
                                res["second_idx"][i], m, eps=float(res["thr_lim"][i]))
                vals[i] = sk.pct1
            out[m][sl] = vals
        if progress:
            progress(sl.stop, area.size)
    frames = []
    for m in methods:
        pct = out[m]
        frames.append(pd.DataFrame({
            "method": m, "p1_area_pct": area, "symmetry2": sym, "resolution": rs,
            "status_code": status, "integration_type": [STATUS_LABELS[int(c)] for c in status],
            "int_pct1": pct, "bias1": pct - area, "abs_bias1": np.abs(pct - area),
            "rel_bias1": rel_bias(pct - area, area),
            "rel_bias1_pct": 100.0 * np.abs(area - pct) / np.where(area > 0, area, np.nan),
        }))
    return pd.concat(frames, ignore_index=True)


def minimum_resolution(df: pd.DataFrame, tolerance: float, relative: bool = False) -> pd.DataFrame:
    """Lowest resolution from which every larger scanned Rs is integrable
    and has |P1 bias| within the tolerance.

    ``relative``: tolerance in % of the theoretical P1 area instead of
    absolute percentage points.  The Rs is interpolated linearly between the
    last failing and first passing grid points when both are integrable;
    when the failure is non-integrability, the first passing grid value is
    reported (grid-limited).  Returns one row per method x area x As2 with
    ``min_rs`` (NaN = not reached within the scanned range).
    """
    col = "rel_bias1_pct" if relative else "abs_bias1"
    rows = []
    for (m, a, s), g in df.groupby(["method", "p1_area_pct", "symmetry2"], sort=False):
        g = g.sort_values("resolution")
        rs = g["resolution"].to_numpy()
        e = g[col].to_numpy()
        integ = g["status_code"].to_numpy() != STATUS_NON_INTEGRABLE
        ok = integ & (e <= tolerance)
        if not ok[-1]:
            min_rs, how = np.nan, f"not reached up to Rs {rs[-1]:.2f}"
        else:
            bad = np.flatnonzero(~ok)
            if bad.size == 0:
                min_rs, how = rs[0], f"≤ {rs[0]:.2f} (lowest scanned)"
            else:
                i = bad[-1]           # last failing point; i + 1 passes
                if integ[i] and e[i] > e[i + 1]:
                    f = (e[i] - tolerance) / (e[i] - e[i + 1])
                    min_rs, how = rs[i] + f * (rs[i + 1] - rs[i]), "interpolated"
                else:
                    min_rs = rs[i + 1]
                    how = "grid (integrability limit)" if not integ[i] else "grid"
        rows.append({"method": m, "p1_area_pct": a, "symmetry2": s, "min_rs": min_rs, "basis": how})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
@dataclass
class MonteCarloConfig:
    n_simulations: int = 1_000_000
    seed: int = DEFAULT_MC_SEED
    batch_size: int = 5000
    p1_area_min: float = 0.0
    p1_area_max: float = 100.0
    rs_min: float = 0.8
    rs_max: float = 2.0
    symmetry1: float = 1.0
    symmetry2_levels: tuple = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)
    total_area: float = 100.0
    t1: float = 5.0
    fwhm1: float = 0.10
    fwhm2: float = 0.10
    points_per_fwhm: float = 40.0
    window_margin_fwhm: float = 8.0
    baseline_offset: float = 0.0
    noise_sd: float = 0.0
    profile_check_samples: int = 2000

    def grid(self):
        fw = max(self.fwhm1, self.fwhm2)
        dt = min(self.fwhm1, self.fwhm2) / self.points_per_fwhm
        dmax = float(separation_for_resolution(self.rs_max, self.fwhm1, self.fwhm2))
        lo = self.t1 - self.window_margin_fwhm * fw
        hi = self.t1 + dmax + self.window_margin_fwhm * fw
        return time_axis(lo, hi, dt)

    def to_dict(self):
        d = asdict(self)
        d["symmetry2_levels"] = list(self.symmetry2_levels)
        return d

    def draw_parameters(self):
        """All random inputs, drawn up-front so that results do not depend
        on the batch size (numpy PCG64 generator, documented seed)."""
        rng = np.random.default_rng(self.seed)
        n = self.n_simulations
        area = rng.uniform(self.p1_area_min, self.p1_area_max, n)
        rs = rng.uniform(self.rs_min, self.rs_max, n)
        sym_levels = np.asarray(self.symmetry2_levels, dtype=float)
        sym = sym_levels[rng.integers(0, sym_levels.size, n)]
        return area, rs, sym

    def explorer_parameters(self, area, rs, sym) -> ChromatogramParameters:
        t = self.grid()
        return ChromatogramParameters(
            p1_area_pct=float(area), total_area=self.total_area, t1=self.t1, fwhm1=self.fwhm1,
            fwhm2=self.fwhm2, symmetry2=float(sym), symmetry1=self.symmetry1, rt_mode=RT_MODE_TARGET,
            target_resolution=float(rs), dt=float(t[1] - t[0]), auto_range=False,
            t_start=float(t[0]), t_end=float(t[-1]), baseline_offset=self.baseline_offset,
            noise_sd=self.noise_sd)


MC_COLUMNS = ["sim_id", "p1_area_pct", "p2_area_pct", "resolution", "symmetry1", "symmetry2",
              "integration_type", "status_code", "reason_code", "drop_time_min",
              "theo_area1", "theo_area2", "int_area1", "int_area2",
              "int_pct1", "int_pct2", "bias1", "bias2", "abs_bias1",
              "lost1_p1_to_p2", "gained1_p2_to_p1", "transfer_bias_pp",
              "valley_depth_rel", "shoulder_depth_rel"]


def _batch(cfg: MonteCarloConfig, t, ids, area, rs, sym, settings):
    T1 = cfg.total_area * area / 100.0
    T2 = cfg.total_area - T1
    t2 = cfg.t1 + separation_for_resolution(rs, cfg.fwhm1, cfg.fwhm2)
    P1, P2 = generate_batch(t, cfg.t1, cfg.fwhm1, T1, cfg.symmetry1, t2, cfg.fwhm2, T2, sym)
    Y = P1 + P2 + cfg.baseline_offset
    if cfg.noise_sd > 0:
        nrng = np.random.default_rng([cfg.seed, int(ids[0])])
        Y = Y + nrng.normal(0.0, cfg.noise_sd, Y.shape)
    res = integrate_batch(t, Y, settings, return_diagnostics=True)
    bal = batch_area_balance(t, P1, P2, res["corrected"], res, T1, T2)
    status = res["status"]
    df = pd.DataFrame({
        "sim_id": ids, "p1_area_pct": area, "p2_area_pct": 100.0 - area, "resolution": rs,
        "symmetry1": cfg.symmetry1, "symmetry2": sym,
        "integration_type": pd.Categorical.from_codes(status, ["Non-integrable", "Valley", "Shoulder"]),
        "status_code": status, "reason_code": res["reason"],
        "drop_time_min": res["drop_time"],
        "theo_area1": T1, "theo_area2": T2, "int_area1": bal["int_area1"], "int_area2": bal["int_area2"],
        "int_pct1": bal["int_pct1"], "int_pct2": bal["int_pct2"], "bias1": bal["bias1"],
        "bias2": bal["bias2"], "abs_bias1": np.abs(bal["bias1"]),
        "lost1_p1_to_p2": bal["lost1"], "gained1_p2_to_p1": bal["gained1"],
        "transfer_bias_pp": bal["transfer_bias_pp"],
        "valley_depth_rel": res["valley_depth_rel"], "shoulder_depth_rel": res["shoulder_depth_rel"],
    })
    # numerical consistency of the gain/loss identity (single dropline, flat baseline)
    integ = status != STATUS_NON_INTEGRABLE
    ident = np.abs(bal["int_area1"] - (bal["theo_area1"] - bal["lost1"] + bal["gained1"]
                                      - bal["outside1"] + bal["residual1"]))
    max_ident = float(np.nanmax(ident[integ])) if integ.any() else 0.0
    return df, max_ident


def run_monte_carlo(cfg: MonteCarloConfig, out_dir: str,
                    settings: Optional[IntegrationSettings] = None,
                    progress: Optional[Callable[[int, int, float], None]] = None) -> dict:
    """Run the Monte Carlo in batches and write results to ``out_dir``.

    Files written:
      mc_successful.csv, mc_rejected.csv, mc_summary.csv, mc_by_resolution.csv,
      mc_by_symmetry.csv, mc_config.json, mc_traceability_report.txt
    Returns a dict with the summary and the path of every file.
    """
    settings = settings or IntegrationSettings()
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    t = cfg.grid()
    area, rs, sym = cfg.draw_parameters()
    n = cfg.n_simulations
    f_ok = os.path.join(out_dir, "mc_successful.csv")
    f_rej = os.path.join(out_dir, "mc_rejected.csv")
    for f in (f_ok, f_rej):
        if os.path.exists(f):
            os.remove(f)
    parts = []
    max_ident = 0.0
    done = 0
    for b0 in range(0, n, cfg.batch_size):
        b1 = min(n, b0 + cfg.batch_size)
        ids = np.arange(b0, b1)
        df, mi = _batch(cfg, t, ids, area[b0:b1], rs[b0:b1], sym[b0:b1], settings)
        max_ident = max(max_ident, mi)
        ok = df["status_code"] != STATUS_NON_INTEGRABLE
        df[ok].to_csv(f_ok, mode="a", header=not os.path.exists(f_ok), index=False, float_format="%.8g")
        df[~ok].drop(columns=["int_area1", "int_area2", "int_pct1", "int_pct2", "bias1", "bias2", "abs_bias1",
                               "lost1_p1_to_p2", "gained1_p2_to_p1", "transfer_bias_pp", "drop_time_min"]
                     ).to_csv(f_rej, mode="a", header=not os.path.exists(f_rej), index=False, float_format="%.8g")
        parts.append(compact(df))
        done = b1
        if progress:
            progress(done, n, time.time() - t0)
    results = pd.concat(parts, ignore_index=True)
    runtime = time.time() - t0

    # independent check: actual resolution re-measured from profiles on a subsample
    rs_check = _resolution_check(cfg, t, area, rs, sym)

    summary = summarize(results)
    by_rs = grouped_summary(results, "resolution", np.round(np.arange(cfg.rs_min, cfg.rs_max + 1e-9, 0.1), 2))
    by_sym = grouped_summary(results, "symmetry2", None)
    f_sum = os.path.join(out_dir, "mc_summary.csv")
    f_rs = os.path.join(out_dir, "mc_by_resolution.csv")
    f_sym = os.path.join(out_dir, "mc_by_symmetry.csv")
    summary.to_csv(f_sum, index=False)
    by_rs.to_csv(f_rs, index=False)
    by_sym.to_csv(f_sym, index=False)
    meta = {"app_version": APP_VERSION, "bias_convention": BIAS_CONVENTION,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runtime_s": runtime, "n_points_per_chromatogram": int(t.size),
            "time_window_min": [float(t[0]), float(t[-1])], "dt_min": float(t[1] - t[0]),
            "config": cfg.to_dict(), "integration_settings": settings.to_dict(),
            "max_gain_loss_identity_error": max_ident, "resolution_check": rs_check,
            "software": software_versions()}
    f_cfg = os.path.join(out_dir, "mc_config.json")
    with open(f_cfg, "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    files = {"successful": f_ok, "rejected": f_rej, "summary": f_sum, "by_resolution": f_rs,
             "by_symmetry": f_sym, "config": f_cfg}
    report = monte_carlo_report(meta, summary, by_rs, by_sym, files)
    f_rep = os.path.join(out_dir, "mc_traceability_report.txt")
    with open(f_rep, "w", encoding="utf-8") as fh:
        fh.write(report)
    files["report"] = f_rep
    return {"results": results, "summary": summary, "by_resolution": by_rs, "by_symmetry": by_sym,
            "meta": meta, "files": files, "report": report}


def compact(df: pd.DataFrame) -> pd.DataFrame:
    """Memory-light copy of the per-simulation table for the dashboard."""
    keep = ["sim_id", "p1_area_pct", "resolution", "symmetry2", "integration_type", "status_code",
            "reason_code", "int_pct1", "bias1", "abs_bias1", "transfer_bias_pp"]
    out = df[keep].copy()
    for c in ["p1_area_pct", "resolution", "symmetry2", "int_pct1", "bias1", "abs_bias1", "transfer_bias_pp"]:
        out[c] = out[c].astype(np.float32)
    out["rel_bias1"] = rel_bias(out["bias1"].to_numpy(np.float64),
                                out["p1_area_pct"].to_numpy(np.float64)).astype(np.float32)
    out["sim_id"] = out["sim_id"].astype(np.int32)
    out["status_code"] = out["status_code"].astype(np.int8)
    out["reason_code"] = out["reason_code"].astype(np.int8)
    return out


def _resolution_check(cfg, t, area, rs, sym):
    n = min(cfg.profile_check_samples, cfg.n_simulations)
    if n == 0:
        return {}
    rng = np.random.default_rng(cfg.seed + 1)
    sel = rng.choice(cfg.n_simulations, n, replace=False)
    dev = []
    for i in sel:
        p = cfg.explorer_parameters(max(area[i], 1.0), rs[i], sym[i])   # area does not affect Rs
        p1, p2 = p.peaks()
        m1, m2 = measure_peak(t, p1.profile(t)), measure_peak(t, p2.profile(t))
        dev.append(actual_resolution(m1, m2)["rs_half_height"] - rs[i])
    dev = np.abs(np.asarray(dev))
    return {"n_checked": int(n), "max_abs_deviation": float(dev.max()), "mean_abs_deviation": float(dev.mean())}


def load_results(out_dir: str) -> dict:
    """Load a previous Monte Carlo run written by :func:`run_monte_carlo`."""
    ok = pd.read_csv(os.path.join(out_dir, "mc_successful.csv"))
    rej = pd.read_csv(os.path.join(out_dir, "mc_rejected.csv"))
    for c in ok.columns.difference(rej.columns):
        rej[c] = np.nan
    df = pd.concat([ok, rej[ok.columns]], ignore_index=True)
    with open(os.path.join(out_dir, "mc_config.json")) as fh:
        meta = json.load(fh)
    converted = meta.get("bias_convention") != BIAS_CONVENTION
    if converted:
        # runs written before v1.3 used bias = theoretical - integrated: flip to the current sign
        for c in _BIAS_COLS:
            if c in df.columns:
                df[c] = -df[c]
        meta["bias_converted_on_load"] = True
    res = compact(df)
    out = {"results": res, "meta": meta}
    out["summary"] = (summarize(res) if converted
                      else pd.read_csv(os.path.join(out_dir, "mc_summary.csv")))
    rp = os.path.join(out_dir, "mc_traceability_report.txt")
    out["report"] = open(rp, encoding="utf-8").read() if os.path.exists(rp) else ""
    out["files"] = {k: os.path.join(out_dir, f) for k, f in [
        ("successful", "mc_successful.csv"), ("rejected", "mc_rejected.csv"), ("summary", "mc_summary.csv"),
        ("by_resolution", "mc_by_resolution.csv"), ("by_symmetry", "mc_by_symmetry.csv"),
        ("config", "mc_config.json"), ("report", "mc_traceability_report.txt")]}
    return out


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    n = len(results)
    ok = results[results["status_code"] != STATUS_NON_INTEGRABLE]
    rows = [("Simulations", n), ("Successfully integrated", len(ok)),
            ("Success rate (%)", 100.0 * len(ok) / n if n else np.nan)]
    for code, lab in STATUS_LABELS.items():
        if code == STATUS_MANUAL:
            continue
        c = int((results["status_code"] == code).sum())
        rows.append((f"{lab} (n)", c))
        rows.append((f"{lab} (% of all)", 100.0 * c / n if n else np.nan))
    for lab, sub in [("All integrated", ok), ("Valley", ok[ok.status_code == STATUS_VALLEY]),
                     ("Shoulder", ok[ok.status_code == STATUS_SHOULDER])]:
        b = sub["bias1"].astype(float)
        rows += [(f"{lab}: mean P1 bias (pp)", b.mean()), (f"{lab}: SD P1 bias (pp)", b.std()),
                 (f"{lab}: median P1 bias (pp)", b.median()),
                 (f"{lab}: mean |P1 bias| (pp)", b.abs().mean()),
                 (f"{lab}: 95th pct |P1 bias| (pp)", b.abs().quantile(0.95) if len(b) else np.nan),
                 (f"{lab}: max |P1 bias| (pp)", b.abs().max())]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def grouped_summary(results: pd.DataFrame, col: str, edges) -> pd.DataFrame:
    df = results
    if edges is not None:
        key = pd.cut(df[col], bins=edges, include_lowest=True)
    else:
        key = df[col].round(2)
    g = df.groupby(key, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "success_rate_pct": g["status_code"].apply(lambda s: 100.0 * (s != 0).mean()),
        "valley_pct": g["status_code"].apply(lambda s: 100.0 * (s == 1).mean()),
        "shoulder_pct": g["status_code"].apply(lambda s: 100.0 * (s == 2).mean()),
        "n_integrated": g["status_code"].apply(lambda s: int((s != 0).sum())),
        "mean_bias1_pp": g["bias1"].mean(),
        "sd_bias1_pp": g["bias1"].std(),
        "mean_abs_bias1_pp": g["abs_bias1"].mean(),
    }).reset_index().rename(columns={col: f"{col}_group"})
    out[f"{col}_group"] = out[f"{col}_group"].astype(str)
    return out


# ---------------------------------------------------------------------------
# Traceability reports
# ---------------------------------------------------------------------------
def software_versions() -> dict:
    import scipy
    vers = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "platform": platform.platform()}
    for mod in ("streamlit", "plotly"):
        try:
            vers[mod] = __import__(mod).__version__
        except Exception:
            pass
    return vers


MODEL_TEXT = """MODEL AND ASSUMPTIONS
- Peaks: bi-Gaussian (split Gaussian). Apex at the retention time; leading SD sL, trailing SD sR.
  y(t) = h exp(-(t-tR)^2 / (2 s^2)), s = sL for t < tR, s = sR for t >= tR.
- Width parameter: FWHM W = sqrt(2 ln 2) (sL + sR). Area A = h sqrt(pi/2) (sL + sR).
- Symmetry parameter: Ph. Eur. 2.2.46 symmetry factor As = W0.05/(2d) = (sL + sR)/(2 sL),
  i.e. sR/sL = 2 As - 1 (= asymmetry factor b/a). As = 1 symmetric, < 1 fronting, > 1 tailing.
- Both peaks may be asymmetric (As1, As2; the Monte Carlo keeps As1 = 1). Peak 2 area = 100 % - peak 1 area.
- Tailing convention (both peaks): constant FWHM (default; Monte Carlo always) keeps the entered FWHM, so Rs
  does not depend on As; constant leading half-width keeps sL = W/(2 sqrt(2 ln 2)), sR = (2 As - 1) sL,
  actual FWHM = W As, so Rs falls with tailing at fixed retention times.
- Resolution: Rs = sqrt(2 ln 2) (t2 - t1)/(W1 + W2) = 1.1774 dt/(W1 + W2) (half-height definition;
  Ph. Eur. rounds the constant to 1.18). For bi-Gaussian peaks identical to the tangent (USP) value.
  Target-resolution mode: t2 = t1 + Rs (W1 + W2)/1.1774.
- Baseline: flat (offset), optional white Gaussian noise. Detector linear, no drift, no extra-column effects.
- This is a mathematical model, NOT experimentally validated chromatographic behaviour.

INTEGRATION (signal-only; theoretical profiles/areas are never used to place the dropline)
- Baseline: median of the first/last {brf:.0%} of the window ({bm}).
- Noise: robust SD (1.4826 x MAD) of the baseline regions; significance factor k = {k}.
- Smoothing/derivatives: Savitzky-Golay (order {po}); window = {sf} x FWHM estimated from the signal
  (>= {mw} points, odd).
- Priority 1 Valley: second local maximum with height >= max(k sd, {mph} H) and dip (prominence)
  >= max({vd} x smaller maximum, k sd). Dropline at the valley minimum.
- Priority 2 Shoulder: oriented slope (d1 on the leading flank, -d1 on the trailing flank) shows a second
  maximum (>= max(k sd_d1, {ssr} x flank slope max)) separated by a slope minimum whose depth
  >= {sd} x the smaller slope maximum and >= k sd_d1. Dropline at the slope minimum (d2 = 0).
- Priority 3 Non-integrable otherwise (no forced result).
- Integration limits: walk outward until the smoothed corrected signal < max(k sd, {lt:g} H).
- Areas: trapezoidal rule with exact linear interpolation at the dropline.
- Bias: integrated % - theoretical % (percentage points); negative = underestimated (a peak missing
  1 % of its share has a bias of -1 pp), positive = overestimated.

ALTERNATIVE SPLITS (reported for comparison; same baseline, limits and separation point)
- Manual dropline: user-placed perpendicular boundary (what-if, labelled 'Manual dropline').
- Tangent skim: straight line from the separation point (smoothed signal) touching the signal beyond the
  rider's maximum (minimum slope towards the rider side). Exponential skim: same construction on ln(signal).
  Rider = component without the tallest maximum; rider area = signal above the skim; parent = cluster - rider.

SYSTEM SUITABILITY (Ph. Eur. 2.2.46 definitions applied to the simulated data)
- p/v = Hp/Hv (minor-peak height / valley height above baseline, smoothed signal; valley cases only).
- S/N = 2H/h, H = theoretical peak height, h = peak-to-peak noise of a simulated blank (independent seed
  noise_seed + 7919) over 5 x FWHM. Levels at S/N = 3 / 10 = %area x 3/(S/N), %area x 10/(S/N)."""


def model_text(settings: IntegrationSettings) -> str:
    return MODEL_TEXT.format(brf=settings.baseline_region_fraction, bm=settings.baseline_model,
                             k=settings.noise_k, po=settings.sg_polyorder, sf=settings.smoothing_fraction,
                             mw=settings.min_window_points, mph=settings.min_peak_height_rel,
                             vd=settings.valley_min_depth_rel, ssr=settings.shoulder_min_slope_rel,
                             sd=settings.shoulder_min_depth_rel, lt=settings.limit_threshold_rel)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def monte_carlo_report(meta, summary, by_rs, by_sym, files) -> str:
    cfg = meta["config"]
    s = IntegrationSettings(**meta["integration_settings"])
    L = ["=" * 78, "MONTE CARLO SIMULATION - TRACEABILITY REPORT",
         "Interactive Chromatogram Simulator and Integration Explorer v" + meta["app_version"],
         "=" * 78, f"Created (UTC): {meta['created_utc']}", f"Runtime: {meta['runtime_s']:.1f} s", "",
         "SOFTWARE", *[f"  {k}: {v}" for k, v in meta["software"].items()], "",
         "RANDOM NUMBER GENERATION",
         f"  numpy.random.default_rng (PCG64), seed = {cfg['seed']}",
         "  All random inputs are drawn up-front in the order: peak-1 area (uniform),",
         "  resolution (uniform), peak-2 symmetry index (integers) - results do not depend on batch size.", "",
         "SIMULATION DESIGN",
         f"  Number of simulations: {cfg['n_simulations']:,}",
         f"  Batch size: {cfg['batch_size']:,} (signals are discarded after each batch)",
         f"  Peak 1 theoretical area: U({cfg['p1_area_min']}, {cfg['p1_area_max']}) %",
         "  Peak 2 theoretical area: 100 % - peak 1",
         f"  Resolution: U({cfg['rs_min']}, {cfg['rs_max']})",
         f"  Peak 1 symmetry: {cfg['symmetry1']}",
         f"  Peak 2 symmetry levels (equiprobable): {cfg['symmetry2_levels']}",
         f"  Total area: {cfg['total_area']} mAU*min; t1 = {cfg['t1']} min; FWHM1 = {cfg['fwhm1']} min; "
         f"FWHM2 = {cfg['fwhm2']} min",
         f"  Sampling: {cfg['points_per_fwhm']} points per FWHM (dt = {meta['dt_min']:.6g} min); "
         f"{meta['n_points_per_chromatogram']} points per chromatogram",
         f"  Time window: {meta['time_window_min'][0]:.4f} - {meta['time_window_min'][1]:.4f} min",
         f"  Baseline offset: {cfg['baseline_offset']}; noise SD: {cfg['noise_sd']}", "",
         model_text(s), "",
         "NUMERICAL CONSISTENCY CHECKS",
         f"  Max |I1 - (T1 - lost1 + gained1 - outside1 + residual1)|: {meta['max_gain_loss_identity_error']:.3e} mAU*min",
         ]
    rc = meta.get("resolution_check") or {}
    if rc:
        L.append(f"  Actual Rs re-measured from profiles on {rc['n_checked']} random simulations: "
                 f"max |actual - nominal| = {rc['max_abs_deviation']:.2e}, mean = {rc['mean_abs_deviation']:.2e}")
    L += ["", "SUMMARY"]
    for _, r in summary.iterrows():
        v = r["Value"]
        vs = f"{v:,.0f}" if float(v).is_integer() else f"{v:,.4f}"
        L.append(f"  {r['Statistic']:<45} {vs}")
    L += ["", "BY RESOLUTION (bias statistics among successfully integrated simulations only)",
          by_rs.to_string(index=False, float_format=lambda x: f"{x:.4f}"), "",
          "BY PEAK 2 SYMMETRY", by_sym.to_string(index=False, float_format=lambda x: f"{x:.4f}"), "",
          "OUTPUT FILES (SHA-256)"]
    for k, f in files.items():
        if os.path.exists(f):
            L.append(f"  {os.path.basename(f)}  {_sha256(f)}")
    L += ["", "Reason codes for non-integrable simulations:"]
    L += [f"  {k}: {v}" for k, v in REASON_TEXT.items() if k]
    L += ["", "Note: integration success rates refer to all simulations; bias statistics refer to the",
          "successfully integrated subset only. This is a model-based study, not experimental validation."]
    return "\n".join(L) + "\n"


def single_report(r: SimulationResult, method_table: Optional[pd.DataFrame] = None,
                  suitability: Optional[pd.DataFrame] = None, shown_method: str = "Automatic dropline",
                  extra_sections: Optional[dict] = None) -> str:
    tab = r.table()
    L = ["=" * 78, "SINGLE CHROMATOGRAM - TRACEABILITY REPORT",
         "Interactive Chromatogram Simulator and Integration Explorer v" + APP_VERSION, "=" * 78,
         f"Created (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
         f"Scenario: {r.label or 'custom parameters'}", f"Split method of the reported areas: {shown_method}",
         "", "SOFTWARE",
         *[f"  {k}: {v}" for k, v in software_versions().items()], ""]
    for sec in tab["Section"].unique():
        L.append(sec.upper())
        for _, row in tab[tab["Section"] == sec].iterrows():
            v = row["Value"]
            vs = f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v)
            L.append(f"  {row['Quantity']:<58} {vs} {row['Unit']}")
        L.append("")
    if method_table is not None and len(method_table):
        L.append("INTEGRATION METHOD COMPARISON (same baseline, limits and separation point)")
        for _, m in method_table.iterrows():
            p1 = m["P1 reported (%)"]
            bb = m["P1 bias (pp)"]
            br = m["P1 bias (% of P1)"]
            L.append(f"  {m['Method']:<32} {m['Split']:<30} P1 {p1:9.4f} %  bias {bb:+9.4f} pp ({br:+.2f} % of P1)"
                     + (f"  [{m['Note']}]" if m["Note"] else "") if np.isfinite(p1) else
                     f"  {m['Method']:<32} {m['Split']}")
        L.append("")
    if suitability is not None and len(suitability):
        L.append("SYSTEM SUITABILITY INDICATORS (Ph. Eur. 2.2.46 definitions, simulated)")
        for _, row in suitability.iterrows():
            L.append(f"  {row['Indicator']:<44} {row['Value']:<10} {row['Basis']}")
        L.append("")
    for title, lines in (extra_sections or {}).items():
        L.append(title.upper())
        L += ["  " + x for x in lines]
        L.append("")
    L += ["INTEGRATION DECISION", "  " + r.integ.explanation, "",
          "CONSISTENCY CHECKS",
          f"  Generated window area / analytical area, peak 1: "
          f"{r.balance.window_area1 / r.balance.theo_area1 if r.balance.theo_area1 else float('nan'):.8f}",
          f"  Generated window area / analytical area, peak 2: "
          f"{r.balance.window_area2 / r.balance.theo_area2 if r.balance.theo_area2 else float('nan'):.8f}",
          f"  Area lost by P1 = area gained by P2: {r.balance.lost1:.6g} = {r.balance.gained2:.6g}",
          f"  Area gained by P1 = area lost by P2: {r.balance.gained1:.6g} = {r.balance.lost2:.6g}",
          f"  Bias P1 + bias P2 = {r.balance.bias1 + r.balance.bias2:.3e} (should be 0)",
          f"  Zero-bias partition time (theoretical reference, not used): {r.zero_bias_time:.5f} min", "",
          "INTEGRATION SETTINGS", *[f"  {k}: {v}" for k, v in r.settings.to_dict().items()], "",
          model_text(r.settings), ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Batched Monte Carlo of two-peak chromatogram integration.")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=DEFAULT_MC_SEED)
    ap.add_argument("--batch", type=int, default=5000)
    ap.add_argument("--fwhm1", type=float, default=0.10)
    ap.add_argument("--fwhm2", type=float, default=0.10)
    ap.add_argument("--points-per-fwhm", type=float, default=40.0)
    ap.add_argument("--out", default="mc_results/default_run")
    a = ap.parse_args(argv)
    cfg = MonteCarloConfig(n_simulations=a.n, seed=a.seed, batch_size=a.batch, fwhm1=a.fwhm1,
                           fwhm2=a.fwhm2, points_per_fwhm=a.points_per_fwhm)

    def prog(done, total, el):
        if done == total or (done // cfg.batch_size) % 20 == 0:
            print(f"  {done:>9,}/{total:,}  {el:6.1f} s", flush=True)

    out = run_monte_carlo(cfg, a.out, progress=prog)
    print(out["summary"].to_string(index=False))
    print("Files:", *out["files"].values(), sep="\n  ")


if __name__ == "__main__":
    main()
