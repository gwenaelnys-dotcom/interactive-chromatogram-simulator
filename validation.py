"""
validation.py
=============

Scientific validation of the simulator (section 14 of the specification).

Run::

    python validation.py            # prints the report, writes validation_report.txt

Every check is independent of the implementation where possible:
* theoretical and partial areas are compared with closed-form erf integrals
  of the bi-Gaussian model;
* valley positions are cross-checked with ``scipy.signal.find_peaks``;
* shoulder positions are cross-checked with an independent finite-difference
  derivative of the noise-free signal;
* the batch (Monte Carlo) engine is compared with the single-chromatogram
  engine used by the interactive explorer.
Exit status is 1 if any check fails.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone

import numpy as np
from scipy.signal import find_peaks
from scipy.special import erf

from chromatogram_engine import (ChromatogramParameters, RT_MODE_FIXED, RT_MODE_TARGET, separation_for_resolution,
                                 bigaussian_sigmas, measure_peak, TAILING_CONSTANT_FWHM, TAILING_CONSTANT_LEADING,
                                 SQRT_2LN2)
from integration_engine import IntegrationSettings, STATUS_VALLEY, STATUS_SHOULDER, STATUS_NON_INTEGRABLE
from integration_engine import METHOD_DROPLINE, METHOD_TANGENT, METHOD_EXPONENTIAL
from analysis_engine import dropline_position_scan, peak_to_valley, signal_to_noise, blank_noise
from simulation_engine import (simulate, MonteCarloConfig, _batch, software_versions, with_dropline,
                               skim_results, scan, minimum_resolution, animation_frames,
                               animation_parameters, scenario_record, simulate_scenario, scenarios_to_json,
                               scenarios_from_json, scenario_differences, SPLIT_AUTO, SPLIT_MANUAL,
                               SCENARIO_FILE_FORMAT)

LINES = []
FAILURES = []


def log(s=""):
    print(s)
    LINES.append(s)


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    log(f"  [{tag}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# Closed-form reference integrals of the bi-Gaussian
# ---------------------------------------------------------------------------
def bigauss_cdf_area(peak, a, b):
    """Exact integral of a bi-Gaussian peak between a and b."""
    sl, sr = peak.sigmas
    h = peak.height
    tr = peak.retention_time

    def F(x):  # antiderivative, F(-inf) = 0
        if x < tr:
            return h * sl * np.sqrt(np.pi / 2) * (1 + erf((x - tr) / (np.sqrt(2) * sl)))
        return h * sl * np.sqrt(np.pi / 2) + h * sr * np.sqrt(np.pi / 2) * erf((x - tr) / (np.sqrt(2) * sr))
    return F(b) - F(a)


def generic_checks(r, label):
    """Checks applied to every validation case."""
    p1, p2 = r.chrom.peak1, r.chrom.peak2
    b, ig = r.balance, r.integ
    t = r.chrom.t
    # 1. theoretical areas accurately generated
    for pk, wa in ((p1, b.window_area1), (p2, b.window_area2)):
        if pk.area > 0:
            exact_window = bigauss_cdf_area(pk, t[0], t[-1])
            check(f"{label}: {pk.name} generated area (window) = analytical",
                  abs(wa - exact_window) / pk.area < 1e-6 and abs(exact_window - pk.area) / pk.area < 1e-9,
                  f"rel. err {abs(wa - exact_window) / pk.area:.1e}")
    # 2. actual resolution consistent
    if p1.area > 0 and p2.area > 0:
        nom = r.params.nominal_resolution()
        check(f"{label}: actual Rs (half-height & tangent) = nominal",
              abs(r.meas["rs_half_height"] - nom) / nom < 1e-3 and abs(r.meas["rs_tangent"] - nom) / nom < 2e-3,
              f"nominal {nom:.4f}, half-height {r.meas['rs_half_height']:.5f}, tangent {r.meas['rs_tangent']:.5f}")
    if not ig.integrable:
        return
    # 3. integrated areas numerically consistent
    check(f"{label}: I1 + I2 = cluster area", abs(b.int_total - ig.cluster_area) < 1e-9 * max(1, ig.cluster_area),
          f"|diff| {abs(b.int_total - ig.cluster_area):.1e}")
    if r.params.noise_sd == 0:
        ts, td, te = ig.start_time, ig.drop_time, ig.end_time
        i1_exact = bigauss_cdf_area(p1, ts, td) + bigauss_cdf_area(p2, ts, td)
        i2_exact = bigauss_cdf_area(p1, td, te) + bigauss_cdf_area(p2, td, te)
        check(f"{label}: integrated areas = exact erf integrals",
              abs(b.int_area1 - i1_exact) < 1e-4 * b.theo_total and abs(b.int_area2 - i2_exact) < 1e-4 * b.theo_total,
              f"dI1 {b.int_area1 - i1_exact:.2e}, dI2 {b.int_area2 - i2_exact:.2e} mAU·min")
        lost_exact = bigauss_cdf_area(p1, td, te)
        gain_exact = bigauss_cdf_area(p2, ts, td)
        check(f"{label}: area lost by P1 = area gained by P2 (exact erf)",
              abs(b.lost1 - lost_exact) < 1e-4 * b.theo_total and abs(b.gained2 - lost_exact) < 1e-4 * b.theo_total
              and abs(b.gained1 - gain_exact) < 1e-4 * b.theo_total,
              f"lost1 {b.lost1:.6f}, gained2 {b.gained2:.6f}, exact {lost_exact:.6f}")
    # 4. bias sign convention
    check(f"{label}: bias = integrated % − theoretical %; bias1 = −bias2",
          abs(b.bias1 - (b.int_pct1 - b.theo_pct1)) < 1e-12 and abs(b.bias1 + b.bias2) < 1e-9)
    if abs(b.transfer_bias_pp) > 10 * abs(b.other_bias_pp) and abs(b.transfer_bias_pp) > 1e-3:
        check(f"{label}: positive net transfer P1→P2 gives negative P1 bias (underestimation)",
              np.sign(b.bias1) == -np.sign(b.net_transfer_1_to_2),
              f"net transfer {b.net_transfer_1_to_2:+.4f}, bias1 {b.bias1:+.4f} pp")


def independent_boundary_check(r, label):
    ig = r.integ
    t = r.chrom.t
    y = r.chrom.combined_true - r.chrom.baseline_true
    dt = t[1] - t[0]
    if ig.status == STATUS_VALLEY:
        pk, prop = find_peaks(y, prominence=1e-3 * y.max())
        check(f"{label}: scipy.signal.find_peaks finds 2 maxima", len(pk) == 2, f"{len(pk)} maxima")
        if len(pk) == 2:
            seg = np.arange(pk[0], pk[1] + 1)
            imin = seg[np.argmin(y[seg])]
            flat = y[imin] < 1e-6 * y.max()
            ok = flat or abs(t[imin] - ig.drop_time) <= 1.5 * dt
            check(f"{label}: dropline at the valley minimum", ok,
                  f"dropline {ig.drop_time:.5f}, argmin {t[imin]:.5f}" + (" (baseline-resolved)" if flat else ""))
    elif ig.status == STATUS_SHOULDER:
        pk, _ = find_peaks(y, prominence=1e-6 * y.max())
        check(f"{label}: no valley (single maximum, scipy.signal.find_peaks)", len(pk) == 1, f"{len(pk)} maxima")
        g = np.gradient(y, t)
        i = int(round((ig.drop_time - t[0]) / dt))
        w = 3
        loc = np.abs(g[i - w:i + w + 1])
        check(f"{label}: dropline at a local minimum of |slope| (independent np.gradient)",
              np.argmin(loc) in (w - 1, w, w + 1) and np.abs(g[i]) > 0,
              f"|d1| at dropline {abs(g[i]):.3f} mAU/min")


def case(label, **kw):
    log("")
    log(f"Case: {label}")
    p = ChromatogramParameters(**kw)
    r = simulate(p, IntegrationSettings(), label=label)
    b = r.balance
    log(f"  P1 {p.p1_area_pct:g} %, As2 {p.symmetry2:g}, FWHM {p.fwhm1:g}/{p.fwhm2:g} min, nominal Rs "
        f"{p.nominal_resolution():.3f} -> {r.integ.status_label}; dropline {r.integ.drop_time:.4f} min; "
        f"integrated P1 {b.int_pct1:.4f} %; bias {b.bias1:+.4f} pp; P1→P2 {b.pct_of_total(b.lost1):.4f} %, "
        f"P2→P1 {b.pct_of_total(b.gained1):.4f} %")
    generic_checks(r, label)
    independent_boundary_check(r, label)
    return r


def extended_checks():
    """Manual dropline, skim methods, system suitability and method-development scans."""
    # ---- manual dropline --------------------------------------------------------
    log("")
    log("Case: manual dropline (what-if) consistency")
    r = simulate(ChromatogramParameters(p1_area_pct=5.0, target_resolution=1.0))
    m = with_dropline(r, r.integ.drop_time)
    check("Manual dropline at the automatic position reproduces the automatic areas",
          abs(m.integ.area1 - r.integ.area1) < 1e-9 and abs(m.balance.bias1 - r.balance.bias1) < 1e-9,
          f"Δ area1 {abs(m.integ.area1 - r.integ.area1):.1e}")
    worst_id, worst_cl = 0.0, 0.0
    for td in np.linspace(r.integ.start_time + 0.01, r.integ.end_time - 0.01, 25):
        mm = with_dropline(r, td)
        b = mm.balance
        worst_id = max(worst_id, abs(b.lost1 - b.gained2) + abs(b.gained1 - b.lost2))
        worst_cl = max(worst_cl, abs(mm.integ.area1 + mm.integ.area2 - r.integ.cluster_area))
    check("Manual dropline: area lost by one peak = area gained by the other (25 positions)", worst_id < 1e-12,
          f"max {worst_id:.1e}")
    check("Manual dropline: I1 + I2 = cluster area at every position", worst_cl < 1e-9, f"max {worst_cl:.1e}")
    sc = dropline_position_scan(r.chrom, r.integ, n=41)
    dmax = max(abs(with_dropline(r, float(tt)).balance.bias1 - bb) for tt, bb in zip(sc.drop_time, sc.bias1))
    check("Bias-vs-position curve equals the manual-dropline bias at its grid points", dmax < 1e-9,
          f"max |Δ| {dmax:.1e} pp")
    z = with_dropline(r, r.zero_bias_time)
    check("Dropline at the zero-bias time: net transfer P1→P2 ≈ 0",
          abs(z.balance.transfer_bias_pp) < 1e-3, f"{z.balance.transfer_bias_pp:+.2e} pp")
    ni = simulate(ChromatogramParameters(p1_area_pct=10.0, target_resolution=0.5))
    mn = with_dropline(ni, ni.zero_bias_time)
    check("Manual dropline works on a non-integrable chromatogram (labelled, finite areas)",
          (not ni.integ.integrable) and mn.integ.status_label == "Manual dropline" and np.isfinite(mn.balance.int_pct1))

    # ---- skims --------------------------------------------------------------------
    log("")
    log("Case: tangent and exponential skims")
    cases = [dict(p1_area_pct=98.0, target_resolution=1.2), dict(p1_area_pct=98.0, target_resolution=1.0),
             dict(p1_area_pct=5.0, target_resolution=1.0), dict(p1_area_pct=5.0, target_resolution=0.8),
             dict(p1_area_pct=95.0, target_resolution=1.0, symmetry2=1.4),
             dict(p1_area_pct=2.0, target_resolution=1.2, symmetry2=0.8)]
    worst_cons, worst_below, worst_touch = 0.0, 0.0, 0.0
    for kw in cases:
        rr = simulate(ChromatogramParameters(**kw))
        sk = skim_results(rr)
        H = rr.integ.raw["smoothed"].max()
        for meth, k in sk.items():
            worst_cons = max(worst_cons, abs(k.area1 + k.area2 - rr.integ.cluster_area))
            zs = np.interp(k.curve_t, rr.chrom.t, rr.integ.raw["smoothed"])
            worst_below = max(worst_below, float(np.max(k.curve_y - zs)) / H)
            worst_touch = max(worst_touch, abs(k.curve_y[-1 if k.side == "trailing" else 0] -
                                               zs[-1 if k.side == "trailing" else 0]) / H)
        log(f"  {kw}: dropline {rr.balance.int_pct1:.4f} %, tangent {sk[METHOD_TANGENT].pct1:.4f} %, "
            f"exponential {sk[METHOD_EXPONENTIAL].pct1:.4f} % (rider = peak {sk[METHOD_TANGENT].rider})")
    check("Skims conserve the cluster area (rider + parent = dropline total)", worst_cons < 1e-9,
          f"max {worst_cons:.1e}")
    check("Skim curves never rise above the smoothed signal", worst_below < 1e-6, f"max excess {worst_below:.1e} H")
    check("Skim curves touch the signal at the tangent point", worst_touch < 1e-6, f"max gap {worst_touch:.1e} H")
    rb = simulate(ChromatogramParameters(p1_area_pct=50.0, target_resolution=3.0))
    skb = skim_results(rb)
    d = max(abs(k.pct1 - rb.balance.int_pct1) for k in skb.values())
    check("Baseline-resolved peaks: skims identical to the dropline", d < 1e-9, f"max |Δ| {d:.1e} pp")

    # ---- system suitability ------------------------------------------------------
    log("")
    log("Case: peak-to-valley ratio and signal-to-noise")
    rv = simulate(ChromatogramParameters(p1_area_pct=20.0, target_resolution=1.0))
    y = rv.chrom.combined_true
    pk, _ = find_peaks(y)
    minor = pk[np.argmin(y[pk])]
    major = pk[np.argmax(y[pk])]
    lo_, hi_ = sorted((minor, major))
    hv = y[lo_ + np.argmin(y[lo_:hi_ + 1])]
    pv_ref = y[minor] / hv
    pv = peak_to_valley(rv.integ)["p_v"]
    check("p/v agrees with an independent find_peaks evaluation of the noise-free signal",
          abs(pv - pv_ref) / pv_ref < 0.01, f"{pv:.4f} vs {pv_ref:.4f}")
    check("p/v is not defined for a shoulder",
          np.isnan(peak_to_valley(simulate(ChromatogramParameters(p1_area_pct=10.0, target_resolution=0.8)).integ)["p_v"]))
    p = ChromatogramParameters(p1_area_pct=5.0, target_resolution=1.5, noise_sd=0.05)
    rs_ = simulate(p)
    sn = signal_to_noise(rs_.chrom)
    blank = np.random.default_rng(p.noise_seed + 7919).normal(0, p.noise_sd, blank_noise(p, p.fwhm1).size)
    sn_ref = 2 * rs_.chrom.peak1.height / np.ptp(blank)
    check("S/N = 2H/h reproduced independently", abs(sn["sn1"] - sn_ref) < 1e-9 * sn_ref, f"S/N₁ = {sn_ref:.2f}")
    check("S/N = 10 level × (S/N)/10 equals the peak % area", abs(sn["loq_pct1"] * sn["sn1"] / 10 - 5.0) < 1e-9)
    check("Noise-free chromatogram: S/N infinite", np.isinf(signal_to_noise(rv.chrom)["sn1"]))

    # ---- method-development scans ----------------------------------------------------
    log("")
    log("Case: resolution scans (minimum Rs, design space) vs the single-chromatogram engine")
    base = ChromatogramParameters()
    rs_vals = np.round(np.arange(0.6, 2.21, 0.1), 2)
    df = scan(base, IntegrationSettings(), rs_vals, [1.0, 5.0], [0.8, 1.2])
    worst, same = 0.0, True
    for _, row in df.iterrows():
        rr = simulate(base.copy(p1_area_pct=row.p1_area_pct, symmetry2=row.symmetry2,
                                target_resolution=row.resolution))
        same &= (rr.integ.status == row.status_code)
        if rr.integ.integrable:
            ref = rr.balance.int_pct1 if row.method == METHOD_DROPLINE else skim_results(rr)[row.method].pct1
            worst = max(worst, abs(ref - row.int_pct1))
    check("Scan classification identical to the explorer", bool(same))
    check("Scan integrated % agrees with the explorer (all methods)", worst < 2e-3, f"max |Δ| {worst:.1e} pp")
    fine = scan(base, IntegrationSettings(), np.round(np.arange(0.3, 3.0001, 0.01), 2), [5.0], [1.0])
    mr = minimum_resolution(fine, 0.1)
    ok_all = True
    for _, row in mr.iterrows():
        rmin = row.min_rs
        above = fine[(fine.method == row.method) & (fine.resolution >= rmin + 0.005)]
        below = fine[(fine.method == row.method) & (fine.resolution <= rmin - 0.015)].sort_values("resolution").tail(1)
        ok = bool(((above.status_code != 0) & (above.abs_bias1 <= 0.1)).all())
        ok &= bool(((below.status_code == 0) | (below.abs_bias1 > 0.1)).all())
        ok_all &= ok
        log(f"  P1 5 %, As₂ 1.0, |bias| ≤ 0.1 pp: minimum Rs {row.method} = {rmin:.3f} ({row.basis})")
    check("Minimum Rs: every higher scanned Rs passes, the Rs just below fails", ok_all)


def animation_checks():
    """Tailing convention (constant FWHM / constant leading half-width) and animation frames."""
    log("")
    log("Case: tailing convention of peak 2 (P1 10 %, fixed t1 = 5.0, t2 = 5.25 min, FWHM 0.10 min)")
    syms = np.round(np.arange(0.7, 2.01, 0.1), 2)
    worst_fw, rs_const = 0.0, []
    worst_lead, worst_rs, worst_area, worst_as = 0.0, 0.0, 0.0, 0.0
    rs_lead = []
    for sym in syms:
        base = ChromatogramParameters(p1_area_pct=10, symmetry2=float(sym), rt_mode=RT_MODE_FIXED, t2=5.25)
        r = simulate(base.copy(tailing_mode=TAILING_CONSTANT_FWHM))
        m2 = measure_peak(r.chrom.t, r.chrom.p2)
        worst_fw = max(worst_fw, abs(m2["fwhm"] - 0.10) / 0.10)
        rs_const.append(r.actual_rs)
        r = simulate(base.copy(tailing_mode=TAILING_CONSTANT_LEADING))
        m2 = measure_peak(r.chrom.t, r.chrom.p2)
        worst_lead = max(worst_lead, abs(m2["fwhm"] - 0.10 * sym) / (0.10 * sym))
        sl_meas = m2["d005"] / np.sqrt(2 * np.log(20.0))
        worst_as = max(worst_as, abs(sl_meas - 0.10 / (2 * SQRT_2LN2)) / (0.10 / (2 * SQRT_2LN2)))
        worst_rs = max(worst_rs, abs(r.actual_rs - r.params.nominal_resolution()))
        worst_area = max(worst_area, abs(np.trapezoid(r.chrom.p2, r.chrom.t) - 90.0) / 90.0)
        rs_lead.append(r.actual_rs)
        if sym in (0.7, 1.0, 1.4, 2.0):
            log(f"  As2 {sym:.1f}: constant FWHM -> Rs {rs_const[-1]:.4f}; constant leading -> FWHM2 "
                f"{m2['fwhm']:.4f} min, Rs {rs_lead[-1]:.4f}, {r.integ.status_label}, bias {r.balance.bias1:+.4f} pp")
    check("Constant FWHM: measured FWHM2 equals the entered FWHM for As 0.7-2.0", worst_fw < 1e-4,
          f"max rel. dev. {worst_fw:.1e}")
    check("Constant FWHM: half-height Rs does not change with As", np.ptp(rs_const) < 1e-4,
          f"range {np.ptp(rs_const):.1e}")
    check("Constant leading: measured FWHM2 = entered FWHM x As", worst_lead < 1e-4, f"max rel. dev. {worst_lead:.1e}")
    check("Constant leading: leading sigma unchanged (from the 5 % front half-width)", worst_as < 1e-3,
          f"max rel. dev. {worst_as:.1e}")
    check("Constant leading: actual Rs = nominal Rs from the actual widths", worst_rs < 1e-4, f"max {worst_rs:.1e}")
    check("Constant leading: Rs decreases strictly as tailing increases (fixed t2)",
          bool(np.all(np.diff(rs_lead) < 0)), f"Rs {rs_lead[0]:.3f} -> {rs_lead[-1]:.3f}")
    check("Constant leading: peak 2 area unchanged (90.000 mAU·min)", worst_area < 1e-6, f"max rel. dev. {worst_area:.1e}")
    dev = max(abs(simulate(ChromatogramParameters(p1_area_pct=5, symmetry2=float(a), target_resolution=1.2,
                                                  tailing_mode=TAILING_CONSTANT_LEADING)).actual_rs - 1.2)
              for a in (0.8, 1.3, 1.9))
    check("Constant leading in target-Rs mode: actual Rs equals the target for any As", dev < 1e-4, f"max {dev:.1e}")
    a = simulate(ChromatogramParameters(p1_area_pct=5, symmetry2=1.3, target_resolution=1.0))
    b = simulate(ChromatogramParameters.from_dict({k: v for k, v in a.params.to_dict().items() if k != "tailing_mode"}))
    check("Default convention is constant FWHM (v1.1 results unchanged)",
          a.params.tailing_mode == TAILING_CONSTANT_FWHM and a.balance.int_pct1 == b.balance.int_pct1)

    log("")
    log("Case: animation frames")
    base = ChromatogramParameters(p1_area_pct=10, target_resolution=1.5)
    st = IntegrationSettings()
    fr = animation_frames(base, st, "width_scale", np.linspace(0.6, 2.0, 15), rt_mode=RT_MODE_FIXED)
    same_axis = all(np.array_equal(r.chrom.t, fr.results[0].chrom.t) for r in fr.results)
    check("Animation: every frame on the same time axis", same_axis)
    prod = np.array([r.actual_rs * v for r, v in zip(fr.results, fr.values)])
    check("Broadening at fixed retention times: Rs x width scale is constant", np.ptp(prod) < 1e-4,
          f"Rs·s = {prod.mean():.4f} ± {np.ptp(prod):.1e}")
    worst = 0.0
    for v, r in zip(fr.values, fr.results):
        p = animation_parameters(base, "width_scale", v, RT_MODE_FIXED).copy(
            auto_range=False, t_start=r.params.t_start, t_end=r.params.t_end, dt=r.params.dt)
        d = simulate(p, st)
        if d.integ.integrable != r.integ.integrable:
            worst = np.inf
        elif d.integ.integrable:
            worst = max(worst, abs(d.balance.int_pct1 - r.balance.int_pct1))
    check("Animation frame = direct simulation of the same parameters", worst < 1e-12, f"max |Δ| {worst:.1e} pp")
    fr2 = animation_frames(base, st, "target_resolution", np.linspace(0.8, 2.0, 7))
    dev = float(np.max(np.abs(fr2.table.actual_rs - fr2.values)))
    check("Resolution animation: actual Rs follows the animated target", dev < 1e-4, f"max {dev:.1e}")
    fr3 = animation_frames(base, st, "symmetry2", np.linspace(0.8, 2.0, 7), rt_mode=RT_MODE_FIXED,
                           tailing_mode=TAILING_CONSTANT_LEADING)
    check("Tailing animation (constant leading, fixed tR): Rs falls frame by frame",
          bool(np.all(np.diff(fr3.table.actual_rs) < 0)),
          f"Rs {fr3.table.actual_rs.iloc[0]:.3f} -> {fr3.table.actual_rs.iloc[-1]:.3f}")
    fr4 = animation_frames(base, st, "symmetry2", np.linspace(0.8, 2.0, 7), rt_mode=RT_MODE_TARGET,
                           tailing_mode=TAILING_CONSTANT_LEADING)
    check("Tailing animation (fixed Rs): t2 moves, Rs stays at the base value",
          float(np.ptp(fr4.table.actual_rs)) < 1e-4 and float(np.ptp(fr4.table.t2)) > 0.01)
    try:
        import io as _io
        from PIL import Image
        import visualization as viz
        g = viz.animation_gif(fr2, frame_ms=100)
        im = Image.open(_io.BytesIO(g))
        n_fwd = im.n_frames
        im2 = Image.open(_io.BytesIO(viz.animation_gif(fr2, frame_ms=100, bounce=True)))
        check("GIF export: one image per frame (forward), 2n-2 with back-and-forth, 900 x 560 px",
              n_fwd == 7 and im2.n_frames == 12 and im.size == (900, 560),
              f"{n_fwd} / {im2.n_frames} frames, {im.size[0]}x{im.size[1]}, {len(g) / 1e3:.0f} kB")
        if viz.ffmpeg_available():
            mp4 = viz.animation_mp4(fr2, frame_ms=100)
            check("MP4 export (ffmpeg available): valid MP4 container", mp4[4:8] == b"ftyp", f"{len(mp4) / 1e3:.0f} kB")
        f = viz.animation_figure(fr2)
        check("Interactive animation: one Plotly frame per value", len(f.frames) == 7)
    except ImportError as exc:  # pragma: no cover
        log(f"  (export checks skipped: {exc})")


def sign_convention_checks():
    """Bias = integrated % - theoretical %: a peak that is missing area has a negative bias."""
    log("")
    log("Case: bias sign convention (integrated − theoretical)")
    r = simulate(ChromatogramParameters(p1_area_pct=10.0, target_resolution=1.0))
    lo = with_dropline(r, r.integ.drop_time - 0.03)      # dropline moved into peak 1: P1 loses area
    hi = with_dropline(r, r.integ.drop_time + 0.03)      # moved into peak 2: P1 gains area
    check("Dropline moved into peak 1: P1 integrated < theoretical and P1 bias < 0, P2 bias > 0",
          lo.balance.int_pct1 < 10.0 and lo.balance.bias1 < 0 < lo.balance.bias2,
          f"P1 {lo.balance.int_pct1:.4f} % → bias {lo.balance.bias1:+.4f} pp")
    check("Dropline moved into peak 2: P1 bias > 0 (overestimated)", hi.balance.bias1 > 0,
          f"bias {hi.balance.bias1:+.4f} pp")
    # exact example: a P1 reported 1 percentage point low has a bias of -1 pp
    from scipy.optimize import brentq
    td9 = brentq(lambda x: with_dropline(r, x).balance.int_pct1 - 9.0, r.integ.start_time + 0.05,
                 r.integ.drop_time, xtol=1e-12)
    m9 = with_dropline(r, td9).balance
    check("A peak 1 reported at 9 % instead of 10 % has a bias of −1 pp",
          abs(m9.int_pct1 - 9.0) < 1e-6 and abs(m9.bias1 + 1.0) < 1e-6,
          f"P1 {m9.int_pct1:.6f} % → bias {m9.bias1:+.6f} pp")
    cfg = MonteCarloConfig(n_simulations=2000, batch_size=2000)
    t = cfg.grid()
    area, rs, sym = cfg.draw_parameters()
    df, _ = _batch(cfg, t, np.arange(2000), area, rs, sym, IntegrationSettings())
    ok = df.status_code != 0
    check("Monte Carlo engine uses the same convention (bias1 = int % − theo %)",
          bool(np.allclose(df.bias1[ok], df.int_pct1[ok] - df.p1_area_pct[ok], atol=1e-9)))


def teaching_checks():
    """v1.4 teaching features: peak 1 asymmetry, peak swap, sensitivity curve, two-variable map, share link,
    plain-language explanation, animation y-axis modes."""
    from chromatogram_engine import TAILING_CONSTANT_LEADING
    from simulation_engine import (swap_peaks, sensitivity_table, grid_scan, state_token, token_to_record,
                                   scenario_record, animation_frames)
    from analysis_engine import explain_result
    import visualization as viz
    log("")
    log("Case: teaching features (v1.4)")
    st_ = IntegrationSettings()
    # --- peak 1 asymmetry
    worst_a, worst_fw, worst_lead = 0.0, 0.0, 0.0
    for a1 in (0.7, 1.0, 1.3, 1.8, 2.5):
        p = ChromatogramParameters(p1_area_pct=60.0, symmetry1=a1, target_resolution=2.5)
        r = simulate(p, st_)
        worst_a = max(worst_a, abs(np.trapezoid(r.chrom.p1, r.chrom.t) - 60.0) / 60.0)
        worst_fw = max(worst_fw, abs(r.meas["peak1"]["fwhm"] - p.fwhm1) / p.fwhm1)
        q = p.copy(tailing_mode=TAILING_CONSTANT_LEADING)
        rq = simulate(q, st_)
        worst_lead = max(worst_lead, abs(rq.meas["peak1"]["fwhm"] - p.fwhm1 * a1) / (p.fwhm1 * a1)
                         + abs(rq.actual_rs - 2.5))
    check("Peak 1 asymmetry (As₁ 0.7–2.5): area exact, FWHM₁ kept (constant FWHM)", worst_a < 1e-6 and worst_fw < 1e-4,
          f"area {worst_a:.1e}, FWHM {worst_fw:.1e}")
    check("Peak 1 asymmetry, constant leading: FWHM₁ = FWHM × As₁ and target Rs reached", worst_lead < 1e-3,
          f"max {worst_lead:.1e}")
    r_t = simulate(ChromatogramParameters(p1_area_pct=10.0, symmetry1=1.6, target_resolution=1.2), st_)
    r_0 = simulate(ChromatogramParameters(p1_area_pct=10.0, symmetry1=1.0, target_resolution=1.2), st_)
    check("A tailing peak 1 (As₁ 1.6) loses more area to peak 2 than a Gaussian one at the same Rs",
          r_t.balance.lost1 > r_0.balance.lost1, f"lost {r_t.balance.pct_of_total(r_t.balance.lost1):.3f} % vs "
          f"{r_0.balance.pct_of_total(r_0.balance.lost1):.3f} %")
    generic_checks(r_t, "As₁ 1.6, P1 10 %, Rs 1.2")
    # --- swap
    p = ChromatogramParameters(p1_area_pct=4.0, fwhm1=0.08, fwhm2=0.15, symmetry1=1.0, symmetry2=1.7,
                               target_resolution=1.3)
    q = swap_peaks(p)
    check("Swap peaks twice returns the original parameters", swap_peaks(q) == p)
    rp, rq = simulate(p, st_), simulate(q.copy(target_resolution=p.nominal_resolution()), st_)
    shape_ok = (abs(rq.meas["peak1"]["fwhm"] - rp.meas["peak2"]["fwhm"]) < 1e-4
                and abs(rq.meas["peak2"]["fwhm"] - rp.meas["peak1"]["fwhm"]) < 1e-4
                and abs(rq.balance.theo_pct1 - rp.balance.theo_pct2) < 1e-9
                and abs(rq.meas["peak1"]["symmetry"] - rp.meas["peak2"]["symmetry"]) < 1e-3)
    check("Swap: the first peak takes the second peak's area, width and symmetry (and vice versa)", shape_ok)
    check("Swap at fixed Rs keeps the resolution", abs(rq.actual_rs - rp.actual_rs) < 1e-4,
          f"Rs {rp.actual_rs:.4f} → {rq.actual_rs:.4f}")
    # --- sensitivity curve
    base = ChromatogramParameters(p1_area_pct=5.0, target_resolution=1.0, symmetry2=1.2)
    df = sensitivity_table(base, st_, "target_resolution", [0.9, 1.1, 1.4])
    worst = max(abs(row.bias1 - simulate(base.copy(target_resolution=row.value), st_).balance.bias1)
                for row in df.itertuples())
    check("Sensitivity curve: each point equals a direct simulation", worst < 1e-12, f"max |Δ| {worst:.1e} pp")
    rs_curve = sensitivity_table(base, st_, "target_resolution", np.linspace(1.2, 2.4, 7))["bias1"].abs().to_numpy()
    check("Sensitivity curve: |P1 bias| decreases as Rs increases (valley region, P1 5 %)",
          bool(np.all(np.diff(rs_curve) < 0)), " → ".join(f"{v:.3g}" for v in rs_curve))
    dft = sensitivity_table(base, st_, "symmetry2", [1.0, 1.5], method=METHOD_TANGENT)
    from simulation_engine import skim_results
    ref = skim_results(simulate(base.copy(symmetry2=1.5), st_))[METHOD_TANGENT].pct1 - 5.0
    check("Sensitivity curve with a skim equals the explorer's skim", abs(dft.bias1.iloc[-1] - ref) < 1e-12)
    # --- two-variable map
    g = grid_scan(base, st_, "resolution", [0.9, 1.2, 1.6], "symmetry1", [0.8, 1.0, 1.4])
    worst = 0.0
    for row in g.itertuples():
        rr = simulate(base.copy(target_resolution=row.x, symmetry1=row.y), st_)
        ref = rr.balance.int_pct1 if rr.integ.integrable else np.nan
        if np.isfinite(ref) != np.isfinite(row.int_pct1):
            worst = np.inf
        elif np.isfinite(ref):
            worst = max(worst, abs(ref - row.int_pct1))
    check("Two-variable map (Rs × As₁): every cell equals a direct simulation (incl. integrability)",
          worst < 2e-3, f"max |Δ| {worst:.1e} pp (map uses a common time axis)")
    g2 = grid_scan(base, st_, "p1_area_pct", [2.0, 10.0], "width_ratio", [0.7, 1.5], method=METHOD_EXPONENTIAL)
    rr = simulate(base.copy(p1_area_pct=10.0, fwhm2=base.fwhm1 * 1.5), st_)
    ref = skim_results(rr)[METHOD_EXPONENTIAL].pct1
    val = g2[(g2.x == 10.0) & (g2.y == 1.5)].int_pct1.iloc[0]
    check("Two-variable map (P1 % × width ratio, exponential skim) equals the explorer", abs(val - ref) < 2e-3,
          f"|Δ| {abs(val - ref):.1e} pp")
    # --- share link
    rec = scenario_record(ChromatogramParameters(p1_area_pct=3.3, symmetry1=1.25, symmetry2=0.85, fwhm2=0.13,
                                                 target_resolution=1.07, noise_sd=0.5),
                          IntegrationSettings(valley_min_depth_rel=0.002), "manual", 5.04321)
    back = token_to_record(state_token(rec))
    check("Share link: parameters, thresholds, split and manual dropline survive the round trip",
          back["params"] == rec["params"] and back["settings"] == rec["settings"] and back["split"] == "manual"
          and abs(back["manual_time"] - 5.04321) < 1e-9, f"token length {len(state_token(rec))}")
    try:
        token_to_record("not-a-token")
        bad = False
    except ValueError:
        bad = True
    check("Share link: an invalid link is rejected with a readable error", bad)
    # --- explanation
    ok = True
    for kw in (dict(p1_area_pct=5.0, target_resolution=1.0), dict(p1_area_pct=10.0, target_resolution=0.8),
               dict(p1_area_pct=90.0, symmetry1=1.5, target_resolution=1.2)):
        rr = simulate(ChromatogramParameters(**kw), st_)
        txt = " ".join(explain_result(rr))
        word = "underestimated" if rr.balance.bias1 < 0 else "overestimated"
        ok &= (f"peak 1 is {word}" in txt) and (f"{rr.balance.bias1:+.2f}" in txt or f"{rr.balance.bias1:+.3f}" in txt)
        ok &= (rr.integ.status_label.lower() in txt.lower())
    rn = simulate(ChromatogramParameters(p1_area_pct=2.0, target_resolution=0.5), st_)
    ok &= "no split" in " ".join(explain_result(rn))
    check("Plain-language explanation states the integration type, the bias value and its sign correctly", ok)
    # --- animation y modes
    fr = animation_frames(ChromatogramParameters(p1_area_pct=10.0), st_, "width_scale", np.linspace(1, 2.5, 6),
                          rt_mode=RT_MODE_FIXED)
    tops_fit = viz.anim_y_tops(fr, viz.ANIM_Y_FIT)
    heights = np.array([r.chrom.signal.max() for r in fr.results])
    fig = viz.animation_figure(fr, y_mode=viz.ANIM_Y_FIT)
    rng_ok = all(abs(f.layout.yaxis.range[1] - t) < 1e-6 for f, t in zip(fig.frames, tops_fit))
    check("Animation 'fit each frame': y range follows the tallest point of every frame",
          rng_ok and bool(np.all(np.diff(tops_fit) < 0)) and np.allclose(tops_fit, 1.08 * heights, rtol=1e-6))
    tops_fix = viz.anim_y_tops(fr, viz.ANIM_Y_FIXED)
    check("Animation 'fixed': one y range for all frames", np.ptp(tops_fix) == 0)


def scenario_checks():
    """User scenarios: record, re-simulation, file round trip, differences."""
    import json as _json
    log("")
    log("Case: user scenarios (My scenarios)")
    st = IntegrationSettings()
    p = ChromatogramParameters(p1_area_pct=5.0, target_resolution=1.0, symmetry2=1.2)
    r = simulate(p, st)
    recs = [scenario_record(p, st), scenario_record(p, st, SPLIT_MANUAL, r.integ.drop_time + 0.02, "manual"),
            scenario_record(p.copy(tailing_mode=TAILING_CONSTANT_LEADING, noise_sd=0.5), st, METHOD_TANGENT),
            scenario_record(p, IntegrationSettings(valley_min_depth_rel=0.01), METHOD_EXPONENTIAL, name="exp")]
    back = scenarios_from_json(scenarios_to_json(recs))
    check("Scenario file: save and load give identical scenarios (4 split methods / settings)", back == recs)
    a, _ = simulate_scenario(recs[0])
    m, _ = simulate_scenario(recs[1])
    ref = with_dropline(r, r.integ.drop_time + 0.02)
    check("Automatic scenario reproduces the explorer result", a.balance.int_pct1 == r.balance.int_pct1)
    check("Manual-dropline scenario reproduces the manual what-if result",
          m.integ.drop_time == ref.integ.drop_time and m.balance.int_pct1 == ref.balance.int_pct1,
          f"dropline {m.integ.drop_time:.4f} min, P1 {m.balance.int_pct1:.4f} %")
    t_r, t_sk = simulate_scenario(recs[2])
    direct = simulate(ChromatogramParameters.from_dict(recs[2]["params"]), st)
    sk_ref = skim_results(direct)[METHOD_TANGENT]
    check("Skim scenario reproduces the skim split (tailing convention and noise stored)",
          t_sk is not None and abs(t_sk.pct1 - sk_ref.pct1) < 1e-12 and t_r.params.noise_sd == 0.5
          and t_r.params.tailing_mode == TAILING_CONSTANT_LEADING)
    far = dict(recs[1], manual_time=1e6)
    mf, _ = simulate_scenario(far)
    check("Manual time outside the integration limits is clipped to them",
          abs(mf.integ.drop_time - r.integ.end_time) <= r.chrom.dt)
    bad = [("not JSON", "{"), ("other JSON", _json.dumps({"a": 1})),
           ("invalid parameters", _json.dumps({"format": SCENARIO_FILE_FORMAT, "version": 1,
                                               "scenarios": [{"params": {"p1_area_pct": 120}}]})),
           ("newer file version", _json.dumps({"format": SCENARIO_FILE_FORMAT, "version": 99, "scenarios": []})),
           ("manual without time", _json.dumps({"format": SCENARIO_FILE_FORMAT, "version": 1,
                                                "scenarios": [{"params": {}, "split": "manual"}]}))]
    rejected = 0
    for _, txt in bad:
        try:
            scenarios_from_json(txt)
        except ValueError:
            rejected += 1
    check("Scenario file: malformed or invalid files are rejected with a message", rejected == len(bad),
          f"{rejected}/{len(bad)} rejected")
    d = scenario_differences([recs[0], recs[1]])
    check("Differences table: only the split method differs between an automatic and a manual copy",
          list(d.index) == ["Split method"])
    d = scenario_differences([recs[0], recs[2], recs[3]])
    need = {"Tailing convention", "Noise SD", "Split method", "Integration thresholds", "t₂ obtained (min)"}
    check("Differences table lists tailing convention, noise, split, thresholds and derived t₂",
          need <= set(d.index) and "P1 area (%)" not in d.index, ", ".join(d.index))


def reporting_checks():
    """v1.5: relative bias, headline, result chain, specification decision, tornado, data entry."""
    from analysis_engine import (rel_bias, headline, result_chain, peak_values, SpecLimit, spec_decision,
                                 spec_decision_codes, round_half_up, SPEC_NMT, SPEC_NLT)
    from simulation_engine import (tornado_table, true_pct_for_reported, parameters_from_observation,
                                   fwhm_from_observation, symmetry_from_observation, WIDTH_TANGENT,
                                   WIDTH_PLATES, WIDTH_FWHM, SHAPE_BA, SHAPE_AS)
    import visualization as viz
    log("")
    log("Reportable result, specification limit and data entry (v1.5)")
    check("Relative bias: -1 pp on a 10 % peak is -10 % of the peak", abs(rel_bias(-1.0, 10.0) + 10.0) < 1e-12)
    S = IntegrationSettings()
    base = ChromatogramParameters(p1_area_pct=5.0, target_resolution=1.0)
    r = simulate(base, S)
    b = r.balance
    check("Relative bias = 100 x bias / true % for both peaks",
          abs(b.rel_bias1 - 100 * b.bias1 / 5.0) < 1e-12 and abs(b.rel_bias2 - 100 * b.bias2 / 95.0) < 1e-12)
    v = peak_values(r, None, 1, 1.0)
    check("Reported - true = bias (pp), peak 1", abs(v["reported"] - v["true"] - v["bias_pp"]) < 1e-12)
    v2 = peak_values(r, None, 1, 0.4)
    check("Report scale changes % values and pp but not the relative bias",
          abs(v2["reported"] - 0.4 * v["reported"]) < 1e-12 and abs(v2["bias_pp"] - 0.4 * v["bias_pp"]) < 1e-12
          and abs(v2["rel_bias"] - v["rel_bias"]) < 1e-9)
    h = headline(r, None, 1, 1.0)
    check("Headline states 'low' and the relative size for an underestimated peak",
          "low" in h and f"{abs(v['rel_bias']):.1f}" in h, h[:70])
    ch = result_chain(r, None, 1, 1.0)
    check("Result chain has five stages", len(ch) == 5)
    figs_ok = True
    for k in range(6):
        try:
            viz.chromatogram_figure(r, viz.DisplayOptions(step=k))
        except Exception:
            figs_ok = False
    check("Step-by-step chromatogram builds for steps 0-5", figs_ok)

    # rounding and specification decision
    check("Round half up: 0.145 -> 0.15, 0.144 -> 0.14, 2.5 -> 3 (0 dec.)",
          round_half_up(0.145, 2) == 0.15 and round_half_up(0.144, 2) == 0.14 and round_half_up(2.5, 0) == 3)
    nmt = SpecLimit(enabled=True, peak=1, kind=SPEC_NMT, value=4.5, decimals=2)
    d = spec_decision(5.0, 4.306, nmt)
    check("NMT: true 5.00 > 4.5 but reported 4.31 <= 4.5 is a false pass", d["code"] == "false_pass", d["code"])
    check("NMT: true and reported both below the limit is a correct pass",
          spec_decision(4.0, 3.9, nmt)["code"] == "correct_pass")
    check("NMT: reported above, true below is a false fail", spec_decision(4.4, 4.6, nmt)["code"] == "false_fail")
    check("NMT: on the limit after rounding complies (4.504 -> 4.50)",
          spec_decision(4.0, 4.504, nmt)["reported_complies"])
    nlt = SpecLimit(enabled=True, peak=1, kind=SPEC_NLT, value=98.0, decimals=1)
    check("NLT: true 98.2 complies, reported 97.9 does not -> false fail",
          spec_decision(98.2, 97.9, nlt)["code"] == "false_fail")
    sc = SpecLimit(enabled=True, peak=1, kind=SPEC_NMT, value=0.5, decimals=2, pair_share=10.0)
    ds = spec_decision(5.0, 4.306, sc)
    check("Pair share 10 %: limit applies to 10 % of the pair value (0.50 true, 0.43 reported)",
          ds["true_rounded"] == 0.5 and ds["reported_rounded"] == 0.43 and ds["code"] == "correct_pass",
          f"{ds['true_rounded']} / {ds['reported_rounded']}")
    codes = spec_decision_codes(np.array([5.0, 4.4, 4.0, 4.0]), np.array([4.3, 4.6, 3.9, np.nan]), nmt)
    check("Vectorised decision codes equal the scalar ones",
          [str(c) for c in codes] == ["false_pass", "false_fail", "correct_pass", "no_result"], str(list(codes)))

    # tornado: every bar is a direct simulation
    tt = tornado_table(base, S)
    row = tt[tt.input.str.startswith("Resolution")].iloc[0]
    r_lo = simulate(base.copy(target_resolution=1.0 - 0.1), S)
    r_hi = simulate(base.copy(target_resolution=1.0 + 0.1), S)
    check("Tornado Rs bars equal direct simulations at Rs 0.9 and 1.1",
          abs(row.reported_low - r_lo.balance.int_pct1) < 1e-9 and abs(row.reported_high - r_hi.balance.int_pct1) < 1e-9)
    row = tt[tt.input.str.startswith("Peak 2 symmetry")].iloc[0]
    r_s = simulate(base.copy(symmetry2=1.1), S)
    check("Tornado As2 bar equals a direct simulation", abs(row.reported_high - r_s.balance.int_pct1) < 1e-9)
    check("Tornado rows sorted by swing (largest first)", bool((np.diff(tt.swing.to_numpy()) <= 1e-12).all()))

    # data entry
    t_r = 10.0
    fw = 0.1
    check("Width conversions: tangent W -> FWHM = 0.5887 W; plates N -> FWHM = tR sqrt(5.54/N)",
          abs(fwhm_from_observation(WIDTH_TANGENT, fw / 0.58871, t_r) - fw) < 1e-4
          and abs(fwhm_from_observation(WIDTH_PLATES, 5.54 * (t_r / fw) ** 2, t_r) - fw) < 1e-9
          and fwhm_from_observation(WIDTH_FWHM, fw, t_r) == fw)
    check("Shape conversion: b/a 1.6 -> As 1.3; As passes through",
          abs(symmetry_from_observation(SHAPE_BA, 1.6) - 1.3) < 1e-12 and symmetry_from_observation(SHAPE_AS, 1.2) == 1.2)
    obs = dict(t1=5.0, t2=5.3, width_kind=WIDTH_FWHM, w1=base.fwhm1, w2=base.fwhm2,
               shape_kind=SHAPE_BA, s1=1.0, s2=1.6)
    p_obs, warns = parameters_from_observation(obs, base)
    check("Data entry: fixed retention times, entered FWHM and As kept",
          p_obs.rt_mode == RT_MODE_FIXED and p_obs.t1 == 5.0 and p_obs.t2 == 5.3
          and abs(p_obs.fwhm2 - base.fwhm2) < 1e-12 and abs(p_obs.symmetry2 - 1.3) < 1e-12)
    inv = true_pct_for_reported(base, S, r.balance.int_pct1)
    check("Inversion: the true % that reproduces the reported value is recovered (5 %)",
          inv["ok"] and abs(inv["true_pct1"] - 5.0) < 1e-5, f"{inv['true_pct1']:.7f}")
    rr = simulate(base.copy(p1_area_pct=inv["true_pct1"]), S)
    check("Inversion round trip: simulating the recovered true % reports the observed value",
          abs(rr.balance.int_pct1 - r.balance.int_pct1) < 1e-5)


def main():
    log("=" * 78)
    log("SCIENTIFIC VALIDATION REPORT - Chromatogram Simulator and Integration Explorer")
    log(f"Created (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    log("Software: " + ", ".join(f"{k} {v}" for k, v in software_versions().items()))
    log("=" * 78)

    # 1 clearly separated
    r = case("1. Two clearly separated Gaussian peaks", p1_area_pct=50, target_resolution=3.0)
    check("1: valley integration, negligible bias", r.integ.status == STATUS_VALLEY and abs(r.balance.bias1) < 1e-4,
          f"bias {r.balance.bias1:+.2e} pp")
    # 2 distinct valley
    r = case("2. Two peaks with a distinct valley", p1_area_pct=30, target_resolution=1.0)
    check("2: valley integration with a dip > 10 %", r.integ.status == STATUS_VALLEY and r.integ.valley_depth_rel > 0.1,
          f"dip {100 * r.integ.valley_depth_rel:.1f} %")
    # 3 shoulder
    r = case("3. Overlapping peaks with a shoulder and no valley", p1_area_pct=10, target_resolution=0.8)
    check("3: shoulder integration", r.integ.status == STATUS_SHOULDER)
    # 4 not distinguishable
    for lab, kw in [("4a. Equal peaks, Rs 0.4", dict(p1_area_pct=50, target_resolution=0.4)),
                    ("4b. 2 % peak, Rs 0.5", dict(p1_area_pct=2, target_resolution=0.5)),
                    ("4c. Single peak (P1 = 0 %)", dict(p1_area_pct=0, target_resolution=1.5))]:
        r = case(lab, **kw)
        check(f"{lab}: classified non-integrable, no result forced",
              r.integ.status == STATUS_NON_INTEGRABLE and not np.isfinite(r.balance.int_pct1))
    # 5 strongly unequal
    for a, rs in [(1.0, 1.5), (0.5, 2.0), (99.0, 1.5)]:
        r = case(f"5. Strongly unequal areas P1 {a:g} %, Rs {rs}", p1_area_pct=a, target_resolution=rs)
        check(f"5 ({a:g} %): integrated", r.integ.integrable)
    # 6 different widths
    r = case("6a. Different widths (P2 = 3 × P1), Rs 1.5", p1_area_pct=20, fwhm1=0.08, fwhm2=0.24, target_resolution=1.5)
    r = case("6b. Different widths (P1 = 2.5 × P2), Rs 1.2", p1_area_pct=20, fwhm1=0.25, fwhm2=0.10, target_resolution=1.2)
    # 7 symmetries
    log("")
    log("Case: 7. Peak 2 symmetry 0.7 - 1.4 (P1 10 %, Rs 1.2)")
    for sym in np.round(np.arange(0.7, 1.41, 0.1), 1):
        p = ChromatogramParameters(p1_area_pct=10, symmetry2=float(sym), target_resolution=1.2)
        r = simulate(p)
        m2 = measure_peak(r.chrom.t, r.chrom.p2)
        log(f"  As2 {sym:.1f}: measured As {m2['symmetry']:.5f}, b/a {m2['asym_b_a_10']:.5f}; "
            f"{r.integ.status_label}; bias {r.balance.bias1:+.4f} pp")
        check(f"7: As2 {sym:.1f} measured on profile (5 % height)", abs(m2["symmetry"] - sym) < 1e-3)
        generic_checks(r, f"7 As2 {sym:.1f}")
    # 8 resolution
    log("")
    log("Case: 8. Resolution 0.6 - 3.0 (P1 10 %, As2 1.0)")
    prev = None
    mono = True
    for rs in [0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]:
        r = simulate(ChromatogramParameters(p1_area_pct=10, target_resolution=rs))
        log(f"  Rs {rs:.1f}: actual {r.actual_rs:.4f}; {r.integ.status_label}; bias {r.balance.bias1:+.5f} pp")
        generic_checks(r, f"8 Rs {rs}")
        if r.integ.status == STATUS_VALLEY:
            if prev is not None and abs(r.balance.bias1) > prev + 1e-9:
                mono = False
            prev = abs(r.balance.bias1)
    check("8: |bias| decreases monotonically with Rs among valley integrations", mono)
    # fixed retention mode
    r = case("8b. Fixed retention times (t1 5.0, t2 5.12)", p1_area_pct=25, rt_mode=RT_MODE_FIXED, t2=5.12)

    # baseline offset and noise
    log("")
    log("Case: baseline offset and noise robustness")
    r0 = simulate(ChromatogramParameters(p1_area_pct=10, target_resolution=1.0))
    r50 = simulate(ChromatogramParameters(p1_area_pct=10, target_resolution=1.0, baseline_offset=50.0))
    check("Baseline offset 50 mAU gives identical integration",
          abs(r0.balance.int_pct1 - r50.balance.int_pct1) < 1e-8 and abs(r0.integ.drop_time - r50.integ.drop_time) < 1e-9,
          f"{r0.balance.int_pct1:.8f} vs {r50.balance.int_pct1:.8f}")
    pcts = []
    for seed in range(50):
        rn = simulate(ChromatogramParameters(p1_area_pct=10, target_resolution=1.0, noise_sd=0.5, noise_seed=seed))
        if rn.integ.integrable:
            pcts.append(rn.balance.int_pct1)
            generic_checks(rn, f"noise seed {seed}") if seed < 3 else None
    log(f"  noise SD 0.5 mAU (S/N of P1 ≈ {r0.chrom.peak1.height / 0.5:.0f}): {len(pcts)}/50 integrated, "
        f"integrated P1 {np.mean(pcts):.4f} ± {np.std(pcts):.4f} % (noise-free {r0.balance.int_pct1:.4f} %)")
    check("Noise: all 50 replicates integrated, mean within 0.1 pp of noise-free",
          len(pcts) == 50 and abs(np.mean(pcts) - r0.balance.int_pct1) < 0.1)

    # batch (Monte Carlo) engine == single engine
    log("")
    log("Case: Monte Carlo batch engine vs interactive single-chromatogram engine")
    cfg = MonteCarloConfig(n_simulations=300, seed=7, batch_size=300)
    area, rs, sym = cfg.draw_parameters()
    t = cfg.grid()
    df, ident = _batch(cfg, t, np.arange(300), area, rs, sym, IntegrationSettings())
    maxdiff = 0.0
    same_status = True
    for i in range(300):
        rr = simulate(cfg.explorer_parameters(area[i], rs[i], sym[i]))
        same_status &= rr.integ.status == int(df.status_code.iloc[i])
        if rr.integ.integrable:
            maxdiff = max(maxdiff, abs(rr.balance.int_pct1 - df.int_pct1.iloc[i]))
    check("Batch and single engines give identical classification", bool(same_status))
    check("Batch and single engines give identical integrated %", maxdiff < 1e-9, f"max |diff| {maxdiff:.1e} pp")
    check("Batch gain/loss identity holds", ident < 1e-9, f"max residual {ident:.1e}")

    extended_checks()
    animation_checks()
    scenario_checks()
    sign_convention_checks()
    teaching_checks()
    reporting_checks()

    log("")
    log("=" * 78)
    log(f"RESULT: {'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} CHECK(S) FAILED'}")
    for f in FAILURES:
        log(f"  failed: {f}")
    log("Note: validation verifies numerical/mathematical consistency of the model and algorithm. It does not")
    log("constitute experimental validation of chromatographic behaviour.")
    with open("validation_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
