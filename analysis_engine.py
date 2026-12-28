"""
analysis_engine.py
==================

Area accounting, gain/loss decomposition and bias.

Definitions (peak 1 elutes first; ``td`` = dropline, ``ts``/``te`` =
integration start/end chosen by the integrator; ``p1``, ``p2`` = noise-free
theoretical profiles; ``z`` = baseline-corrected recorded signal)::

    T1, T2          analytical (theoretical) areas of the two peaks
    I1 = int_ts^td z dt          integrated area of peak 1
    I2 = int_td^te z dt          integrated area of peak 2

    retained_1 = int_ts^td p1    peak-1 signal correctly kept by peak 1
    lost_1     = int_td^te p1    peak-1 signal assigned to peak 2  (P1 -> P2)
    gained_1   = int_ts^td p2    peak-2 signal assigned to peak 1  (P2 -> P1)
    retained_2 = int_td^te p2
    lost_2     = gained_1 ;  gained_2 = lost_1     (single dropline identity)
    outside_k  = T_k - int_ts^te p_k               (tails outside the limits
                                                    + discretisation error)
    residual_k = I_k - (retained_k + gained_k)     (baseline-estimation and
                                                    noise contribution)

so that exactly ``I1 = T1 - lost_1 + gained_1 - outside_1 + residual_1``.

Percentage areas are normalised to the integrated total ``I1 + I2``;
theoretical percentages are the input percentages ``100 T_k/(T1+T2)``::

    bias_1 = integrated % P1 - theoretical % P1   (< 0: P1 underestimated, > 0: overestimated)
    bias_2 = integrated % P2 - theoretical % P2   (= -bias_1)

The *transfer* contribution to the bias (in percentage points) is the net
area transferred from P1 to P2 expressed as % of the total theoretical area,
``100 (gained_1 - lost_1)/(T1 + T2)``; the remainder of the bias is due to
truncation, baseline/noise and re-normalisation.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from chromatogram_engine import (Chromatogram, measure_peak, actual_resolution,
                                 ChromatogramParameters)
from integration_engine import (IntegrationResult, cumulative_trapezoid, integral_at,
                                STATUS_NON_INTEGRABLE, STATUS_LABELS)


def batch_area_balance(t, P1, P2, Z, res, T1, T2) -> dict:
    """Vectorised area decomposition for a batch.

    P1, P2: (B, N) theoretical profiles (no baseline); Z: (B, N) corrected
    signal actually integrated; res: output of ``integrate_batch``;
    T1, T2: (B,) analytical areas.
    """
    dt = float(t[1] - t[0])
    integ = res["status"] != STATUS_NON_INTEGRABLE
    ts = res["start_idx"]
    te = res["end_idx"]
    td = np.where(integ, res["drop_idx"], ts)
    C1 = cumulative_trapezoid(P1, dt)
    C2 = cumulative_trapezoid(P2, dt)
    a1s, a1d, a1e = (integral_at(C1, P1, dt, x) for x in (ts, td, te))
    a2s, a2d, a2e = (integral_at(C2, P2, dt, x) for x in (ts, td, te))
    nan = np.where(integ, 1.0, np.nan)
    retained1 = (a1d - a1s) * nan
    lost1 = (a1e - a1d) * nan
    gained1 = (a2d - a2s) * nan
    retained2 = (a2e - a2d) * nan
    outside1 = (T1 - (a1e - a1s)) * nan
    outside2 = (T2 - (a2e - a2s)) * nan
    I1 = res["area1"]
    I2 = res["area2"]
    resid1 = I1 - (retained1 + gained1)
    resid2 = I2 - (retained2 + lost1)
    Tt = T1 + T2
    It = I1 + I2
    with np.errstate(divide="ignore", invalid="ignore"):
        th1 = 100.0 * T1 / Tt
        int1 = 100.0 * I1 / It
        int2 = 100.0 * I2 / It
        bias1 = int1 - th1
        bias2 = int2 - (100.0 - th1)
        transfer_pp = 100.0 * (gained1 - lost1) / Tt
    return dict(theo_area1=T1, theo_area2=T2, int_area1=I1, int_area2=I2,
                retained1=retained1, lost1=lost1, gained1=gained1, retained2=retained2,
                outside1=outside1, outside2=outside2, residual1=resid1, residual2=resid2,
                theo_pct1=th1, theo_pct2=100.0 - th1, int_pct1=int1, int_pct2=int2,
                bias1=bias1, bias2=bias2, transfer_bias_pp=transfer_pp,
                other_bias_pp=bias1 - transfer_pp)


def rel_bias(bias, true_pct):
    """Relative bias, in % of the peak's own true amount: 100 * bias / true %.

    A peak of 10 % reported as 9 % has a bias of -1 pp and a relative bias of
    -10 %.  NaN where the true amount is 0.  Works on scalars and arrays."""
    b = np.asarray(bias, dtype=float)
    t = np.asarray(true_pct, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(t > 0, 100.0 * b / np.where(t > 0, t, 1.0), np.nan)
    return float(out) if out.ndim == 0 else out


@dataclass
class AreaBalance:
    theo_area1: float
    theo_area2: float
    window_area1: float          # numerical integral of p1 over the full window
    window_area2: float
    int_area1: float
    int_area2: float
    retained1: float
    lost1: float
    gained1: float
    retained2: float
    outside1: float
    outside2: float
    residual1: float
    residual2: float
    theo_pct1: float
    theo_pct2: float
    int_pct1: float
    int_pct2: float
    bias1: float
    bias2: float
    transfer_bias_pp: float
    other_bias_pp: float

    # --- convenience ------------------------------------------------------
    @property
    def lost2(self):
        return self.gained1

    @property
    def gained2(self):
        return self.lost1

    @property
    def net_transfer_1_to_2(self):
        return self.lost1 - self.gained1

    @property
    def theo_total(self):
        return self.theo_area1 + self.theo_area2

    @property
    def int_total(self):
        return self.int_area1 + self.int_area2

    def pct_of_total(self, x):
        return 100.0 * x / self.theo_total

    @property
    def rel_bias1(self):
        """Peak 1 bias relative to its own true amount, % (NaN if peak 1 is absent)."""
        return rel_bias(self.bias1, self.theo_pct1)

    @property
    def rel_bias2(self):
        return rel_bias(self.bias2, self.theo_pct2)

    def to_dict(self):
        d = asdict(self)
        d.update(lost2=self.lost2, gained2=self.gained2,
                 net_transfer_1_to_2=self.net_transfer_1_to_2)
        return d


def compute_area_balance(chrom: Chromatogram, integ: IntegrationResult) -> AreaBalance:
    t = chrom.t
    P1 = chrom.p1[None, :]
    P2 = chrom.p2[None, :]
    Z = integ.raw["corrected"][None, :]
    res = {k: np.atleast_1d(v) for k, v in integ.raw.items() if np.ndim(v) <= 1}
    T1 = np.array([chrom.peak1.area])
    T2 = np.array([chrom.peak2.area])
    b = batch_area_balance(t, P1, P2, Z, res, T1, T2)
    b = {k: float(np.asarray(v)[0]) for k, v in b.items()}
    return AreaBalance(window_area1=float(np.trapezoid(chrom.p1, t)),
                       window_area2=float(np.trapezoid(chrom.p2, t)), **b)


def zero_bias_partition_time(t, p1, p2):
    """Dropline position at which the area lost by P1 equals the area it
    gains from P2 (theoretical reference only; never used by the integrator).
    Returns NaN if not bracketed inside the window."""
    dt = float(t[1] - t[0])
    c1 = cumulative_trapezoid(p1[None, :], dt)[0]
    c2 = cumulative_trapezoid(p2[None, :], dt)[0]
    f = (c1[-1] - c1) - c2          # lost1(td) - gained1(td): decreasing
    if not (f[0] > 0 > f[-1]):
        return np.nan
    i = int(np.argmax(f <= 0))
    f0, f1v = f[i - 1], f[i]
    return float(t[i - 1] + f0 / (f0 - f1v) * dt)


def overlap_metrics(t, p1, p2) -> dict:
    """Theoretical overlap of the two profiles."""
    common = np.minimum(p1, p2)
    a_common = float(np.trapezoid(common, t))
    a1 = float(np.trapezoid(p1, t))
    a2 = float(np.trapezoid(p2, t))
    return {
        "overlap_area": a_common,
        "overlap_pct_of_p1": 100.0 * a_common / a1 if a1 > 0 else np.nan,
        "overlap_pct_of_total": 100.0 * a_common / (a1 + a2) if (a1 + a2) > 0 else np.nan,
    }


def profile_measurements(chrom: Chromatogram) -> dict:
    m1 = measure_peak(chrom.t, chrom.p1)
    m2 = measure_peak(chrom.t, chrom.p2)
    if np.isfinite(m1["fwhm"]) and np.isfinite(m2["fwhm"]):
        rs = actual_resolution(m1, m2)
    else:
        rs = {"rs_half_height": np.nan, "rs_tangent": np.nan}
    return {"peak1": m1, "peak2": m2, **rs}


def results_table(params: ChromatogramParameters, integ: IntegrationResult,
                  bal: AreaBalance, meas: dict) -> pd.DataFrame:
    """Parameter + result table (used for display and CSV export)."""
    p1, p2 = params.peaks()
    rows = [
        ("Input", "Peak 1 theoretical area", params.p1_area_pct, "%"),
        ("Input", "Peak 2 theoretical area", params.p2_area_pct, "%"),
        ("Input", "Total theoretical area", params.total_area, "mAU·min"),
        ("Input", "Peak 1 retention time", p1.retention_time, "min"),
        ("Input", "Peak 2 retention time", p2.retention_time, "min"),
        ("Input", "Peak 1 FWHM", params.fwhm1, "min"),
        ("Input", "Peak 2 FWHM (entered)", params.fwhm2, "min"),
        ("Input", "Peak 1 symmetry (As)", params.symmetry1, "-"),
        ("Input", "Peak 2 symmetry (As)", params.symmetry2, "-"),
        ("Input", "Tailing convention", params.tailing_mode, ""),
        ("Input", "Peak 1 FWHM (model, after tailing convention)", params.fwhm1_actual, "min"),
        ("Input", "Peak 2 FWHM (model, after tailing convention)", params.fwhm2_actual, "min"),
        ("Input", "Retention mode", params.rt_mode, ""),
        ("Input", "Target resolution", params.target_resolution if params.rt_mode == "target_resolution" else np.nan, "-"),
        ("Input", "Nominal resolution (from parameters)", params.nominal_resolution(), "-"),
        ("Input", "Sampling interval", params.dt, "min"),
        ("Input", "Window start", params.window()[0], "min"),
        ("Input", "Window end", params.window()[1], "min"),
        ("Input", "Baseline offset", params.baseline_offset, "mAU"),
        ("Input", "Noise SD", params.noise_sd, "mAU"),
        ("Input", "Noise seed", params.noise_seed, ""),
        ("Profile", "Actual resolution (half height, from profiles)", meas["rs_half_height"], "-"),
        ("Profile", "Actual resolution (tangent/USP, from profiles)", meas["rs_tangent"], "-"),
        ("Profile", "Peak 1 measured FWHM", meas["peak1"]["fwhm"], "min"),
        ("Profile", "Peak 2 measured FWHM", meas["peak2"]["fwhm"], "min"),
        ("Profile", "Peak 2 measured symmetry (5 % height)", meas["peak2"]["symmetry"], "-"),
        ("Profile", "Peak 2 asymmetry b/a (10 % height)", meas["peak2"]["asym_b_a_10"], "-"),
        ("Integration", "Integration type", integ.status_label, ""),
        ("Integration", "Dropline time", integ.drop_time, "min"),
        ("Integration", "Integration start", integ.start_time, "min"),
        ("Integration", "Integration end", integ.end_time, "min"),
        ("Integration", "Estimated baseline level", integ.baseline_level, "mAU"),
        ("Integration", "Estimated noise SD", integ.noise_sd, "mAU"),
        ("Integration", "Savitzky-Golay window", integ.smoothing_window, "points"),
        ("Integration", "Valley depth (rel. smaller maximum)", integ.valley_depth_rel, "fraction"),
        ("Integration", "Shoulder slope-dip depth", integ.shoulder_depth_rel, "fraction"),
        ("Areas", "Peak 1 theoretical area", bal.theo_area1, "mAU·min"),
        ("Areas", "Peak 2 theoretical area", bal.theo_area2, "mAU·min"),
        ("Areas", "Peak 1 integrated area", bal.int_area1, "mAU·min"),
        ("Areas", "Peak 2 integrated area", bal.int_area2, "mAU·min"),
        ("Areas", "Total integrated area", bal.int_total, "mAU·min"),
        ("Areas", "Peak 1 area lost to peak 2 (P1→P2)", bal.lost1, "mAU·min"),
        ("Areas", "Peak 1 area gained from peak 2 (P2→P1)", bal.gained1, "mAU·min"),
        ("Areas", "Net transfer P1→P2", bal.net_transfer_1_to_2, "mAU·min"),
        ("Areas", "Peak 1 area outside integration limits", bal.outside1, "mAU·min"),
        ("Areas", "Peak 2 area outside integration limits", bal.outside2, "mAU·min"),
        ("Areas", "Peak 1 baseline/noise residual", bal.residual1, "mAU·min"),
        ("Areas", "Peak 2 baseline/noise residual", bal.residual2, "mAU·min"),
        ("Percent", "Peak 1 theoretical % area", bal.theo_pct1, "%"),
        ("Percent", "Peak 1 integrated % area", bal.int_pct1, "%"),
        ("Percent", "Peak 2 theoretical % area", bal.theo_pct2, "%"),
        ("Percent", "Peak 2 integrated % area", bal.int_pct2, "%"),
        ("Percent", "Peak 1 bias (integrated − theoretical)", bal.bias1, "percentage points"),
        ("Percent", "Peak 1 relative bias (bias / theoretical)", bal.rel_bias1, "% of peak 1"),
        ("Percent", "Peak 2 bias (integrated − theoretical)", bal.bias2, "percentage points"),
        ("Percent", "Peak 2 relative bias (bias / theoretical)", bal.rel_bias2, "% of peak 2"),
        ("Percent", "Bias explained by net transfer", bal.transfer_bias_pp, "percentage points"),
        ("Percent", "Other bias (truncation, baseline, noise, normalisation)", bal.other_bias_pp, "percentage points"),
    ]
    return pd.DataFrame(rows, columns=["Section", "Quantity", "Value", "Unit"])


def transfer_matrix(bal: AreaBalance, as_percent: bool = True) -> pd.DataFrame:
    """Rows: true origin of the signal; columns: peak it was assigned to."""
    f = (lambda x: 100.0 * x / bal.theo_total) if as_percent else (lambda x: x)
    data = {
        "Assigned to Peak 1": [f(bal.retained1), f(bal.gained1)],
        "Assigned to Peak 2": [f(bal.lost1), f(bal.retained2)],
        "Outside limits": [f(bal.outside1), f(bal.outside2)],
        "Theoretical total": [f(bal.theo_area1), f(bal.theo_area2)],
    }
    return pd.DataFrame(data, index=["Signal from Peak 1", "Signal from Peak 2"])


def bias_interpretation(bias1: float) -> str:
    if not np.isfinite(bias1):
        return "not available"
    if abs(bias1) < 0.005:
        return "no significant bias"
    return "Peak 1 underestimated" if bias1 < 0 else "Peak 1 overestimated"


# ---------------------------------------------------------------------------
# Manual dropline and dropline-position scan (theoretical what-if, C1)
# ---------------------------------------------------------------------------
def manual_balance(chrom: Chromatogram, integ: IntegrationResult, drop_time: float) -> tuple:
    """Area balance for a user-placed perpendicular dropline.

    The integration limits and the baseline are those found by the
    integrator; only the dropline is moved.  Returns ``(res, balance)`` where
    ``res`` is an ``integrate_batch``-style dict for a single row.
    """
    t = chrom.t
    dt = chrom.dt
    raw = integ.raw
    z = raw["corrected"][None, :]
    s, e = float(raw["start_idx"]), float(raw["end_idx"])
    x = float(np.clip((drop_time - t[0]) / dt, s, e))
    C = cumulative_trapezoid(z, dt)
    a1 = float(integral_at(C, z, dt, np.array([x]))[0] - integral_at(C, z, dt, np.array([s]))[0])
    a2 = float(integral_at(C, z, dt, np.array([e]))[0] - integral_at(C, z, dt, np.array([x]))[0])
    res = {"status": np.array([3]), "start_idx": np.array([s]), "end_idx": np.array([e]),
           "drop_idx": np.array([x]), "area1": np.array([a1]), "area2": np.array([a2])}
    T1 = np.array([chrom.peak1.area])
    T2 = np.array([chrom.peak2.area])
    b = batch_area_balance(t, chrom.p1[None, :], chrom.p2[None, :], z, res, T1, T2)
    b = {k: float(np.asarray(v)[0]) for k, v in b.items()}
    bal = AreaBalance(window_area1=float(np.trapezoid(chrom.p1, t)),
                      window_area2=float(np.trapezoid(chrom.p2, t)), **b)
    return res, bal


def dropline_position_scan(chrom: Chromatogram, integ: IntegrationResult, n: int = 600) -> pd.DataFrame:
    """Integrated % and bias of peak 1 for every dropline position between
    the integration limits (same baseline and limits as the integrator).

    Purely a what-if: the integrator itself never uses this curve.
    """
    t = chrom.t
    dt = chrom.dt
    raw = integ.raw
    s, e = float(raw["start_idx"]), float(raw["end_idx"])
    x = np.linspace(s, e, int(n))
    B = x.size

    def cum_at(y):
        Y = np.broadcast_to(y[None, :], (B, y.size))
        C = cumulative_trapezoid(y[None, :], dt)
        C = np.broadcast_to(C, (B, y.size))
        return integral_at(C, Y, dt, x)

    z = raw["corrected"]
    Iz = cum_at(z)
    Is = Iz[0]
    cluster = Iz[-1] - Is
    I1 = Iz - Is
    P1c = cum_at(chrom.p1)
    P2c = cum_at(chrom.p2)
    lost1 = P1c[-1] - P1c
    gained1 = P2c - P2c[0]
    th1 = 100.0 * chrom.peak1.area / (chrom.peak1.area + chrom.peak2.area)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct1 = 100.0 * I1 / cluster
    return pd.DataFrame({"drop_time": t[0] + x * dt, "int_pct1": pct1, "bias1": pct1 - th1,
                         "lost1": lost1, "gained1": gained1})


# ---------------------------------------------------------------------------
# System-suitability style indicators (B1)
# ---------------------------------------------------------------------------
BLANK_SEED_OFFSET = 7919          # independent noise realisation for the simulated blank
SN_WINDOW_FWHM = 5.0              # Ph. Eur. 2.2.46: noise over >= 5 x peak width at half height


def peak_to_valley(integ: IntegrationResult) -> dict:
    """Ph. Eur. 2.2.46 peak-to-valley ratio p/v = Hp / Hv.

    Hp = height above the estimated baseline of the minor peak (smoothed
    signal at its maximum); Hv = height above the baseline of the lowest
    point between the two peaks.  Defined only for valley integration.
    """
    out = {"p_v": np.nan, "hp": np.nan, "hv": np.nan, "p_v_note": ""}
    if integ.status_label != "Valley":
        out["p_v_note"] = ("not defined: no valley (shoulder)" if integ.status_label == "Shoulder"
                           else "not defined: no second maximum resolved")
        return out
    raw = integ.raw
    zs = raw["smoothed"]
    t = np.arange(zs.size, dtype=float)
    hp = float(np.interp(float(raw["second_idx"]), t, zs))
    hv = float(np.interp(float(raw["drop_idx"]), t, zs))
    out.update(hp=hp, hv=hv)
    floor = float(raw.get("thr_lim", 0.0))
    if hv <= max(floor, 1e-12 * max(hp, 1.0)):
        out["p_v"] = np.inf
        out["p_v_note"] = "baseline-resolved (valley at baseline level)"
    else:
        out["p_v"] = hp / hv
    return out


def blank_noise(params: ChromatogramParameters, fwhm: float) -> np.ndarray:
    """Simulated blank trace (same noise model, independent seed) over a
    window of ``SN_WINDOW_FWHM`` x FWHM."""
    n = max(int(np.ceil(SN_WINDOW_FWHM * fwhm / params.dt)) + 1, 21)
    if params.noise_sd <= 0:
        return np.zeros(n)
    rng = np.random.default_rng(int(params.noise_seed) + BLANK_SEED_OFFSET)
    return rng.normal(0.0, float(params.noise_sd), n)


def signal_to_noise(chrom: Chromatogram) -> dict:
    """Ph. Eur. 2.2.46 signal-to-noise ratio S/N = 2H / h for each peak.

    H = height of the (theoretical) peak above the baseline; h = range
    (peak-to-peak) of the noise in a simulated blank over 5 x FWHM of that
    peak.  The S/N = 3 and S/N = 10 levels are converted to the equivalent %
    area of a peak of the same shape: level_k = %area_k x 3 / (S/N)_k and
    %area_k x 10 / (S/N)_k (linear detector, constant shape assumed).
    """
    p = chrom.params
    out = {}
    for k, pk, pct in ((1, chrom.peak1, p.p1_area_pct), (2, chrom.peak2, p.p2_area_pct)):
        h_noise = float(np.ptp(blank_noise(p, pk.fwhm)))
        H = float(pk.height)
        sn = 2.0 * H / h_noise if h_noise > 0 else np.inf
        out[f"H{k}"] = H
        out[f"h_noise{k}"] = h_noise
        out[f"sn{k}"] = sn
        out[f"lod_pct{k}"] = pct * 3.0 / sn if np.isfinite(sn) and sn > 0 else np.nan
        out[f"loq_pct{k}"] = pct * 10.0 / sn if np.isfinite(sn) and sn > 0 else np.nan
    return out


def suitability_table(integ: IntegrationResult, chrom: Chromatogram, rs: float) -> pd.DataFrame:
    pv = peak_to_valley(integ)
    sn = signal_to_noise(chrom)

    def fmt(v, d=2):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "n/a"
        if np.isinf(v):
            return "∞"
        return f"{v:.{d}f}"

    rows = [
        ("Resolution (half height, from profiles)", fmt(rs, 3), "Ph. Eur. 2.2.46"),
        ("Peak-to-valley ratio p/v", fmt(pv["p_v"], 2), pv["p_v_note"] or
         f"Hp = {pv['hp']:.3f} mAU, Hv = {pv['hv']:.3f} mAU (smoothed signal above baseline)"),
        ("S/N peak 1", fmt(sn["sn1"], 1), "noise-free" if not np.isfinite(sn["sn1"]) else
         f"H = {sn['H1']:.3f} mAU, h = {sn['h_noise1']:.4f} mAU (blank, 5 × FWHM)"),
        ("S/N peak 2", fmt(sn["sn2"], 1), "noise-free" if not np.isfinite(sn["sn2"]) else
         f"H = {sn['H2']:.3f} mAU, h = {sn['h_noise2']:.4f} mAU (blank, 5 × FWHM)"),
        ("Peak 1 level at S/N = 3 (LOD-equivalent)", fmt(sn["lod_pct1"], 3) + (" %" if np.isfinite(sn["lod_pct1"]) else ""),
         "same shape as peak 1"),
        ("Peak 1 level at S/N = 10 (LOQ-equivalent)", fmt(sn["loq_pct1"], 3) + (" %" if np.isfinite(sn["loq_pct1"]) else ""),
         "same shape as peak 1"),
        ("Peak 2 level at S/N = 3 (LOD-equivalent)", fmt(sn["lod_pct2"], 3) + (" %" if np.isfinite(sn["lod_pct2"]) else ""),
         "same shape as peak 2"),
        ("Peak 2 level at S/N = 10 (LOQ-equivalent)", fmt(sn["loq_pct2"], 3) + (" %" if np.isfinite(sn["loq_pct2"]) else ""),
         "same shape as peak 2"),
    ]
    return pd.DataFrame(rows, columns=["Indicator", "Value", "Basis"])


# ---------------------------------------------------------------------------
# Plain-language explanation of a result (teaching aid)
# ---------------------------------------------------------------------------
def _pp(x, nd=2):
    return f"{x:+.{nd}f} pp" if abs(x) >= 10 ** (-nd) else f"{x:+.2g} pp"


def explain_result(r, skim=None, auto_drop_time=None) -> list:
    """Sentences (Markdown) that explain the current result in plain words.

    ``r`` is a SimulationResult (possibly carrying a manual dropline), ``skim``
    an optional SkimResult that is the split shown, ``auto_drop_time`` the
    integrator's dropline when a manual one is shown.  Purely descriptive: every
    number comes from the result itself."""
    p, ig, b = r.params, r.integ, r.balance
    rs = r.actual_rs
    out = []
    a1, a2 = p.p1_area_pct, 100.0 - p.p1_area_pct
    small = 1 if a1 < a2 else 2
    # 1. separation
    if np.isfinite(rs):
        if rs >= 1.495:
            sep = (f"**Separation.** Rs = {rs:.2f}: well separated. For two Gaussian peaks of similar size, "
                   "Rs ≥ 1.5 means the signal practically returns to the baseline between them.")
        elif rs >= 0.995:
            sep = (f"**Separation.** Rs = {rs:.2f}: the peaks overlap partly; the signal does not return to "
                   "the baseline between them.")
        else:
            sep = f"**Separation.** Rs = {rs:.2f}: the peaks overlap strongly."
        if min(a1, a2) < 15 and 0 < min(a1, a2):
            sep += (f" The peaks differ in size (P1 {a1:.3g} %, P2 {a2:.3g} %): the flank of the large peak "
                    f"weighs heavily against the small one, so the same Rs causes a larger error for the "
                    f"smaller peak.")
        out.append(sep)
    # 2. how the boundary was found
    from integration_engine import STATUS_VALLEY, STATUS_SHOULDER, STATUS_MANUAL, METHOD_LABELS
    if ig.status == STATUS_MANUAL:
        auto = (f" (the integrator would put it at {auto_drop_time:.3f} min)"
                if auto_drop_time is not None and np.isfinite(auto_drop_time) else "")
        out.append(f"**Boundary.** You placed the dropline at {ig.drop_time:.3f} min{auto}. Baseline and "
                   "integration limits are the integrator's.")
    elif ig.status == STATUS_VALLEY:
        out.append(f"**Boundary.** The summed signal has a valley (a local minimum) at {ig.drop_time:.3f} min; "
                   "the integrator drops a perpendicular line there.")
    elif ig.status == STATUS_SHOULDER:
        out.append(f"**Boundary.** There is no valley: the smaller peak only shows as a shoulder. The integrator "
                   f"uses the shoulder point found from the slope (first derivative) at {ig.drop_time:.3f} min. "
                   "Shoulder splits are much less accurate than valley splits.")
    else:
        out.append("**Boundary.** The integrator found neither a valley nor a usable shoulder, so it reports no "
                   f"split at all. {ig.explanation}")
        return out
    # 3. where the area goes
    if skim is not None:
        meth = METHOD_LABELS[skim.method].lower()
        bias = skim.pct1 - b.theo_pct1
        out.append(f"**Split.** A {meth} cuts the smaller peak (peak {skim.rider}) off the larger one along a "
                   f"{'straight line' if 'tangent' in meth else 'exponential curve'} that follows the larger "
                   f"peak's flank. Peak 1 is reported at {skim.pct1:.2f} % instead of {b.theo_pct1:.3g} %: "
                   f"bias {_pp(bias)}.")
    else:
        lost, gained = b.pct_of_total(b.lost1), b.pct_of_total(b.gained1)
        out.append(f"**Where the area goes.** Peak 1's tail beyond the dropline ({lost:.3f} % of the total area) "
                   f"is counted as peak 2, and peak 2's front before the dropline ({gained:.3f} %) is counted as "
                   "peak 1.")
        if abs(b.bias1) < 0.005:
            out.append(f"**Result.** The two transfers cancel or are negligible: peak 1 is reported at "
                       f"{b.int_pct1:.2f} % for {b.theo_pct1:.3g} % (bias {_pp(b.bias1, 3)}).")
        else:
            rel = 100.0 * b.bias1 / b.theo_pct1 if b.theo_pct1 > 0 else np.nan
            word = "underestimated" if b.bias1 < 0 else "overestimated"
            out.append(f"**Result.** Peak 1 is reported at {b.int_pct1:.2f} % instead of {b.theo_pct1:.3g} %: "
                       f"bias {_pp(b.bias1)}, i.e. {abs(rel):.1f} % of its own area; peak 1 is {word} and "
                       f"peak 2 is {'overestimated' if b.bias1 < 0 else 'underestimated'} by the same amount.")
    # 4. why
    why = []
    if p.symmetry1 > 1.02:
        why.append(f"peak 1 tails (As₁ {p.symmetry1:.2f}) towards peak 2, so more of it lies behind the boundary")
    elif p.symmetry1 < 0.98:
        why.append(f"peak 1 fronts (As₁ {p.symmetry1:.2f}): its side facing peak 2 is steep, so it loses less")
    if p.symmetry2 < 0.98:
        why.append(f"peak 2 fronts (As₂ {p.symmetry2:.2f}) towards peak 1, so more of it lies before the boundary")
    elif p.symmetry2 > 1.02:
        why.append(f"peak 2 tails (As₂ {p.symmetry2:.2f}) away from peak 1; its front is steep, so it gives "
                   "little area to peak 1")
    if ig.status == STATUS_VALLEY and skim is None and 0 < min(a1, a2):
        bsmall = b.bias1 if small == 1 else -b.bias1
        if bsmall < -0.005:
            why.append(f"the valley of the summed signal is pulled towards the smaller peak (peak {small}), "
                       "so the dropline cuts it short")
    if why:
        txt = "; ".join(why)
        out.append("**Why.** " + txt[0].upper() + txt[1:] + ".")
    if np.isfinite(r.zero_bias_time) and skim is None:
        out.append(f"**Reference.** An unbiased split would need the boundary at {r.zero_bias_time:.3f} min "
                   f"({ig.drop_time - r.zero_bias_time:+.3f} min from the one used). An integrator cannot know "
                   "this: it only sees the summed signal, not the individual peaks.")
    return out



# ---------------------------------------------------------------------------
# Reportable result: headline, result chain, specification decision
# ---------------------------------------------------------------------------
def _rel(x, nd=1):
    return f"{x:+.{nd}f} %" if np.isfinite(x) else "n/a"


def peak_values(r, skim=None, peak: int = 1, scale: float = 1.0) -> dict:
    """Reported and true % of one peak (report units = pair % x ``scale``), with
    the bias in pp and relative to the peak, and the transfers in % of the total."""
    b = r.balance
    if r.integ.integrable:
        pct1 = skim.pct1 if skim is not None else b.int_pct1
    else:
        pct1 = np.nan
    true1 = b.theo_pct1
    rep = pct1 if peak == 1 else (100.0 - pct1 if np.isfinite(pct1) else np.nan)
    true = true1 if peak == 1 else 100.0 - true1
    bias = rep - true if np.isfinite(rep) else np.nan
    if skim is None and r.integ.integrable:
        lost = b.pct_of_total(b.lost1 if peak == 1 else b.gained1)
        gained = b.pct_of_total(b.gained1 if peak == 1 else b.lost1)
    else:
        lost = gained = np.nan
    return {"peak": peak, "reported": rep * scale, "true": true * scale, "bias_pp": bias * scale,
            "rel_bias": rel_bias(bias, true) if np.isfinite(bias) else np.nan,
            "lost": lost * scale, "gained": gained * scale, "scale": scale}


def _fmt_pct(x):
    if not np.isfinite(x):
        return "n/a"
    if x == 0:
        return "0"
    return f"{x:.3g}" if abs(x) < 0.1 else f"{x:.2f}"


def headline(r, skim=None, peak: int = 1, scale: float = 1.0) -> str:
    """One sentence that states the reported result of ``peak`` and its main cause."""
    from integration_engine import STATUS_VALLEY, STATUS_SHOULDER, STATUS_MANUAL, METHOD_LABELS
    ig = r.integ
    v = peak_values(r, skim, peak, scale)
    other = 2 if peak == 1 else 1
    rs = r.actual_rs
    if not ig.integrable:
        return (f"**No result for peak {peak}**: the integrator finds neither a valley nor a shoulder "
                f"(Rs {rs:.2f}), so the two peaks would be reported as one.")
    rep, true, rel = v["reported"], v["true"], v["rel_bias"]
    vals = f"{_fmt_pct(rep)} % instead of {_fmt_pct(true)} %"
    if not np.isfinite(rel) or (abs(v["bias_pp"]) < 0.005 and abs(rel) < 0.5):
        return (f"**Peak {peak} is reported correctly** ({_fmt_pct(rep)} % for a true {_fmt_pct(true)} %): "
                f"practically no area crosses the boundary (Rs {rs:.2f}).")
    word = "low" if rel < 0 else "high"
    head = f"**Peak {peak} is reported {abs(rel):.1f} % {word}** ({vals})"
    if skim is not None:
        parent = 1 if skim.rider == 2 else 2
        return (head + f" with a {METHOD_LABELS[skim.method].lower()}: the area under the skim line is given to "
                f"the larger peak (peak {parent}), only the part above it to peak {skim.rider}.")
    kind = {STATUS_VALLEY: "the valley", STATUS_SHOULDER: "the shoulder",
            STATUS_MANUAL: "your manual"}.get(ig.status, "the")
    side = "beyond" if peak == 1 else "before"
    fl = "tail" if peak == 1 else "front"
    if rel < 0:
        return (head + f" because its {fl} {side} {kind} dropline ({_fmt_pct(v['lost'])} % of the total area) "
                f"is counted as peak {other}, and only {_fmt_pct(v['gained'])} % of peak {other} comes back "
                "the other way.")
    return (head + f" because it receives {_fmt_pct(v['gained'])} % of the total area from peak {other} across "
            f"{kind} dropline and gives only {_fmt_pct(v['lost'])} % back.")


def result_chain(r, skim=None, peak: int = 1, scale: float = 1.0) -> list:
    """The five steps from the inputs to the reported value, as (title, text) pairs."""
    from integration_engine import STATUS_MANUAL, METHOD_LABELS
    p, ig = r.params, r.integ
    v = peak_values(r, skim, peak, scale)
    other = 2 if peak == 1 else 1
    a1 = p.p1_area_pct * scale
    a2 = (100.0 - p.p1_area_pct) * scale
    inputs = (f"P1 {_fmt_pct(a1)} % · P2 {_fmt_pct(a2)} %<br>FWHM {p.fwhm1_actual:.3g} / {p.fwhm2_actual:.3g} min"
              f"<br>As {p.symmetry1:.2f} / {p.symmetry2:.2f}")
    tk = r.balance.theo_area1 if peak == 1 else r.balance.theo_area2
    ov = 100.0 * r.overlap["overlap_area"] / tk if tk > 0 else np.nan
    overlap = (f"Rs {r.actual_rs:.2f}<br>{_fmt_pct(ov)} % of peak {peak} lies under peak {other}")
    if not ig.integrable:
        boundary = "No valley, no shoulder:<br>no split"
        transfer = "—"
        result = f"Peak {peak}: no result"
    else:
        if skim is not None:
            boundary = f"{METHOD_LABELS[skim.method]}<br>{skim.t_from:.3f} → {skim.t_to:.3f} min"
            transfer = (f"Area under the skim line<br>goes to peak {1 if skim.rider == 2 else 2}")
        else:
            kind = "Manual dropline" if ig.status == STATUS_MANUAL else f"{ig.status_label} dropline"
            boundary = f"{kind}<br>at {ig.drop_time:.3f} min"
            transfer = (f"P{peak} → P{other}: {_fmt_pct(v['lost'])} %<br>P{other} → P{peak}: {_fmt_pct(v['gained'])} %"
                        "<br><span style='opacity:.7'>% of total area</span>")
        result = (f"Peak {peak}: <b>{_fmt_pct(v['reported'])} %</b><br>true {_fmt_pct(v['true'])} %<br>"
                  f"{v['bias_pp']:+.3g} pp · {_rel(v['rel_bias'])}")
    return [("1 · What is injected", inputs), ("2 · How the peaks overlap", overlap),
            ("3 · Where the integrator splits", boundary), ("4 · What crosses the split", transfer),
            ("5 · What is reported", result)]


SPEC_NMT = "NMT"   # not more than (impurity limit)
SPEC_NLT = "NLT"   # not less than (content / assay limit)


@dataclass
class SpecLimit:
    """A single specification limit on one peak's reported % area.

    ``pair_share`` is the % of the whole chromatogram represented by the two
    simulated peaks (100 = only these two peaks): values in the report are pair %
    x pair_share / 100.  Values are rounded to ``decimals`` (round half up) before
    being compared with the limit, as on a report."""
    enabled: bool = False
    peak: int = 1
    kind: str = SPEC_NMT
    value: float = 0.15
    decimals: int = 2
    pair_share: float = 100.0

    @property
    def scale(self) -> float:
        return self.pair_share / 100.0

    def complies(self, x: float) -> bool:
        return bool(x <= self.value + 1e-12) if self.kind == SPEC_NMT else bool(x >= self.value - 1e-12)

    def text(self) -> str:
        sign = "≤" if self.kind == SPEC_NMT else "≥"
        return f"{self.kind} {self.value:g} % ({sign})"


def round_half_up(x: float, decimals: int) -> float:
    """Rounding as on a report (half up), robust to binary representation (0.145 -> 0.15)."""
    if not np.isfinite(x):
        return np.nan
    q = 10.0 ** decimals
    return float(np.sign(x) * np.floor(abs(x) * q + 0.5 + 1e-9) / q)


SPEC_OUTCOMES = {
    "correct_pass": ("Correct decision: complies", "ok"),
    "correct_fail": ("Correct decision: does not comply", "ok"),
    "false_pass": ("Wrong decision: complies on the report, but the true value does not (false pass)", "bad"),
    "false_fail": ("Wrong decision: fails on the report, but the true value complies (false fail)", "warn"),
    "no_result": ("No reportable result (not integrable)", "warn"),
}


def spec_decision(true_pair_pct: float, reported_pair_pct: float, spec: SpecLimit) -> dict:
    """Compare the decision from the reported value with the one a perfect integration
    (the true value, same rounding) would give.  Inputs are pair % of the spec peak."""
    t = true_pair_pct * spec.scale
    rp = reported_pair_pct * spec.scale if np.isfinite(reported_pair_pct) else np.nan
    tr, rr = round_half_up(t, spec.decimals), round_half_up(rp, spec.decimals)
    t_ok = spec.complies(tr)
    if not np.isfinite(rr):
        code, r_ok = "no_result", None
    else:
        r_ok = spec.complies(rr)
        code = (("correct_pass" if r_ok else "correct_fail") if r_ok == t_ok
                else ("false_pass" if r_ok else "false_fail"))
    label, sev = SPEC_OUTCOMES[code]
    room = (spec.value - rr) if spec.kind == SPEC_NMT else (rr - spec.value)
    return {"true": t, "reported": rp, "true_rounded": tr, "reported_rounded": rr, "true_complies": t_ok,
            "reported_complies": r_ok, "code": code, "label": label, "severity": sev,
            "margin": room if np.isfinite(rr) else np.nan}


SPEC_CODE_ORDER = ("correct_pass", "correct_fail", "false_fail", "false_pass", "no_result")


def spec_decision_codes(true_pair_pct, reported_pair_pct, spec: SpecLimit) -> np.ndarray:
    """Vectorised :func:`spec_decision` outcome code for arrays of pair % of the spec peak."""
    t = np.asarray(true_pair_pct, dtype=float)
    r = np.asarray(reported_pair_pct, dtype=float)
    out = np.empty(np.broadcast(t, r).shape, dtype=object)
    for idx in np.ndindex(out.shape):
        out[idx] = spec_decision(float(np.broadcast_to(t, out.shape)[idx]),
                                 float(np.broadcast_to(r, out.shape)[idx]), spec)["code"]
    return out
