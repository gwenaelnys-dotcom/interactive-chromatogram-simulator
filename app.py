"""
Interactive Chromatogram Simulator and Integration Explorer
===========================================================

Launch with::

    streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from chromatogram_engine import (ChromatogramParameters, RT_MODE_FIXED, RT_MODE_TARGET,
                                 separation_for_resolution, resolution_from_times, symmetry_to_sigma_ratio,
                                 TAILING_CONSTANT_FWHM, TAILING_CONSTANT_LEADING, TAILING_LABELS,
                                 MIN_SYMMETRY, MAX_SYMMETRY)
from integration_engine import (IntegrationSettings, STATUS_LABELS, STATUS_VALLEY, STATUS_SHOULDER, REASON_TEXT,
                                METHOD_DROPLINE, METHOD_TANGENT, METHOD_EXPONENTIAL, METHOD_LABELS)
from analysis_engine import (transfer_matrix, dropline_position_scan, suitability_table, peak_to_valley,
                             signal_to_noise)
from simulation_engine import (simulate, predefined_scenarios, scenario_parameters, width_sweep,
                               chromatogram_dataframe, single_report, MonteCarloConfig, run_monte_carlo,
                               load_results, DEFAULT_MC_SEED, APP_VERSION, with_dropline, skim_results,
                               method_comparison, scan, minimum_resolution, animation_frames,
                               ANIM_VARIABLES, scenario_record, simulate_scenario, scenario_row,
                               scenario_differences, scenarios_to_json, scenarios_from_json, SPLIT_AUTO,
                               SPLIT_MANUAL, SPLIT_LABELS)
import visualization as viz

APP_DIR = Path(__file__).resolve().parent
MC_DIR = APP_DIR / "mc_results"
SCENARIOS = predefined_scenarios()
MODE_TARGET = "Target resolution (t₂ computed)"
MODE_FIXED = "Fixed retention times (Rs computed)"
RS_PRESETS = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0)

st.set_page_config(page_title="Chromatogram Integration Explorer", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 100%;}
  section[data-testid="stSidebar"] .block-container {padding-top: 1rem;}
  div[data-testid="stMetric"] {background: #fafafa; border: 1px solid #ececec; border-radius: 6px;
                               padding: 6px 10px;}
  div[data-testid="stMetricLabel"] p {font-size: 0.78rem; color: #555;}
  div[data-testid="stMetricValue"] {font-size: 1.25rem;}
  .chip {display:inline-block; padding:2px 10px; border-radius: 12px; font-weight:600; font-size:0.85rem;
         border: 1px solid; margin-right: 6px;}
  .chip-valley {color:#1a5fb0; background:#e8f1fc; border-color:#9cc3f0;}
  .chip-shoulder {color:#7a5200; background:#fff4d6; border-color:#f2c75c;}
  .chip-non {color:#555; background:#efefef; border-color:#c8c8c8;}
  .small-note {color:#666; font-size:0.82rem;}
  .scn-card {border:1px solid #e3e3e3; border-radius:8px; padding:10px 14px; background:#fcfcfc;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state: defaults, synced widgets, callbacks
# ---------------------------------------------------------------------------
_P = ChromatogramParameters()
_S = IntegrationSettings()
DEFAULTS = {
    "p_area1": _P.p1_area_pct, "p_area1__sl": _P.p1_area_pct,
    "p_t1": _P.t1, "p_fwhm1": _P.fwhm1, "p_fwhm2": _P.fwhm2, "p_sym2": _P.symmetry2,
    "p_rt_mode": MODE_TARGET,
    "p_target_rs": _P.target_resolution, "p_target_rs__sl": _P.target_resolution,
    "p_t2": _P.t1 + float(separation_for_resolution(_P.target_resolution, _P.fwhm1, _P.fwhm2)),
    "p_total_area": _P.total_area, "p_dt": _P.dt, "p_auto_range": True, "p_margin": _P.range_margin_fwhm,
    "p_t_start": _P.t_start, "p_t_end": _P.t_end, "p_baseline": 0.0,
    "p_noise_on": False, "p_noise_sd": 1.0, "p_noise_seed": _P.noise_seed,
    "w_link": "Independent", "w_ratio": 1.0,
    "p_tailing": TAILING_LABELS[TAILING_CONSTANT_FWHM],
    "s_baseline_model": _S.baseline_model, "s_noise_k": _S.noise_k, "s_smooth": _S.smoothing_fraction,
    "s_valley": _S.valley_min_depth_rel * 100, "s_shoulder": _S.shoulder_min_depth_rel * 100,
    "s_shoulder_slope": _S.shoulder_min_slope_rel * 100, "s_min_peak": _S.min_peak_height_rel * 100,
    "s_limit": _S.limit_threshold_rel * 100,
}
SYNCED = {"p_area1": (0.0, 100.0, 0.1), "p_target_rs": (0.3, 3.0, 0.01)}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("active_scenario", None)
st.session_state.setdefault("scn_select", 0)
st.session_state.setdefault("my_scn", [])          # user scenarios (records + an 'id')
st.session_state.setdefault("mc", None)
st.session_state.setdefault("mc_loaded_from", None)
st.session_state.setdefault("from_mc_sim", None)


def _snap(key, v):
    lo, hi, step = SYNCED[key]
    return float(np.clip(round(round(v / step) * step, 6), lo, hi))


def set_param(key, value):
    """Set a parameter (and its synced slider twin) from a callback."""
    st.session_state[key] = value
    if key in SYNCED:
        st.session_state[key + "__sl"] = _snap(key, value)


def _from_slider(key):
    st.session_state[key] = st.session_state[key + "__sl"]
    _touch()


def _from_number(key):
    st.session_state[key + "__sl"] = _snap(key, st.session_state[key])
    _touch()


def _touch():
    st.session_state.from_mc_sim = None


# ----- My scenarios -------------------------------------------------------------
def _new_id():
    import uuid
    return uuid.uuid4().hex[:8]


def current_record(name: str = "") -> dict:
    """The panel's inputs plus the split method shown in the explorer."""
    s = st.session_state
    method = s.get("main_method", "Automatic dropline")
    split = {"Manual dropline": SPLIT_MANUAL, "Tangent skim": METHOD_TANGENT,
             "Exponential skim": METHOD_EXPONENTIAL}.get(method, SPLIT_AUTO)
    td = s.get("manual_td") if split == SPLIT_MANUAL else None
    if split == SPLIT_MANUAL and td is None:
        split = SPLIT_AUTO
    return scenario_record(params_from_state(), settings_from_state(), split, td, name)


def add_my_scenario(name_key: str | None = None):
    try:
        rec = current_record(st.session_state.get(name_key, "") if name_key else "")
    except ValueError as exc:
        st.toast(f"Not added: {exc}")
        return
    rec["id"] = _new_id()
    st.session_state.my_scn.append(rec)
    sel = list(st.session_state.get("cmp_sel", []))
    sel.append(f"my:{rec['id']}")
    st.session_state.cmp_sel = sel
    st.session_state.my_nav = len(st.session_state.my_scn) - 1
    if name_key:
        st.session_state[name_key] = ""
    st.toast(f"Added to my scenarios: {rec['name']}")


def load_my_scenario(uid: str):
    rec = next((r for r in st.session_state.my_scn if r["id"] == uid), None)
    if rec is None:
        return
    apply_params_to_state(ChromatogramParameters.from_dict(rec["params"]),
                          IntegrationSettings(**{k: v for k, v in rec["settings"].items()
                                                 if k in IntegrationSettings.__dataclass_fields__}))
    st.session_state.main_method = SPLIT_LABELS[rec.get("split", SPLIT_AUTO)]
    if rec.get("split") == SPLIT_MANUAL:
        st.session_state.pending_manual = rec["manual_time"]
    st.session_state.active_scenario = None
    st.session_state.from_mc_sim = None
    st.session_state.my_loaded = uid
    st.session_state.my_nav = next(i for i, r in enumerate(st.session_state.my_scn) if r["id"] == uid)
    _touch()


def nav_my(step: int):
    n = len(st.session_state.my_scn)
    if n:
        st.session_state.my_nav = (int(st.session_state.get("my_nav", 0)) + step) % n
        load_my_scenario(st.session_state.my_scn[st.session_state.my_nav]["id"])


def on_my_select():
    i = st.session_state.my_nav
    if 0 <= i < len(st.session_state.my_scn):
        load_my_scenario(st.session_state.my_scn[i]["id"])


def move_my(uid: str, step: int):
    L = st.session_state.my_scn
    i = next(k for k, r in enumerate(L) if r["id"] == uid)
    j = i + step
    if 0 <= j < len(L):
        L[i], L[j] = L[j], L[i]


def delete_my(uid: str):
    st.session_state.my_scn = [r for r in st.session_state.my_scn if r["id"] != uid]
    st.session_state.cmp_sel = [x for x in st.session_state.get("cmp_sel", []) if x != f"my:{uid}"]
    st.session_state.my_nav = 0


def rename_my(uid: str):
    new = st.session_state.get(f"myname_{uid}", "").strip()
    for r in st.session_state.my_scn:
        if r["id"] == uid and new:
            r["name"] = new


def clear_my():
    st.session_state.my_scn = []
    st.session_state.cmp_sel = [x for x in st.session_state.get("cmp_sel", []) if not x.startswith("my:")]


def import_my(recs: list, replace: bool):
    for r in recs:
        r["id"] = _new_id()
    if replace:
        clear_my()
    st.session_state.my_scn.extend(recs)
    st.session_state.cmp_sel = list(st.session_state.get("cmp_sel", [])) + [f"my:{r['id']}" for r in recs]


def reset_parameters():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.active_scenario = None
    st.session_state.from_mc_sim = None
    st.session_state.manual_td = None


# ----- peak widths: independent, equal or locked ratio -----------------------
W_MIN, W_MAX = 0.02, 0.50
LINK_IND, LINK_EQ, LINK_RATIO = "Independent", "Equal", "Locked ratio"


def _clampw(v):
    return float(np.clip(round(float(v), 3), W_MIN, W_MAX))


def _apply_link(changed):
    """Propagate a width change according to the link mode."""
    s = st.session_state
    if s.w_link == LINK_EQ:
        if changed == 1:
            s.p_fwhm2 = s.p_fwhm1
        else:
            s.p_fwhm1 = s.p_fwhm2
    elif s.w_link == LINK_RATIO:
        rho = float(s.w_ratio)
        if changed == 1:
            f2 = s.p_fwhm1 * rho
            if not W_MIN <= f2 <= W_MAX:
                f2 = _clampw(f2)
                s.p_fwhm1 = _clampw(f2 / rho)
            s.p_fwhm2 = _clampw(f2)
        else:
            f1 = s.p_fwhm2 / rho
            if not W_MIN <= f1 <= W_MAX:
                f1 = _clampw(f1)
                s.p_fwhm2 = _clampw(f1 * rho)
            s.p_fwhm1 = _clampw(f1)
    _touch()


def on_link_change():
    s = st.session_state
    if s.w_link == LINK_EQ:
        s.p_fwhm2 = s.p_fwhm1
    elif s.w_link == LINK_RATIO:
        s.w_ratio = float(s.p_fwhm2) / float(s.p_fwhm1)
    _touch()


def scale_both_widths(f):
    """Multiply both widths by f (clipped so that the ratio is preserved)."""
    s = st.session_state
    f1, f2 = float(s.p_fwhm1), float(s.p_fwhm2)
    f = float(np.clip(f, max(W_MIN / f1, W_MIN / f2), min(W_MAX / f1, W_MAX / f2)))
    s.p_fwhm1, s.p_fwhm2 = _clampw(f1 * f), _clampw(f2 * f)
    if s.w_link == LINK_RATIO:
        s.w_ratio = s.p_fwhm2 / s.p_fwhm1 if abs(s.p_fwhm2 / s.p_fwhm1 - s.w_ratio) > 0.02 else s.w_ratio
    _touch()


def sync_link_with_widths():
    """After widths were set programmatically, keep the link mode consistent."""
    s = st.session_state
    if s.w_link == LINK_EQ and abs(s.p_fwhm1 - s.p_fwhm2) > 1e-12:
        s.w_link = LINK_IND
    elif s.w_link == LINK_RATIO:
        s.w_ratio = float(s.p_fwhm2) / float(s.p_fwhm1)


def apply_scenario(i):
    i = int(i) % len(SCENARIOS)
    sc = SCENARIOS[i]
    set_param("p_area1", sc["p1_area_pct"])
    set_param("p_target_rs", sc["target_resolution"])
    st.session_state.p_sym2 = sc["symmetry2"]
    st.session_state.p_rt_mode = MODE_TARGET
    st.session_state.scn_select = i
    st.session_state.active_scenario = i
    st.session_state.from_mc_sim = None


def nav_scenario(step):
    cur = st.session_state.active_scenario
    apply_scenario(0 if cur is None and step > 0 else (len(SCENARIOS) - 1 if cur is None else cur + step))


def on_select_scenario():
    apply_scenario(st.session_state.scn_select)


def set_rs_preset(v):
    set_param("p_target_rs", v)
    st.session_state.p_rt_mode = MODE_TARGET
    _touch()


def on_mode_change():
    """Keep the chromatogram continuous when switching retention mode."""
    s = st.session_state
    p = params_from_state()
    if s.p_rt_mode == MODE_FIXED:
        s.p_t2 = round(p.copy(rt_mode=RT_MODE_TARGET).effective_t2(), 4)
    else:
        rs = p.copy(rt_mode=RT_MODE_FIXED).nominal_resolution()
        set_param("p_target_rs", round(max(0.3, min(3.0, rs)), 4))
    _touch()


TAILING_BY_LABEL = {v: k for k, v in TAILING_LABELS.items()}


def params_from_state() -> ChromatogramParameters:
    s = st.session_state
    return ChromatogramParameters(
        p1_area_pct=float(s.p_area1), total_area=float(s.p_total_area), t1=float(s.p_t1),
        fwhm1=float(s.p_fwhm1), fwhm2=float(s.p_fwhm2), symmetry2=float(s.p_sym2), symmetry1=1.0,
        rt_mode=RT_MODE_TARGET if s.p_rt_mode == MODE_TARGET else RT_MODE_FIXED,
        target_resolution=float(s.p_target_rs), t2=float(s.p_t2), dt=float(s.p_dt),
        auto_range=bool(s.p_auto_range), range_margin_fwhm=float(s.p_margin),
        t_start=float(s.p_t_start), t_end=float(s.p_t_end), baseline_offset=float(s.p_baseline),
        noise_sd=float(s.p_noise_sd) if s.p_noise_on else 0.0, noise_seed=int(s.p_noise_seed),
        tailing_mode=TAILING_BY_LABEL.get(s.p_tailing, TAILING_CONSTANT_FWHM))


def settings_from_state() -> IntegrationSettings:
    s = st.session_state
    return IntegrationSettings(
        baseline_model=s.s_baseline_model, noise_k=float(s.s_noise_k), smoothing_fraction=float(s.s_smooth),
        valley_min_depth_rel=float(s.s_valley) / 100, shoulder_min_depth_rel=float(s.s_shoulder) / 100,
        shoulder_min_slope_rel=float(s.s_shoulder_slope) / 100, min_peak_height_rel=float(s.s_min_peak) / 100,
        limit_threshold_rel=float(s.s_limit) / 100)


def apply_params_to_state(p: ChromatogramParameters, s: IntegrationSettings | None = None):
    set_param("p_area1", float(p.p1_area_pct))
    set_param("p_target_rs", float(p.target_resolution))
    st.session_state.update({
        "p_t1": p.t1, "p_fwhm1": _clampw(p.fwhm1), "p_fwhm2": _clampw(p.fwhm2), "p_sym2": p.symmetry2,
        "p_rt_mode": MODE_TARGET if p.rt_mode == RT_MODE_TARGET else MODE_FIXED, "p_t2": p.effective_t2(),
        "p_total_area": p.total_area, "p_dt": p.dt, "p_auto_range": p.auto_range,
        "p_margin": p.range_margin_fwhm, "p_t_start": p.t_start, "p_t_end": p.t_end,
        "p_baseline": p.baseline_offset, "p_noise_on": p.noise_sd > 0,
        "p_noise_sd": p.noise_sd if p.noise_sd > 0 else st.session_state.p_noise_sd,
        "p_noise_seed": p.noise_seed,
        "p_tailing": TAILING_LABELS.get(p.tailing_mode, TAILING_LABELS[TAILING_CONSTANT_FWHM])})
    sync_link_with_widths()
    if s is not None:
        st.session_state.update({
            "s_baseline_model": s.baseline_model, "s_noise_k": s.noise_k, "s_smooth": s.smoothing_fraction,
            "s_valley": s.valley_min_depth_rel * 100, "s_shoulder": s.shoulder_min_depth_rel * 100,
            "s_shoulder_slope": s.shoulder_min_slope_rel * 100, "s_min_peak": s.min_peak_height_rel * 100,
            "s_limit": s.limit_threshold_rel * 100})


def scenario_status():
    """(label, modified?) of the parameters currently in the panel."""
    i = st.session_state.active_scenario
    if i is None:
        return None, False
    sc = SCENARIOS[i]
    s = st.session_state
    same = (abs(s.p_area1 - sc["p1_area_pct"]) < 1e-9 and abs(s.p_sym2 - sc["symmetry2"]) < 1e-9
            and abs(s.p_target_rs - sc["target_resolution"]) < 1e-9 and s.p_rt_mode == MODE_TARGET)
    return sc, not same


def current_label():
    if st.session_state.from_mc_sim is not None:
        return f"Monte Carlo simulation #{st.session_state.from_mc_sim}"
    sc, modified = scenario_status()
    if sc is None:
        return "Custom parameters"
    return f"{sc['id']} (modified)" if modified else sc["label"]


def chip(label):
    cls = {"Valley": "chip-valley", "Shoulder": "chip-shoulder"}.get(label, "chip-non")
    return f"<span class='chip {cls}'>{label}</span>"


def fmt(v, nd=4, unit=""):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{nd}f}{unit}"


def show_plot(fig, key, config=None, on_click=None):
    """Render a Plotly figure. ``on_click``: callback for a point click (selection_mode='points')."""
    if on_click is None:
        st.plotly_chart(fig, width="stretch", theme=None, key=key, config=config or viz.PLOTLY_CONFIG)
        return
    # a click selects a point; keep every visible trace at full opacity (no dimming of unselected points)
    for tr in fig.data:
        if tr.type == "scatter" and tr.name != viz.CLICK_LAYER:
            tr.update(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    if fig.layout.dragmode is None:
        fig.update_layout(dragmode="zoom")      # keep box-zoom as the drag action (Streamlit defaults to pan)
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config=config or viz.PLOTLY_CONFIG,
                    on_select=on_click, selection_mode="points")


def clicked_x(chart_key):
    """Retention time of the last clicked point of a chart (None if no click)."""
    ev = st.session_state.get(chart_key)
    try:
        pts = ev["selection"]["points"]
    except (KeyError, TypeError):
        return None
    for p in pts or []:
        x = p.get("x")
        if isinstance(x, (int, float)) and np.isfinite(x):
            return float(x)
    return None


# ---------------------------------------------------------------------------
# Sidebar - parameter control panel
# ---------------------------------------------------------------------------
def synced(container, label, key, fmt_="%.2f", help_=None):
    lo, hi, step = SYNCED[key]
    container.slider(label, lo, hi, step=step, key=key + "__sl", on_change=_from_slider, args=(key,), help=help_)
    container.number_input(f"{label} (exact value)", lo, hi, step=step, key=key, format=fmt_,
                           on_change=_from_number, args=(key,), label_visibility="collapsed")


with st.sidebar:
    st.markdown("### Parameter panel")
    sc, modified = scenario_status()
    if st.session_state.from_mc_sim is not None:
        st.info(f"Loaded **Monte Carlo simulation #{st.session_state.from_mc_sim}**")
    elif sc is not None:
        st.markdown(f"Scenario **{sc['id']}**" + (" · <span class='small-note'>modified</span>" if modified else ""),
                    unsafe_allow_html=True)
    else:
        st.markdown("Custom parameters")
    c1, c2 = st.columns(2)
    c1.button("◀ Scenario", on_click=nav_scenario, args=(-1,), width="stretch", help="Previous predefined scenario")
    c2.button("Scenario ▶", on_click=nav_scenario, args=(1,), width="stretch", help="Next predefined scenario")
    st.button("Reset parameters", on_click=reset_parameters, width="stretch", type="primary")
    st.button("➕ Add to my scenarios", on_click=add_my_scenario, width="stretch", key="add_my_sidebar",
              help="Save the current parameters and split method (automatic/manual dropline or skim) to *My "
                   "scenarios* in the Scenario Comparison tab, and add them to the comparison.")

    with st.expander("Peak 1 · Gaussian", expanded=True):
        synced(st, "Peak 1 theoretical area (%)", "p_area1", "%.4f")
        st.number_input("Retention time t₁ (min)", 0.5, 100.0, step=0.05, key="p_t1", format="%.4f", on_change=_touch)
        st.caption("Shape: Gaussian · symmetry factor As₁ = 1.00 (fixed) · width: see *Peak widths*")

    with st.expander("Peak 2 · bi-Gaussian", expanded=True):
        st.markdown(f"Peak 2 theoretical area: **{100 - st.session_state.p_area1:.4f} %** "
                    "<span class='small-note'>(100 % − peak 1)</span>", unsafe_allow_html=True)
        st.slider("Peak 2 symmetry factor As₂", 0.7, 1.4, step=0.1, key="p_sym2", format="%.1f", on_change=_touch,
                  help="Ph. Eur./USP symmetry factor As = W₀.₀₅/(2d). 1.0 = symmetric, <1 fronting, >1 tailing. "
                       "Model: σ_trailing/σ_leading = 2·As − 1.")
        r = float(symmetry_to_sigma_ratio(st.session_state.p_sym2))
        kind = "symmetric" if abs(st.session_state.p_sym2 - 1) < 1e-9 else (
            "fronting" if st.session_state.p_sym2 < 1 else "tailing")
        st.caption(f"{kind} · σ_trailing/σ_leading = b/a(10 %) = {r:.2f}")
        st.segmented_control(
            "Tailing convention", list(TAILING_LABELS.values()), key="p_tailing", required=True, on_change=_touch,
            help="How As₂ changes peak 2. Constant FWHM: the entered FWHM₂ is kept and As only moves width from "
                 "one side to the other, so half-height Rs does not change with As. Constant leading half-width: "
                 "the front of the peak is kept and only the tail grows; the actual FWHM₂ becomes FWHM₂ × As₂ "
                 "and Rs falls as tailing increases. The Monte Carlo always uses constant FWHM.")
        if st.session_state.p_tailing == TAILING_LABELS[TAILING_CONSTANT_LEADING]:
            st.caption(f"Actual FWHM₂ = FWHM₂ × As₂ = {st.session_state.p_fwhm2 * st.session_state.p_sym2:.4f} min "
                       "(the width slider sets the symmetric-equivalent FWHM)")

    with st.expander("Peak widths (FWHM)", expanded=True):
        st.segmented_control("Width link", [LINK_IND, LINK_EQ, LINK_RATIO], key="w_link", required=True,
                             on_change=on_link_change,
                             help="Independent: each slider moves one peak. Equal: both peaks always have the "
                                  "same width. Locked ratio: moving either slider scales both, keeping "
                                  "FWHM₂/FWHM₁ constant.")
        st.slider("Peak 1 width, FWHM₁ (min)", W_MIN, W_MAX, step=0.001, key="p_fwhm1", format="%.3f",
                  on_change=_apply_link, args=(1,))
        st.slider("Peak 2 width, FWHM₂ (min)", W_MIN, W_MAX, step=0.001, key="p_fwhm2", format="%.3f",
                  on_change=_apply_link, args=(2,), disabled=st.session_state.w_link == LINK_EQ)
        st.caption("Scale both widths")
        bc = st.columns(2)
        for j, f in enumerate((0.8, 1.25, 0.9, 1.1)):
            bc[j % 2].button(f"× {f:g}", key=f"wscale_{f}", on_click=scale_both_widths, args=(f,), width="stretch",
                             help=f"Multiply both FWHM by {f:g}")
        ratio_now = st.session_state.p_fwhm2 / st.session_state.p_fwhm1
        st.caption(f"FWHM₂/FWHM₁ = {ratio_now:.3f}" + (" (locked)" if st.session_state.w_link == LINK_RATIO else "")
                   + (" · target-resolution mode: t₂ follows the widths, Rs is kept"
                      if st.session_state.p_rt_mode == MODE_TARGET else
                      " · fixed retention times: Rs changes with the widths"))

    with st.expander("Retention & resolution", expanded=True):
        st.radio("Retention mode", [MODE_TARGET, MODE_FIXED], key="p_rt_mode", on_change=on_mode_change)
        if st.session_state.p_rt_mode == MODE_TARGET:
            synced(st, "Target resolution Rs", "p_target_rs", "%.4f")
            st.caption("Presets")
            cols = st.columns(3)
            for j, v in enumerate(RS_PRESETS):
                cols[j % 3].button(f"{v:.1f}", key=f"rs_{v}", on_click=set_rs_preset, args=(v,), width="stretch")
            t2_now = st.session_state.p_t1 + float(separation_for_resolution(
                st.session_state.p_target_rs, st.session_state.p_fwhm1, st.session_state.p_fwhm2))
            st.caption(f"Computed t₂ = {t2_now:.4f} min")
        else:
            st.number_input("Retention time t₂ (min)", 0.5, 100.0, step=0.01, key="p_t2", format="%.4f",
                            on_change=_touch)
            rs_now = float(resolution_from_times(st.session_state.p_t1, st.session_state.p_fwhm1,
                                                 st.session_state.p_t2, st.session_state.p_fwhm2))
            st.caption(f"Resolution from retention times and widths: Rs = {rs_now:.4f}")

    with st.expander("Acquisition & signal", expanded=False):
        st.number_input("Total theoretical area (mAU·min)", 1.0, 10000.0, step=10.0, key="p_total_area",
                        on_change=_touch)
        st.number_input("Sampling interval (min)", 0.0002, 0.05, step=0.0005, key="p_dt", format="%.4f",
                        on_change=_touch)
        st.caption(f"{min(st.session_state.p_fwhm1, st.session_state.p_fwhm2) / st.session_state.p_dt:.0f} "
                   "points per FWHM (narrower peak)")
        st.checkbox("Automatic time range", key="p_auto_range", on_change=_touch)
        if st.session_state.p_auto_range:
            st.slider("Margin around peaks (× FWHM)", 6.0, 40.0, step=1.0, key="p_margin", on_change=_touch)
        else:
            c1, c2 = st.columns(2)
            c1.number_input("Start (min)", 0.0, 100.0, step=0.1, key="p_t_start", format="%.3f", on_change=_touch)
            c2.number_input("End (min)", 0.1, 200.0, step=0.1, key="p_t_end", format="%.3f", on_change=_touch)
        st.number_input("Baseline offset (mAU)", -1000.0, 1000.0, step=1.0, key="p_baseline", on_change=_touch)
        st.toggle("Add Gaussian noise", key="p_noise_on", on_change=_touch)
        if st.session_state.p_noise_on:
            c1, c2 = st.columns(2)
            c1.number_input("Noise SD (mAU)", 0.0, 100.0, step=0.1, key="p_noise_sd", on_change=_touch)
            c2.number_input("Noise seed", 0, 10**9, step=1, key="p_noise_seed", on_change=_touch)

    with st.expander("Integration thresholds (advanced)", expanded=False):
        st.caption("Documented detection criteria. The integrator only sees the recorded signal.")
        st.selectbox("Baseline model", ["flat", "linear"], key="s_baseline_model")
        st.number_input("Noise significance factor k (× robust SD)", 1.0, 20.0, step=0.5, key="s_noise_k")
        st.number_input("Savitzky–Golay window (× estimated FWHM)", 0.05, 1.0, step=0.05, key="s_smooth")
        st.number_input("Valley: minimum dip (% of smaller maximum)", 0.0, 50.0, step=0.05, key="s_valley",
                        format="%.3f")
        st.number_input("Shoulder: minimum slope-dip depth (% of smaller slope maximum)", 0.1, 90.0, step=0.5,
                        key="s_shoulder", format="%.2f")
        st.number_input("Shoulder: minimum slope maximum (% of flank slope maximum)", 0.0, 50.0, step=0.1,
                        key="s_shoulder_slope", format="%.3f")
        st.number_input("Second maximum: minimum height (% of main maximum)", 0.0, 50.0, step=0.05,
                        key="s_min_peak", format="%.3f")
        st.number_input("Integration start/end threshold (% of main maximum)", 0.0, 5.0, step=0.005,
                        key="s_limit", format="%.4f")

    st.caption(f"v{APP_VERSION} · model-based simulation; not experimentally validated chromatographic behaviour.")

# ---------------------------------------------------------------------------
# Current simulation (single chromatogram, generated on demand)
# ---------------------------------------------------------------------------
PARAMS = params_from_state()
SETTINGS = settings_from_state()
PROBLEMS = PARAMS.validate()
RESULT = None
if not PROBLEMS:
    try:
        RESULT = simulate(PARAMS, SETTINGS, label=current_label())
    except Exception as exc:  # pragma: no cover - defensive UI guard
        PROBLEMS = [f"Simulation failed: {exc}"]

# Previous chromatogram (C2): remember the last result whenever the inputs change
PREV = None
if RESULT is not None:
    _key = json.dumps([PARAMS.to_dict(), SETTINGS.to_dict()], sort_keys=True, default=str)
    _h = st.session_state.get("hist")
    if _h is None:
        st.session_state.hist = {"key": _key, "res": RESULT, "prev": None}
    elif _h["key"] != _key:
        st.session_state.hist = {"key": _key, "res": RESULT, "prev": _h["res"]}
    PREV = st.session_state.hist["prev"]

st.markdown("## Chromatogram Integration Explorer")
st.caption("Two-component chromatogram simulation · perpendicular-dropline integration · area transfer analysis")

tabs = st.tabs(["Interactive Explorer", "Scenario Comparison", "Peak Width & Resolution", "Animation",
                "Method Development", "Monte Carlo Simulation", "Statistical Analysis", "Model & Methods"])
TAB_EXPLORER, TAB_SCN, TAB_WIDTH, TAB_ANIM, TAB_DEV, TAB_MC, TAB_STATS, TAB_MODEL = tabs


# ---------------------------------------------------------------------------
# Tab 1 - Interactive explorer
# ---------------------------------------------------------------------------
def metrics_row(r, skim=None):
    b, ig = r.balance, r.integ
    cols = st.columns([1.15, 1, 1, 1, 1, 1.15])
    label = METHOD_LABELS[skim.method] if skim is not None else ig.status_label
    with cols[0]:
        st.markdown("<div class='small-note'>Integration</div>" + chip(ig.status_label)
                    + (chip(label) if skim is not None else ""), unsafe_allow_html=True)
        st.markdown(f"<div class='small-note'>{r.label}</div>", unsafe_allow_html=True)
    tgt = PARAMS.nominal_resolution()
    kw = dict(delta_color="off", delta_arrow="off")
    cols[1].metric("Actual Rs", fmt(r.actual_rs, 3), delta=f"nominal {tgt:.3f}", **kw,
                   help="Half-height resolution re-measured on the generated individual profiles "
                        "(nominal = value implied by the parameters).")
    if skim is not None:
        ip1, ip2 = skim.pct1, skim.pct2
        bias1, bias2 = ip1 - b.theo_pct1, ip2 - b.theo_pct2
    else:
        ip1, bias1, bias2 = b.int_pct1, b.bias1, b.bias2
    cols[2].metric("Peak 1 integrated", fmt(ip1, 3, " %"), delta=f"theoretical {b.theo_pct1:.3f} %", **kw,
                   help="Integrated % area (normalised to the integrated total) vs theoretical % area.")

    def word(x):
        if not np.isfinite(x):
            return "n/a"
        return "no bias" if abs(x) < 0.005 else ("underestimated" if x < 0 else "overestimated")

    cols[3].metric("Peak 1 bias", fmt(bias1, 4, " pp"), delta=word(bias1), **kw,
                   help="Integrated % − theoretical %. Negative: peak 1 underestimated (missing area); positive: overestimated.")
    cols[4].metric("Peak 2 bias", fmt(bias2, 4, " pp"), delta=word(bias2), **kw,
                   help="Integrated % − theoretical %. Negative: peak 2 underestimated (missing area); positive: overestimated.")
    if skim is not None:
        cols[5].metric(f"Rider = peak {skim.rider}", fmt(100 * skim.rider_area / skim.total_area, 4, " %"),
                       delta=f"{skim.rider_area:.4f} mAU·min", **kw,
                       help="The rider is the component without the tallest maximum; its area is the signal "
                            "above the skim line.")
    else:
        cols[5].metric("Net transfer P1 → P2", fmt(b.pct_of_total(b.net_transfer_1_to_2), 4, " %"),
                       delta=f"{fmt(b.net_transfer_1_to_2, 4)} mAU·min", **kw,
                       help="(P1 signal assigned to P2) − (P2 signal assigned to P1), as % of total theoretical area.")


LAYERS = ["Peak 1 profile", "Peak 2 profile", "Combined signal", "Baseline", "Dropline",
          "Integrated areas", "Gain/loss regions", "Detected maxima", "Previous chromatogram",
          "Zero-bias reference", "Noise-free signal"]
LAYER_DEFAULT = LAYERS[:9]
M_AUTO, M_MANUAL = "Automatic dropline", "Manual dropline"
M_TANGENT, M_EXP = METHOD_LABELS[METHOD_TANGENT], METHOD_LABELS[METHOD_EXPONENTIAL]
SPLIT_OPTIONS = [M_AUTO, M_MANUAL, M_TANGENT, M_EXP]


def manual_bounds(r):
    t = r.chrom.t
    lo = r.integ.start_time if np.isfinite(r.integ.start_time) else float(t[0])
    hi = r.integ.end_time if np.isfinite(r.integ.end_time) else float(t[-1])
    step = 10.0 ** np.floor(np.log10(r.chrom.dt / 10.0))
    return float(lo), float(hi), float(step)


def default_manual_time(r):
    if r.integ.integrable:
        return r.integ.drop_time
    if np.isfinite(r.zero_bias_time):
        return r.zero_bias_time
    return r.integ.main_apex_time


def _snap_td(v, r):
    lo, hi, step = manual_bounds(r)
    return float(np.clip(round(round(float(v) / step) * step, 8), lo, hi))


def set_manual(v):
    st.session_state.manual_td = _snap_td(v, RESULT)


def place_dropline_from_click(chart_key):
    """Chart click callback: switch to the manual dropline and put it at the clicked time."""
    x = clicked_x(chart_key)
    if x is None or RESULT is None:
        return
    st.session_state.main_method = M_MANUAL
    st.session_state.manual_td = _snap_td(x, RESULT)
    # the click belongs to the current chromatogram: do not reset it to the automatic position
    st.session_state.manual_for = st.session_state.hist["key"]


def delta_line(prev, cur, cur_skim=None):
    """One-line summary of what changed since the previous chromatogram."""
    def pct(r):
        return r.balance.int_pct1
    parts = []
    if prev.integ.integrable and cur.integ.integrable:
        d = cur.integ.drop_time - prev.integ.drop_time
        parts.append(f"dropline {prev.integ.drop_time:.4f} → {cur.integ.drop_time:.4f} min (Δ {d:+.4f})")
    elif prev.integ.status_label != cur.integ.status_label:
        parts.append(f"integration {prev.integ.status_label} → {cur.integ.status_label}")
    parts.append(f"P1 integrated {fmt(pct(prev), 3, ' %')} → {fmt(pct(cur), 3, ' %')}")
    parts.append(f"P1 bias {fmt(prev.balance.bias1, 4)} → {fmt(cur.balance.bias1, 4)} pp")
    parts.append(f"Rs {fmt(prev.actual_rs, 3)} → {fmt(cur.actual_rs, 3)}")
    return "Since the previous chromatogram (automatic dropline): " + " · ".join(parts)


def full_results_table(r_auto, shown, skims, method_tab, manual=None):
    """Result table of the displayed split + method comparison + suitability (CSV export)."""
    tab = shown.table()
    rows = []
    for _, m in method_tab.iterrows():
        rows += [("Methods", f"{m['Method']}: P1 integrated %", m["P1 integrated (%)"], "%"),
                 ("Methods", f"{m['Method']}: P1 bias", m["P1 bias (pp)"], "percentage points"),
                 ("Methods", f"{m['Method']}: split", m["Split"], "")]
    pv = peak_to_valley(r_auto.integ)
    sn = signal_to_noise(r_auto.chrom)
    rows += [("Suitability", "Peak-to-valley ratio p/v", pv["p_v"], "-"),
             ("Suitability", "S/N peak 1 (2H/h, simulated blank over 5 × FWHM)", sn["sn1"], "-"),
             ("Suitability", "S/N peak 2", sn["sn2"], "-"),
             ("Suitability", "Peak 1 level at S/N = 3", sn["lod_pct1"], "%"),
             ("Suitability", "Peak 1 level at S/N = 10", sn["loq_pct1"], "%"),
             ("Suitability", "Peak 2 level at S/N = 3", sn["lod_pct2"], "%"),
             ("Suitability", "Peak 2 level at S/N = 10", sn["loq_pct2"], "%")]
    return pd.concat([tab, pd.DataFrame(rows, columns=tab.columns)], ignore_index=True)


def gain_loss_table(b):
    rows = {
        "Theoretical area (mAU·min)": [b.theo_area1, b.theo_area2],
        "Integrated area (mAU·min)": [b.int_area1, b.int_area2],
        "Area gained from other peak": [b.gained1, b.gained2],
        "Area lost to other peak": [b.lost1, b.lost2],
        "Outside integration limits": [b.outside1, b.outside2],
        "Baseline / noise residual": [b.residual1, b.residual2],
        "Net area difference (integrated − theoretical)": [b.int_area1 - b.theo_area1, b.int_area2 - b.theo_area2],
        "Theoretical % area": [b.theo_pct1, b.theo_pct2],
        "Integrated % area": [b.int_pct1, b.int_pct2],
        "% area bias (int − theo, pp)": [b.bias1, b.bias2],
    }
    return pd.DataFrame(rows, index=["Peak 1", "Peak 2"]).T


with TAB_EXPLORER:
    if PROBLEMS:
        for p in PROBLEMS:
            st.error(p)
    else:
        r_auto = RESULT
        st.session_state.setdefault("main_method", M_AUTO)
        mcol, ncol, acol = st.columns([3.2, 1.7, 1.3])
        with acol.popover("➕ Add to my scenarios", width="stretch"):
            st.text_input("Name (optional)", key="my_name_explorer", placeholder="automatic name if empty")
            st.button("Add", key="add_my_explorer", on_click=add_my_scenario, args=("my_name_explorer",),
                      type="primary", width="stretch")
            st.caption("Saves the panel parameters, integration thresholds and the split method shown "
                       "(with the manual dropline position) for the Scenario Comparison tab.")
        method = mcol.segmented_control(
            "Split method shown", SPLIT_OPTIONS, key="main_method", required=True,
            help="Automatic dropline: the integrator's decision. Manual dropline: move the boundary yourself "
                 "(what-if). Tangent / exponential skim: the smaller peak (rider) is cut off the larger one by "
                 "a line or exponential curve from the same separation point.") or M_AUTO
        skims = skim_results(r_auto)
        skim = None
        shown = r_auto
        if method in (M_TANGENT, M_EXP):
            if r_auto.integ.integrable:
                skim = skims[METHOD_TANGENT if method == M_TANGENT else METHOD_EXPONENTIAL]
            else:
                ncol.warning("Non-integrable: a skim needs a separation point. Showing the automatic result.")
        manual = None
        if method == M_MANUAL:
            lo, hi, step = manual_bounds(r_auto)
            cur_td = st.session_state.get("manual_td")
            hkey = st.session_state.hist["key"]
            if st.session_state.get("pending_manual") is not None:      # loaded from a saved scenario
                cur_td = st.session_state.pop("pending_manual")
                st.session_state.manual_for = hkey
            if st.session_state.get("manual_for") != hkey and not st.session_state.get("manual_keep", False):
                cur_td = None          # parameters changed: start again from the automatic dropline
            st.session_state.manual_for = hkey
            if cur_td is None or not lo <= cur_td <= hi:
                cur_td = default_manual_time(r_auto)
            # re-assign every run: the slider identity changes with its range, which would otherwise reset it
            st.session_state.manual_td = _snap_td(cur_td, r_auto)
            m1, m2, m3 = st.columns([4, 1.2, 1.2])
            m1.slider("Manual dropline position (min)", lo, hi, step=step, key="manual_td", format="%.4f",
                      help="Baseline and integration limits stay those of the automatic integration.")
            m1.toggle("Keep this position when parameters change", key="manual_keep",
                      help="Off: the manual dropline restarts at the automatic dropline whenever the "
                           "chromatogram changes. On: it stays at the same retention time.")
            m2.button("Reset to automatic", width="stretch", on_click=set_manual,
                      args=(default_manual_time(r_auto),), disabled=not r_auto.integ.integrable)
            m3.button("Snap to zero-bias point", width="stretch", on_click=set_manual,
                      args=(r_auto.zero_bias_time,), disabled=not np.isfinite(r_auto.zero_bias_time),
                      help="Theoretical reference computed from the true profiles (unknown to an integrator).")
            manual = with_dropline(r_auto, float(st.session_state.manual_td))
            manual.label = r_auto.label
            shown = manual
        metrics_row(shown, skim)
        layers = st.pills("Display layers", LAYERS, selection_mode="multi", default=LAYER_DEFAULT, key="layers")
        oc2, oc3, _ = st.columns([3.2, 1.2, 2])
        zoom = oc2.segmented_control("Zoom preset", ["Peak cluster", "Dropline region", "Minor-peak detail (y × 10)",
                                             "Full window"], default="Peak cluster", key="zoom",
                                     required=True)
        zoom = zoom or "Peak cluster"
        oc3.write("")
        keep = oc3.toggle("Keep my zoom", value=True, key="keep_zoom",
                          help="Keep the current zoom/pan when parameters change. Double-click the chart to reset.")
        opt = viz.DisplayOptions(
            show_p1="Peak 1 profile" in layers, show_p2="Peak 2 profile" in layers,
            show_signal="Combined signal" in layers, show_baseline="Baseline" in layers,
            show_dropline="Dropline" in layers, show_integrated_fill="Integrated areas" in layers,
            show_gain_loss="Gain/loss regions" in layers, show_maxima="Detected maxima" in layers,
            show_zero_bias_ref="Zero-bias reference" in layers, show_noise_free="Noise-free signal" in layers,
            show_previous="Previous chromatogram" in layers,
            zoom=zoom, height=640,
            uirevision=zoom if keep else f"{zoom}-{hash(json.dumps(PARAMS.to_dict(), sort_keys=True))}")
        auto_ref = r_auto.integ.drop_time if (manual is not None and r_auto.integ.integrable) else None
        show_plot(viz.chromatogram_figure(shown, opt, skim=skim, previous=PREV, auto_drop_time=auto_ref,
                                          clickable=True),
                  "main_chart", on_click=lambda: place_dropline_from_click("main_chart"))
        ig = shown.integ
        if skim is not None:
            st.success(f"**{METHOD_LABELS[skim.method]}** — rider = peak {skim.rider} ({skim.side}); skim from "
                       f"the separation point at {skim.t_from:.4f} min ({r_auto.integ.status_label.lower()}) to the "
                       f"tangent point at {skim.t_to:.4f} min. {skim.note} "
                       f"Separation point found by the integrator: {r_auto.integ.explanation}")
        elif manual is not None:
            st.info(f"**Manual dropline (what-if).** {ig.explanation}")
        elif ig.integrable:
            st.success(f"**{ig.status_label} integration.** {ig.explanation}")
        else:
            st.warning(f"**Non-integrable.** {ig.explanation}")
        if PREV is not None and "Previous chromatogram" in layers:
            st.markdown(f"<span class='small-note'>{delta_line(PREV, r_auto)}</span>", unsafe_allow_html=True)
        st.markdown("<span class='small-note'><b>Click anywhere on the chromatogram to place a manual "
                    "dropline there</b> (the slider refines it) · "
                    "zoom: drag a box · pan: shift-drag or the pan tool · "
                    "scroll to zoom · double-click to reset · click legend entries to toggle traces · "
                    "camera icon saves a PNG.</span>", unsafe_allow_html=True)

        if manual is not None:
            st.markdown("#### Where should the dropline be?")
            scan_df = dropline_position_scan(r_auto.chrom, r_auto.integ)
            show_plot(viz.dropline_position_figure(
                scan_df, r_auto.integ.drop_time if r_auto.integ.integrable else None,
                manual.integ.drop_time, r_auto.zero_bias_time, clickable=True), "dl_scan",
                on_click=lambda: place_dropline_from_click("dl_scan"))
            st.caption("Click a point of the curve to move the dropline there. "
                       "Peak 1 bias for every possible dropline position between the integration limits (same "
                       "baseline and limits). The zero-bias position needs the true profiles and cannot be found "
                       "from the signal; it shows how far the integrator's choice is from an unbiased split. "
                       "Double-click the chart to see the whole curve.")

        # --- system suitability (B1) ------------------------------------------
        st.markdown("#### System suitability indicators")
        pv = peak_to_valley(r_auto.integ)
        sn = signal_to_noise(r_auto.chrom)

        def _num(v, d):
            return "∞" if (isinstance(v, float) and np.isinf(v)) else fmt(v, d)

        k1, k2, k3, k4, k5 = st.columns(5)
        kw = dict(delta_color="off", delta_arrow="off")
        k1.metric("Resolution Rs", fmt(r_auto.actual_rs, 3), delta="half height, profiles", **kw)
        k2.metric("Peak-to-valley p/v", _num(pv["p_v"], 2),
                  delta=("valley" if np.isfinite(pv["p_v"]) else (pv["p_v_note"].split(":")[0] or "—")), **kw,
                  help="Ph. Eur. 2.2.46: p/v = Hp/Hv, height of the minor peak over height of the lowest point "
                       "between the peaks (both above the estimated baseline). Defined for valley separations.")
        k3.metric("S/N peak 1", _num(sn["sn1"], 1),
                  delta=("noise-free" if not np.isfinite(sn["sn1"]) else f"S/N=10 at {sn['loq_pct1']:.3f} %"), **kw,
                  help="Ph. Eur. 2.2.46: S/N = 2H/h; h = peak-to-peak noise of a simulated blank over 5 × FWHM.")
        k4.metric("S/N peak 2", _num(sn["sn2"], 1),
                  delta=("noise-free" if not np.isfinite(sn["sn2"]) else f"S/N=10 at {sn['loq_pct2']:.3f} %"), **kw)
        with k5:
            with st.popover("Details", width="stretch"):
                st.dataframe(suitability_table(r_auto.integ, r_auto.chrom, r_auto.actual_rs), hide_index=True,
                             width="stretch")
                st.caption("The blank uses the same noise SD with an independent seed (noise seed + 7919). "
                           "Levels at S/N = 3/10 are the % areas of a peak of the same shape whose S/N would be "
                           "3 or 10 (LOD/LOQ-equivalent; linear detector assumed). Enable noise in "
                           "*Acquisition & signal* to obtain finite S/N.")

        st.markdown("#### Area gain / loss")
        b = shown.balance
        if skim is not None:
            st.info("The gain/loss decomposition applies to perpendicular splits (one boundary in time). A skim "
                    "assigns the signal below the skim line to the parent peak and above it to the rider, so it "
                    "is compared with the dropline in *Integration method comparison* below. Select "
                    "*Automatic dropline* or *Manual dropline* to see the gain/loss tables.")
        elif ig.integrable:
            g1, g2 = st.columns([1.05, 1])
            with g1:
                st.dataframe(gain_loss_table(b).style.format("{:.5f}"), width="stretch")
                ident = abs(b.lost1 - b.gained2) + abs(b.gained1 - b.lost2)
                st.markdown(
                    f"<span class='small-note'>Absolute areas are baseline-corrected signal areas (mAU·min). "
                    f"Percentages are normalised to the integrated total ({b.int_total:.4f} mAU·min). "
                    f"Single dropline identity: area lost by P1 = area gained by P2 "
                    f"({b.lost1:.6f} = {b.gained2:.6f}); |Δ| = {ident:.1e}.</span>", unsafe_allow_html=True)
                st.markdown("**Transfer matrix** · % of total theoretical area · rows = true origin of the signal")
                st.dataframe(transfer_matrix(b, True).style.format("{:.4f}"), width="stretch")
                st.markdown(
                    f"<span class='small-note'>P1 → P2 transferred: <b>{b.pct_of_total(b.lost1):.4f} %</b> · "
                    f"P2 → P1 transferred: <b>{b.pct_of_total(b.gained1):.4f} %</b> · "
                    f"bias explained by net transfer: {b.transfer_bias_pp:+.4f} pp; other contributions "
                    f"(truncation, baseline, noise, normalisation): {b.other_bias_pp:+.4f} pp.</span>",
                    unsafe_allow_html=True)
            with g2:
                show_plot(viz.percent_comparison_figure(b), "pct_bars")
                wf_peak = st.segmented_control("Waterfall for", ["Peak 1", "Peak 2"], default="Peak 1",
                                               key="wf_peak")
                show_plot(viz.waterfall_figure(b, 2 if wf_peak == "Peak 2" else 1), "waterfall")
        else:
            st.info("No areas are reported for a non-integrable chromatogram. Theoretical areas: "
                    f"P1 {b.theo_pct1:.3f} %, P2 {b.theo_pct2:.3f} %. Use *Manual dropline* to explore "
                    "what a forced split would give.")

        # --- method comparison (A1) ---------------------------------------------
        st.markdown("#### Integration method comparison")
        mtab = method_comparison(r_auto, skims, manual)
        if r_auto.integ.integrable:
            show_plot(viz.method_panels_figure(r_auto, skims), "method_panels")
        st.dataframe(mtab.style.format({"P1 integrated (%)": "{:.4f}", "P2 integrated (%)": "{:.4f}",
                                        "P1 bias (pp)": "{:+.4f}"}, na_rep="—"),
                     width="stretch", hide_index=True)
        st.caption("All methods use the same baseline, integration limits and separation point (valley minimum "
                   "or shoulder slope minimum); only the way the overlapping signal is shared differs. Tangent "
                   "skim: straight line from the separation point tangent to the rider's far side of the parent "
                   "signal; exponential skim: exponential curve, i.e. a straight tangent of ln(signal). The skim "
                   "line is drawn on the smoothed signal; areas use the recorded signal. Skims are conventionally "
                   "used for a small peak on the tail of a large one (trailing rider); a leading rider (front "
                   "skim) is shown for completeness.")
        if manual is None:
            with st.expander("Peak 1 bias versus dropline position (what-if)", expanded=False):
                scan_df = dropline_position_scan(r_auto.chrom, r_auto.integ)
                show_plot(viz.dropline_position_figure(
                    scan_df, r_auto.integ.drop_time if r_auto.integ.integrable else None, None,
                    r_auto.zero_bias_time, clickable=True), "dl_scan_exp",
                    on_click=lambda: place_dropline_from_click("dl_scan_exp"))
                st.caption("Click a point of the curve, or anywhere on the chromatogram, to place a manual dropline.")

        with st.expander("Derivative diagnostics (valley / shoulder detection)", expanded=False):
            ig = r_auto.integ
            st.markdown(
                f"Savitzky–Golay window **{ig.smoothing_window} points** (signal-estimated FWHM "
                f"{ig.fwhm_estimate:.4f} min) · estimated noise SD "
                f"{(f'{ig.noise_sd:.3g} mAU') if ig.noise_sd > 1e-9 else '≈ 0 (noise-free)'} · "
                f"valley depth {fmt(ig.valley_depth_rel * 100, 3, ' %')} · shoulder slope-dip depth "
                f"{fmt(ig.shoulder_depth_rel * 100, 2, ' %')} · curvature minima (d2) in cluster: {ig.curvature_lobes}")
            show_plot(viz.derivative_figure(r_auto), "deriv_chart")
            st.caption("A valley is a sign change of d1 between two maxima. A shoulder is a local minimum of the "
                       "slope magnitude on one flank (two slope maxima, d2 crossing zero twice); the dropline is "
                       "placed at that slope minimum. Dotted lines in the d1 panel: ± k × derivative noise SD.")

        with st.expander("Profile measurements and full result table", expanded=False):
            r = shown
            m1, m2 = r.meas["peak1"], r.meas["peak2"]
            mt = pd.DataFrame({
                "Peak 1": [m1["apex_time"], m1["height"], m1["fwhm"], m1["tangent_width"], m1["symmetry"],
                           m1["asym_b_a_10"], m1["area"]],
                "Peak 2": [m2["apex_time"], m2["height"], m2["fwhm"], m2["tangent_width"], m2["symmetry"],
                           m2["asym_b_a_10"], m2["area"]]},
                index=["Apex time (min)", "Height (mAU)", "FWHM (min)", "Tangent base width (min)",
                       "Symmetry factor As (5 %)", "Asymmetry b/a (10 %)", "Area in window (mAU·min)"])
            st.dataframe(mt.style.format("{:.5f}"), width="stretch")
            st.write(f"Actual resolution: half-height **{r.meas['rs_half_height']:.5f}**, tangent (USP) "
                     f"**{r.meas['rs_tangent']:.5f}** · nominal {PARAMS.nominal_resolution():.5f} · "
                     f"theoretical overlap {r.overlap['overlap_pct_of_p1']:.3f} % of P1 area · zero-bias "
                     f"partition time (reference only) {fmt(r.zero_bias_time, 5)} min")
            tab = full_results_table(r_auto, shown, skims, mtab, manual)
            tab["Value"] = tab["Value"].astype(str)
            st.dataframe(tab, width="stretch", hide_index=True)

        st.markdown("#### Export")
        e1, e2, e3, e4 = st.columns(4)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        e1.download_button("Chromatogram PNG",
                           data=lambda r=shown, opt=opt, sk=skim, pv_=PREV, ar=auto_ref:
                           viz.chromatogram_png(r, opt, skim=sk, previous=pv_, auto_drop_time=ar),
                           file_name=f"chromatogram_{stamp}.png", mime="image/png", on_click="ignore",
                           width="stretch")
        e2.download_button("Chromatogram data CSV",
                           data=lambda r=shown, sk=skims: chromatogram_dataframe(r, sk).to_csv(index=False).encode(),
                           file_name=f"chromatogram_data_{stamp}.csv", mime="text/csv", on_click="ignore",
                           width="stretch")
        e3.download_button("Parameters & results CSV",
                           data=lambda: full_results_table(r_auto, shown, skims, mtab, manual).to_csv(index=False).encode(),
                           file_name=f"scenario_results_{stamp}.csv", mime="text/csv", on_click="ignore",
                           width="stretch")
        e4.download_button("Traceability report TXT",
                           data=lambda: single_report(shown, method_table=mtab,
                                                      suitability=suitability_table(r_auto.integ, r_auto.chrom,
                                                                                    r_auto.actual_rs),
                                                      shown_method=(METHOD_LABELS[skim.method] if skim else
                                                                    ("Manual dropline" if manual else
                                                                     "Automatic dropline"))).encode("utf-8"),
                           file_name=f"traceability_{stamp}.txt", mime="text/plain", on_click="ignore",
                           width="stretch")


# ---------------------------------------------------------------------------
# Tab 2 - Scenario explorer and comparison
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=32)
def scenario_overview(base_dict, settings_dict):
    base = ChromatogramParameters(**base_dict)
    s = IntegrationSettings(**settings_dict)
    rows = []
    for sc in SCENARIOS:
        r = simulate(scenario_parameters(base, sc), s)
        rows.append({"ID": sc["id"], "P1 area (%)": sc["p1_area_pct"], "As₂": sc["symmetry2"],
                     "Target Rs": sc["target_resolution"], "Actual Rs": r.actual_rs,
                     "Integration": r.integ.status_label, "Integrated P1 (%)": r.balance.int_pct1,
                     "Integrated P2 (%)": r.balance.int_pct2, "P1 bias (pp)": r.balance.bias1,
                     "P1→P2 (% of total)": r.balance.pct_of_total(r.balance.lost1),
                     "P2→P1 (% of total)": r.balance.pct_of_total(r.balance.gained1)})
    return pd.DataFrame(rows)


def _my_by_id():
    return {r["id"]: r for r in st.session_state.my_scn}


def _cmp_label(opt):
    if opt.startswith("my:"):
        r = _my_by_id().get(opt[3:])
        return f"★ {r['name']}" if r else opt
    return opt


def _cmp_record(opt):
    """Scenario record of a comparison option (predefined scenarios use the panel's other inputs)."""
    if opt.startswith("my:"):
        return _my_by_id()[opt[3:]]
    sc = next(s for s in SCENARIOS if s["label"] == opt)
    return scenario_record(scenario_parameters(PARAMS, sc), SETTINGS, SPLIT_AUTO, name=sc["label"])


@st.cache_data(show_spinner=False, max_entries=128)
def cached_scenario(rec_json: str):
    rec = json.loads(rec_json)
    r, sk = simulate_scenario(rec)
    return r, sk


with TAB_SCN:
    st.markdown("#### Scenario explorer · 27 predefined conditions")
    st.markdown("<span class='small-note'>Scenarios set the peak 1 area (2, 5, 10 %), the peak 2 symmetry "
                "(0.8, 1.0, 1.2) and the target resolution (0.8, 1.0, 1.5). Peak widths, t₁, acquisition and "
                "integration settings come from the parameter panel. After loading a scenario, any parameter "
                "can be changed in the panel; the chromatogram is recalculated immediately.</span>",
                unsafe_allow_html=True)
    n1, n2, n3 = st.columns([1, 6, 1])
    n1.button("◀ Previous", on_click=nav_scenario, args=(-1,), width="stretch", key="prev2")
    n2.selectbox("Scenario", list(range(len(SCENARIOS))), format_func=lambda i: SCENARIOS[i]["label"],
                 key="scn_select", on_change=on_select_scenario, label_visibility="collapsed")
    n3.button("Next ▶", on_click=nav_scenario, args=(1,), width="stretch", key="next2")
    if st.session_state.active_scenario is None:
        st.info("Custom parameters are active. Select a scenario or use Previous/Next to load one.")
    if RESULT is not None:
        r = RESULT
        sc, modified = scenario_status()
        left, right = st.columns([1, 2.6])
        with left:
            title = sc["id"] if sc else "Custom"
            st.markdown(f"<div class='scn-card'><b>Current: {title}</b>"
                        + (" <span class='small-note'>(modified)</span>" if modified else "")
                        + f"<br>{chip(r.integ.status_label)}</div>", unsafe_allow_html=True)
            b = r.balance
            info = pd.DataFrame({"Value": [
                f"{PARAMS.p1_area_pct:.4f} %", f"{PARAMS.p2_area_pct:.4f} %", f"{PARAMS.symmetry2:.2f}",
                f"{PARAMS.nominal_resolution():.4f}", fmt(r.actual_rs, 4), f"{PARAMS.fwhm1:.3f} / {PARAMS.fwhm2:.3f} min",
                f"{PARAMS.t1:.4f} / {PARAMS.effective_t2():.4f} min", r.integ.status_label,
                fmt(b.int_pct1, 4, " %"), fmt(b.int_pct2, 4, " %"), fmt(b.bias1, 4, " pp"),
                fmt(b.pct_of_total(b.lost1), 4, " %"), fmt(b.pct_of_total(b.gained1), 4, " %")]},
                index=["Peak 1 theoretical area", "Peak 2 theoretical area", "Peak 2 symmetry As₂",
                       "Target / nominal Rs", "Actual Rs", "FWHM P1 / P2", "t₁ / t₂", "Integration type",
                       "Integrated P1", "Integrated P2", "Peak 1 bias", "P1 → P2 transfer", "P2 → P1 transfer"])
            st.dataframe(info, width="stretch")
        with right:
            show_plot(viz.chromatogram_figure(r, viz.DisplayOptions(height=470, uirevision="scn")), "scn_chart")

    with st.expander("All 27 scenarios with the current panel settings", expanded=False):
        base_dict = PARAMS.to_dict()
        ov = scenario_overview(base_dict, SETTINGS.to_dict())
        st.dataframe(ov.style.format({"Actual Rs": "{:.3f}", "Integrated P1 (%)": "{:.4f}",
                                      "Integrated P2 (%)": "{:.4f}", "P1 bias (pp)": "{:+.4f}",
                                      "P1→P2 (% of total)": "{:.4f}", "P2→P1 (% of total)": "{:.4f}"}, na_rep="—"),
                     width="stretch", hide_index=True, height=420)
        st.download_button("Download scenario table CSV", data=ov.to_csv(index=False).encode(),
                           file_name="scenario_overview.csv", mime="text/csv", on_click="ignore")

    st.divider()
    st.markdown("#### My scenarios")
    my = st.session_state.my_scn
    st.markdown("<span class='small-note'>Your own saved cases: complete parameter sets, integration thresholds "
                "and the split method (automatic or manual dropline, tangent or exponential skim). Add one with "
                "<b>➕ Add to my scenarios</b> in the sidebar or the Interactive Explorer. Loading a scenario puts "
                "it back into the parameter panel. Save the list to a file to keep it or share it.</span>",
                unsafe_allow_html=True)
    a1, a2, a3 = st.columns([3, 1.4, 1.2])
    a1.text_input("Name for the current parameters", key="my_name_tab", label_visibility="collapsed",
                  placeholder="Name for the current parameters (optional), e.g. Rs 1.0, wide peak 2")
    a2.button("➕ Add current parameters", on_click=add_my_scenario, args=("my_name_tab",), width="stretch",
              key="add_my_tab")
    a3.button("Clear all", on_click=clear_my, width="stretch", disabled=not my, key="clear_my")
    if my:
        st.session_state.setdefault("my_nav", 0)
        if not 0 <= st.session_state.my_nav < len(my):
            st.session_state.my_nav = 0
        m1, m2, m3 = st.columns([1, 6, 1])
        m1.button("◀ Previous", on_click=nav_my, args=(-1,), width="stretch", key="my_prev")
        m2.selectbox("My scenario", list(range(len(my))), key="my_nav", on_change=on_my_select,
                     format_func=lambda i: f"{i + 1}. {my[i]['name']} · {SPLIT_LABELS[my[i].get('split', SPLIT_AUTO)]}"
                     if i < len(my) else "", label_visibility="collapsed")
        m3.button("Next ▶", on_click=nav_my, args=(1,), width="stretch", key="my_next")
        loaded = st.session_state.get("my_loaded")
        if loaded in _my_by_id():
            rec = _my_by_id()[loaded]
            same = (rec["params"] == PARAMS.to_dict()
                    and rec["settings"] == json.loads(json.dumps(SETTINGS.to_dict(), default=str)))
            st.caption(f"Panel loaded from **{rec['name']}**" + ("" if same else " · *modified since loading*"))
        with st.expander(f"Manage my scenarios ({len(my)})", expanded=len(my) <= 6):
            for i, rec in enumerate(my):
                uid = rec["id"]
                st.session_state.setdefault(f"myname_{uid}", rec["name"])
                c = st.columns([4.2, 1.9, 0.6, 0.6, 0.9, 0.6])
                c[0].text_input("Name", key=f"myname_{uid}", on_change=rename_my, args=(uid,),
                                label_visibility="collapsed")
                split = SPLIT_LABELS[rec.get("split", SPLIT_AUTO)]
                if rec.get("split") == SPLIT_MANUAL:
                    split += f" @ {rec['manual_time']:.4f}"
                c[1].caption(split)
                c[2].button("↑", key=f"myup_{uid}", on_click=move_my, args=(uid, -1), disabled=i == 0,
                            help="Move up")
                c[3].button("↓", key=f"mydn_{uid}", on_click=move_my, args=(uid, 1), disabled=i == len(my) - 1,
                            help="Move down")
                c[4].button("Load", key=f"myld_{uid}", on_click=load_my_scenario, args=(uid,),
                            help="Put these parameters and this split method into the panel and the explorer")
                c[5].button("🗑", key=f"mydel_{uid}", on_click=delete_my, args=(uid,), help="Delete")
    f1, f2 = st.columns([1, 2])
    f1.download_button("Save my scenarios (JSON)", data=scenarios_to_json(
        [{k: v for k, v in r.items() if k != "id"} for r in my]).encode(),
        file_name="my_chromatogram_scenarios.json", mime="application/json", disabled=not my,
        on_click="ignore", width="stretch")
    with f2.popover("Load scenarios from a file", width="stretch"):
        up = st.file_uploader("Scenario file (.json)", type=["json"], key="my_upload")
        how = st.radio("When loading", ["Add to my scenarios", "Replace my scenarios"], key="my_import_mode",
                       horizontal=True)
        if up is not None:
            try:
                recs = scenarios_from_json(up.getvalue().decode("utf-8"))
                st.success(f"{len(recs)} scenario(s) read: " + ", ".join(r["name"] for r in recs[:5])
                           + (" …" if len(recs) > 5 else ""))
                st.button("Import", type="primary", on_click=import_my, args=(recs, how.startswith("Replace")),
                          key="my_import_btn")
            except (ValueError, UnicodeDecodeError) as exc:
                st.error(f"Cannot load this file: {exc}")

    st.divider()
    st.markdown("#### Side-by-side comparison")
    options = [s["label"] for s in SCENARIOS] + [f"my:{r['id']}" for r in my]
    st.session_state.setdefault("cmp_sel", [SCENARIOS[i]["label"] for i in (3, 4, 5)])
    st.session_state.cmp_sel = [x for x in st.session_state.cmp_sel if x in options]
    c1, c2, c3, c4 = st.columns([4, 1.4, 1, 1])
    c1.multiselect("Chromatograms to compare (★ = my scenarios, complete parameter sets with their split method; "
                   "predefined scenarios use the panel's widths, acquisition and thresholds)", options,
                   key="cmp_sel", format_func=_cmp_label)
    ncols = c2.number_input("Columns", 1, 4, value=2, step=1, key="cmp_cols")
    shared = c3.toggle("Shared axes", value=True, key="cmp_shared")
    fills = c4.toggle("Area fills", value=True, key="cmp_fills")
    q1, q2, _ = st.columns([1.3, 1.3, 3])
    q1.button("Compare all my scenarios", disabled=not my, width="stretch", key="cmp_all_my",
              on_click=lambda: st.session_state.update(cmp_sel=[f"my:{r['id']}" for r in st.session_state.my_scn]))
    q2.button("Clear selection", width="stretch", key="cmp_clear",
              on_click=lambda: st.session_state.update(cmp_sel=[]))
    sel = st.session_state.cmp_sel
    if len(sel) >= 1:
        recs = [_cmp_record(o) for o in sel]
        sims = []
        for o, rec in zip(sel, recs):
            r, sk = cached_scenario(json.dumps({k: v for k, v in rec.items() if k != "id"}, sort_keys=True,
                                               default=str))
            r.label = _cmp_label(o)
            sims.append((r, sk))
        cmp_results, cmp_splits = [x[0] for x in sims], [x[1] for x in sims]
        show_plot(viz.comparison_figure(cmp_results, shared_axes=shared, ncols=int(ncols), show_fills=fills,
                                        splits=cmp_splits), "cmp_chart")
        ct = pd.DataFrame([scenario_row(dict(rec, name=_cmp_label(o)), r, sk)
                           for o, rec, (r, sk) in zip(sel, recs, sims)])
        ct_show = ct.copy()
        for c in ct_show.columns:
            if c not in ("Chromatogram", "Integration", "Split method"):
                ct_show[c] = [f"{v:.4f}" if np.isfinite(v) else "—" for v in ct_show[c].astype(float)]
        st.dataframe(ct_show, width="stretch", hide_index=True)
        if len(sel) >= 2:
            with st.expander("What differs between the selected chromatograms", expanded=True):
                diff = scenario_differences([dict(rec, name=_cmp_label(o)) for o, rec in zip(sel, recs)])
                st.dataframe(diff.astype(str), width="stretch")
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("Comparison PNG",
                           data=lambda res=cmp_results, sh=shared, nc=int(ncols), sp=cmp_splits:
                           viz.comparison_png(res, sh, nc, splits=sp),
                           file_name="comparison.png", mime="image/png", on_click="ignore", width="stretch")
        d2.download_button("Comparison table CSV", data=ct.to_csv(index=False).encode(),
                           file_name="comparison.csv", mime="text/csv", on_click="ignore", width="stretch")
    else:
        st.info("Select at least one chromatogram to compare.")


# ---------------------------------------------------------------------------
# Tab 3 - Peak width and resolution
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=64)
def cached_sweep(base_dict, settings_dict, mode, which, scales):
    return width_sweep(ChromatogramParameters(**base_dict), IntegrationSettings(**settings_dict),
                       list(scales), mode, which)


def apply_width_study():
    s = st.session_state
    base = params_from_state()
    f1 = base.fwhm1 * s.ws_scale1 * s.ws_scale_both
    f2 = base.fwhm2 * s.ws_scale2 * s.ws_scale_both
    if s.ws_mode.startswith("Mode A"):
        st.session_state.p_t2 = base.effective_t2()
        st.session_state.p_rt_mode = MODE_FIXED
    else:
        set_param("p_target_rs", round(base.nominal_resolution(), 4))
        st.session_state.p_rt_mode = MODE_TARGET
    st.session_state.p_fwhm1 = _clampw(f1)
    st.session_state.p_fwhm2 = _clampw(f2)
    sync_link_with_widths()
    st.session_state.ws_scale1 = 1.0
    st.session_state.ws_scale2 = 1.0
    st.session_state.ws_scale_both = 1.0
    _touch()


def build_width_params(base, s1, s2, mode_a):
    p = base.copy(fwhm1=base.fwhm1 * s1, fwhm2=base.fwhm2 * s2, auto_range=True,
                  dt=base.dt * min(1.0, s1, s2))
    if mode_a:
        return p.copy(rt_mode=RT_MODE_FIXED, t2=base.effective_t2())
    return p.copy(rt_mode=RT_MODE_TARGET, target_resolution=base.nominal_resolution())


with TAB_WIDTH:
    st.markdown("#### Peak width versus peak separation")
    st.markdown("<span class='small-note'>The reference chromatogram is the one defined in the parameter "
                "panel. Scale the widths here to separate the effect of peak width from the effect of peak "
                "separation. <b>Mode A</b> keeps both retention times: wider peaks lower the actual "
                "resolution. <b>Mode B</b> keeps the target resolution: t₂ moves so that Rs stays constant "
                "while the widths change.</span>", unsafe_allow_html=True)
    if RESULT is None:
        st.error("Fix the parameter errors first.")
    else:
        st.session_state.setdefault("ws_scale1", 1.0)
        st.session_state.setdefault("ws_scale2", 1.0)
        st.session_state.setdefault("ws_scale_both", 1.0)
        w1, w2, w3, w5, w4 = st.columns([2.0, 1.4, 1.4, 1.4, 1.2])
        mode = w1.radio("Mode", ["Mode A · fixed retention times", "Mode B · fixed target resolution"],
                        key="ws_mode")
        w2.slider("Peak 1 width scale", 0.25, 3.0, step=0.05, key="ws_scale1")
        w3.slider("Peak 2 width scale", 0.25, 3.0, step=0.05, key="ws_scale2")
        w5.slider("Both peaks width scale", 0.25, 3.0, step=0.05, key="ws_scale_both",
                  help="Multiplies both widths (on top of the individual scales).")
        w4.button("Apply to panel", on_click=apply_width_study, width="stretch",
                  help="Copy the scaled widths to the parameter panel. Mode A switches the panel to fixed "
                       "retention times; Mode B to target resolution.")
        mode_a = mode.startswith("Mode A")
        sb = st.session_state.ws_scale_both
        s1, s2 = st.session_state.ws_scale1 * sb, st.session_state.ws_scale2 * sb
        pm = build_width_params(PARAMS, s1, s2, mode_a)
        ref = RESULT
        try:
            mod = simulate(pm, SETTINGS, label=f"Modified (×{s1:.2f} / ×{s2:.2f})")
        except ValueError as e:
            mod = None
            st.error(str(e))
        if mod is not None:
            ref.label = "Reference (panel)"
            mt = pd.DataFrame({
                "Reference": [PARAMS.fwhm1, PARAMS.fwhm2, PARAMS.effective_t2() - PARAMS.t1,
                              PARAMS.nominal_resolution(), ref.actual_rs, ref.overlap["overlap_pct_of_p1"],
                              ref.integ.status_label, ref.balance.int_pct1, ref.balance.bias1],
                "Modified": [pm.fwhm1, pm.fwhm2, pm.effective_t2() - pm.t1,
                             pm.nominal_resolution() if not mode_a else np.nan, mod.actual_rs,
                             mod.overlap["overlap_pct_of_p1"], mod.integ.status_label, mod.balance.int_pct1,
                             mod.balance.bias1]},
                index=["FWHM peak 1 (min)", "FWHM peak 2 (min)", "Apex separation t₂ − t₁ (min)",
                       "Target resolution", "Actual resolution (profiles)", "Theoretical overlap (% of P1)",
                       "Integration type", "Integrated P1 (%)", "P1 bias (pp)"])
            a, bcol = st.columns([1, 2.4])
            with a:
                st.dataframe(mt.map(lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                    else ("—" if isinstance(v, float) else v)), width="stretch")
                st.caption("Target resolution is shown only where it is imposed (Mode B, or reference in "
                           "target mode). Actual resolution is always re-measured from the profiles.")
            with bcol:
                show_plot(viz.comparison_figure([ref, mod], shared_axes=True, ncols=2), "ws_cmp")
        which = st.segmented_control("Sweep", ["both", "p1", "p2"], default="both", key="ws_which",
                                     format_func={"both": "Both widths", "p1": "Peak 1 width only",
                                                  "p2": "Peak 2 width only"}.get)
        scales = tuple(np.round(np.arange(0.4, 2.51, 0.1), 2))
        da = cached_sweep(PARAMS.to_dict(), SETTINGS.to_dict(), RT_MODE_FIXED, which or "both", scales)
        db = cached_sweep(PARAMS.to_dict(), SETTINGS.to_dict(), RT_MODE_TARGET, which or "both", scales)
        cur = s1 if which == "p1" else (s2 if which == "p2" else s1)
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown("**Actual resolution vs width**")
            show_plot(viz.sweep_figure(da, db, "actual_rs", "Actual Rs (profiles)", cur), "sw_rs")
        with g2:
            st.markdown("**Theoretical overlap vs width**")
            show_plot(viz.sweep_figure(da, db, "overlap_pct_of_p1", "Overlap (% of P1 area)", cur), "sw_ov")
        with g3:
            st.markdown("**Peak 1 bias vs width**")
            show_plot(viz.sweep_figure(da, db, "bias1", "P1 bias (pp)", cur), "sw_bias")
        st.caption("Gaps in the bias curve mark non-integrable chromatograms. In Mode B the actual resolution "
                   "stays at the target value: changes in bias there reflect the peak-shape/area configuration "
                   "at constant Rs, not a loss of separation.")
        with st.expander("Overlay of chromatograms at several widths", expanded=False):
            sc_list = [0.5, 0.75, 1.0, 1.5, 2.0]
            res_list = [simulate(build_width_params(PARAMS, x if which != "p2" else 1.0,
                                                    x if which != "p1" else 1.0, mode_a), SETTINGS)
                        for x in sc_list]
            show_plot(viz.width_overlay_figure(res_list, [f"× {x:g}" for x in sc_list]), "ws_overlay")
            st.dataframe(pd.DataFrame({"Width scale": sc_list,
                                       "Actual Rs": [r.actual_rs for r in res_list],
                                       "Integration": [r.integ.status_label for r in res_list],
                                       "P1 bias (pp)": [r.balance.bias1 for r in res_list]}),
                         hide_index=True)
        st.download_button("Download sweep CSV (both modes)",
                           data=pd.concat([da.assign(mode="A_fixed_rt"), db.assign(mode="B_fixed_rs")]
                                          ).to_csv(index=False).encode(),
                           file_name="width_resolution_sweep.csv", mime="text/csv", on_click="ignore")


# ---------------------------------------------------------------------------
# Tab 4 - Animation (one variable changes, everything else fixed)
# ---------------------------------------------------------------------------
METHOD_KEYS = {METHOD_LABELS[m]: m for m in (METHOD_DROPLINE, METHOD_TANGENT, METHOD_EXPONENTIAL)}
AN_VARS = list(ANIM_VARIABLES)
AN_LABEL = {k: v[0] for k, v in ANIM_VARIABLES.items()}
AN_KEEP_RT, AN_KEEP_RS = "Retention times fixed (Rs changes)", "Resolution fixed (t₂ moves)"
AN_WIDTH_VARS = ("width_scale", "fwhm1", "fwhm2", "symmetry2")


def an_defaults(var, p: ChromatogramParameters):
    """(from, to, step, min, max, format) for the range inputs of a variable."""
    if var == "width_scale":
        return 0.5, 2.0, 0.05, 0.1, 5.0, "%.2f"
    if var in ("fwhm1", "fwhm2"):
        w = p.fwhm1 if var == "fwhm1" else p.fwhm2
        return round(w * 0.5, 4), round(w * 2.0, 4), 0.005, 0.005, 1.0, "%.4f"
    if var == "symmetry2":
        return 0.8, 2.0, 0.05, MIN_SYMMETRY, MAX_SYMMETRY, "%.2f"
    if var == "target_resolution":
        return 0.6, 2.0, 0.05, 0.2, 4.0, "%.2f"
    if var == "t2":
        d = float(separation_for_resolution(1.0, p.fwhm1, p.fwhm2_actual))
        return round(p.t1 + 0.6 * d, 4), round(p.t1 + 2.0 * d, 4), 0.005, round(p.t1 + 0.001, 4), p.t1 + 50.0, "%.4f"
    return 1.0, 50.0, 0.5, 0.0, 100.0, "%.2f"


def an_preset(var, keep, tailing, a, b):
    s = st.session_state
    s.an_var = var
    lo, hi, *_ = an_defaults(var, PARAMS)
    s[f"an_from_{var}"], s[f"an_to_{var}"] = (lo if a is None else a), (hi if b is None else b)
    if keep:
        s.an_keep = keep
    if tailing:
        s.an_tailing = tailing


@st.cache_resource(show_spinner=False, max_entries=6)
def cached_animation(params: str, settings: str, var: str, values: tuple, rt_mode, tailing, method):
    return animation_frames(ChromatogramParameters.from_dict(json.loads(params)),
                            IntegrationSettings(**json.loads(settings)), var, np.asarray(values), rt_mode, tailing,
                            method)


@st.cache_resource(show_spinner=False, max_entries=6)
def cached_animation_figure(key: str, _fr, frame_ms, trail, minor, profiles):
    return viz.animation_figure(_fr, frame_ms=frame_ms, trail=trail, minor_detail=minor, show_profiles=profiles)


with TAB_ANIM:
    st.markdown("#### Animation · watch the chromatogram change with one variable")
    st.markdown("<span class='small-note'>Every other input is taken from the parameter panel. All frames share "
                "the same axes, so what moves is the chromatogram itself. Press ▶ Play or drag the slider under "
                "the chart; export the animation as a GIF (or MP4) below.</span>", unsafe_allow_html=True)
    st.session_state.setdefault("an_var", "width_scale")
    st.session_state.setdefault("an_keep", AN_KEEP_RT)
    st.session_state.setdefault("an_tailing", TAILING_LABELS[TAILING_CONSTANT_LEADING])
    pc = st.columns(3)
    pc[0].button("Preset: peak broadening (fixed tR)", width="stretch", on_click=an_preset,
                 args=("width_scale", AN_KEEP_RT, None, 0.5, 2.0),
                 help="Both widths × 0.5 → × 2 with fixed retention times: Rs falls as the peaks broaden.")
    pc[1].button("Preset: peak 2 tailing (front fixed)", width="stretch", on_click=an_preset,
                 args=("symmetry2", AN_KEEP_RT, TAILING_LABELS[TAILING_CONSTANT_LEADING], 0.8, 2.0),
                 help="As₂ 0.8 → 2.0 with the leading half kept: the tail grows, FWHM₂ widens and Rs falls.")
    pc[2].button("Preset: separation (Rs 0.6 → 2.0)", width="stretch", on_click=an_preset,
                 args=("target_resolution", None, None, 0.6, 2.0),
                 help="Target resolution from 0.6 to 2.0 at the panel's widths: peak 2 moves away.")
    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1.2])
    var = c1.selectbox("Variable", AN_VARS, key="an_var", format_func=lambda k: AN_LABEL[k])
    lo, hi, step, vmin, vmax, f = an_defaults(var, PARAMS)
    for k, v in ((f"an_from_{var}", lo), (f"an_to_{var}", hi)):
        if k not in st.session_state or not vmin <= st.session_state[k] <= vmax:
            st.session_state[k] = v
    v_from = c2.number_input("From", float(vmin), float(vmax), step=float(step), key=f"an_from_{var}", format=f)
    v_to = c3.number_input("To", float(vmin), float(vmax), step=float(step), key=f"an_to_{var}", format=f)
    n_frames = c4.slider("Frames", 5, 80, 30, key="an_frames")
    d1, d2, d3 = st.columns([1.6, 1.6, 1.4])
    rt_mode = tailing = None
    if var in AN_WIDTH_VARS:
        keep = d1.radio("While it changes, keep", [AN_KEEP_RT, AN_KEEP_RS], key="an_keep",
                        help="Fixed retention times show how broadening or tailing degrades resolution. Fixed "
                             "resolution moves peak 2 to compensate, isolating the effect of the peak shape.")
        rt_mode = RT_MODE_FIXED if keep == AN_KEEP_RT else RT_MODE_TARGET
    else:
        d1.caption({"target_resolution": "Retention times follow the target resolution (t₂ moves).",
                    "t2": "Fixed retention-time mode: Rs follows t₂.",
                    "p1_area_pct": "Retention times and widths from the panel."}[var])
    if var == "symmetry2":
        tl = d2.radio("Tailing convention", list(TAILING_LABELS.values()), key="an_tailing",
                      help="Constant leading half-width: only the tail grows, FWHM₂ = FWHM₂(entered) × As₂, so "
                           "Rs falls with tailing. Constant FWHM: shape changes at constant FWHM, Rs stays constant.")
        tailing = TAILING_BY_LABEL[tl]
    an_method = d3.selectbox("Split method", list(METHOD_KEYS), key="an_method")
    o1, o2, o3, o4 = st.columns(4)
    frame_ms = o1.slider("Speed (ms per frame)", 40, 800, 150, step=10, key="an_ms")
    trail = o2.toggle("Trail of earlier frames", value=True, key="an_trail")
    minor = o3.toggle("Minor-peak detail (y zoom)", value=False, key="an_minor")
    profiles = o4.toggle("Show individual profiles", value=True, key="an_profiles")

    values = tuple(float(v) for v in np.round(np.linspace(v_from, v_to, int(n_frames)), 6))
    fr = None
    if PROBLEMS:
        st.warning("Fix the parameter panel first: " + " ".join(PROBLEMS))
    elif v_from == v_to:
        st.info("Choose two different values for *From* and *To*.")
    else:
        try:
            with st.spinner("Simulating frames…"):
                fr = cached_animation(json.dumps(PARAMS.to_dict(), sort_keys=True),
                                      json.dumps(SETTINGS.to_dict(), sort_keys=True, default=str), var, values,
                                      rt_mode, tailing, METHOD_KEYS[an_method])
        except ValueError as exc:
            st.warning(f"Some frames are not valid: {exc}")
    if fr is not None:
        akey = json.dumps([PARAMS.to_dict(), SETTINGS.to_dict(), var, values, rt_mode, tailing, an_method],
                          sort_keys=True, default=str)
        with st.spinner("Building animation…"):
            fig = cached_animation_figure(akey, fr, int(frame_ms), bool(trail), bool(minor), bool(profiles))
        show_plot(fig, "anim_chart")
        tab = fr.table
        ok = tab["integration_type"].isin(["Valley", "Shoulder"])
        rs0, rs1 = tab["actual_rs"].iloc[0], tab["actual_rs"].iloc[-1]
        b = tab["bias1"]
        p0 = fr.results[0].params
        st.markdown(
            f"<span class='small-note'>Over the animation: Rs {rs0:.3f} → {rs1:.3f}; integrated in "
            f"{int(ok.sum())} of {len(tab)} frames"
            + (f"; P1 bias from {b.min():+.3f} to {b.max():+.3f} pp" if b.notna().any() else "")
            + f". All frames on the window {p0.t_start:.3f}–{p0.t_end:.3f} min, sampling {p0.dt:.4g} min.</span>",
            unsafe_allow_html=True)
        if var == "symmetry2" and tailing == TAILING_CONSTANT_FWHM:
            st.info("Constant-FWHM convention: half-height resolution does not change with As₂, only the base of "
                    "the peak and the bias do. Switch to *Constant leading half-width* to see tailing degrade Rs.")

        st.markdown("##### Export")
        e1, e2, e3, e4 = st.columns([1.2, 1.2, 1.2, 1.6])
        bounce = e4.toggle("Play forward then back", value=False, key="an_bounce",
                           help="GIF/MP4 only: the animation runs to the last value and back.")
        gsize = e4.selectbox("Size", ["900 × 560 px", "1200 × 746 px", "700 × 436 px"], key="an_size")
        size_in = {"900 × 560 px": (9.0, 5.6), "1200 × 746 px": (12.0, 7.46), "700 × 436 px": (7.0, 4.36)}[gsize]
        ekey = akey + json.dumps([frame_ms, trail, minor, profiles, bounce, gsize])
        store = st.session_state.setdefault("an_exports", {})
        if store.get("key") != ekey:
            store.clear()
            store["key"] = ekey
        stem = f"chromatogram_animation_{var}"
        if e1.button("Create GIF", type="primary", width="stretch"):
            with st.spinner(f"Rendering {len(values)} frames…"):
                store["gif"] = viz.animation_gif(fr, frame_ms=int(frame_ms), bounce=bounce, size=size_in,
                                                 trail=trail, minor_detail=minor, show_profiles=profiles)
        if viz.ffmpeg_available():
            if e2.button("Create MP4", width="stretch"):
                with st.spinner(f"Encoding {len(values)} frames…"):
                    store["mp4"] = viz.animation_mp4(fr, frame_ms=int(frame_ms), bounce=bounce, size=size_in,
                                                     trail=trail, minor_detail=minor, show_profiles=profiles)
        else:
            e2.button("Create MP4", width="stretch", disabled=True,
                      help="Needs the ffmpeg program installed on the computer running the app.")
        e3.download_button("Frame data (CSV)", tab.to_csv(index=False).encode(), f"{stem}.csv", "text/csv",
                           width="stretch")
        if "gif" in store:
            g1, g2 = st.columns([3, 1])
            g1.image(store["gif"], caption=f"GIF preview · {len(store['gif']) / 1e6:.2f} MB")
            g2.download_button("Download GIF", store["gif"], f"{stem}.gif", "image/gif", width="stretch",
                               type="primary")
        if "mp4" in store:
            st.download_button(f"Download MP4 ({len(store['mp4']) / 1e6:.2f} MB)", store["mp4"], f"{stem}.mp4",
                               "video/mp4")
        with st.expander("Frame table"):
            st.dataframe(tab.rename(columns={
                "value": AN_LABEL[var], "fwhm2_entered": "FWHM₂ entered", "fwhm2_actual": "FWHM₂ actual",
                "fwhm1": "FWHM₁", "symmetry2": "As₂", "t2": "t₂", "nominal_rs": "Rs nominal",
                "actual_rs": "Rs actual", "integration_type": "Integration", "drop_time": "Dropline (min)",
                "theo_pct1": "P1 theoretical %", "int_pct1": "P1 integrated %", "bias1": "P1 bias (pp)"}),
                hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Tab 5 - Method development: minimum resolution and design space (B2, B3)
# ---------------------------------------------------------------------------
DEV_AREAS_TABLE = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
DEV_SYMS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)


def _scan_base(p: ChromatogramParameters) -> dict:
    """Only the inputs that matter for a noise-free scan (cache key)."""
    return dict(t1=p.t1, fwhm1=p.fwhm1, fwhm2=p.fwhm2, dt=p.dt, total_area=p.total_area,
                tailing_mode=p.tailing_mode)


@st.cache_data(show_spinner=False, max_entries=48)
def cached_scan(base: dict, settings: dict, rs: tuple, areas: tuple, syms: tuple, methods: tuple):
    return scan(ChromatogramParameters(**base), IntegrationSettings(**settings), np.asarray(rs), areas, syms,
                methods)


def load_min_rs(area, sym, rs):
    set_param("p_area1", float(area))
    st.session_state.p_sym2 = float(sym)
    set_param("p_target_rs", float(np.clip(np.ceil(rs * 100) / 100, 0.3, 3.0)))
    st.session_state.p_rt_mode = MODE_TARGET
    st.session_state.active_scenario = None
    _touch()


with TAB_DEV:
    st.markdown("#### Method development · how much resolution is enough?")
    st.markdown(
        f"<span class='small-note'>Noise-free chromatograms on a flat baseline, integrated with the same engine "
        f"and thresholds as the explorer. Widths (FWHM₁ {PARAMS.fwhm1:.3f} min, FWHM₂ {PARAMS.fwhm2:.3f} min), "
        f"t₁, sampling interval and integration thresholds come from the parameter panel; the resolution is "
        f"varied by moving t₂. A resolution is <b>acceptable</b> when the chromatogram is integrable and "
        f"|P1 bias| is within the tolerance; the <b>minimum Rs</b> is the lowest resolution from which every "
        f"higher scanned resolution is acceptable.</span>", unsafe_allow_html=True)
    if PROBLEMS:
        st.error("Fix the parameter errors first.")
    else:
        t1c, t2c, t3c = st.columns([1.3, 1.1, 3])
        tol_kind = t1c.segmented_control("Tolerance on peak 1", ["Absolute (pp)", "Relative (% of P1)"],
                                         default="Absolute (pp)", key="dev_tol_kind", required=True)
        relative = tol_kind == "Relative (% of P1)"
        tol = t2c.number_input("Acceptable |bias|", min_value=0.001, max_value=50.0,
                               value=0.1 if not relative else 5.0, step=0.01 if not relative else 0.5,
                               key=f"dev_tol_{'rel' if relative else 'abs'}", format="%.3f")
        unit = "% of P1" if relative else "pp"
        t3c.markdown(f"<div class='small-note' style='padding-top:1.9rem'>Example: 0.1 pp means the reported "
                     f"peak 1 % area may differ from the true value by at most 0.1 percentage points. Relative "
                     f"5 % means at most 5 % of the peak 1 amount.</div>", unsafe_allow_html=True)
        base = _scan_base(PARAMS)
        sett = SETTINGS.to_dict()

        st.markdown("##### Minimum-resolution calculator")
        c1, c2, c3 = st.columns([1.2, 1.0, 2.4])
        st.session_state.setdefault("dev_area", float(np.clip(PARAMS.p1_area_pct, 0.01, 99.99)))
        st.session_state.setdefault("dev_sym", round(float(PARAMS.symmetry2), 1))
        area = c1.number_input("Peak 1 theoretical area (%)", 0.01, 99.99, step=0.1, key="dev_area", format="%.3f")
        sym = c2.selectbox("Peak 2 symmetry As₂", DEV_SYMS, key="dev_sym", format_func=lambda v: f"{v:.1f}")
        meth_labels = c3.multiselect("Split methods", list(METHOD_KEYS), default=list(METHOD_KEYS),
                                     key="dev_methods")

        def _dev_from_panel():
            st.session_state.dev_area = float(np.clip(st.session_state.p_area1, 0.01, 99.99))
            st.session_state.dev_sym = round(float(st.session_state.p_sym2), 1)
            st.session_state.dev_map_sym = round(float(st.session_state.p_sym2), 1)

        c3.button("Use the panel's P1 area and As₂", on_click=_dev_from_panel)
        methods = tuple(METHOD_KEYS[m] for m in meth_labels) or (METHOD_DROPLINE,)
        rs_grid = tuple(np.round(np.arange(0.3, 3.0001, 0.01), 2))
        with st.spinner("Scanning resolutions…"):
            d = cached_scan(base, sett, rs_grid, (float(area),), (float(sym),), methods)
        mr = minimum_resolution(d, tol, relative)
        mcols = st.columns(len(methods) + 1)
        for j, m in enumerate(methods):
            row = mr[mr["method"] == m].iloc[0]
            v = row["min_rs"]
            mcols[j].metric(f"Minimum Rs · {METHOD_LABELS[m]}", f"{v:.2f}" if np.isfinite(v) else "> 3.0",
                            delta=row["basis"], delta_color="off", delta_arrow="off")
        dl = mr[mr["method"] == METHOD_DROPLINE]
        if len(dl) and np.isfinite(dl["min_rs"].iloc[0]):
            mcols[-1].write("")
            mcols[-1].button("Open in explorer at this Rs", width="stretch", on_click=load_min_rs,
                             args=(area, sym, float(dl["min_rs"].iloc[0])),
                             help="Loads P1 area, As₂ and the dropline minimum Rs (rounded up to 0.01) into the "
                                  "parameter panel (target-resolution mode).")
        show_plot(viz.min_rs_figure(d, tol, relative, mr), "dev_minrs")
        st.caption("Grey bands: the integrator finds neither a valley nor a shoulder (no result reported). "
                   "Vertical dotted lines: minimum Rs of each method. The skim curves join the dropline once the "
                   "valley reaches the baseline (no skim needed). Hover for integrated % and signed bias.")

        with st.expander("Requirement table · minimum Rs for every P1 area × As₂", expanded=False):
            r1, r2 = st.columns([1.5, 3])
            tmeth = r1.selectbox("Method", list(METHOD_KEYS), key="dev_tab_method")
            r2.markdown("<div class='small-note' style='padding-top:1.9rem'>Resolution scanned from 0.30 to 3.00 "
                        "in steps of 0.02; '> 3.0' = tolerance not reached; blank = the peak 1 maximum is below the "
                        "detection threshold for a second maximum at every resolution.</div>",
                        unsafe_allow_html=True)
            if st.toggle("Compute the requirement table", key="dev_tab_on",
                         help="≈ 11 000 noise-free chromatograms per method (a few seconds, then cached)."):
                with st.spinner("Computing requirement table (≈ 11 000 chromatograms, first time only)…"):
                    dt_ = cached_scan(base, sett, tuple(np.round(np.arange(0.3, 3.0001, 0.02), 2)),
                                      DEV_AREAS_TABLE, DEV_SYMS, (METHOD_KEYS[tmeth],))
                mt = minimum_resolution(dt_, tol, relative)
                piv = mt.pivot(index="p1_area_pct", columns="symmetry2", values="min_rs")
                never = dt_.groupby(["p1_area_pct", "symmetry2"])["status_code"].max().unstack() == 0
                show = piv.copy().astype(object)
                for a_ in piv.index:
                    for s_ in piv.columns:
                        v = piv.loc[a_, s_]
                        show.loc[a_, s_] = ("" if never.loc[a_, s_] else (f"{v:.2f}" if np.isfinite(v) else "> 3.0"))
                show.index = [f"P1 {a:g} %" for a in show.index]
                show.columns = [f"As₂ {c:.1f}" for c in show.columns]
                st.dataframe(show, width="stretch")
                st.download_button("Download requirement table CSV", data=mt.to_csv(index=False).encode(),
                                   file_name=f"minimum_resolution_{METHOD_KEYS[tmeth]}.csv", mime="text/csv",
                                   on_click="ignore")

        st.divider()
        st.markdown("##### Design-space map")
        g1, g2, g3 = st.columns([1.5, 1.0, 3])
        dmeth = g1.selectbox("Method", list(METHOD_KEYS), key="dev_map_method")
        st.session_state.setdefault("dev_map_sym", round(float(PARAMS.symmetry2), 1))
        dsym = g2.selectbox("Peak 2 symmetry As₂", DEV_SYMS, key="dev_map_sym", format_func=lambda v: f"{v:.1f}")
        g3.markdown("<div class='small-note' style='padding-top:1.9rem'>|P1 bias| over resolution × peak 1 area "
                    "(log scale, 0.05–50 %). Green line: tolerance contour; dashed line: minimum Rs; grey: "
                    "non-integrable.</div>", unsafe_allow_html=True)
        areas_map = tuple(np.round(np.geomspace(0.05, 50.0, 31), 4))
        rs_map = tuple(np.round(np.arange(0.3, 3.0001, 0.025), 3))
        with st.spinner("Computing design space…"):
            dm = cached_scan(base, sett, rs_map, areas_map, (float(dsym),), (METHOD_KEYS[dmeth],))
        mrm = minimum_resolution(dm, tol, relative)
        show_plot(viz.design_space_figure(dm, tol, relative, mrm), "dev_map")
        ok = (dm["status_code"] != 0) & (dm["rel_bias1_pct" if relative else "abs_bias1"] <= tol)
        st.caption(f"{100 * ok.mean():.1f} % of the mapped conditions are integrable and within ±{tol:g} {unit}. "
                   f"The current panel condition is P1 {PARAMS.p1_area_pct:.3g} %, Rs {PARAMS.nominal_resolution():.2f}, "
                   f"As₂ {PARAMS.symmetry2:.1f}. Model-based map: it shows the integration bias of this peak model "
                   f"and these thresholds, not an experimentally validated design space.")
        st.download_button("Download design-space data CSV", data=dm.to_csv(index=False).encode(),
                           file_name=f"design_space_{METHOD_KEYS[dmeth]}_As{dsym:.1f}.csv", mime="text/csv",
                           on_click="ignore")


# ---------------------------------------------------------------------------
# Tab 6 - Monte Carlo
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Monte Carlo results…", max_entries=4)
def cached_load(path, mtime):
    return load_results(path)


def list_runs():
    if not MC_DIR.exists():
        return []
    runs = [p for p in MC_DIR.iterdir() if (p / "mc_config.json").exists() and (p / "mc_successful.csv").exists()]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def load_run(path: Path):
    st.session_state.mc = cached_load(str(path), (path / "mc_config.json").stat().st_mtime)
    st.session_state.mc_loaded_from = str(path)


with TAB_MC:
    st.markdown("#### Monte Carlo simulation")
    st.markdown("<span class='small-note'>Independent of the interactive explorer: chromatograms are generated "
                "and integrated in batches with the same integration engine and then discarded; only "
                "per-simulation results are kept and written to CSV. The explorer never needs this run.</span>",
                unsafe_allow_html=True)
    with st.form("mc_form"):
        f1, f2, f3, f4 = st.columns(4)
        n_sim = f1.number_input("Number of simulations", 1000, 5_000_000, value=1_000_000, step=50_000)
        seed = f2.number_input("Random seed (documented)", 0, 2**31 - 1, value=DEFAULT_MC_SEED, step=1)
        batch = f3.number_input("Batch size", 500, 50_000, value=5000, step=500)
        ppf = f4.number_input("Points per FWHM", 10, 200, value=40, step=5)
        g1, g2, g3, g4 = st.columns(4)
        a_rng = g1.slider("Peak 1 area range (%)", 0.0, 100.0, (0.0, 100.0), step=0.5)
        rs_rng = g2.slider("Resolution range", 0.3, 3.0, (0.8, 2.0), step=0.05)
        fw1 = g3.number_input("FWHM peak 1 (min)", 0.02, 0.5, value=float(PARAMS.fwhm1), step=0.005, format="%.3f")
        fw2 = g4.number_input("FWHM peak 2 (min)", 0.02, 0.5, value=float(PARAMS.fwhm2), step=0.005, format="%.3f")
        syms = st.multiselect("Peak 2 symmetry levels (equiprobable)", [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
                              default=[0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
        st.caption("Peak 1 symmetry 1.0 (Gaussian) · peak 2 area = 100 % − peak 1 · noise-free, flat baseline · "
                   "integration thresholds from the parameter panel. Expected run time for 1,000,000 "
                   "chromatograms: roughly 2–4 minutes on a typical laptop.")
        submitted = st.form_submit_button("Run Monte Carlo simulation", type="primary")
    if submitted:
        if not syms:
            st.error("Select at least one symmetry level.")
        else:
            cfg = MonteCarloConfig(n_simulations=int(n_sim), seed=int(seed), batch_size=int(batch),
                                   p1_area_min=a_rng[0], p1_area_max=a_rng[1], rs_min=rs_rng[0], rs_max=rs_rng[1],
                                   symmetry2_levels=tuple(sorted(syms)), fwhm1=float(fw1), fwhm2=float(fw2),
                                   points_per_fwhm=float(ppf), total_area=float(PARAMS.total_area), t1=float(PARAMS.t1))
            out_dir = MC_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_n{int(n_sim)}_seed{int(seed)}"
            bar = st.progress(0.0, text="Starting…")

            def prog(done, total, el):
                rate = done / el if el > 0 else 0
                eta = (total - done) / rate if rate > 0 else float("nan")
                bar.progress(done / total, text=f"{done:,} / {total:,} chromatograms · {el:.0f} s elapsed · "
                                                f"≈ {eta:.0f} s remaining")

            out = run_monte_carlo(cfg, str(out_dir), SETTINGS, progress=prog)
            bar.progress(1.0, text=f"Finished in {out['meta']['runtime_s']:.1f} s · results in {out_dir}")
            cached_load.clear()
            load_run(out_dir)
            st.success("Monte Carlo finished. Results are available below and in the Statistical Analysis tab.")

    runs = list_runs()
    if runs:
        l1, l2 = st.columns([4, 1])
        names = [p.name for p in runs]
        cur = Path(st.session_state.mc_loaded_from).name if st.session_state.mc_loaded_from else None
        pick = l1.selectbox("Saved runs (mc_results/)", names, index=names.index(cur) if cur in names else 0)
        if l2.button("Load selected run", width="stretch"):
            load_run(MC_DIR / pick)
    mc = st.session_state.mc
    if mc is None and runs:
        load_run(runs[0])
        mc = st.session_state.mc
    if mc is not None:
        meta = mc["meta"]
        st.markdown(f"**Loaded run:** `{st.session_state.mc_loaded_from}` · created {meta['created_utc']} · "
                    f"seed {meta['config']['seed']} · runtime {meta['runtime_s']:.1f} s")
        if meta.get("bias_converted_on_load"):
            st.info("This run was saved by an older version that used bias = theoretical − integrated. Its bias "
                    "values were converted to integrated − theoretical when loaded; the CSV files on disk keep the "
                    "old sign.")
        summ = mc["summary"]
        res = mc["results"]
        k1, k2, k3, k4, k5 = st.columns(5)
        n = len(res)
        ok = res[res.status_code != 0]
        k1.metric("Simulations", f"{n:,}")
        k2.metric("Integration success", f"{100 * len(ok) / n:.2f} %")
        k3.metric("Valley", f"{100 * (res.status_code == 1).mean():.2f} %")
        k4.metric("Shoulder", f"{100 * (res.status_code == 2).mean():.2f} %")
        k5.metric("Mean |P1 bias| (integrated)", f"{ok['abs_bias1'].mean():.4f} pp")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.dataframe(summ.assign(Value=[f"{v:,.0f}" if float(v).is_integer() else f"{v:,.4f}" for v in summ["Value"]]),
                         width="stretch", hide_index=True, height=360)
        with c2:
            st.markdown("**Downloads**")
            files = mc["files"]
            for key, label in [("summary", "Simulation summary CSV"), ("by_resolution", "Summary by resolution CSV"),
                               ("by_symmetry", "Summary by symmetry CSV"), ("report", "Traceability report TXT"),
                               ("config", "Configuration JSON"), ("successful", "Successfully integrated CSV"),
                               ("rejected", "Rejected (non-integrable) CSV")]:
                pth = files.get(key)
                if pth and os.path.exists(pth):
                    size = os.path.getsize(pth)
                    sz = f"{size / 1e6:.1f} MB" if size > 1e5 else f"{size / 1e3:.1f} kB"
                    st.download_button(f"{label} ({sz})", data=lambda p=pth: open(p, "rb").read(),
                                       file_name=os.path.basename(pth), on_click="ignore", key=f"dl_{key}",
                                       width="stretch")

            def zip_all(fs=dict(files)):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    for p in fs.values():
                        if os.path.exists(p):
                            z.write(p, arcname=os.path.basename(p))
                return buf.getvalue()

            st.download_button("All results as ZIP", data=zip_all, file_name="monte_carlo_results.zip",
                               mime="application/zip", on_click="ignore", width="stretch", type="primary")
        with st.expander("Traceability report", expanded=False):
            st.code(mc.get("report", ""), language=None)
    else:
        st.info("No Monte Carlo results yet. Configure and run a simulation above, or run it from the command "
                "line: `python simulation_engine.py --n 1000000 --out mc_results/my_run`.")


# ---------------------------------------------------------------------------
# Tab 7 - Statistical analysis
# ---------------------------------------------------------------------------
def open_mc_sim(sim_id):
    mc = st.session_state.mc
    res = mc["results"]
    row = res[res.sim_id == sim_id]
    if row.empty:
        st.session_state.mc_open_error = f"Simulation #{sim_id} not found."
        return
    row = row.iloc[0]
    cfgd = dict(mc["meta"]["config"])
    cfgd["symmetry2_levels"] = tuple(cfgd["symmetry2_levels"])
    cfg = MonteCarloConfig(**cfgd)
    # recover the exact (double precision) inputs from the documented seed
    area, rs, sym = cfg.draw_parameters()
    i = int(sim_id)
    p = cfg.explorer_parameters(area[i], rs[i], sym[i])
    apply_params_to_state(p, IntegrationSettings(**mc["meta"]["integration_settings"]))
    st.session_state.active_scenario = None
    st.session_state.from_mc_sim = i
    st.session_state.mc_open_error = None


def _memo(key, fn):
    store = st.session_state.setdefault("_memo", {})
    if key not in store:
        if len(store) > 40:
            store.clear()
        store[key] = fn()
    return store[key]


with TAB_STATS:
    st.markdown("#### Statistical analysis of Monte Carlo results")
    mc = st.session_state.mc
    if mc is None:
        st.info("Load or run a Monte Carlo simulation in the Monte Carlo tab first.")
    else:
        res = mc["results"]
        cfg = mc["meta"]["config"]
        run_id = st.session_state.mc_loaded_from
        f1, f2, f3, f4 = st.columns([1.3, 1.3, 1.4, 1.4])
        rs_lo, rs_hi = float(cfg["rs_min"]), float(cfg["rs_max"])
        rs_f = f1.slider("Resolution range", rs_lo, rs_hi, (rs_lo, rs_hi), step=0.01, key="f_rs")
        ar_f = f2.slider("Peak 1 area range (%)", float(cfg["p1_area_min"]), float(cfg["p1_area_max"]),
                         (float(cfg["p1_area_min"]), float(cfg["p1_area_max"])), step=0.5, key="f_area")
        sym_levels = sorted(float(x) for x in cfg["symmetry2_levels"])
        sym_f = f3.multiselect("Peak 2 symmetry", sym_levels, default=sym_levels, key="f_sym")
        type_f = f4.multiselect("Integration type (bias plots)", ["Valley", "Shoulder"], default=["Valley", "Shoulder"],
                                key="f_type")
        fkey = (run_id, rs_f, ar_f, tuple(sym_f), tuple(type_f))

        def compute():
            base = res[(res.resolution >= rs_f[0]) & (res.resolution <= rs_f[1]) &
                       (res.p1_area_pct >= ar_f[0]) & (res.p1_area_pct <= ar_f[1]) &
                       (res.symmetry2.astype(np.float64).round(2).isin([round(float(s), 2) for s in sym_f]))]
            codes = [{"Valley": 1, "Shoulder": 2}[t] for t in type_f]
            integ = base[base.status_code.isin(codes)]
            return base, integ

        base, integ = _memo(("filter",) + fkey, compute)
        n_all = len(base)
        n_ok = int((base.status_code != 0).sum())
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Simulations in filter", f"{n_all:,}")
        s2.metric("Integration success rate", f"{100 * n_ok / n_all:.2f} %" if n_all else "n/a",
                  help="Successfully integrated / all simulations in the filter (independent of the type filter).")
        s3.metric("Bias sample size", f"{len(integ):,}", help="Successfully integrated simulations of the selected types.")
        s4.metric("Mean P1 bias", f"{integ.bias1.mean():+.4f} pp" if len(integ) else "n/a")
        s5.metric("Mean |P1 bias|", f"{integ.abs_bias1.mean():.4f} pp" if len(integ) else "n/a")
        st.caption("Success rates refer to all simulations in the filter; all bias statistics refer only to "
                   "successfully integrated chromatograms of the selected integration types.")
        if n_all == 0:
            st.warning("No simulations match the filter.")
        else:
            rs_edges = np.round(np.linspace(rs_f[0], rs_f[1], 25), 4)
            ar_edges = np.linspace(ar_f[0], ar_f[1], 41)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Peak 1 bias vs resolution**")
                show_plot(_memo(("b_rs",) + fkey, lambda: viz.binned_bias_figure(
                    integ, "resolution", rs_edges, "Resolution (Rs)")), "st_b_rs")
            with c2:
                st.markdown("**Peak 1 bias vs theoretical peak 1 area**")
                show_plot(_memo(("b_ar",) + fkey, lambda: viz.binned_bias_figure(
                    integ, "p1_area_pct", ar_edges, "Peak 1 theoretical area (%)")), "st_b_ar")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Peak 1 bias vs peak 2 symmetry**")
                show_plot(_memo(("b_sym",) + fkey, lambda: viz.box_by_category_figure(
                    integ, "symmetry2", "Peak 2 symmetry factor As₂")), "st_b_sym")
            with c2:
                st.markdown("**Valley vs shoulder integration bias**")
                show_plot(_memo(("b_type",) + fkey, lambda: viz.binned_bias_figure(
                    integ, "resolution", rs_edges, "Resolution (Rs)", by_type=True)), "st_b_type")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Integration outcome vs resolution** (all simulations in filter)")
                show_plot(_memo(("succ",) + fkey, lambda: viz.success_rate_figure(base, rs_edges)), "st_succ")
            with c2:
                st.markdown("**Bias by integration type** (whiskers: 5th–95th percentile)")
                show_plot(_memo(("box_type",) + fkey, lambda: viz.box_by_category_figure(
                    integ.assign(type_lbl=integ.integration_type.astype(str)), "type_lbl", "Integration type",
                    color_map=viz.STATUS_COLORS)), "st_box_type")
            hm1, hm2 = st.columns([3, 1])
            stat = hm2.radio("Heatmap statistic", ["mean", "abs"], format_func={"mean": "Mean bias",
                                                                                 "abs": "Mean |bias|"}.get,
                             key="hm_stat")
            min_n = hm2.number_input("Hide cells with n <", 1, 10000, value=20, key="hm_min")
            with hm1:
                st.markdown("**Heatmap of peak 1 bias vs resolution and peak 1 area**")
                show_plot(_memo(("hm", stat, min_n) + fkey, lambda: viz.heatmap_figure(
                    integ, np.round(np.linspace(rs_f[0], rs_f[1], 25), 4), np.linspace(ar_f[0], ar_f[1], 21),
                    stat=stat, min_n=int(min_n))), "st_hm")
            c1, c2 = st.columns(2)
            logy = st.toggle("Logarithmic count axis for distributions", value=True, key="hist_log")
            with c1:
                show_plot(_memo(("h1", logy) + fkey, lambda: viz.histogram_figure(
                    integ.bias1.values, "Distribution of peak 1 bias", "Peak 1 bias (pp)", log_y=logy)), "st_h1")
            with c2:
                show_plot(_memo(("h2", logy) + fkey, lambda: viz.histogram_figure(
                    integ.abs_bias1.values, "Distribution of absolute peak 1 bias", "|Peak 1 bias| (pp)",
                    log_y=logy, color="#11427d")), "st_h2")

            st.divider()
            st.markdown("#### Inspect an individual simulation in the Interactive Explorer")
            st.caption("The chromatogram is regenerated on demand from the documented seed; the 1,000,000 "
                       "simulations are not rerun.")
            top = integ.reindex(integ.abs_bias1.sort_values(ascending=False).index).head(15)
            st.dataframe(top[["sim_id", "p1_area_pct", "resolution", "symmetry2", "integration_type", "int_pct1",
                              "bias1"]].style.format({"p1_area_pct": "{:.3f}", "resolution": "{:.3f}",
                                                      "symmetry2": "{:.1f}", "int_pct1": "{:.4f}",
                                                      "bias1": "{:+.4f}"}),
                         hide_index=True, width="stretch")
            o1, o2, _ = st.columns([1, 1.4, 3])
            sim_id = o1.number_input("Simulation ID", 0, int(res.sim_id.max()),
                                     value=int(top.sim_id.iloc[0]) if len(top) else 0, step=1, key="open_id")
            o2.button("Open in Interactive Explorer", on_click=open_mc_sim, args=(int(sim_id),), type="primary",
                      width="stretch")
            if st.session_state.get("mc_open_error"):
                st.error(st.session_state.mc_open_error)
            elif st.session_state.from_mc_sim is not None:
                st.success(f"Simulation #{st.session_state.from_mc_sim} is loaded in the parameter panel - open "
                           "the Interactive Explorer tab.")


# ---------------------------------------------------------------------------
# Tab 8 - Model & methods
# ---------------------------------------------------------------------------
with TAB_MODEL:
    st.markdown(r"""
#### Peak model
Both peaks are **bi-Gaussian** (split-Gaussian) profiles sharing apex time $t_R$ and height $h$:

$$y(t)=h\,\exp\!\left(-\frac{(t-t_R)^2}{2\sigma^2}\right),\quad \sigma=\sigma_L\ (t<t_R),\ \ \sigma=\sigma_R\ (t\ge t_R)$$

* Area $A = h\sqrt{\pi/2}\,(\sigma_L+\sigma_R)$, width at half height $W_{0.5}=\sqrt{2\ln 2}\,(\sigma_L+\sigma_R)$.
* The **peak width** control is $W_{0.5}$ (FWHM). At constant FWHM, height and area do not depend on symmetry.
* The **symmetry** control is the Ph. Eur. 2.2.46 / USP symmetry factor $A_s = W_{0.05}/(2d)$. For this model
  $A_s = (\sigma_L+\sigma_R)/(2\sigma_L)$, i.e. $\sigma_R/\sigma_L = 2A_s-1$ (equal to the asymmetry factor $b/a$).
  $A_s=1$: symmetric; $A_s<1$: fronting (broader leading edge); $A_s>1$: tailing (broader trailing edge).
* Peak 1 is Gaussian ($A_s = 1$). Theoretical areas are exact: $A_1 = A_{tot}\cdot\%_1/100$, $A_2 = A_{tot}-A_1$.
* **Tailing convention** (peak 2). *Constant FWHM* (default; always used by the Monte Carlo): the entered FWHM is
  kept and $A_s$ only moves width between the two sides, so half-height $R_s$ does not depend on $A_s$.
  *Constant leading half-width*: $\sigma_L = W/(2\sqrt{2\ln 2})$ (a Gaussian of the entered width) and
  $\sigma_R=(2A_s-1)\,\sigma_L$, so the actual FWHM is $W\cdot A_s$ and, at fixed retention times, $R_s$ falls as
  tailing increases. Target-$R_s$ mode then uses the actual FWHM.

#### Resolution
$$R_s = \sqrt{2\ln 2}\,\frac{t_2-t_1}{W_{0.5,1}+W_{0.5,2}} \approx 1.1774\,\frac{t_2-t_1}{W_{0.5,1}+W_{0.5,2}}$$
(Ph. Eur. rounds the constant to 1.18). For bi-Gaussian peaks this equals the tangent (USP) resolution.
*Target* mode places $t_2 = t_1 + R_s (W_1+W_2)/1.1774$. *Actual* resolution is re-measured numerically on the
generated individual profiles (apex by one-sided log-parabola fits, half-height crossings by local cubic
interpolation, tangents at the inflection points).

#### Integration (signal only)
1. Baseline = median of the first and last 5 % of the window (flat or linear model).
2. Noise = 1.4826 × MAD of the baseline regions (signal and derivatives).
3. Savitzky–Golay smoothing and derivatives (cubic), window = 0.25 × FWHM estimated from the signal.
4. **Valley** (priority 1): second maximum ≥ max(k·σ, 0.1 % of main maximum) and dip ≥ max(0.1 % of the
   smaller maximum, k·σ) → dropline at the valley minimum.
5. **Shoulder** (priority 2): on one flank the slope has two maxima separated by a slope minimum (d2 changes
   sign twice); slope-dip depth ≥ 5 % of the smaller slope maximum and ≥ k·σ(d1) → dropline at the slope minimum.
6. **Non-integrable** (priority 3) otherwise — no result is forced.
7. Integration limits: outward from the outermost component until the smoothed signal < max(k·σ, 0.01 % of H).
8. Trapezoidal areas with exact interpolation at the dropline.

All thresholds are editable in *Integration thresholds (advanced)* and recorded in every report.

#### Bias and area transfer
$\text{bias}_k = \%_{k,\text{integrated}} - \%_{k,\text{theoretical}}$ (percentage points). Negative: underestimated
(a peak missing 1 % of the total area has a bias of −1 pp); positive: overestimated.
With dropline $t_d$: lost$_1 = \int_{t_d}^{t_e} p_1$ (P1 signal assigned to P2), gained$_1 = \int_{t_s}^{t_d} p_2$
(P2 signal assigned to P1); lost$_1$ = gained$_2$ and gained$_1$ = lost$_2$ exactly. The integrated area obeys
$I_1 = T_1 - \text{lost}_1 + \text{gained}_1 - \text{outside}_1 + \text{residual}_1$.

#### Alternative splits: manual dropline and skims
* **Manual dropline** (what-if): same baseline and integration limits as the automatic integration; only the
  perpendicular boundary is moved by the user. The *bias vs dropline position* curve integrates the same signal
  for every boundary position. The **zero-bias position** (lost$_1$ = gained$_1$) needs the true profiles and is
  a theoretical reference only.
* **Tangent / exponential skim**: the *rider* is the component without the tallest maximum. The skim starts at
  the separation point found by the integrator (valley minimum or shoulder slope minimum), on the smoothed
  signal, and ends at the point beyond the rider's maximum where it touches the signal from below:
  tangent skim = the straight line with the smallest slope towards the rider side
  ($\min_t\,(z(t)-z_P)/|t-t_P|$); exponential skim = the same construction on $\ln z$ (an exponential curve).
  Rider area = $\int (z - \text{skim})$; parent area = cluster area − rider area, so the total is unchanged.
  When the separation point is at the baseline the skim is identical to the dropline.

#### System-suitability indicators (Ph. Eur. 2.2.46 definitions)
* **Peak-to-valley ratio** $p/v = H_p/H_v$: height of the minor peak and of the lowest point between the peaks,
  both above the estimated baseline (smoothed signal). Defined only for a valley; ∞ when the valley is at baseline.
* **Signal-to-noise** $S/N = 2H/h$: $H$ = theoretical peak height, $h$ = peak-to-peak noise of a simulated blank
  (same noise SD, independent seed = noise seed + 7919) over 5 × FWHM of that peak.
* LOD/LOQ-equivalent levels: % area of a peak of the same shape with $S/N$ = 3 or 10,
  $\%_k \cdot 3/(S/N)_k$ and $\%_k \cdot 10/(S/N)_k$ (linear detector).

#### Method development (minimum resolution, design space)
Noise-free scans over resolution (t₂ moved), P1 area and As₂ with the panel's widths, t₁, sampling interval and
thresholds, integrated by the same engine. A resolution is acceptable if the chromatogram is integrable and
|P1 bias| ≤ tolerance (absolute pp, or % of the P1 area). **Minimum Rs** = lowest scanned Rs from which all higher
scanned Rs are acceptable; it is interpolated linearly between the last failing and the first passing grid point
when both are integrable, otherwise the first passing grid value is reported.

#### Limitations
This is a mathematical model. It is **not** experimentally validated chromatographic behaviour: real peaks
(e.g. exponentially modified shapes), detector non-linearity, drift and real integrator event logic may differ.
""")
