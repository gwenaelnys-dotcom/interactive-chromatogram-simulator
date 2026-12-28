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
                               SPLIT_MANUAL, SPLIT_LABELS, swap_peaks, sensitivity_table, grid_scan,
                               GRID_VARIABLES, state_token, token_to_record)
from analysis_engine import (explain_result, headline, result_chain, peak_values, SpecLimit, spec_decision,
                             spec_decision_codes, round_half_up, SPEC_NMT, SPEC_NLT, rel_bias)
from simulation_engine import (tornado_table, TORNADO_STEPS, true_pct_for_reported, parameters_from_observation,
                               WIDTH_KINDS, SHAPE_KINDS, WIDTH_FWHM, SHAPE_AS)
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
  [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div,
  [data-testid="stMetricDelta"] div {white-space: normal !important; overflow: visible !important;
                                     text-overflow: clip !important;}
  .stTabs [data-baseweb="tab-list"] {flex-wrap: wrap; row-gap: 2px;}
  .chip {display:inline-block; padding:2px 10px; border-radius: 12px; font-weight:600; font-size:0.85rem;
         border: 1px solid; margin-right: 6px;}
  .chip-valley {color:#1a5fb0; background:#e8f1fc; border-color:#9cc3f0;}
  .chip-shoulder {color:#7a5200; background:#fff4d6; border-color:#f2c75c;}
  .chip-non {color:#555; background:#efefef; border-color:#c8c8c8;}
  .small-note {color:#666; font-size:0.82rem;}
  .scn-card {border:1px solid #e3e3e3; border-radius:8px; padding:10px 14px; background:#fcfcfc;}
  .rc {border:1px solid #e1e1e1; border-radius:10px; padding:10px 14px; background:#fcfcfc; height:100%;}
  .rc-main {border:2px solid #2b2b2b; background:#ffffff;}
  .rc-t {color:#555; font-size:0.85rem; font-weight:600;}
  .rc-v {font-size:2.0rem; font-weight:700; line-height:1.15; color:#191919;}
  .rc-small .rc-v {font-size:1.45rem;}
  .rc-s {color:#555; font-size:0.9rem;}
  .rc-b {font-weight:700; font-size:1.0rem; margin-top:2px;}
  .rc-under {color:#1f5fae;} .rc-over {color:#c4511a;} .rc-zero {color:#2e7d32;}
  .rc-ok {border-color:#7cc08f; background:#f1faf3;} .rc-bad {border-color:#e0474c; background:#fdeeee;}
  .rc-warn {border-color:#f0b43c; background:#fff7e6;}
  .rc-dec {font-weight:700; margin-top:4px;}
  .ch {border:1px solid #e1e1e1; border-radius:8px; padding:7px 9px; background:#fafafa; font-size:0.86rem;
       min-height:7.2em;}
  .ch-on {border:2px solid #00a383; background:#effaf6;}
  .ch-t {font-weight:700; color:#333; font-size:0.8rem; margin-bottom:3px;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state: defaults, synced widgets, callbacks
# ---------------------------------------------------------------------------
_P = ChromatogramParameters()
_S = IntegrationSettings()

# D1: named starting cases (everything not listed takes the model defaults: t1 5 min, FWHM 0.1 min, As 1)
STARTERS = {
    "Small peak before a large one (Rs 1.0)": (
        dict(p1_area_pct=5.0, target_resolution=1.0), 1,
        "A 5 % peak just before a large one, with a valley. The tail of the small peak beyond the valley is counted "
        "in the large one: about 14 % of the small peak is lost."),
    "Baseline separated (Rs 2.0)": (
        dict(p1_area_pct=5.0, target_resolution=2.0), 1,
        "The signal returns to the baseline between the peaks: practically no area crosses the dropline."),
    "The usual criterion (Rs 1.5)": (
        dict(p1_area_pct=5.0, target_resolution=1.5), 1,
        "Rs 1.5 is often quoted as 'baseline separation'. For a 5 % peak the loss is small (≈ 0.4 % of the peak) "
        "but not zero."),
    "Shoulder, no valley (Rs 0.8)": (
        dict(p1_area_pct=5.0, target_resolution=0.8), 1,
        "No valley: the integrator splits at the shoulder found from the slope. About half of the small peak is "
        "reported as the large one."),
    "Impurity after a tailing main peak": (
        dict(p1_area_pct=98.0, symmetry1=1.5, target_resolution=1.5), 2,
        "A 2 % impurity elutes on the tail of a tailing main peak (As 1.5). Even at Rs 1.5 the impurity is "
        "reported a few % low because the main peak's tail runs under it."),
    "Fronting neighbour (As₂ 0.8)": (
        dict(p1_area_pct=5.0, symmetry2=0.8, target_resolution=1.2), 1,
        "The large peak fronts towards the small one. Compare with As₂ 1.0 to see the effect of shape alone."),
    "Peak 2 twice as broad": (
        dict(p1_area_pct=5.0, fwhm2=0.2, target_resolution=1.2), 1,
        "Unequal widths: here the small peak is reported too HIGH, because the broad peak's front reaches far "
        "under it."),
    "Not integrable (Rs 0.5)": (
        dict(p1_area_pct=2.0, target_resolution=0.5), 1,
        "Neither valley nor shoulder: the integrator reports no split. Try the manual dropline to see what a "
        "forced split would give."),
}
STARTER_DEFAULT = "Small peak before a large one (Rs 1.0)"
_PD = ChromatogramParameters(**STARTERS[STARTER_DEFAULT][0])

DEFAULTS = {
    "p_area1": _PD.p1_area_pct, "p_area1__sl": _PD.p1_area_pct,
    "p_t1": _P.t1, "p_fwhm1": _P.fwhm1, "p_fwhm2": _P.fwhm2, "p_sym2": _P.symmetry2, "p_sym1": _P.symmetry1,
    "p_rt_mode": MODE_TARGET,
    "p_target_rs": _PD.target_resolution, "p_target_rs__sl": _PD.target_resolution,
    "p_t2": _PD.t1 + float(separation_for_resolution(_PD.target_resolution, _PD.fwhm1, _PD.fwhm2)),
    "p_total_area": _P.total_area, "p_dt": _P.dt, "p_auto_range": True, "p_margin": _P.range_margin_fwhm,
    "p_t_start": _P.t_start, "p_t_end": _P.t_end, "p_baseline": 0.0,
    "p_noise_on": False, "p_noise_sd": 1.0, "p_noise_seed": _P.noise_seed,
    "w_link": "Independent", "w_ratio": 1.0,
    "p_tailing": TAILING_LABELS[TAILING_CONSTANT_FWHM],
    "s_baseline_model": _S.baseline_model, "s_noise_k": _S.noise_k, "s_smooth": _S.smoothing_fraction,
    "s_valley": _S.valley_min_depth_rel * 100, "s_shoulder": _S.shoulder_min_depth_rel * 100,
    "s_shoulder_slope": _S.shoulder_min_slope_rel * 100, "s_min_peak": _S.min_peak_height_rel * 100,
    "s_limit": _S.limit_threshold_rel * 100,
    "spec_peak": "Peak 1", "pair_share": 100.0,
}
SYNCED = {"p_area1": (0.0, 100.0, 0.01), "p_target_rs": (0.3, 3.0, 0.01)}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("active_scenario", None)
st.session_state.setdefault("scn_select", 0)
st.session_state.setdefault("my_scn", [])          # user scenarios (records + an 'id')
st.session_state.setdefault("mc", None)
st.session_state.setdefault("mc_loaded_from", None)
st.session_state.setdefault("from_mc_sim", None)
for _k, _v in {"ui_mode": "Teaching", "presenter": False, "full_prec": False, "challenge": False,
               "ch_revealed": False, "ch_td": None, "undo": [], "redo": [], "view": "Areas",
               "show_prev": False, "zoom": "Peak cluster", "keep_zoom": True, "bias_unit": "pp",
               "starter": STARTER_DEFAULT, "step": 0, "spec_on": False, "spec_kind": "NMT (≤)",
               "spec_value": 5.0, "spec_dec": 2, "obs": None, "tor_amount": True, "tor_rs": 0.1, "tor_as": 0.1,
               "tor_w": 10.0, "tor_amt": 10.0, "sens_y": "Reported %"}.items():
    st.session_state.setdefault(_k, _v)

# widgets of tabs or sections that are not drawn in a run lose their value in Streamlit; writing every widget
# value back as ordinary session state keeps it (buttons, uploads and chart selections cannot be written).
_PERSIST_TYPES = ("double_value", "int_value", "bool_value", "string_value", "string_array_value",
                  "double_array_value", "int_array_value")


def _persist_widget_state():
    try:
        from streamlit.runtime.state import get_session_state
        stt = get_session_state()._state
        meta_of = stt._new_widget_state.widget_metadata
    except Exception:          # pragma: no cover - internal API changed: degrade gracefully
        return
    for k in list(st.session_state.keys()):
        try:
            wid = stt._key_id_mapper.get_id_from_key(k, None)
            meta = meta_of.get(wid) if wid else None
            if meta is None or meta.value_type not in _PERSIST_TYPES:
                continue
            v = st.session_state[k]
            if v is None or isinstance(v, dict):       # empty widgets, chart selection state
                continue
            st.session_state[k] = v
        except Exception:
            continue


_persist_widget_state()
TEACH = st.session_state.ui_mode == "Teaching"
FULLP = bool(st.session_state.full_prec)
SYM_MIN, SYM_MAX, SYM_STEP = 0.6, 2.5, 0.05     # As range of every control (the Monte Carlo keeps 0.7-1.4)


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
    st.session_state.starter = None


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
    st.session_state.starter = STARTER_DEFAULT
    st.session_state.obs = None


def apply_starter():
    """D1: load a named starting case (thresholds and measurement settings are kept)."""
    name = st.session_state.starter
    if name not in STARTERS:
        return
    changes, focus, _ = STARTERS[name]
    keep = params_from_state()
    p = ChromatogramParameters(**changes).copy(total_area=keep.total_area, baseline_offset=keep.baseline_offset,
                                               noise_sd=keep.noise_sd, noise_seed=keep.noise_seed)
    apply_params_to_state(p)
    st.session_state.w_link = LINK_IND
    st.session_state.spec_peak = f"Peak {focus}"
    st.session_state.main_method = M_AUTO_LABEL
    st.session_state.active_scenario = None
    st.session_state.from_mc_sim = None
    st.session_state.obs = None
    st.session_state.pair_share = 100.0


M_AUTO_LABEL = "Automatic dropline"
OBS_SPLITS = {"Dropline (valley or shoulder)": METHOD_DROPLINE, "Tangent skim": METHOD_TANGENT,
              "Exponential skim": METHOD_EXPONENTIAL}


def apply_observation():
    """C1: build the model from the values read on a real chromatogram, and find the true amount
    that gives the reported value under this model."""
    s = st.session_state
    obs = {"t1": s.o_t1, "t2": s.o_t2, "width_kind": s.o_wkind, "w1": s.o_w1, "w2": s.o_w2,
           "shape_kind": s.o_skind, "s1": s.o_s1, "s2": s.o_s2}
    r1, r2 = float(s.o_r1), float(s.o_r2)
    info = {"reported1": r1, "reported2": r2, "split": s.o_split, "rs_cds": float(s.o_rs), "warnings": []}
    if r1 + r2 <= 0 or r1 < 0 or r2 < 0:
        info["error"] = "Enter the reported % area of both peaks (each ≥ 0, not both 0)."
        s.obs = info
        return
    if r1 + r2 > 100.0 + 1e-6:
        info["warnings"].append(f"The two reported values add up to {r1 + r2:.3f} % (> 100 %); "
                                "they are treated as 100 %.")
    pair = min(100.0, r1 + r2)
    p, warn = parameters_from_observation(obs, params_from_state())
    info["warnings"] += warn
    if p.validate():
        info["error"] = " ".join(p.validate())
        s.obs = info
        return
    method = OBS_SPLITS[s.o_split]
    rep1 = 100.0 * r1 / (r1 + r2)
    inv = true_pct_for_reported(p, settings_from_state(), rep1, method)
    info.update(pair_share=pair, reported_pair1=rep1, inversion=inv, rs_model=p.nominal_resolution(),
                fwhm1=p.fwhm1, fwhm2=p.fwhm2, as1=p.symmetry1, as2=p.symmetry2)
    p1 = inv["true_pct1"] if inv["ok"] else rep1
    apply_params_to_state(p.copy(p1_area_pct=float(p1)))
    s.w_link = LINK_IND
    s.pair_share = float(round(pair, 6))
    s.main_method = {METHOD_DROPLINE: M_AUTO_LABEL, METHOD_TANGENT: METHOD_LABELS[METHOD_TANGENT],
                     METHOD_EXPONENTIAL: METHOD_LABELS[METHOD_EXPONENTIAL]}[method]
    s.active_scenario = None
    s.from_mc_sim = None
    s.starter = None
    s.obs = info
    # a minor peak below a few % is invisible at full scale: open on the minor-peak zoom
    if min(r1, r2) < 3.0:
        s.zoom = "Minor-peak detail (y × 10)"


def clear_observation():
    st.session_state.obs = None


def spec_from_state() -> SpecLimit:
    s = st.session_state
    return SpecLimit(enabled=bool(s.spec_on), peak=2 if s.spec_peak == "Peak 2" else 1,
                     kind=SPEC_NLT if str(s.spec_kind).startswith("NLT") else SPEC_NMT,
                     value=float(s.spec_value), decimals=int(s.spec_dec), pair_share=float(s.pair_share))


def on_spec_toggle():
    """Switching the limit on: start from the peak's current true value (rounded) as a neutral limit."""
    s = st.session_state
    if s.spec_on and not s.get("spec_value_set"):
        a1 = float(s.p_area1)
        true = (a1 if s.spec_peak != "Peak 2" else 100.0 - a1) * float(s.pair_share) / 100.0
        s.spec_value = round_half_up(true, int(s.spec_dec))


def next_step(d):
    st.session_state.step = int(np.clip(int(st.session_state.step or 0) + d, 0, 5))


def set_step(k):
    st.session_state.step = int(k)


# ----- peak widths: independent, equal or locked ratio -----------------------
W_MIN, W_MAX = 0.002, 5.0            # absolute limits (measured peaks may be narrow or broad)
LINK_IND, LINK_EQ, LINK_RATIO = "Independent", "Equal", "Locked ratio"


def _clampw(v):
    return float(np.clip(round(float(v), 5), W_MIN, W_MAX))


def w_slider_bounds():
    """Range and step of the width sliders: 0.02-0.50 min, widened to contain the current widths."""
    s = st.session_state
    lo_, hi_ = min(float(s.p_fwhm1), float(s.p_fwhm2)), max(float(s.p_fwhm1), float(s.p_fwhm2))
    lo = 0.02 if lo_ >= 0.02 else max(W_MIN, float(np.floor(lo_ * 0.5 * 1e4) / 1e4))
    hi = 0.50 if hi_ <= 0.50 else min(W_MAX, float(np.ceil(hi_ * 2 * 10) / 10))
    step = 0.001 if lo >= 0.01 else 0.0001
    return lo, hi, step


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
    st.session_state.starter = None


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
        fwhm1=float(s.p_fwhm1), fwhm2=float(s.p_fwhm2), symmetry2=float(s.p_sym2), symmetry1=float(s.p_sym1),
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
        "p_t1": p.t1, "p_fwhm1": _clampw(p.fwhm1), "p_fwhm2": _clampw(p.fwhm2),
        "p_sym2": float(np.clip(p.symmetry2, SYM_MIN, SYM_MAX)), "p_sym1": float(np.clip(p.symmetry1, SYM_MIN, SYM_MAX)),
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


def restore_record(rec: dict):
    """Put a scenario record (parameters, thresholds, split method) into the panel (callback-safe)."""
    apply_params_to_state(ChromatogramParameters.from_dict(rec["params"]),
                          IntegrationSettings(**{k: v for k, v in rec.get("settings", {}).items()
                                                 if k in IntegrationSettings.__dataclass_fields__}))
    split = rec.get("split", SPLIT_AUTO)
    st.session_state.main_method = SPLIT_LABELS.get(split, SPLIT_LABELS[SPLIT_AUTO])
    if split == SPLIT_MANUAL and rec.get("manual_time") is not None:
        st.session_state.pending_manual = rec["manual_time"]
        st.session_state.manual_td = rec["manual_time"]
    st.session_state.active_scenario = None
    st.session_state.from_mc_sim = None
    st.session_state.starter = None


# ----- undo / redo (U8) ---------------------------------------------------------
UNDO_MAX = 60


def _norm_record(rec: dict) -> str:
    """Comparable key of a record: ignores inputs that do not affect the chromatogram."""
    p = dict(rec["params"])
    if p.get("rt_mode") == RT_MODE_TARGET:
        p.pop("t2", None)
    else:
        p.pop("target_resolution", None)
    if p.get("auto_range", True):
        for k in ("t_start", "t_end"):
            p.pop(k, None)
    else:
        p.pop("range_margin_fwhm", None)
    if not p.get("noise_sd"):
        p.pop("noise_seed", None)
    mt = rec.get("manual_time")
    return json.dumps([p, rec.get("settings"), rec.get("split"), None if mt is None else round(float(mt), 6)],
                      sort_keys=True, default=str)


def history_track(rec: dict):
    """Called once per run with the current record: a changed record becomes a new undo step."""
    U = st.session_state.undo
    key = _norm_record(rec)
    if U and U[-1][0] == key:
        return
    U.append((key, rec))
    del U[:-UNDO_MAX]
    if len(U) > 1:
        st.session_state.redo = []


def undo():
    U, R = st.session_state.undo, st.session_state.redo
    if len(U) > 1:
        R.append(U.pop())
        restore_record(U[-1][1])


def redo():
    U, R = st.session_state.undo, st.session_state.redo
    if R:
        item = R.pop()
        U.append(item)
        saved = list(R)
        restore_record(item[1])
        st.session_state.redo = saved


# ----- teaching helpers ------------------------------------------------------------
def do_swap():
    """F5: exchange the two peaks' area, width and symmetry (retention times stay)."""
    p = params_from_state()
    q = swap_peaks(p)
    if p.rt_mode == RT_MODE_TARGET:
        q = q.copy(target_resolution=round(p.nominal_resolution(), 6))
    apply_params_to_state(q)
    st.session_state.active_scenario = None
    _touch()


def challenge_random():
    """F3: a random chromatogram whose parameters stay hidden until revealed."""
    rng = np.random.default_rng()
    for _ in range(200):
        a1 = float(np.round(10 ** rng.uniform(np.log10(0.5), np.log10(40)), 2))
        if rng.random() < 0.3:
            a1 = round(100 - a1, 2)
        rs = float(np.round(rng.uniform(0.7, 1.7), 2))
        s2 = float(np.round(rng.choice(np.arange(0.8, 1.81, 0.05)), 2))
        s1 = float(np.round(rng.choice([1.0, 1.0, 1.0, 1.1, 1.2, 1.3, 0.9]), 2))
        f1 = float(np.round(rng.uniform(0.07, 0.14), 3))
        f2 = float(np.round(f1 * rng.uniform(0.8, 1.4), 3))
        p = params_from_state().copy(p1_area_pct=a1, target_resolution=rs, symmetry1=s1, symmetry2=s2, fwhm1=f1,
                                     fwhm2=f2, rt_mode=RT_MODE_TARGET, noise_sd=0.0)
        if not p.validate() and simulate(p, settings_from_state()).integ.integrable:
            break
    apply_params_to_state(p)
    st.session_state.p_noise_on = False
    st.session_state.challenge = True
    st.session_state.ch_revealed = False
    st.session_state.ch_td = None
    st.session_state.active_scenario = None
    _touch()


def challenge_toggle():
    st.session_state.ch_revealed = False
    st.session_state.ch_td = None


def challenge_click(chart_key):
    x = clicked_x(chart_key)
    if x is not None and RESULT is not None and not st.session_state.ch_revealed:
        st.session_state.ch_td = _snap_td(x, RESULT)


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
    if st.session_state.get("starter") in STARTERS:
        return st.session_state.starter
    obs = st.session_state.get("obs")
    if sc is None and obs is not None and "error" not in obs:
        return "From your chromatogram"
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


def fpct(v, unit=" %"):
    """Percentage for display: 2 decimals (rounded view) or 4 (full precision)."""
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:.4f}{unit}" if FULLP else f"{v:.2f}{unit}"


def fpp(v, unit=" pp"):
    """Signed bias in percentage points; small values keep 2 significant digits in the rounded view."""
    if v is None or not np.isfinite(v):
        return "n/a"
    if FULLP:
        return f"{v:+.4f}{unit}"
    a = abs(v)
    if a >= 0.095:
        return f"{v:+.2f}{unit}"
    if a >= 0.0005:
        return f"{v:+.3f}{unit}"
    return f"≈ 0{unit}"


def frep(v, unit=" %"):
    """A reported/true % value: 4 decimals (full precision), else 3 below 1 % and 2 above."""
    if v is None or not np.isfinite(v):
        return "n/a"
    if FULLP:
        return f"{v:.4f}{unit}"
    return f"{v:.3f}{unit}" if abs(v) < 1 else f"{v:.2f}{unit}"


def frel(v, unit=" %"):
    """Relative bias (% of the peak's own true amount)."""
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:+.3f}{unit}" if FULLP else f"{v:+.1f}{unit}"


def fboth(pp, rel, peak=None):
    """Bias in both units: '−0.69 pp (−13.9 % of peak 1)'."""
    tail = f" of peak {peak}" if peak else ""
    return f"{fpp(pp)} ({frel(rel)}{tail})"


def fnum(v, nd_short=2, nd_full=4, unit=""):
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:.{nd_full if FULLP else nd_short}f}{unit}"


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


# ----- reporting settings in the link: ?r=<token> (peak of interest, pair share, specification) ----------
_RT_KEYS = ("spec_peak", "pair_share", "spec_on", "spec_kind", "spec_value", "spec_dec", "bias_unit")
_RT_DEFAULT = {"spec_peak": "Peak 1", "pair_share": 100.0, "spec_on": False, "spec_kind": "NMT (≤)",
               "spec_value": 5.0, "spec_dec": 2, "bias_unit": "pp"}


def report_token() -> str:
    import base64
    d = {k: st.session_state[k] for k in _RT_KEYS if st.session_state.get(k) != _RT_DEFAULT[k]}
    if not d:
        return ""
    return base64.urlsafe_b64encode(json.dumps(d, separators=(",", ":")).encode()).decode().rstrip("=")


def apply_report_token(tok: str):
    import base64
    d = json.loads(base64.urlsafe_b64decode(tok + "=" * (-len(tok) % 4)).decode())
    for k, v in d.items():
        if k in _RT_KEYS and isinstance(v, (int, float, str, bool)):
            st.session_state[k] = v
    if "spec_value" in d:
        st.session_state.spec_value_set = True


_rtok = st.query_params.get("r")
if _rtok and st.session_state.get("_applied_rtoken") != _rtok:
    st.session_state._applied_rtoken = _rtok
    try:
        apply_report_token(_rtok)
    except Exception:  # malformed link part: keep the current settings
        st.toast("The reporting settings in the link could not be read.")

# ----- shareable link (U7): ?s=<token> restores parameters, thresholds and split method ------------------
_tok = st.query_params.get("s")
if _tok and st.session_state.get("_applied_token") != _tok:
    st.session_state._applied_token = _tok
    try:
        restore_record(token_to_record(_tok))
        st.toast("Parameters loaded from the link.")
    except ValueError as _exc:
        st.toast(f"The link could not be read: {_exc}")

PRESENTER = bool(st.session_state.presenter)
viz.set_font_scale(1.35 if PRESENTER else 1.0)
if PRESENTER:
    st.markdown("""<style>
      html {font-size: 19px;}
      div[data-testid="stMetricValue"] {font-size: 1.7rem !important;}
      .stTabs [data-baseweb="tab"] p {font-size: 1.05rem;}
    </style>""", unsafe_allow_html=True)


def _sym_caption(v):
    r = float(symmetry_to_sigma_ratio(v))
    kind = "symmetric" if abs(v - 1) < 1e-9 else ("fronting" if v < 1 else "tailing")
    return f"{kind} · σ_trailing/σ_leading = {r:.2f}"


HIDE_PARAMS = bool(st.session_state.challenge and not st.session_state.ch_revealed)


def section(title, expanded=True):
    """Sidebar section: an expander, or a plain container while the challenge hides the parameters
    (expanders cannot be nested in the 'hidden parameters' expander)."""
    if HIDE_PARAMS:
        c = st.container()
        c.markdown(f"**{title}**")
        return c
    return st.expander(title, expanded=expanded)


def _peaks_section():
    synced(st, "Peak 1 area (%)", "p_area1", "%.4f" if FULLP else "%.2f",
           help_="True share of peak 1 in the area of the two peaks. Peak 2 = 100 % − peak 1.")
    st.markdown(f"Peak 2 area: **{fpct(100 - st.session_state.p_area1)}** "
                "<span class='small-note'>(100 % − peak 1)</span>", unsafe_allow_html=True)
    st.button("⇄ Swap the two peaks", on_click=do_swap, width="stretch",
              help="Exchange area, width and symmetry of the two peaks (retention times stay), e.g. turn "
                   "'small impurity before a large peak' into 'large peak followed by a small impurity'.")


def _shapes_section():
    wlo, whi, wstep = w_slider_bounds()
    wf = "%.4f" if wstep < 0.001 else "%.3f"
    st.markdown("**Peak 1** <span class='small-note'>(elutes first)</span>", unsafe_allow_html=True)
    if not TEACH:
        st.number_input("Retention time t₁ (min)", 0.05, 200.0, step=0.05, key="p_t1", format="%.4f",
                        on_change=_touch)
    st.slider("Width FWHM₁ (min)", wlo, whi, step=wstep, key="p_fwhm1", format=wf,
              on_change=_apply_link, args=(1,), help="Full width at half maximum of peak 1.")
    st.slider("Symmetry As₁", SYM_MIN, SYM_MAX, step=SYM_STEP, key="p_sym1", format="%.2f",
              on_change=_touch,
              help="Symmetry factor As = W₀.₀₅/(2d): 1 = symmetric (Gaussian), < 1 fronting, > 1 tailing. "
                   "Model: σ_trailing/σ_leading = 2·As − 1. A tailing peak 1 spreads towards peak 2.")
    st.caption(_sym_caption(st.session_state.p_sym1))
    st.markdown("**Peak 2** <span class='small-note'>(elutes second)</span>", unsafe_allow_html=True)
    st.slider("Width FWHM₂ (min)", wlo, whi, step=wstep, key="p_fwhm2", format=wf,
              on_change=_apply_link, args=(2,), disabled=st.session_state.w_link == LINK_EQ,
              help="Full width at half maximum of peak 2.")
    st.slider("Symmetry As₂", SYM_MIN, SYM_MAX, step=SYM_STEP, key="p_sym2", format="%.2f",
              on_change=_touch,
              help="Symmetry factor As = W₀.₀₅/(2d): 1 = symmetric, < 1 fronting (spreads towards peak 1), "
                   "> 1 tailing. Model: σ_trailing/σ_leading = 2·As − 1.")
    st.caption(_sym_caption(st.session_state.p_sym2))
    st.markdown("<span class='small-note'>Scale both widths</span>", unsafe_allow_html=True)
    for row in ((0.8, 0.9), (1.1, 1.25)):
        bc = st.columns(2)
        for j, f in enumerate(row):
            bc[j].button(f"×{f:g}", key=f"wscale_{f}", on_click=scale_both_widths, args=(f,), width="stretch",
                         help=f"Multiply both widths by {f:g}")
    st.caption(f"FWHM₂/FWHM₁ = {st.session_state.p_fwhm2 / st.session_state.p_fwhm1:.2f}"
               + (" (locked)" if st.session_state.w_link == LINK_RATIO else "")
               + (" · Rs kept: t₂ follows the widths" if st.session_state.p_rt_mode == MODE_TARGET else
                  " · fixed times: Rs changes with the widths"))
    if st.toggle("More shape options", key="more_shape",
                 help="Width link between the two sliders and the tailing convention."):
        st.segmented_control("Width link", [LINK_IND, LINK_EQ, LINK_RATIO], key="w_link", required=True,
                             on_change=on_link_change,
                             help="Independent: each slider moves one peak. Equal: both peaks always have the "
                                  "same width. Locked ratio: moving either slider scales both, keeping "
                                  "FWHM₂/FWHM₁ constant.")
        st.segmented_control(
            "Tailing convention", list(TAILING_LABELS.values()), key="p_tailing", required=True,
            on_change=_touch,
            help="How As changes a peak (both peaks). Constant FWHM: the entered FWHM is kept and As only "
                 "moves width from one side to the other, so half-height Rs does not change with As. Constant "
                 "leading half-width: the front of the peak is kept and only the tail grows; the actual FWHM "
                 "becomes FWHM × As and Rs falls as tailing increases. The Monte Carlo always uses "
                 "constant FWHM.")
    if st.session_state.p_tailing == TAILING_LABELS[TAILING_CONSTANT_LEADING]:
        st.caption(f"Constant leading half-width: actual FWHM₁ = "
                   f"{st.session_state.p_fwhm1 * st.session_state.p_sym1:.3f} min, "
                   f"FWHM₂ = {st.session_state.p_fwhm2 * st.session_state.p_sym2:.3f} min "
                   "(the sliders set the symmetric-equivalent width)")


def _separation_section():
    st.radio("Retention mode", [MODE_TARGET, MODE_FIXED], key="p_rt_mode", on_change=on_mode_change,
             help="Target resolution: you choose Rs and t₂ is placed accordingly. Fixed retention times: "
                  "you choose t₂ and Rs follows from the times and widths.")
    if st.session_state.p_rt_mode == MODE_TARGET:
        synced(st, "Target resolution Rs", "p_target_rs", "%.4f" if FULLP else "%.2f",
               help_="Rs = 1.18 × (t₂ − t₁) / (FWHM₁ + FWHM₂), at half height.")
        cols = st.columns(6)
        for j, v in enumerate(RS_PRESETS):
            cols[j].button(f"{v:g}", key=f"rs_{v}", on_click=set_rs_preset, args=(v,), width="stretch",
                           help=f"Rs = {v:g}")
        st.caption(f"Computed t₂ = {params_from_state().effective_t2():.3f} min")
    else:
        if TEACH:
            st.caption(f"t₁ = {st.session_state.p_t1:.3f} min (Full mode to change)")
        st.number_input("Retention time t₂ (min)", 0.05, 200.0, step=0.01, key="p_t2", format="%.4f",
                        on_change=_touch)
        st.caption(f"Rs from times and widths = {params_from_state().nominal_resolution():.3f}")


def _observation_form():
    st.caption("Enter what your data system reports for the two peaks, in elution order. The model takes your "
               "retention times, widths and symmetries, then finds the **true** amount that would give your "
               "**reported** value with this integration.")
    st.selectbox("Width given as", list(WIDTH_KINDS), format_func=WIDTH_KINDS.get, key="o_wkind")
    st.selectbox("Shape given as", list(SHAPE_KINDS), format_func=SHAPE_KINDS.get, key="o_skind")
    st.caption("Width: " + ("plate number N (half height)" if st.session_state.o_wkind == "plates" else
                            "minutes") + " · Shape: " + ("As" if st.session_state.o_skind == SHAPE_AS else "b/a"))
    c1, c2 = st.columns(2)
    for c, k, lab in ((c1, "1", "Peak 1"), (c2, "2", "Peak 2")):
        c.markdown(f"**{lab}**")
        c.number_input("tR (min)", 0.05, 200.0, step=0.01, key=f"o_t{k}", format="%.3f")
        # fixed label/limits: a widget whose identity changes would lose its value
        c.number_input("Width (min) or N", 0.0001, 1e7, step=0.001, key=f"o_w{k}", format="%.5g",
                       help="In the unit chosen under 'Width given as': minutes, or the plate number N.")
        c.number_input("Shape", 0.2, 5.0, step=0.05, key=f"o_s{k}", format="%.2f",
                       help="As (symmetry/tailing factor) or b/a, as chosen under 'Shape given as'.")
        c.number_input("Reported % area", 0.0, 100.0, step=0.01, key=f"o_r{k}", format="%.3f")
    st.selectbox("Your data system split the peaks with", list(OBS_SPLITS), key="o_split")
    st.number_input("Rs reported by your data system (optional, 0 = not given)", 0.0, 20.0, step=0.01,
                    key="o_rs", format="%.2f")
    st.button("Apply to the model", type="primary", on_click=apply_observation, width="stretch", key="o_apply")
    st.caption("Assumptions: two bi-Gaussian peaks on a flat baseline; widths and symmetries as measured (constant "
               "FWHM); values measured on overlapping peaks are themselves slightly distorted. Other peaks in your "
               "chromatogram only enter through the share of the two peaks in the total.")


for _k, _v in {"o_wkind": WIDTH_FWHM, "o_skind": SHAPE_AS, "o_t1": 8.2, "o_t2": 8.45, "o_w1": 0.12, "o_w2": 0.13,
               "o_s1": 1.0, "o_s2": 1.0, "o_r1": 0.12, "o_r2": 99.5, "o_split": list(OBS_SPLITS)[0],
               "o_rs": 0.0}.items():
    st.session_state.setdefault(_k, _v)


def _spec_section():
    st.segmented_control("Peak of interest", ["Peak 1", "Peak 2"], key="spec_peak", required=True,
                         help="The peak whose reported result is put first (result card, tornado, curves) and to "
                              "which the specification limit applies.")
    st.number_input("Share of the two peaks in the total area (%)", 0.01, 100.0, step=0.1, key="pair_share",
                    format="%.3f",
                    help="100 % when the chromatogram has only these two peaks. With other peaks, the reported "
                         "% of a peak is its share of the pair × this value; other peaks are not affected by "
                         "this split.")
    st.toggle("Specification limit", key="spec_on", on_change=on_spec_toggle,
              help="Compare the decision from the reported value with the decision the true value would give.")
    if st.session_state.spec_on:
        c1, c2 = st.columns([1.15, 1])
        c1.selectbox("Type", ["NMT (≤)", "NLT (≥)"], key="spec_kind",
                     help="NMT: not more than (impurity limit). NLT: not less than (content limit).")
        c2.number_input("Limit (% area)", 0.0, 100.0, step=0.01, key="spec_value", format="%.3f",
                        on_change=lambda: st.session_state.update(spec_value_set=True))
        st.number_input("Decimals on the report", 0, 4, step=1, key="spec_dec",
                        help="Reported and true values are rounded (half up) to this number of decimals before "
                             "being compared with the limit, as on a report.")


with st.sidebar:
    st.segmented_control("Mode", ["Teaching", "Full"], key="ui_mode", required=True,
                         help="Teaching: the controls and tabs needed to explore the relationships. Full: also "
                              "integration thresholds, sampling, time range, noise seed, the Monte Carlo and "
                              "Statistics tabs and the diagnostic tables.")
    st.segmented_control("Bias in charts", ["pp", "% of peak"], key="bias_unit", required=True,
                         help="Bias = reported % − true %. pp: percentage points of the total area. % of peak: "
                              "relative to the peak's own true amount (−1 pp on a 10 % peak = −10 %). Tables "
                              "always show both.")
    if not HIDE_PARAMS:
        st.selectbox("Start from a case", list(STARTERS), key="starter", on_change=apply_starter,
                     placeholder="Custom parameters (choose a case)",
                     help="Named situations that show typical effects. Everything stays adjustable.")
        if st.session_state.starter in STARTERS:
            st.caption(STARTERS[st.session_state.starter][2])
    sc, modified = scenario_status()
    if st.session_state.from_mc_sim is not None:
        st.info(f"Loaded **Monte Carlo simulation #{st.session_state.from_mc_sim}**")
    elif HIDE_PARAMS:
        st.markdown("🎓 **Challenge running** · parameters hidden")
    elif st.session_state.obs is not None and "error" not in st.session_state.obs:
        st.markdown("📋 **Built from your chromatogram**")
    elif sc is not None:
        st.markdown(f"Scenario **{sc['id']}**" + (" · <span class='small-note'>modified</span>" if modified else ""),
                    unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.button("◀ Scenario", on_click=nav_scenario, args=(-1,), width="stretch",
              help="Previous of the 27 predefined scenarios (P1 2/5/10 % × As₂ 0.8/1.0/1.2 × Rs 0.8/1.0/1.5)")
    c2.button("Scenario ▶", on_click=nav_scenario, args=(1,), width="stretch", help="Next predefined scenario")
    c1, c2 = st.columns(2)
    c1.button("Reset", on_click=reset_parameters, width="stretch", type="primary",
              help="Back to the default case")
    c2.button("➕ My scenarios", on_click=add_my_scenario, width="stretch", key="add_my_sidebar",
              help="Save the current parameters and split method (automatic/manual dropline or skim) to *My "
                   "scenarios* in the Compare tab, and add them to the comparison.")
    if not HIDE_PARAMS:
        with st.expander("📋 Enter my chromatogram", expanded=False):
            _observation_form()

    lock = st.expander("🔒 Parameters (hidden during the challenge)", expanded=False) if HIDE_PARAMS \
        else st.container()
    with lock:
        with section("1 · Separation", expanded=True):
            _separation_section()
        with section("2 · Peak sizes", expanded=True):
            _peaks_section()
        with section("3 · Widths and shapes", expanded=True):
            _shapes_section()

    with st.expander("4 · Measurement", expanded=False):
        st.number_input("Baseline offset (mAU)", -1000.0, 1000.0, step=1.0, key="p_baseline", on_change=_touch)
        st.toggle("Add Gaussian noise", key="p_noise_on", on_change=_touch)
        if st.session_state.p_noise_on:
            c1, c2 = st.columns(2)
            c1.number_input("Noise SD (mAU)", 0.0, 100.0, step=0.1, key="p_noise_sd", on_change=_touch)
            if not TEACH:
                c2.number_input("Noise seed", 0, 10**9, step=1, key="p_noise_seed", on_change=_touch)
        if not TEACH:
            st.number_input("Total theoretical area (mAU·min)", 1.0, 10000.0, step=10.0, key="p_total_area",
                            on_change=_touch)
            st.number_input("Sampling interval (min)", 0.00002, 0.05, step=0.0005, key="p_dt", format="%.5f",
                            on_change=_touch)
            st.caption(f"{min(st.session_state.p_fwhm1, st.session_state.p_fwhm2) / st.session_state.p_dt:.0f} "
                       "points per FWHM (narrower peak)")
            st.checkbox("Automatic time range", key="p_auto_range", on_change=_touch)
            if st.session_state.p_auto_range:
                st.slider("Margin around peaks (× FWHM)", 6.0, 40.0, step=1.0, key="p_margin", on_change=_touch)
            else:
                c1, c2 = st.columns(2)
                c1.number_input("Start (min)", 0.0, 200.0, step=0.1, key="p_t_start", format="%.3f",
                                on_change=_touch)
                c2.number_input("End (min)", 0.1, 400.0, step=0.1, key="p_t_end", format="%.3f", on_change=_touch)
        else:
            st.caption("Sampling, time range, total area and the noise seed are in Full mode.")

    with st.expander("5 · Reporting and specification", expanded=bool(st.session_state.spec_on)):
        _spec_section()

    if not TEACH:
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

REC = None
if RESULT is not None:
    try:
        REC = current_record()
    except ValueError:
        REC = None
if REC is not None:
    history_track(REC)
    _t = state_token(REC)
    if st.query_params.get("s") != _t:
        st.query_params["s"] = _t
    st.session_state._applied_token = _t
    _rt = report_token()
    if _rt and st.query_params.get("r") != _rt:
        st.query_params["r"] = _rt
    elif not _rt and "r" in st.query_params:
        del st.query_params["r"]
    st.session_state._applied_rtoken = _rt

SPEC = spec_from_state()
PEAK = SPEC.peak
SCALE = SPEC.scale
REL = st.session_state.bias_unit == "% of peak"

GLOSSARY = [
    ("Chromatogram", "Detector signal against time. Each compound gives a peak; its area is proportional to its amount."),
    ("True % area", "The share of each peak in the total area as set in the panel (also called theoretical). "
     "Known in a simulation, never in a real analysis."),
    ("Reported % area", "The share the integrator reports after splitting the summed signal (also called "
     "integrated). This is the reportable result."),
    ("Bias (pp)", "Reported % − true %, in percentage points. A peak missing 1 % of the total area has "
     "−1 pp; the other peak then has +1 pp."),
    ("Relative bias (% of the peak)", "Bias divided by the peak's own true amount: −1 pp on a 10 % peak is −10 %. "
     "It shows how wrong the reported amount of that peak is."),
    ("Specification decision", "Whether the reported value (rounded as on the report) complies with the limit, "
     "compared with the decision the true value would give. A false pass hides an out-of-specification result; "
     "a false fail rejects a compliant one."),
    ("Peak of interest", "The peak whose reported result is shown first and to which the limit applies "
     "(sidebar, 5 · Reporting)."),
    ("Percentage point (pp)", "Difference between two percentages: 5 % → 4 % is −1 pp, which is −20 % of the "
     "peak's own area."),
    ("FWHM", "Full width at half maximum: the peak width at half its height."),
    ("Resolution Rs", "Separation of two peaks relative to their widths: Rs = 1.18 (t₂ − t₁)/(FWHM₁ + FWHM₂). Rs 1.5 "
     "is 'baseline separation' for two similar Gaussian peaks."),
    ("Symmetry factor As", "W₀.₀₅/(2d) at 5 % height: 1 = symmetric, > 1 tailing (long back), < 1 fronting "
     "(long front)."),
    ("Combined signal", "What the detector records: the sum of both peaks (plus baseline and noise). The integrator "
     "only sees this."),
    ("Valley", "A local minimum of the combined signal between two maxima. The dropline goes there."),
    ("Shoulder", "The smaller peak shows only as a bump on a flank, without a valley. Located from the slope "
     "(first derivative)."),
    ("Dropline (perpendicular)", "A vertical line from the valley or shoulder to the baseline; signal left of it "
     "is peak 1, right of it peak 2."),
    ("Tangent / exponential skim", "The small peak (rider) is cut off the large one along a straight or "
     "exponential line under it, instead of a vertical line."),
    ("Area gained / lost", "Signal of one peak counted in the other because of where the boundary lies."),
    ("Zero-bias position", "The dropline position that would give exactly the true areas. It needs the individual "
     "peaks, so an integrator cannot find it."),
    ("Non-integrable", "Neither a valley nor a clear shoulder: the integrator reports no split."),
]

if PRESENTER:
    # presenter: title on its own row so the toolbar keeps readable labels
    st.markdown("### Chromatogram Integration Explorer")
    _, h2, h3, h4, h5, h6, h7 = st.columns([1.2, 0.5, 0.5, 0.6, 0.6, 1.5, 1.8], vertical_alignment="center")
else:
    h1, h2, h3, h4, h5, h6, h7 = st.columns([2.9, 0.42, 0.42, 0.5, 0.5, 1.15, 1.4], vertical_alignment="center")
    h1.markdown("### Chromatogram Integration Explorer")
h2.button("↶", on_click=undo, disabled=len(st.session_state.undo) < 2, width="stretch", key="undo_btn",
          help="Undo: go back to the previous parameters")
h3.button("↷", on_click=redo, disabled=not st.session_state.redo, width="stretch", key="redo_btn",
          help="Redo: re-apply the parameters you undid")
with h4.popover("🔗", width="stretch", help="Share a link to this exact chromatogram"):
    if REC is None:
        st.warning("Fix the parameters first.")
    else:
        base = ""
        try:
            base = (st.context.url or "").split("?")[0]
        except Exception:
            base = ""
        st.markdown("Send this link: it opens the app with these exact parameters, thresholds and split method, "
                    "and the reporting settings (peak of interest, specification limit). The address bar always "
                    "holds the current link too.")
        _r = report_token()
        st.code(f"{base}?s={state_token(REC)}" + (f"&r={_r}" if _r else ""), language=None, wrap_lines=True)
with h5.popover("📖", width="stretch", help="Glossary"):
    for term, text in GLOSSARY:
        st.markdown(f"**{term}** — {text}")
h6.toggle("Presenter", key="presenter", help="Large fonts for projecting. Collapse the sidebar with « for a "
          "wider chart.")
h7.toggle("Full precision", key="full_prec", help="Off: 2 decimals (3 below 1 %), easier to read. On: 4 decimals. "
          "Exports always keep full precision.")
st.caption("Two-component chromatogram simulation · perpendicular-dropline integration · area transfer analysis"
           + (" · **Teaching mode** (switch to Full in the sidebar for all tools)" if TEACH else ""))

TAB_NAMES = ["Explorer", "Compare", "Width & Rs", "Animation", "Maps", "Monte Carlo", "Statistics", "Guide"]
TAB_FULL_ONLY = ("Monte Carlo", "Statistics")
_shown_tabs = [t for t in TAB_NAMES if not (TEACH and t in TAB_FULL_ONLY)]
# stateful tabs: only the open tab runs (fast reruns, Monte Carlo results loaded on demand)
TABS = dict(zip(_shown_tabs, st.tabs(_shown_tabs, key="tab", on_change="rerun")))


def tab_open(name):
    c = TABS.get(name)
    return c is not None and c.open is not False


# ---------------------------------------------------------------------------
# Tab 1 - Interactive explorer
# ---------------------------------------------------------------------------
def _word(x):
    if not np.isfinite(x):
        return "n/a"
    return "no bias" if abs(x) < 0.005 else ("underestimated" if x < 0 else "overestimated")


def _card(v, main=True):
    k = v["peak"]
    rel, pp = v["rel_bias"], v["bias_pp"]
    if not np.isfinite(pp):
        cls, btxt = "rc-zero", "no result"
    elif abs(pp) < 0.0005 and abs(rel) < 0.05:
        cls, btxt = "rc-zero", "no bias"
    else:
        cls = "rc-under" if pp < 0 else "rc-over"
        btxt = f"{fpp(pp)} · {frel(rel)} of peak {k}"
    word = ("" if not np.isfinite(pp) or cls == "rc-zero" else
            (" · underestimated" if pp < 0 else " · overestimated"))
    return (f"<div class='rc {'rc-main' if main else 'rc-small'}'>"
            f"<div class='rc-t'>Peak {k} · reported{word}</div>"
            f"<div class='rc-v'>{frep(v['reported'])}</div>"
            f"<div class='rc-s'>true {frep(v['true'])}</div>"
            f"<div class='rc-b {cls}'>{btxt}</div></div>")


def _spec_card(r, skim):
    v = peak_values(r, skim, SPEC.peak, 1.0)
    d = spec_decision(v["true"], v["reported"], SPEC)
    cls = {"ok": "rc-ok", "bad": "rc-bad", "warn": "rc-warn"}[d["severity"]]
    nd = SPEC.decimals

    def word(ok):
        return "—" if ok is None else ("complies" if ok else "does not comply")
    rr = "n/a" if not np.isfinite(d["reported_rounded"]) else f"{d['reported_rounded']:.{nd}f} %"
    margin = ("" if not np.isfinite(d["margin"]) else
              f"<div class='rc-s'>room to the limit on the report: {d['margin']:+.{nd}f} %</div>")
    return (f"<div class='rc {cls}'><div class='rc-t'>Limit {SPEC.text()} · peak {SPEC.peak}</div>"
            f"<div class='rc-s'>Reported {rr} → <b>{word(d['reported_complies'])}</b></div>"
            f"<div class='rc-s'>True {d['true_rounded']:.{nd}f} % → <b>{word(d['true_complies'])}</b></div>"
            f"<div class='rc-dec'>{d['label']}</div>{margin}</div>")


def result_card(r, skim=None):
    """A1: the reportable result first: peak of interest (large), the other peak, and the specification decision."""
    other = 2 if PEAK == 1 else 1
    c1, c2, c3 = st.columns([1.25, 1.0, 1.45])
    c1.markdown(_card(peak_values(r, skim, PEAK, SCALE), True), unsafe_allow_html=True)
    c2.markdown(_card(peak_values(r, skim, other, SCALE), False), unsafe_allow_html=True)
    if SPEC.enabled:
        c3.markdown(_spec_card(r, skim), unsafe_allow_html=True)
    else:
        ig = r.integ
        label = METHOD_LABELS[skim.method] if skim is not None else ig.status_label
        c3.markdown(
            f"<div class='rc'><div class='rc-t'>How it was integrated</div>"
            f"<div style='margin:4px 0'>{chip(ig.status_label)}{chip(label) if skim is not None else ''}</div>"
            f"<div class='rc-s'>Actual Rs <b>{fnum(r.actual_rs, 2, 3)}</b> · set {PARAMS.nominal_resolution():.2f}</div>"
            f"<div class='rc-s'>Add a specification limit in the sidebar (5 · Reporting) to see whether the "
            f"decision changes.</div></div>", unsafe_allow_html=True)
    if abs(SCALE - 1.0) > 1e-9:
        st.markdown(f"<span class='small-note'>Values are % of the whole chromatogram: the two peaks make up "
                    f"{SPEC.pair_share:.3f} % of the total area (sidebar, 5 · Reporting). Relative biases do "
                    f"not depend on this.</span>", unsafe_allow_html=True)


def metrics_row(r, skim=None):
    """Secondary indicators under the chart."""
    b, ig = r.balance, r.integ
    cols = st.columns([1.2, 1, 1.2, 1.2])
    label = METHOD_LABELS[skim.method] if skim is not None else ig.status_label
    with cols[0]:
        st.markdown("<div class='small-note'>Integration</div>" + chip(ig.status_label)
                    + (chip(label) if skim is not None else ""), unsafe_allow_html=True)
        st.markdown(f"<div class='small-note'>{r.label}</div>", unsafe_allow_html=True)
    tgt = PARAMS.nominal_resolution()
    kw = dict(delta_color="off", delta_arrow="off")
    cols[1].metric("Actual Rs", fnum(r.actual_rs, 2, 3), delta=f"set {tgt:.2f}", **kw,
                   help="Half-height resolution re-measured on the generated individual profiles "
                        "(set = value implied by the parameters).")
    if skim is not None:
        cols[2].metric("Split", f"{skim.t_from:.3f} → {skim.t_to:.3f}", delta="min (skim line)", **kw)
        cols[3].metric(f"Rider = peak {skim.rider}", fpct(100 * skim.rider_area / skim.total_area),
                       delta=f"{skim.rider_area:.4f} mAU·min" if FULLP else "area above the skim", **kw,
                       help="The rider is the component without the tallest maximum; its area is the signal "
                            "above the skim line.")
    else:
        cols[2].metric("Dropline", fnum(ig.drop_time, 3, 4, " min") if ig.integrable else "—",
                       delta=(f"zero-bias at {r.zero_bias_time:.3f}" if np.isfinite(r.zero_bias_time) else "—"),
                       **kw, help="Where the integrator splits; the zero-bias position needs the true profiles.")
        cols[3].metric("Net P1→P2", fpct(b.pct_of_total(b.net_transfer_1_to_2) * SCALE),
                       delta=f"{fmt(b.net_transfer_1_to_2, 4)} mAU·min" if FULLP else "of the total area", **kw,
                       help="(P1 signal counted as P2) − (P2 signal counted as P1), as % of the total area.")


STEP_NAMES = {0: "Off", 1: "1 Signal", 2: "2 True peaks", 3: "3 Boundary", 4: "4 Transfer", 5: "5 Result"}


def chain_row(r, skim=None):
    """B1: the chain from the inputs to the reported value; 'Show' highlights that step on the chart."""
    stages = result_chain(r, skim, PEAK, SCALE)
    cur = int(st.session_state.step or 0)
    cols = st.columns(5)
    for k, ((title, txt), col) in enumerate(zip(stages, cols), start=1):
        arrow = " →" if k < 5 else ""
        col.markdown(f"<div class='ch {'ch-on' if cur == k else ''}'><div class='ch-t'>{title}{arrow}</div>"
                     f"{txt}</div>", unsafe_allow_html=True)
        col.button("Show on chart" if cur != k else "Shown ✓", key=f"chain_{k}", on_click=set_step,
                   args=(0 if cur == k else k,), width="stretch", type="tertiary")


@st.cache_data(show_spinner=False, max_entries=40)
def cached_tornado(params_json: str, settings_json: str, method: str, steps_json: str, peak: int, scale: float,
                   include_amount: bool):
    df = tornado_table(ChromatogramParameters.from_dict(json.loads(params_json)),
                       IntegrationSettings(**json.loads(settings_json)), method, json.loads(steps_json), peak,
                       scale, include_amount)
    return df, dict(df.attrs)


def _dec_icon(code):
    return {"correct_pass": "✓ complies", "correct_fail": "✓ fails", "false_pass": "✗ false pass",
            "false_fail": "✗ false fail", "no_result": "— no result"}.get(code, "")


def tornado_section(skim):
    """B2: which input moves the reported result most (and does any small change cross the limit?)."""
    st.markdown(f"#### 🌪 Which input moves the reported result of peak {PEAK} most?")
    c1, c2 = st.columns([1.25, 3.75])
    with c1:
        st.toggle("Include the true amount", key="tor_amount",
                  help="The smaller peak's true amount ±10 %: a real change of the sample, shown for scale.")
        with st.popover("Step sizes", width="stretch"):
            st.number_input("Rs ±", 0.01, 1.0, step=0.01, key="tor_rs")
            st.number_input("As ±", 0.01, 0.5, step=0.01, key="tor_as")
            st.number_input("Widths ± (%)", 1.0, 50.0, step=1.0, key="tor_w")
            st.number_input("True amount ± (%)", 1.0, 50.0, step=1.0, key="tor_amt")
        meth = METHOD_DROPLINE if skim is None else skim.method
        st.caption("Each input moves down (blue) and up (orange) by its step, everything else unchanged; every bar "
                   "is a complete chromatogram integrated like the one above"
                   + (" (automatic dropline)." if skim is None else f" ({METHOD_LABELS[meth].lower()}).")
                   + (" Widths and symmetries keep Rs (t₂ moves)." if PARAMS.rt_mode == RT_MODE_TARGET else
                      " Widths and symmetries keep the retention times (Rs changes)."))
    steps = {"resolution": float(st.session_state.get("tor_rs") or TORNADO_STEPS["resolution"]),
             "symmetry1": float(st.session_state.get("tor_as") or TORNADO_STEPS["symmetry1"]),
             "symmetry2": float(st.session_state.get("tor_as") or TORNADO_STEPS["symmetry2"]),
             "fwhm1_rel": float(st.session_state.get("tor_w") or TORNADO_STEPS["fwhm1_rel"]),
             "fwhm2_rel": float(st.session_state.get("tor_w") or TORNADO_STEPS["fwhm2_rel"]),
             "true_amount_rel": float(st.session_state.get("tor_amt") or TORNADO_STEPS["true_amount_rel"])}
    df, attrs = cached_tornado(json.dumps(PARAMS.to_dict(), default=str), json.dumps(SETTINGS.to_dict()), meth,
                               json.dumps(steps, sort_keys=True), PEAK, SCALE, bool(st.session_state.tor_amount))
    df.attrs.update(attrs)
    with c2:
        show_plot(viz.tornado_figure(df, SPEC.value if SPEC.enabled else None, f"limit {SPEC.value:g} %"), "tornado_chart")
    top = df.iloc[0]
    if np.isfinite(top["swing"]):
        st.markdown(f"<span class='small-note'>Largest effect: <b>{top['input']}</b> ({top['step']}) moves the "
                    f"reported value by up to {abs(top['swing']):.3g} pp, i.e. "
                    f"{100 * abs(top['swing']) / attrs['true']:.1f} % of the peak's true amount.</span>",
                    unsafe_allow_html=True)
    tab = pd.DataFrame({
        "Input": df["input"], "Step": df["step"],
        "Input −": df["low_value"], "Reported −": df["reported_low"], "Δ − (pp)": df["delta_low"],
        "Bias − (% of peak)": df["rel_bias_low"],
        "Input +": df["high_value"], "Reported +": df["reported_high"], "Δ + (pp)": df["delta_high"],
        "Bias + (% of peak)": df["rel_bias_high"]})
    if SPEC.enabled:
        tab["Decision −"] = [_dec_icon(spec_decision(t / SCALE, r_ / SCALE, SPEC)["code"])
                             for t, r_ in zip(df["true_low"], df["reported_low"])]
        tab["Decision +"] = [_dec_icon(spec_decision(t / SCALE, r_ / SCALE, SPEC)["code"])
                             for t, r_ in zip(df["true_high"], df["reported_high"])]
    with st.expander("Table", expanded=False):
        nd = 4 if FULLP else 3
        st.dataframe(tab.style.format({"Reported −": f"{{:.{nd}f}}", "Reported +": f"{{:.{nd}f}}",
                                       "Δ − (pp)": "{:+.4f}", "Δ + (pp)": "{:+.4f}",
                                       "Bias − (% of peak)": "{:+.2f}", "Bias + (% of peak)": "{:+.2f}"},
                                      na_rep="—"), hide_index=True, width="stretch")
        st.download_button("Tornado table CSV", tab.to_csv(index=False).encode(), "tornado.csv", "text/csv",
                           on_click="ignore")


LAYERS = ["Peak 1 profile", "Peak 2 profile", "Combined signal", "Baseline", "Dropline",
          "Integrated areas", "Gain/loss regions", "Detected maxima", "Previous chromatogram",
          "Zero-bias reference", "Noise-free signal"]
LAYER_DEFAULT = LAYERS[:9]
VIEW_PRESETS = {
    "Signal": ["Combined signal", "Baseline", "Dropline", "Detected maxima"],
    "Areas": ["Peak 1 profile", "Peak 2 profile", "Combined signal", "Baseline", "Dropline", "Integrated areas",
              "Area labels"],
    "Gain / loss": ["Peak 1 profile", "Peak 2 profile", "Combined signal", "Baseline", "Dropline",
                    "Gain/loss regions", "Area labels"],
    "Everything": LAYER_DEFAULT + ["Area labels", "Zero-bias reference"],
}
ZOOM_SHORT = {"Peak cluster": "Cluster", "Dropline region": "Dropline", "Minor-peak detail (y × 10)": "Small peak",
              "Full window": "Full"}
VIEW_HELP = ("Signal: what the integrator sees. Areas: true peak profiles and the areas assigned to each peak. "
             "Gain / loss: the parts of each peak counted in the other one (hatched). Everything: all layers. "
             "Custom: choose the layers yourself.")
LAYERS = LAYERS + ["Area labels"]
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
        parts.append(f"dropline {prev.integ.drop_time:.3f} → {cur.integ.drop_time:.3f} min (Δ {d:+.3f})")
    elif prev.integ.status_label != cur.integ.status_label:
        parts.append(f"integration {prev.integ.status_label} → {cur.integ.status_label}")
    parts.append(f"P1 reported {fpct(pct(prev))} → {fpct(pct(cur))}")
    parts.append(f"P1 bias {fpp(prev.balance.bias1)} → {fpp(cur.balance.bias1)} "
                 f"({frel(prev.balance.rel_bias1)} → {frel(cur.balance.rel_bias1)} of P1)")
    parts.append(f"Rs {fnum(prev.actual_rs)} → {fnum(cur.actual_rs)}")
    return "Since the previous chromatogram (automatic dropline): " + " · ".join(parts)


def full_results_table(r_auto, shown, skims, method_tab, manual=None):
    """Result table of the displayed split + method comparison + suitability (CSV export)."""
    tab = shown.table()
    rows = []
    for _, m in method_tab.iterrows():
        rows += [("Methods", f"{m['Method']}: P1 reported %", m["P1 reported (%)"], "%"),
                 ("Methods", f"{m['Method']}: P1 bias", m["P1 bias (pp)"], "percentage points"),
                 ("Methods", f"{m['Method']}: P1 relative bias", m["P1 bias (% of P1)"], "% of peak 1"),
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
        "True area (mAU·min)": [b.theo_area1, b.theo_area2],
        "Reported area (mAU·min)": [b.int_area1, b.int_area2],
        "Area gained from other peak": [b.gained1, b.gained2],
        "Area lost to other peak": [b.lost1, b.lost2],
        "Outside integration limits": [b.outside1, b.outside2],
        "Baseline / noise residual": [b.residual1, b.residual2],
        "Net area difference (reported − true)": [b.int_area1 - b.theo_area1, b.int_area2 - b.theo_area2],
        "True % area": [b.theo_pct1, b.theo_pct2],
        "Reported % area": [b.int_pct1, b.int_pct2],
        "Bias (reported − true, pp)": [b.bias1, b.bias2],
        "Relative bias (% of the peak)": [b.rel_bias1, b.rel_bias2],
    }
    return pd.DataFrame(rows, index=["Peak 1", "Peak 2"]).T


@st.cache_data(show_spinner=False, max_entries=40)
def cached_sensitivity(params_json: str, settings_json: str, var: str, values: tuple, rt_mode, method: str):
    return sensitivity_table(ChromatogramParameters.from_dict(json.loads(params_json)),
                             IntegrationSettings(**json.loads(settings_json)), var, np.asarray(values), rt_mode, method)


def _sym_values(_p):
    return np.round(np.arange(SYM_MIN, SYM_MAX + 1e-9, 0.05), 3)


# variable -> (label, values(p), log x, current value(p))
SENS_CHOICES = {
    "target_resolution": ("Resolution Rs", lambda p: np.round(np.linspace(0.5, 2.5, 41), 4), False,
                          lambda p: p.nominal_resolution()),
    "p1_area_pct": ("Peak 1 area (%)",
                    lambda p: np.unique(np.round(np.r_[np.geomspace(0.1, 50, 30), np.linspace(50, 99.9, 12)], 4)),
                    True, lambda p: p.p1_area_pct),
    "symmetry2": ("Peak 2 symmetry As₂", _sym_values, False, lambda p: p.symmetry2),
    "symmetry1": ("Peak 1 symmetry As₁", _sym_values, False, lambda p: p.symmetry1),
    "width_scale": ("Both widths × factor", lambda p: np.round(np.linspace(0.5, 2.5, 41), 3), False, lambda p: 1.0),
    "fwhm1": ("Peak 1 width FWHM₁ (min)", lambda p: np.round(np.linspace(W_MIN, W_MAX, 41), 4), False,
              lambda p: p.fwhm1),
    "fwhm2": ("Peak 2 width FWHM₂ (min)", lambda p: np.round(np.linspace(W_MIN, W_MAX, 41), 4), False,
              lambda p: p.fwhm2),
}

WHAT_CHART = """
* **Black line** – the *combined signal*: what the detector records and the only thing the integrator sees.
* **Blue / orange dotted lines** – the *true* individual peaks (known only because this is a simulation).
* **Shaded areas** – the signal the integrator assigns to peak 1 (blue) and peak 2 (orange).
* **Green dashed line** – the *dropline*: the boundary the integrator puts at the valley or shoulder.
* **Hatched regions** (Gain / loss view) – the tail of one peak that lies on the wrong side of the dropline and is
  counted in the other peak. That transfer is the bias.
* The labels give the reported % of each peak, its true % and the bias (reported − true) in percentage points
  and, in brackets, relative to the peak's own amount.
* **Explain step by step** (above the chart) builds this picture up in five steps, from the recorded signal to the
  reported value; the boxes under the chart give the numbers of each step.

Try: lower **Rs** in the sidebar and watch the dropline move and the hatched region grow; make peak 1 small
(1–5 %) and see how the same Rs costs it a much larger share of its own area.
"""


def report_sections(r, skim) -> dict:
    """Reportable-result sections for the traceability report."""
    import re
    v = peak_values(r, skim, PEAK, SCALE)
    lines = [re.sub(r"\*\*", "", headline(r, skim, PEAK, SCALE)),
             f"Peak of interest: peak {PEAK}; share of the two peaks in the total area: {SPEC.pair_share:g} %",
             f"Reported {v['reported']:.6g} %, true {v['true']:.6g} %, bias {v['bias_pp']:+.6g} pp "
             f"({v['rel_bias']:+.4g} % of the peak)"]
    out = {"REPORTABLE RESULT": lines}
    if SPEC.enabled:
        vs = peak_values(r, skim, SPEC.peak, 1.0)
        d = spec_decision(vs["true"], vs["reported"], SPEC)
        out["SPECIFICATION"] = [f"Limit {SPEC.text()} on peak {SPEC.peak}, {SPEC.decimals} decimals (round half up)",
                                f"Reported {d['reported_rounded']} % -> {'complies' if d['reported_complies'] else 'does not comply'}",
                                f"True {d['true_rounded']} % -> {'complies' if d['true_complies'] else 'does not comply'}",
                                d["label"]]
    obs = st.session_state.obs
    if obs is not None and "error" not in obs:
        inv = obs["inversion"]
        out["BUILT FROM A MEASURED CHROMATOGRAM"] = [
            f"Reported % area entered: peak 1 {obs['reported1']:g} %, peak 2 {obs['reported2']:g} % "
            f"({obs['split']})",
            f"Model FWHM {obs['fwhm1']:.5g} / {obs['fwhm2']:.5g} min, As {obs['as1']:.3g} / {obs['as2']:.3g}, "
            f"Rs {obs['rs_model']:.4g}",
            (f"True peak 1 share of the pair that reproduces the reported value: {inv['true_pct1']:.6g} %"
             if inv["ok"] else inv["message"])] + list(obs.get("warnings", []))
    return out


def observation_banner(r_auto, skim):
    """C1: what was entered from a real chromatogram, and what the model infers from it."""
    obs = st.session_state.obs
    if obs is None:
        return
    if "error" in obs:
        st.error(f"📋 Your chromatogram could not be used: {obs['error']}")
        return
    inv = obs["inversion"]
    pk = PEAK
    rep_k = obs["reported1"] if pk == 1 else obs["reported2"]
    true_pair1 = inv["true_pct1"]
    true_k = (true_pair1 if pk == 1 else 100.0 - true_pair1) * obs["pair_share"] / 100.0 if inv["ok"] else np.nan
    with st.container(border=True):
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        if inv["ok"]:
            c1.markdown(f"📋 **Your chromatogram** · peak {pk} reported **{rep_k:.3f} %** ({obs['split'].lower()}) → "
                        f"with these peaks the model finds a **true value of {true_k:.3f} %** "
                        f"(bias {rep_k - true_k:+.3f} pp, {rel_bias(rep_k - true_k, true_k):+.1f} % of the peak). "
                        f"Model Rs from your times and widths: {obs['rs_model']:.2f}"
                        + (f" (your data system: {obs['rs_cds']:.2f})" if obs["rs_cds"] > 0 else "") + ".")
        else:
            c1.markdown(f"📋 **Your chromatogram** · {inv['message']} The panel uses the reported share as the "
                        "true value.")
        c2.button("Clear", key="obs_clear", on_click=clear_observation, width="stretch")
        notes = list(obs.get("warnings", [])) + ([inv["message"]] if inv.get("message") and inv["ok"] else [])
        c1.caption("Change any input in the sidebar to see how small modifications move the reported value "
                   "(the true amount stays as inferred). " + " ".join(notes))


def explorer_tab():
    if PROBLEMS:
        for p in PROBLEMS:
            st.error(p)
        return
    r_auto = RESULT
    st.session_state.setdefault("main_method", M_AUTO)
    challenge = bool(st.session_state.challenge)
    revealed = bool(st.session_state.ch_revealed)

    # ----- top row: split method · challenge · add -------------------------------------------------------
    mcol, ccol, acol = st.columns([3.4, 1.5, 1.3], vertical_alignment="bottom")
    with acol.popover("➕ Add to my scenarios", width="stretch"):
        st.text_input("Name (optional)", key="my_name_explorer", placeholder="automatic name if empty")
        st.button("Add", key="add_my_explorer", on_click=add_my_scenario, args=("my_name_explorer",),
                  type="primary", width="stretch")
        st.caption("Saves the panel parameters, integration thresholds and the split method shown "
                   "(with the manual dropline position) for the Compare tab.")
    ccol.toggle("🎓 Challenge mode", key="challenge", on_change=challenge_toggle,
                help="Analyst view: the true peaks and the true areas are hidden. Click on the chromatogram where "
                     "you would put the dropline, then reveal the truth and compare your bias with the "
                     "integrator's.")
    if challenge:
        explorer_challenge(r_auto, mcol, revealed)
        return
    method = mcol.segmented_control(
        "Split method shown", SPLIT_OPTIONS, key="main_method", required=True,
        help="Automatic dropline: the integrator's decision. Manual dropline: move the boundary yourself "
             "(what-if; or simply click on the chart). Tangent / exponential skim: the smaller peak (rider) is "
             "cut off the larger one by a line or exponential curve from the same separation point.") or M_AUTO
    skims = skim_results(r_auto)
    skim = None
    shown = r_auto
    if method in (M_TANGENT, M_EXP):
        if r_auto.integ.integrable:
            skim = skims[METHOD_TANGENT if method == M_TANGENT else METHOD_EXPONENTIAL]
        else:
            st.warning("Non-integrable: a skim needs a separation point. Showing the automatic result.")
    manual = None
    if method == M_MANUAL:
        lo, hi, step = manual_bounds(r_auto)
        cur_td = st.session_state.get("manual_td")
        hkey = st.session_state.hist["key"]
        if st.session_state.get("pending_manual") is not None:      # loaded from a saved scenario / link / undo
            cur_td = st.session_state.pop("pending_manual")
            st.session_state.manual_for = hkey
        if st.session_state.get("manual_for") != hkey and not st.session_state.get("manual_keep", False):
            cur_td = None          # parameters changed: start again from the automatic dropline
        st.session_state.manual_for = hkey
        if cur_td is None or not lo <= cur_td <= hi:
            cur_td = default_manual_time(r_auto)
        # re-assign every run: the slider identity changes with its range, which would otherwise reset it
        st.session_state.manual_td = _snap_td(cur_td, r_auto)
        m1, m2, m3 = st.columns([4, 1.2, 1.2], vertical_alignment="bottom")
        m1.slider("Manual dropline position (min)", lo, hi, step=step, key="manual_td",
                  format="%.4f" if FULLP else "%.3f",
                  help="Baseline and integration limits stay those of the automatic integration.")
        m2.button("Reset to automatic", width="stretch", on_click=set_manual,
                  args=(default_manual_time(r_auto),), disabled=not r_auto.integ.integrable)
        m3.button("Snap to zero-bias point", width="stretch", on_click=set_manual,
                  args=(r_auto.zero_bias_time,), disabled=not np.isfinite(r_auto.zero_bias_time),
                  help="Theoretical reference computed from the true profiles (unknown to an integrator).")
        m1.toggle("Keep this position when parameters change", key="manual_keep",
                  help="Off: the manual dropline restarts at the automatic dropline whenever the "
                       "chromatogram changes. On: it stays at the same retention time.")
        manual = with_dropline(r_auto, float(st.session_state.manual_td))
        manual.label = r_auto.label
        shown = manual

    # ----- your chromatogram (C1), the reportable result first (A1) and step-by-step control (B3) ----------
    observation_banner(r_auto, skim)
    result_card(shown, skim)
    s1, s2, s3 = st.columns([5.2, 0.55, 0.55], vertical_alignment="bottom")
    s1.segmented_control("Explain step by step", list(STEP_NAMES), key="step", required=True,
                         format_func=STEP_NAMES.get,
                         help="Builds the chart up in five steps, from the recorded signal to the reported value. "
                              "Off: the normal view chosen under the chart.")
    s2.button("◀", key="step_prev", on_click=next_step, args=(-1,), width="stretch",
              disabled=int(st.session_state.step or 0) == 0, help="Previous step")
    s3.button("▶", key="step_next", on_click=next_step, args=(1,), width="stretch",
              disabled=int(st.session_state.step or 0) == 5, help="Next step")

    # ----- chart ------------------------------------------------------------------------------------------
    view = st.session_state.get("view", "Areas")
    if view == "Custom":
        layers = st.session_state.get("layers", VIEW_PRESETS["Everything"])
    else:
        layers = VIEW_PRESETS.get(view, VIEW_PRESETS["Areas"])
    layers = list(layers) + (["Previous chromatogram"] if st.session_state.show_prev else [])
    zoom = st.session_state.get("zoom") or "Peak cluster"
    keep = st.session_state.get("keep_zoom", True)
    opt = viz.DisplayOptions(
        show_p1="Peak 1 profile" in layers, show_p2="Peak 2 profile" in layers,
        show_signal="Combined signal" in layers, show_baseline="Baseline" in layers,
        show_dropline="Dropline" in layers, show_integrated_fill="Integrated areas" in layers,
        show_gain_loss="Gain/loss regions" in layers, show_maxima="Detected maxima" in layers,
        show_zero_bias_ref="Zero-bias reference" in layers, show_noise_free="Noise-free signal" in layers,
        show_previous="Previous chromatogram" in layers, label_areas="Area labels" in layers,
        zoom=zoom, height=560, step=int(st.session_state.step or 0), report_scale=SCALE,
        uirevision=zoom if keep else f"{zoom}-{hash(json.dumps(PARAMS.to_dict(), sort_keys=True))}")
    auto_ref = r_auto.integ.drop_time if (manual is not None and r_auto.integ.integrable) else None
    show_plot(viz.chromatogram_figure(shown, opt, skim=skim, previous=PREV, auto_drop_time=auto_ref,
                                      clickable=True),
              "main_chart", on_click=lambda: place_dropline_from_click("main_chart"))
    v1, v2, v3 = st.columns([3.0, 2.6, 1.0], vertical_alignment="bottom")
    v1.segmented_control("View", list(VIEW_PRESETS) + ["Custom"], key="view", required=True, help=VIEW_HELP)
    v2.segmented_control("Zoom", list(ZOOM_SHORT), key="zoom", required=True, format_func=lambda z: ZOOM_SHORT[z],
                         help="Cluster: both peaks. Dropline: around the boundary. Small peak: y axis × 10 on the "
                              "smaller peak. Full: the whole time window.")
    v3.toggle("Previous", key="show_prev", help="Show the previous chromatogram faintly (what changed with your "
                                                "last adjustment).")
    v3.toggle("Keep zoom", key="keep_zoom",
              help="Keep the current zoom/pan when parameters change. Double-click the chart to reset.")
    if view == "Custom":
        st.pills("Layers", LAYERS, selection_mode="multi", default=VIEW_PRESETS["Everything"], key="layers")
    st.markdown("<span class='small-note'><b>Click on the chromatogram to place a manual dropline there</b> · "
                "drag a box to zoom · double-click to reset · click legend entries to hide traces · "
                "camera icon saves a PNG</span>", unsafe_allow_html=True)
    if PREV is not None and st.session_state.show_prev:
        st.markdown(f"<span class='small-note'>{delta_line(PREV, r_auto)}</span>", unsafe_allow_html=True)

    # ----- one-sentence headline (A2) and the result chain (B1) -------------------------------------------
    st.markdown("💬 " + headline(shown, skim, PEAK, SCALE))
    chain_row(shown, skim)
    metrics_row(shown, skim)

    # ----- plain-language explanation (F4) and notes (U5) --------------------------------------------------
    with st.expander("💬 What happened? (plain-language explanation)", expanded=TEACH):
        for line in explain_result(shown, skim, auto_ref):
            st.markdown(line)
        if not TEACH:
            ig = shown.integ
            st.caption(f"Integrator detail: {ig.explanation}")
    with st.expander("❓ What am I looking at?", expanded=False):
        st.markdown(WHAT_CHART)

    # ----- B2: which input matters most --------------------------------------------------------------------
    if r_auto.integ.integrable:
        tornado_section(skim)
    else:
        st.info("🌪 *Which input matters most* needs a reported value: this chromatogram is not integrable.")

    # ----- F6: one-variable sensitivity -------------------------------------------------------------------
    st.markdown(f"#### 📈 How does the result of peak {PEAK} depend on…")
    s1c, s2c = st.columns([1.3, 3.7])
    with s1c:
        var = st.selectbox("Variable", list(SENS_CHOICES), format_func=lambda k: SENS_CHOICES[k][0],
                           key="sens_var")
        lab, vals_fn, logx, cur_fn = SENS_CHOICES[var]
        st.segmented_control("Show", ["Reported %", "Bias"], key="sens_y", required=True,
                             help="Reported %: the value on the report, with the true value (dotted) and the "
                                  "specification limit. Bias: reported − true, in the unit chosen in the sidebar "
                                  "(pp or % of the peak).")
        st.toggle("Show actual Rs", value=True, key="sens_rs")
        sens_method = METHOD_DROPLINE if skim is None else skim.method
        st.caption("Each point is a complete chromatogram integrated like the one above; all other inputs are "
                   "those of the panel. The green dot is the current chromatogram. "
                   + ("Widths and symmetries: " + ("Rs kept (t₂ moves)." if PARAMS.rt_mode == RT_MODE_TARGET
                                                    else "retention times kept (Rs changes).")
                      if var in ("width_scale", "fwhm1", "fwhm2", "symmetry1", "symmetry2") else "")
                   + (f" Split: {METHOD_LABELS[sens_method]}." if skim is not None else
                      " Split: automatic dropline."))
    with s2c:
        vals = tuple(float(v) for v in vals_fn(PARAMS))
        df = cached_sensitivity(json.dumps(PARAMS.to_dict(), default=str), json.dumps(SETTINGS.to_dict()), var, vals,
                                None, sens_method).copy()
        sgn = 1.0 if PEAK == 1 else -1.0
        df["rep_k"] = (df["int_pct1"] if PEAK == 1 else 100.0 - df["int_pct1"]) * SCALE
        df["true_k"] = (df["theo_pct1"] if PEAK == 1 else 100.0 - df["theo_pct1"]) * SCALE
        df["bias_k"] = sgn * df["bias1"] * SCALE
        df["rel_k"] = rel_bias(df["rep_k"] - df["true_k"], df["true_k"])
        vk = peak_values(r_auto, skim, PEAK, SCALE)
        if st.session_state.sens_y == "Reported %":
            ycol, yt, yu, cur_y = "rep_k", f"Peak {PEAK} reported (%)", "%", vk["reported"]
        elif REL:
            ycol, yt, yu, cur_y = "rel_k", f"Peak {PEAK} bias (% of peak {PEAK})", "%", vk["rel_bias"]
        else:
            ycol, yt, yu, cur_y = "bias_k", f"Peak {PEAK} bias (pp)", "pp", vk["bias_pp"]
        is_rep = ycol == "rep_k"
        fig = viz.sensitivity_figure(df, lab, float(cur_fn(PARAMS)), cur_y, r_auto.actual_rs,
                                     show_rs=st.session_state.sens_rs, height=340, ycol=ycol, ytitle=yt, yunit=yu,
                                     true_col="true_k" if is_rep else None,
                                     limit=SPEC.value if (is_rep and SPEC.enabled and SPEC.peak == PEAK) else None,
                                     limit_label=f"limit {SPEC.text()}")
        if logx:
            fig.update_xaxes(type="log")
        if is_rep and var == "p1_area_pct":
            fig.update_yaxes(type="log", secondary_y=False)
        show_plot(fig, "sens_chart")

    # ----- system suitability (B1) ------------------------------------------------------------------------
    pv = peak_to_valley(r_auto.integ)
    sn = signal_to_noise(r_auto.chrom)

    def _num(v, d):
        return "∞" if (isinstance(v, float) and np.isinf(v)) else fmt(v, d)

    with st.expander("System suitability indicators (Rs, p/v, S/N)", expanded=not TEACH):
        k1, k2, k3, k4, k5 = st.columns(5)
        kw = dict(delta_color="off", delta_arrow="off")
        k1.metric("Resolution Rs", fnum(r_auto.actual_rs, 2, 3), delta="half height", **kw)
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
                           "3 or 10 (LOD/LOQ-equivalent; linear detector assumed). Switch noise on in "
                           "*3 · Measurement* to obtain finite S/N.")

    # ----- gain / loss ------------------------------------------------------------------------------------
    st.markdown("#### Area gain / loss")
    b = shown.balance
    ig = shown.integ
    nd = 5 if FULLP else 3
    if skim is not None:
        st.info("The gain/loss decomposition applies to perpendicular splits (one boundary in time). A skim "
                "assigns the signal below the skim line to the parent peak and above it to the rider, so it "
                "is compared with the dropline in *Integration method comparison* below. Select "
                "*Automatic dropline* or *Manual dropline* to see the gain/loss tables.")
    elif ig.integrable:
        g1, g2 = st.columns([1.05, 1])
        with g1:
            st.markdown(f"Peak 1 gives **{fpct(b.pct_of_total(b.lost1))}** of the total area to peak 2 and receives "
                        f"**{fpct(b.pct_of_total(b.gained1))}** from it → peak 1 bias **{fboth(b.bias1, b.rel_bias1, 1)}**.")
            st.dataframe(gain_loss_table(b).style.format(f"{{:.{nd}f}}"), width="stretch")
            ident = abs(b.lost1 - b.gained2) + abs(b.gained1 - b.lost2)
            st.markdown(
                f"<span class='small-note'>Absolute areas are baseline-corrected signal areas (mAU·min). "
                f"Percentages are normalised to the integrated total ({b.int_total:.4f} mAU·min). "
                f"Single dropline identity: area lost by P1 = area gained by P2 "
                f"({b.lost1:.6f} = {b.gained2:.6f}); |Δ| = {ident:.1e}.</span>", unsafe_allow_html=True)
            if not TEACH:
                st.markdown("**Transfer matrix** · % of total theoretical area · rows = true origin of the signal")
                st.dataframe(transfer_matrix(b, True).style.format("{:.4f}"), width="stretch")
                st.markdown(
                    f"<span class='small-note'>Bias explained by net transfer: {b.transfer_bias_pp:+.4f} pp; other "
                    f"contributions (truncation, baseline, noise, normalisation): {b.other_bias_pp:+.4f} pp."
                    f"</span>", unsafe_allow_html=True)
        with g2:
            show_plot(viz.percent_comparison_figure(b), "pct_bars")
            wf_peak = st.segmented_control("Waterfall for", ["Peak 1", "Peak 2"], default="Peak 1", key="wf_peak")
            show_plot(viz.waterfall_figure(b, 2 if wf_peak == "Peak 2" else 1), "waterfall")
    else:
        st.info("No areas are reported for a non-integrable chromatogram. Theoretical areas: "
                f"P1 {fpct(b.theo_pct1)}, P2 {fpct(b.theo_pct2)}. Use *Manual dropline* (or click on the chart) "
                "to explore what a forced split would give.")

    # ----- method comparison (A1) -------------------------------------------------------------------------
    st.markdown("#### Integration method comparison")
    mtab = method_comparison(r_auto, skims, manual)
    if r_auto.integ.integrable:
        show_plot(viz.method_panels_figure(r_auto, skims), "method_panels")
    pf = "{:.4f}" if FULLP else "{:.2f}"
    st.dataframe(mtab.style.format({"P1 reported (%)": pf, "P2 reported (%)": pf,
                                    "P1 bias (pp)": "{:+.4f}" if FULLP else "{:+.3f}",
                                    "P1 bias (% of P1)": "{:+.3f}" if FULLP else "{:+.1f}"}, na_rep="—"),
                 width="stretch", hide_index=True)
    st.caption("All methods use the same baseline, integration limits and separation point (valley minimum "
               "or shoulder slope minimum); only the way the overlapping signal is shared differs. Tangent "
               "skim: straight line from the separation point tangent to the rider's far side of the parent "
               "signal; exponential skim: exponential curve, i.e. a straight tangent of ln(signal). Skims are "
               "conventionally used for a small peak on the tail of a large one (trailing rider); use "
               "*⇄ Swap the two peaks* to build that case. A leading rider (front skim) is shown for completeness.")
    with st.expander("Peak 1 bias versus dropline position (what-if)", expanded=manual is not None):
        scan_df = dropline_position_scan(r_auto.chrom, r_auto.integ)
        show_plot(viz.dropline_position_figure(
            scan_df, r_auto.integ.drop_time if r_auto.integ.integrable else None,
            manual.integ.drop_time if manual is not None else None, r_auto.zero_bias_time, clickable=True),
            "dl_scan_exp", on_click=lambda: place_dropline_from_click("dl_scan_exp"))
        st.caption("Click a point of the curve, or anywhere on the chromatogram, to place a manual dropline. The "
                   "zero-bias position needs the true profiles and cannot be found from the signal; it shows how "
                   "far the integrator's choice is from an unbiased split.")

    if not TEACH:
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
                                                  extra_sections=report_sections(shown, skim),
                                                  shown_method=(METHOD_LABELS[skim.method] if skim else
                                                                ("Manual dropline" if manual else
                                                                 "Automatic dropline"))).encode("utf-8"),
                       file_name=f"traceability_{stamp}.txt", mime="text/plain", on_click="ignore",
                       width="stretch")


def explorer_challenge(r_auto, head, revealed):
    """F3: analyst view (true profiles hidden) → the student places the dropline → reveal."""
    td = st.session_state.ch_td
    with head:
        b1, b2, b3 = st.columns([1.2, 1, 1.4], vertical_alignment="bottom")
        b1.button("🎲 New random chromatogram", on_click=challenge_random, width="stretch",
                  help="Random peak areas, widths, symmetries and resolution; the parameters stay hidden until you "
                       "reveal them.")
        b2.button("👁 Reveal", type="primary", disabled=td is None or revealed, width="stretch",
                  on_click=lambda: st.session_state.update(ch_revealed=True))
        b3.button("Try again", disabled=not revealed, width="stretch", on_click=challenge_toggle,
                  help="Hide the truth again and place a new dropline.")
    mine = with_dropline(r_auto, float(td)) if td is not None else None
    if not revealed:
        st.info("**Analyst view.** You see only the recorded signal, like a real integrator. **Click on the chart "
                "where you would put the dropline** between the two peaks, then press *Reveal*. The sidebar "
                "parameters stay hidden until then (other tabs still show them).")
        st.session_state.setdefault("ch_zoom", "Peak cluster")
        st.segmented_control("Zoom", list(ZOOM_SHORT), key="ch_zoom", required=True,
                             format_func=lambda z: ZOOM_SHORT[z])
        opt = viz.DisplayOptions(show_p1=False, show_p2=False, show_signal=True, show_baseline=True,
                                 show_dropline=mine is not None, show_integrated_fill=mine is not None,
                                 show_gain_loss=False, show_maxima=False, show_previous=False,
                                 zoom=st.session_state.ch_zoom, height=600,
                                 uirevision="challenge-" + st.session_state.ch_zoom)
        if mine is not None:
            show_plot(viz.chromatogram_figure(mine, opt, clickable=True), "ch_chart",
                      on_click=lambda: challenge_click("ch_chart"))
            c = st.columns(3)
            c[0].metric("Your dropline", f"{td:.3f} min")
            c[1].metric("Peak 1 you would report", fpct(mine.balance.int_pct1))
            c[2].metric("Peak 2 you would report", fpct(mine.balance.int_pct2))
        else:
            fig = viz.chromatogram_figure(r_auto, opt, clickable=True)
            show_plot(fig, "ch_chart", on_click=lambda: challenge_click("ch_chart"))
        return
    # revealed: truth, the student's split and the integrator's
    opt = viz.DisplayOptions(show_gain_loss=True, show_integrated_fill=False, show_maxima=False,
                             show_previous=False, label_areas=True, zoom="Peak cluster", height=600,
                             uirevision="challenge")
    show_plot(viz.chromatogram_figure(mine, opt, auto_drop_time=r_auto.integ.drop_time
                                      if r_auto.integ.integrable else None), "ch_chart_rev")
    b = mine.balance
    rows = [("You", td, b.int_pct1, b.bias1)]
    if r_auto.integ.integrable:
        rows.append(("Integrator (" + r_auto.integ.status_label.lower() + ")", r_auto.integ.drop_time,
                     r_auto.balance.int_pct1, r_auto.balance.bias1))
    else:
        rows.append(("Integrator", np.nan, np.nan, np.nan))
    if np.isfinite(r_auto.zero_bias_time):
        zb = with_dropline(r_auto, float(r_auto.zero_bias_time)).balance
        rows.append(("Zero-bias position (needs the true peaks)", r_auto.zero_bias_time, zb.int_pct1, zb.bias1))
    df = pd.DataFrame(rows, columns=["Dropline by", "Time (min)", "Peak 1 reported (%)", "Peak 1 bias (pp)"])
    df["Peak 1 bias (% of P1)"] = rel_bias(df["Peak 1 bias (pp)"].to_numpy(float), r_auto.balance.theo_pct1)
    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.markdown(f"**True areas:** peak 1 **{fpct(b.theo_pct1)}**, peak 2 **{fpct(b.theo_pct2)}** · Rs "
                    f"{fnum(r_auto.actual_rs)} · As₁ {PARAMS.symmetry1:g}, As₂ {PARAMS.symmetry2:g} · FWHM "
                    f"{PARAMS.fwhm1:g} / {PARAMS.fwhm2:g} min")
        st.dataframe(df.style.format({"Time (min)": "{:.3f}", "Peak 1 reported (%)": "{:.2f}",
                                      "Peak 1 bias (pp)": "{:+.3f}", "Peak 1 bias (% of P1)": "{:+.1f}"},
                                     na_rep="—"), hide_index=True,
                     width="stretch")
    with c2:
        better = (r_auto.integ.integrable and abs(b.bias1) < abs(r_auto.balance.bias1))
        st.success("Your dropline is closer to the true split than the integrator's!" if better else
                   "The integrator's dropline is closer to the true split this time." if r_auto.integ.integrable
                   else "The integrator would not have reported a split at all (non-integrable).")
        st.caption("The hatched regions show the parts of each peak that your dropline gives to the other one. "
                   "Magenta dash-dot line: your dropline; green dashed line: the integrator's.")
    with st.expander("💬 Explanation of your split", expanded=True):
        for line in explain_result(mine, None, r_auto.integ.drop_time if r_auto.integ.integrable else None):
            st.markdown(line)


if tab_open("Explorer"):
    with TABS["Explorer"]:
        explorer_tab()


# ---------------------------------------------------------------------------
# Tab 2 - Scenario explorer and comparison
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=32)
def scenario_overview(base_dict, settings_dict):
    base = ChromatogramParameters(**base_dict)
    s = IntegrationSettings(**settings_dict)
    rows = []
    for sc in SCENARIOS:
        try:
            r = simulate(scenario_parameters(base, sc), s)
        except ValueError:
            continue
        rows.append({"ID": sc["id"], "P1 area (%)": sc["p1_area_pct"], "As₂": sc["symmetry2"],
                     "Target Rs": sc["target_resolution"], "Actual Rs": r.actual_rs,
                     "Integration": r.integ.status_label, "P1 reported (%)": r.balance.int_pct1,
                     "P2 reported (%)": r.balance.int_pct2, "P1 bias (pp)": r.balance.bias1,
                     "P1 bias (% of P1)": r.balance.rel_bias1,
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


if tab_open("Compare"):
    with TABS["Compare"]:
        st.markdown("#### Scenario explorer · 27 predefined conditions")
        st.markdown("<span class='small-note'>Scenarios set the peak 1 area (2, 5, 10 %), the peak 2 symmetry "
                "(0.8, 1.0, 1.2) and the target resolution (0.8, 1.0, 1.5). Peak widths, t₁, acquisition and "
                "integration settings come from the parameter panel. After loading a scenario, any parameter "
                "can be changed in the panel; the chromatogram is recalculated immediately.</span>",
                    unsafe_allow_html=True)
        with st.expander("❓ What am I looking at?", expanded=False):
            st.markdown("Step through the 27 predefined chromatograms (each loads into the panel), or build your own "
                        "list under **My scenarios** with *➕ Add to my scenarios*. The side-by-side comparison "
                        "below draws the selected chromatograms on the same axes so that you can compare dropline "
                        "positions, areas and bias directly; *What differs* lists only the inputs that change.")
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
            st.dataframe(ov.style.format({"Actual Rs": "{:.3f}", "P1 reported (%)": "{:.4f}",
                                          "P2 reported (%)": "{:.4f}", "P1 bias (pp)": "{:+.4f}",
                                          "P1 bias (% of P1)": "{:+.2f}",
                                          "P1→P2 (% of total)": "{:.4f}", "P2→P1 (% of total)": "{:.4f}"}, na_rep="—"),
                         width="stretch", hide_index=True, height=420)
            st.download_button("Download scenario table CSV", data=ov.to_csv(index=False).encode(),
                               file_name="scenario_overview.csv", mime="text/csv", on_click="ignore")

        st.divider()
        st.markdown("#### My scenarios")
        my = st.session_state.my_scn
        st.markdown("<span class='small-note'>Your own saved cases: complete parameter sets, integration thresholds "
                "and the split method (automatic or manual dropline, tangent or exponential skim). Add one with "
                "<b>➕ Add to my scenarios</b> in the sidebar or the Explorer. Loading a scenario puts "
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


if tab_open("Width & Rs"):
    with TABS["Width & Rs"]:
        st.markdown("#### Peak width versus peak separation")
        st.markdown("<span class='small-note'>The reference chromatogram is the one defined in the parameter "
                "panel. Scale the widths here to separate the effect of peak width from the effect of peak "
                "separation. <b>Mode A</b> keeps both retention times: wider peaks lower the actual "
                "resolution. <b>Mode B</b> keeps the target resolution: t₂ moves so that Rs stays constant "
                "while the widths change.</span>", unsafe_allow_html=True)
        with st.expander("❓ What am I looking at?", expanded=False):
            st.markdown("Resolution depends on two things: how far apart the peaks are (t₂ − t₁) and how wide they "
                        "are (FWHM). Broadening at fixed retention times (Mode A) lowers Rs and increases the "
                        "bias; broadening at fixed Rs (Mode B) moves peak 2 away by the same factor, so the "
                        "chromatogram only stretches and the bias stays almost constant. The overlay shows the "
                        "reference and the scaled chromatograms; the curves show Rs and bias over the scale factor.")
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
                                  ref.integ.status_label, ref.balance.int_pct1, ref.balance.bias1,
                                  ref.balance.rel_bias1],
                    "Modified": [pm.fwhm1, pm.fwhm2, pm.effective_t2() - pm.t1,
                                 pm.nominal_resolution() if not mode_a else np.nan, mod.actual_rs,
                                 mod.overlap["overlap_pct_of_p1"], mod.integ.status_label, mod.balance.int_pct1,
                                 mod.balance.bias1, mod.balance.rel_bias1]},
                    index=["FWHM peak 1 (min)", "FWHM peak 2 (min)", "Apex separation t₂ − t₁ (min)",
                           "Target resolution", "Actual resolution (profiles)", "Theoretical overlap (% of P1)",
                           "Integration type", "P1 reported (%)", "P1 bias (pp)", "P1 bias (% of P1)"])
                a, bcol = st.columns([1.35, 2.4])
                nd = 4 if FULLP else 3
                with a:
                    st.dataframe(mt.map(lambda v: f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                        else ("—" if isinstance(v, float) else v)), width="stretch",
                                 column_config={"_index": st.column_config.Column(width="medium"),
                                                "Reference": st.column_config.Column(width="small"),
                                                "Modified": st.column_config.Column(width="small")})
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
                show_plot(viz.sweep_figure(da, db, "rel_bias1" if REL else "bias1",
                                           "P1 bias (% of P1)" if REL else "P1 bias (pp)", cur), "sw_bias")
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
                                           "P1 bias (pp)": [r.balance.bias1 for r in res_list],
                                           "P1 bias (% of P1)": [r.balance.rel_bias1 for r in res_list]}),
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
AN_WIDTH_VARS = ("width_scale", "fwhm1", "fwhm2", "symmetry2", "symmetry1")


def an_defaults(var, p: ChromatogramParameters):
    """(from, to, step, min, max, format) for the range inputs of a variable."""
    if var == "width_scale":
        return 0.5, 2.0, 0.05, 0.1, 5.0, "%.2f"
    if var in ("fwhm1", "fwhm2"):
        w = p.fwhm1 if var == "fwhm1" else p.fwhm2
        return round(w * 0.5, 4), round(w * 2.0, 4), 0.005, 0.005, 1.0, "%.4f"
    if var in ("symmetry2", "symmetry1"):
        return 0.8, 2.0, 0.05, SYM_MIN, SYM_MAX, "%.2f"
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
def cached_animation_figure(key: str, _fr, frame_ms, trail, y_mode, profiles, relative=False):
    return viz.animation_figure(_fr, frame_ms=frame_ms, trail=trail, y_mode=y_mode, show_profiles=profiles,
                                relative=relative)


if tab_open("Animation"):
    with TABS["Animation"]:
        st.markdown("#### Animation · watch the chromatogram change with one variable")
        st.markdown("<span class='small-note'>Every other input is taken from the parameter panel. All frames share "
                "the same time axis; choose how the signal axis follows the frames under *Y axis*. Press ▶ Play or "
                "drag the slider under the chart; export the animation as a GIF (or MP4) below.</span>",
                unsafe_allow_html=True)
        with st.expander("❓ What am I looking at?", expanded=False):
            st.markdown("The **top panel** is the chromatogram of the current frame (shaded = areas assigned to "
                        "each peak, green dashed = dropline or skim, grey = the last frames). The **bottom panel** "
                        "builds up, frame by frame, the actual resolution (black, left axis) and the peak 1 bias "
                        "(blue, right axis), so you can read the relationship while you watch the peaks move. "
                        "*Fixed retention times* shows how broadening or tailing degrades Rs; *fixed Rs* moves "
                        "peak 2 to compensate and isolates the effect of the peak shape.")
        st.session_state.setdefault("an_var", "width_scale")
        st.session_state.setdefault("an_keep", AN_KEEP_RT)
        st.session_state.setdefault("an_tailing", TAILING_LABELS[TAILING_CONSTANT_LEADING])
        pc = st.columns(4)
        pc[0].button("Preset: peak broadening (fixed tR)", width="stretch", on_click=an_preset,
                     args=("width_scale", AN_KEEP_RT, None, 0.5, 2.0),
                     help="Both widths × 0.5 → × 2 with fixed retention times: Rs falls as the peaks broaden.")
        pc[1].button("Preset: peak 2 tailing (front fixed)", width="stretch", on_click=an_preset,
                     args=("symmetry2", AN_KEEP_RT, TAILING_LABELS[TAILING_CONSTANT_LEADING], 0.8, 2.0),
                     help="As₂ 0.8 → 2.0 with the leading half kept: the tail grows, FWHM₂ widens and Rs falls.")
        pc[3].button("Preset: peak 1 tailing (front fixed)", width="stretch", on_click=an_preset,
                     args=("symmetry1", AN_KEEP_RT, TAILING_LABELS[TAILING_CONSTANT_LEADING], 0.8, 2.0),
                     help="As₁ 0.8 → 2.0: peak 1's tail grows towards peak 2 (fixed retention times).")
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
        if var in ("symmetry2", "symmetry1"):
            tl = d2.radio("Tailing convention", list(TAILING_LABELS.values()), key="an_tailing",
                          help="Constant leading half-width: only the tail grows, FWHM = FWHM(entered) × As, so "
                           "Rs falls with tailing. Constant FWHM: shape changes at constant FWHM, Rs stays constant.")
            tailing = TAILING_BY_LABEL[tl]
        an_method = d3.selectbox("Split method", list(METHOD_KEYS), key="an_method")
        o1, o2, o3, o4 = st.columns(4)
        frame_ms = o1.slider("Speed (ms per frame)", 40, 800, 150, step=10, key="an_ms")
        trail = o2.toggle("Trail of earlier frames", value=True, key="an_trail")
        y_mode = o3.selectbox("Y axis", list(viz.ANIM_Y_LABELS), format_func=lambda k: viz.ANIM_Y_LABELS[k],
                              key="an_ymode", help="Fixed: every frame on the scale of the tallest one (heights "
                              "comparable). Fit each frame: the signal fills the panel in every frame (shapes easy "
                              "to see). Zoom on the smaller peak: the y axis follows the smaller peak.")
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
                fig = cached_animation_figure(akey, fr, int(frame_ms), bool(trail), y_mode, bool(profiles), REL)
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
            if var in ("symmetry2", "symmetry1") and tailing == TAILING_CONSTANT_FWHM:
                st.info("Constant-FWHM convention: half-height resolution does not change with As, only the base of "
                    "the peak and the bias do. Switch to *Constant leading half-width* to see tailing degrade Rs.")

            st.markdown("##### Export")
            e1, e2, e3, e4 = st.columns([1.2, 1.2, 1.2, 1.6])
            bounce = e4.toggle("Play forward then back", value=False, key="an_bounce",
                               help="GIF/MP4 only: the animation runs to the last value and back.")
            gsize = e4.selectbox("Size", ["900 × 560 px", "1200 × 746 px", "700 × 436 px"], key="an_size")
            size_in = {"900 × 560 px": (9.0, 5.6), "1200 × 746 px": (12.0, 7.46), "700 × 436 px": (7.0, 4.36)}[gsize]
            ekey = akey + json.dumps([frame_ms, trail, y_mode, profiles, bounce, gsize, REL])
            store = st.session_state.setdefault("an_exports", {})
            if store.get("key") != ekey:
                store.clear()
                store["key"] = ekey
            stem = f"chromatogram_animation_{var}"
            if e1.button("Create GIF", type="primary", width="stretch"):
                with st.spinner(f"Rendering {len(values)} frames…"):
                    store["gif"] = viz.animation_gif(fr, frame_ms=int(frame_ms), bounce=bounce, size=size_in,
                                                     trail=trail, y_mode=y_mode, show_profiles=profiles, relative=REL)
            if viz.ffmpeg_available():
                if e2.button("Create MP4", width="stretch"):
                    with st.spinner(f"Encoding {len(values)} frames…"):
                        store["mp4"] = viz.animation_mp4(fr, frame_ms=int(frame_ms), bounce=bounce, size=size_in,
                                                         trail=trail, y_mode=y_mode, show_profiles=profiles, relative=REL)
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
                    "fwhm1": "FWHM₁", "fwhm1_actual": "FWHM₁ actual", "symmetry1": "As₁", "symmetry2": "As₂",
                    "t2": "t₂", "nominal_rs": "Rs nominal",
                    "actual_rs": "Rs actual", "integration_type": "Integration", "drop_time": "Dropline (min)",
                    "theo_pct1": "P1 true %", "int_pct1": "P1 reported %", "bias1": "P1 bias (pp)",
                    "rel_bias1": "P1 bias (% of P1)"}),
                    hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Tab 5 - Method development: minimum resolution and design space (B2, B3)
# ---------------------------------------------------------------------------
DEV_AREAS_TABLE = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
DEV_SYMS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)


def _scan_base(p: ChromatogramParameters) -> dict:
    """Only the inputs that matter for a noise-free scan (cache key)."""
    return dict(t1=p.t1, fwhm1=p.fwhm1, fwhm2=p.fwhm2, dt=p.dt, total_area=p.total_area,
                tailing_mode=p.tailing_mode, symmetry1=p.symmetry1)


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


# variable -> (values, log axis, current value)
def _grid_axis(var, p: ChromatogramParameters, n):
    if var == "resolution":
        return np.round(np.linspace(0.5, 2.5, n), 4), False, p.nominal_resolution()
    if var == "p1_area_pct":
        return np.round(np.geomspace(0.1, 50, n), 4), True, p.p1_area_pct
    if var in ("symmetry1", "symmetry2"):
        return np.round(np.linspace(SYM_MIN, SYM_MAX, n), 4), False, getattr(p, var)
    return np.round(np.geomspace(0.4, 2.5, n), 4), True, p.fwhm2 / p.fwhm1


@st.cache_data(show_spinner=False, max_entries=24)
def cached_grid(params_json: str, settings_json: str, xvar, xvals: tuple, yvar, yvals: tuple, method):
    return grid_scan(ChromatogramParameters.from_dict(json.loads(params_json)),
                     IntegrationSettings(**json.loads(settings_json)), xvar, np.asarray(xvals), yvar,
                     np.asarray(yvals), method)


def open_grid_point(xvar, x, yvar, y):
    """Load a map point into the panel (the map's other inputs are the panel's)."""
    p = params_from_state()
    upd = {}
    for var, v in ((xvar, x), (yvar, y)):
        if var == "resolution":
            upd.update(rt_mode=RT_MODE_TARGET, target_resolution=float(v))
        elif var == "p1_area_pct":
            upd["p1_area_pct"] = float(v)
        elif var in ("symmetry1", "symmetry2"):
            upd[var] = float(v)
        elif var == "width_ratio":
            upd["fwhm2"] = float(np.clip(p.fwhm1 * v, W_MIN, W_MAX))
    if "rt_mode" not in upd:
        upd.update(rt_mode=RT_MODE_TARGET, target_resolution=p.nominal_resolution())
    apply_params_to_state(p.copy(**upd))
    st.session_state.active_scenario = None
    st.session_state.tab = "Explorer"
    _touch()


def maps_two_variable():
    """F7: signed P1 bias over any two variables."""
    st.markdown("#### Two-variable bias map")
    st.markdown("<span class='small-note'>Peak 1 bias (reported − true) for every combination of two variables; "
                "all other inputs come from the parameter panel. Blue = peak 1 underestimated, red = "
                "overestimated, white = no bias, grey = non-integrable. Noise-free, flat baseline. The × marks the "
                "current chromatogram.</span>", unsafe_allow_html=True)
    names = list(GRID_VARIABLES)
    colour = st.segmented_control(
        "Colour by", ["Bias", "Decision against the limit"], key="map_colour", required=True,
        default="Bias",
        help="Bias: peak 1 bias in the unit chosen in the sidebar. Decision: would the reported value of the peak "
             "of interest lead to the same decision as its true value (needs a specification limit, sidebar "
             "5 · Reporting)?")
    c1, c2, c3, c4, c5 = st.columns([1.3, 1.3, 1.1, 1.0, 0.9])
    xvar = c1.selectbox("X axis", names, index=0, format_func=lambda k: GRID_VARIABLES[k][0], key="map_x")
    yopts = [n for n in names if n != xvar]
    if st.session_state.get("map_y") not in yopts:
        st.session_state.map_y = "symmetry2" if "symmetry2" in yopts else yopts[0]
    yvar = c2.selectbox("Y axis", yopts, format_func=lambda k: GRID_VARIABLES[k][0], key="map_y")
    meth = c3.selectbox("Split method", list(METHOD_KEYS), key="map_method")
    if REL:
        tolm = c4.number_input("Contour |bias| (% of P1)", 0.0, 100.0, value=5.0, step=0.5, key="map_tol_rel",
                               format="%.1f", help="Draw the line where |bias| equals this value (0 = no line).")
    else:
        tolm = c4.number_input("Contour |bias| (pp)", 0.0, 20.0, value=0.1, step=0.05, key="map_tol",
                               format="%.2f", help="Draw the line where |bias| equals this value (0 = no line).")
    n = c5.select_slider("Detail", [15, 25, 35], value=25, key="map_n")
    xv, logx, xc = _grid_axis(xvar, PARAMS, n + 6)
    yv, logy, yc = _grid_axis(yvar, PARAMS, n)
    with st.spinner("Integrating the grid…"):
        g = cached_grid(json.dumps(PARAMS.to_dict(), default=str), json.dumps(SETTINGS.to_dict()), xvar,
                        tuple(map(float, xv)), yvar, tuple(map(float, yv)), METHOD_KEYS[meth])
    xl = GRID_VARIABLES[xvar][0] + (f" ({GRID_VARIABLES[xvar][1]})" if GRID_VARIABLES[xvar][1] else "")
    yl = GRID_VARIABLES[yvar][0] + (f" ({GRID_VARIABLES[yvar][1]})" if GRID_VARIABLES[yvar][1] else "")
    if colour == "Decision against the limit":
        if not SPEC.enabled:
            st.info("Switch on a specification limit in the sidebar (5 · Reporting and specification) to colour "
                    "the map by decision. Showing the bias instead.")
            colour = "Bias"
        else:
            true_k = (g["p1_area_pct"] if SPEC.peak == 1 else 100.0 - g["p1_area_pct"])
            rep_k = (g["int_pct1"] if SPEC.peak == 1 else 100.0 - g["int_pct1"])
            codes = spec_decision_codes(true_k.to_numpy(float), rep_k.to_numpy(float), SPEC)
            gd = g.assign(true_report=true_k * SCALE, rep_report=rep_k * SCALE)
            show_plot(viz.decision_map_figure(gd, codes, xl, yl, current=(xc, yc), log_x=logx, log_y=logy,
                                              height=520, spec_text=f"Peak {SPEC.peak}, limit {SPEC.text()}, "
                                                                    f"{SPEC.decimals} decimals"), "grid_map_dec")
            cnt = pd.Series(codes).value_counts()
            wrong = int(cnt.get("false_pass", 0) + cnt.get("false_fail", 0))
            st.caption(f"Wrong decisions in {wrong} of {len(codes)} cells ({100 * wrong / len(codes):.1f} %): "
                       f"false pass {int(cnt.get('false_pass', 0))}, false fail {int(cnt.get('false_fail', 0))}. "
                       "Red: the report complies although the true value does not; amber: the opposite. Wrong "
                       "decisions cluster where the true value is close to the limit and the bias pushes the "
                       "reported value across it.")
    if colour == "Bias":
        show_plot(viz.grid_map_figure(g, xl, yl, current=(xc, yc), tolerance=tolm or None, log_x=logx, log_y=logy,
                                      height=520, zcol="rel_bias1" if REL else "bias1",
                                      ztitle="P1 bias (% of P1)" if REL else "P1 bias (pp)",
                                      zunit="%" if REL else "pp"), "grid_map")
    o1, o2, o3, o4 = st.columns([1, 1, 1, 2], vertical_alignment="bottom")
    px_ = o1.number_input(f"Open point: {GRID_VARIABLES[xvar][0]}", float(xv.min()), float(xv.max()),
                          float(np.clip(xc, xv.min(), xv.max())), key=f"map_px_{xvar}")
    py_ = o2.number_input(GRID_VARIABLES[yvar][0], float(yv.min()), float(yv.max()),
                          float(np.clip(yc, yv.min(), yv.max())), key=f"map_py_{yvar}")
    o3.button("Open in Explorer", on_click=open_grid_point, args=(xvar, px_, yvar, py_), width="stretch",
              help="Set these two values in the parameter panel and switch to the Explorer.")
    ok = g["bias1"].notna()
    o4.caption(f"{len(g)} chromatograms · integrable {100 * ok.mean():.0f} % · bias from "
               f"{g['bias1'].min():+.3f} to {g['bias1'].max():+.3f} pp" if ok.any() else f"{len(g)} chromatograms · "
               "none integrable")
    with st.expander("❓ How to read the map", expanded=False):
        st.markdown("Each cell is one simulated chromatogram, integrated like the one in the Explorer. Follow a "
                    "row or a column to see how the bias changes with one variable while the other is fixed; where "
                    "the colour changes faster along one axis, that variable matters more. Examples: *Rs × peak 1 "
                    "area* shows that small peaks need more resolution; *Rs × As₂* shows how fronting or tailing of "
                    "peak 2 shifts that requirement; *As₁ × As₂* shows how the two shapes combine. The green line "
                    "encloses the region where |bias| is below the chosen value.")
    st.divider()


if tab_open("Maps"):
    with TABS["Maps"]:
        if not PROBLEMS:
            maps_two_variable()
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
                   "valley reaches the baseline (no skim needed). Hover for reported % and signed bias.")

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


if tab_open("Monte Carlo"):
    with TABS["Monte Carlo"]:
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
            fw1 = g3.number_input("FWHM peak 1 (min)", 0.02, 0.5, value=float(np.clip(PARAMS.fwhm1, 0.02, 0.5)), step=0.005, format="%.3f")
            fw2 = g4.number_input("FWHM peak 2 (min)", 0.02, 0.5, value=float(np.clip(PARAMS.fwhm2, 0.02, 0.5)), step=0.005, format="%.3f")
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
                st.success("Monte Carlo finished. Results are available below and in the Statistics tab.")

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
    st.session_state.tab = "Explorer"


def _memo(key, fn):
    store = st.session_state.setdefault("_memo", {})
    if key not in store:
        if len(store) > 40:
            store.clear()
        store[key] = fn()
    return store[key]


if tab_open("Statistics"):
    with TABS["Statistics"]:
        st.markdown("#### Statistical analysis of Monte Carlo results")
        mc = st.session_state.mc
        if mc is None and list_runs():
            load_run(list_runs()[0])          # loaded on demand, when this tab is first opened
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
            s4.metric("Mean P1 bias", f"{integ.bias1.mean():+.4f} pp" if len(integ) else "n/a",
                      delta=(f"median {integ.rel_bias1.median():+.2f} % of P1" if len(integ) and "rel_bias1" in integ
                             else None), delta_color="off", delta_arrow="off")
            s5.metric("Mean |P1 bias|", f"{integ.abs_bias1.mean():.4f} pp" if len(integ) else "n/a",
                      delta=(f"median {integ.rel_bias1.abs().median():.2f} % of P1"
                             if len(integ) and "rel_bias1" in integ else None), delta_color="off", delta_arrow="off")
            st.caption("Success rates refer to all simulations in the filter; all bias statistics refer only to "
                   "successfully integrated chromatograms of the selected integration types.")
            if n_all == 0:
                st.warning("No simulations match the filter.")
            else:
                rs_edges = np.round(np.linspace(rs_f[0], rs_f[1], 25), 4)
                ar_edges = np.linspace(ar_f[0], ar_f[1], 41)
                su = "% of P1" if REL and "rel_bias1" in integ else "pp"
                integ_v = (integ.assign(bias1=integ.rel_bias1, abs_bias1=integ.rel_bias1.abs())
                           if su != "pp" else integ)
                fkey = fkey + (su,)
                if su != "pp":
                    st.caption("Bias shown relative to the peak 1 amount (sidebar: Bias in charts). Very small peak 1 "
                               "areas give large relative values; narrow the peak 1 area filter to focus.")
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Peak 1 bias vs resolution**")
                    show_plot(_memo(("b_rs",) + fkey, lambda: viz.binned_bias_figure(
                        integ_v, "resolution", rs_edges, "Resolution (Rs)", unit=su)), "st_b_rs")
                with c2:
                    st.markdown("**Peak 1 bias vs theoretical peak 1 area**")
                    show_plot(_memo(("b_ar",) + fkey, lambda: viz.binned_bias_figure(
                        integ_v, "p1_area_pct", ar_edges, "Peak 1 true area (%)", unit=su)), "st_b_ar")
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Peak 1 bias vs peak 2 symmetry**")
                    show_plot(_memo(("b_sym",) + fkey, lambda: viz.box_by_category_figure(
                        integ_v, "symmetry2", "Peak 2 symmetry factor As₂", unit=su)), "st_b_sym")
                with c2:
                    st.markdown("**Valley vs shoulder integration bias**")
                    show_plot(_memo(("b_type",) + fkey, lambda: viz.binned_bias_figure(
                        integ_v, "resolution", rs_edges, "Resolution (Rs)", by_type=True, unit=su)), "st_b_type")
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Integration outcome vs resolution** (all simulations in filter)")
                    show_plot(_memo(("succ",) + fkey, lambda: viz.success_rate_figure(base, rs_edges)), "st_succ")
                with c2:
                    st.markdown("**Bias by integration type** (whiskers: 5th–95th percentile)")
                    show_plot(_memo(("box_type",) + fkey, lambda: viz.box_by_category_figure(
                        integ_v.assign(type_lbl=integ_v.integration_type.astype(str)), "type_lbl",
                        "Integration type", color_map=viz.STATUS_COLORS, unit=su)), "st_box_type")
                hm1, hm2 = st.columns([3, 1])
                stat = hm2.radio("Heatmap statistic", ["mean", "abs"], format_func={"mean": "Mean bias",
                                                                                     "abs": "Mean |bias|"}.get,
                                 key="hm_stat")
                min_n = hm2.number_input("Hide cells with n <", 1, 10000, value=20, key="hm_min")
                with hm1:
                    st.markdown("**Heatmap of peak 1 bias vs resolution and peak 1 area**")
                    show_plot(_memo(("hm", stat, min_n) + fkey, lambda: viz.heatmap_figure(
                        integ_v, np.round(np.linspace(rs_f[0], rs_f[1], 25), 4), np.linspace(ar_f[0], ar_f[1], 21),
                        stat=stat, min_n=int(min_n), unit=su)), "st_hm")
                c1, c2 = st.columns(2)
                logy = st.toggle("Logarithmic count axis for distributions", value=True, key="hist_log")
                with c1:
                    show_plot(_memo(("h1", logy) + fkey, lambda: viz.histogram_figure(
                        integ_v.bias1.values, "Distribution of peak 1 bias", f"Peak 1 bias ({su})", log_y=logy)),
                        "st_h1")
                with c2:
                    show_plot(_memo(("h2", logy) + fkey, lambda: viz.histogram_figure(
                        integ_v.abs_bias1.values, "Distribution of absolute peak 1 bias", f"|Peak 1 bias| ({su})",
                        log_y=logy, color="#11427d")), "st_h2")

                st.divider()
                st.markdown("#### Inspect an individual simulation in the Explorer")
                st.caption("The chromatogram is regenerated on demand from the documented seed; the 1,000,000 "
                       "simulations are not rerun.")
                top = integ.reindex(integ_v.abs_bias1.sort_values(ascending=False).index).head(15)
                tcols = ["sim_id", "p1_area_pct", "resolution", "symmetry2", "integration_type", "int_pct1", "bias1"]
                tcols += ["rel_bias1"] if "rel_bias1" in top else []
                st.dataframe(top[tcols].rename(columns={"p1_area_pct": "P1 true (%)", "int_pct1": "P1 reported (%)",
                                                        "bias1": "P1 bias (pp)", "rel_bias1": "P1 bias (% of P1)"}
                                               ).style.format({"P1 true (%)": "{:.3f}", "resolution": "{:.3f}",
                                                               "symmetry2": "{:.1f}", "P1 reported (%)": "{:.4f}",
                                                               "P1 bias (pp)": "{:+.4f}",
                                                               "P1 bias (% of P1)": "{:+.2f}"}),
                             hide_index=True, width="stretch")
                o1, o2, _ = st.columns([1, 1.4, 3])
                sim_id = o1.number_input("Simulation ID", 0, int(res.sim_id.max()),
                                         value=int(top.sim_id.iloc[0]) if len(top) else 0, step=1, key="open_id")
                o2.button("Open in Explorer", on_click=open_mc_sim, args=(int(sim_id),), type="primary",
                          width="stretch")
                if st.session_state.get("mc_open_error"):
                    st.error(st.session_state.mc_open_error)
                elif st.session_state.from_mc_sim is not None:
                    st.success(f"Simulation #{st.session_state.from_mc_sim} is loaded in the parameter panel - open "
                           "the Explorer tab.")


# ---------------------------------------------------------------------------
# Tab 8 - Model & methods
# ---------------------------------------------------------------------------
LESSON_IDEAS = """
Suggested explorations (each takes a few minutes; start from **Reset**):

1. **Resolution.** Peak 1 at 5 %. Use the Rs presets 2.0 → 1.5 → 1.2 → 1.0 → 0.8. At which Rs does the bias become
   visible? Where does the valley turn into a shoulder?
2. **Size matters.** Rs 1.0. Compare peak 1 at 50 %, 10 %, 2 %. The bias in pp shrinks, but as a share of the
   peak's own area it grows: look at the explanation under the chart.
3. **Which side tails?** Rs 1.2, peak 1 at 5 %. Increase As₂ (tailing away from peak 1), then decrease it
   (fronting towards peak 1). Then use **⇄ Swap** and tail the large first peak instead (As₁).
4. **Width or separation?** Width & Rs tab: Mode A (fixed times) versus Mode B (fixed Rs). Only the separation in
   units of width matters.
5. **Dropline or skim?** Swap so that a small peak follows a large tailing one, then compare the methods.
6. **Can you beat the integrator?** Challenge mode in the Explorer: place the dropline yourself, then reveal.
7. **The whole picture.** Maps tab: Rs × peak 1 area, then Rs × As₂.

#### Questions this app answers
* **Why is my small peak reported low?** Start from *Small peak before a large one*, follow
  *Explain step by step*, then read the result chain.
* **Which method parameter matters most for my result?** Enter your chromatogram (sidebar 📋), then the
  tornado chart in the Explorer.
* **Could my reported value pass a limit that the true value fails?** Set the limit in sidebar 5, look at
  the decision in the result card, then Maps → *Colour by: Decision against the limit*.
* **How much resolution do I need?** Maps → *How much resolution is enough?*
* **Does peak shape matter?** Start from *Impurity after a tailing main peak* or *Fronting neighbour*,
  then the sensitivity curve with As₁ or As₂.
"""

if tab_open("Guide"):
    with TABS["Guide"]:
        g1, g2 = st.columns([1.2, 1])
        with g1:
            st.markdown("#### Glossary")
            st.markdown("| Term | Meaning |\n|---|---|\n" + "\n".join(f"| **{t}** | {m} |" for t, m in GLOSSARY))
        with g2:
            st.markdown("#### Ideas for a lesson")
            st.markdown(LESSON_IDEAS)
        st.divider()
        st.markdown(r"""
#### Peak model
Both peaks are **bi-Gaussian** (split-Gaussian) profiles sharing apex time $t_R$ and height $h$:

$$y(t)=h\,\exp\!\left(-\frac{(t-t_R)^2}{2\sigma^2}\right),\quad \sigma=\sigma_L\ (t<t_R),\ \ \sigma=\sigma_R\ (t\ge t_R)$$

* Area $A = h\sqrt{\pi/2}\,(\sigma_L+\sigma_R)$, width at half height $W_{0.5}=\sqrt{2\ln 2}\,(\sigma_L+\sigma_R)$.
* The **peak width** control is $W_{0.5}$ (FWHM). At constant FWHM, height and area do not depend on symmetry.
* The **symmetry** control is the Ph. Eur. 2.2.46 / USP symmetry factor $A_s = W_{0.05}/(2d)$. For this model
  $A_s = (\sigma_L+\sigma_R)/(2\sigma_L)$, i.e. $\sigma_R/\sigma_L = 2A_s-1$ (equal to the asymmetry factor $b/a$).
  $A_s=1$: symmetric; $A_s<1$: fronting (broader leading edge); $A_s>1$: tailing (broader trailing edge).
* Both peaks can be asymmetric ($A_{s,1}$, $A_{s,2}$; the Monte Carlo keeps $A_{s,1}=1$). Theoretical areas are exact: $A_1 = A_{tot}\cdot\%_1/100$, $A_2 = A_{tot}-A_1$.
* **Tailing convention** (both peaks). *Constant FWHM* (default; always used by the Monte Carlo): the entered FWHM is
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
$\text{bias}_k = \%_{k,\text{reported}} - \%_{k,\text{true}}$ (percentage points). Negative: underestimated
(a peak missing 1 % of the total area has a bias of −1 pp); positive: overestimated.
Relative bias $= 100\cdot\text{bias}_k/\%_{k,\text{true}}$ (% of the peak's own amount: −1 pp on a 10 % peak is −10 %).
With a pair share $s$ (other peaks present), reported and true values and the pp bias are multiplied by $s/100$;
the relative bias is unchanged. **Specification decision**: reported and true values are rounded half up to the
reported decimals and compared with the limit; a *false pass* complies on the report but not in truth.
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
