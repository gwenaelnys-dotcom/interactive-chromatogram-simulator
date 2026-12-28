"""
visualization.py
================

Plotly figures for the interactive application and matplotlib renderings for
PNG export (no browser/Chrome dependency).

Visual conventions
------------------
Peak 1 theoretical profile  blue   #257de0
Peak 2 theoretical profile  orange #f47230
Combined (recorded) signal  dark grey #2b2b2b
Integration baseline        grey   #8c8c8c
Dropline (boundary)         green  #00a383, dashed
Manual dropline             magenta #e24d8b, dash-dot
Skim curve                  green  #00a383, dashed curve
Previous chromatogram       faint grey (signal) / grey dotted (dropline)
Zero-bias reference         grey   #7a7a7a, dotted
Area assigned to peak 1     translucent blue fill
Area assigned to peak 2     translucent orange fill
P1 signal assigned to P2    blue hatching ("lost by P1")
P2 signal assigned to P1    orange hatching ("gained by P1")
"""
from __future__ import annotations

import io
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from integration_engine import (STATUS_VALLEY, STATUS_SHOULDER, STATUS_NON_INTEGRABLE, STATUS_MANUAL,
                                METHOD_DROPLINE, METHOD_TANGENT, METHOD_EXPONENTIAL, METHOD_LABELS)

C_P1 = "#257de0"
C_P2 = "#f47230"
C_SIG = "#2b2b2b"
C_BASE = "#8c8c8c"
C_DROP = "#00a383"
C_REF = "#7a7a7a"          # zero-bias reference (grey dotted)
C_MANUAL = "#e24d8b"       # user-placed dropline (magenta dash-dot)
C_GHOST = "rgba(120,120,120,0.45)"
METHOD_COLORS = {METHOD_DROPLINE: "#00a383", METHOD_TANGENT: "#6a4ce2", METHOD_EXPONENTIAL: "#ec4647"}
C_GRID = "#e6e6e6"
C_TEXT = "#191919"
C_TEXT2 = "#666666"
F_P1 = "rgba(37,125,224,0.16)"
F_P2 = "rgba(244,114,48,0.16)"
STATUS_COLORS = {"Valley": "#257de0", "Shoulder": "#f2a600", "Non-integrable": "#9c9c9c"}
DIVERGING = [[0.0, "#1f5fae"], [0.5, "#f2f2f2"], [1.0, "#c4511a"]]

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToAdd": ["drawline", "eraseshape"],
    "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "chromatogram"},
}


@dataclass
class DisplayOptions:
    show_p1: bool = True
    show_p2: bool = True
    show_signal: bool = True
    show_baseline: bool = True
    show_dropline: bool = True
    show_integrated_fill: bool = True
    show_gain_loss: bool = True
    show_maxima: bool = True
    show_zero_bias_ref: bool = False
    show_noise_free: bool = False
    show_previous: bool = True
    label_areas: bool = False        # write the integrated % of each peak on the chart
    step: int = 0                    # 1-5: step-by-step explanation (0 = normal view)
    report_scale: float = 1.0        # labels in report units (pair % x scale)
    hovermode: str = "x unified"
    zoom: str = "Peak cluster"
    height: int = 640
    uirevision: str = "keep"


import threading

_LOCAL = threading.local()     # per-thread (= per app session) presenter font scale


def set_font_scale(f: float):
    """Presenter mode: enlarge fonts (and heights a little) of every figure built afterwards in this thread."""
    _LOCAL.font_scale = float(f)


def font_scale() -> float:
    return getattr(_LOCAL, "font_scale", 1.0)


def _layout(fig, height, title=None, hovermode="x unified"):
    fs = font_scale()
    fig.update_layout(
        height=int(height * (1 + 0.25 * (fs - 1))), template="simple_white", hovermode=hovermode,
        margin=dict(l=int(70 * fs), r=20, t=50 if title else 20, b=int(55 * fs)),
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=round(13 * fs), color=C_TEXT),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(size=round(12 * fs)), groupclick="toggleitem", traceorder="normal"),
        title=dict(text=title, x=0, font=dict(size=round(15 * fs))) if title else None,
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=True, gridcolor=C_GRID, zeroline=False, ticks="outside",
                     showline=True, linecolor="#bdbdbd", showspikes=True, spikemode="across",
                     spikethickness=1, spikedash="dot", spikecolor="#999999")
    fig.update_yaxes(showgrid=True, gridcolor=C_GRID, zeroline=False, ticks="outside",
                     showline=True, linecolor="#bdbdbd")
    return fig


def _polygon(x, top, bottom):
    return np.concatenate([x, x[::-1]]), np.concatenate([top, bottom[::-1]])


def _sel(t, a, b):
    return (t >= a) & (t <= b)


def _segment(t, y, a, b):
    """Samples of y on [a, b] including linearly interpolated end points."""
    m = (t > a) & (t < b)
    xs = np.concatenate([[a], t[m], [b]])
    ys = np.interp(xs, t, y)
    return xs, ys


def zoom_range(r, mode: str):
    """x/y ranges for a zoom preset (None = autoscale)."""
    t = r.chrom.t
    ig = r.integ
    sig = r.chrom.signal
    base = r.chrom.params.baseline_offset
    fw = max(r.params.fwhm1, r.params.fwhm2)
    if mode == "Full window":
        return [float(t[0]), float(t[-1])], None
    if mode == "Peak cluster":
        if ig.integrable:
            a, b = ig.start_time, ig.end_time
        else:
            a, b = ig.start_time if np.isfinite(ig.start_time) else t[0], ig.end_time if np.isfinite(ig.end_time) else t[-1]
        pad = 0.15 * (b - a) + fw
        return [float(max(t[0], a - pad)), float(min(t[-1], b + pad))], None
    if mode == "Dropline region":
        c = ig.drop_time if ig.integrable else ig.main_apex_time
        return [float(c - 2.5 * fw), float(c + 2.5 * fw)], None
    if mode == "Minor-peak detail (y × 10)":
        xr, _ = zoom_range(r, "Peak cluster")
        top = base + 0.1 * (np.nanmax(sig) - base)
        span = top - base
        return xr, [float(base - 0.05 * span), float(top)]
    return None, None


CLICK_LAYER = "click layer"


def add_click_layer(fig, x, y, **kw):
    """Invisible markers along a curve. Streamlit reports clicks only on marker points; with an
    'x' / 'x unified' hover mode a click anywhere in the plot selects the marker at that x."""
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name=CLICK_LAYER, showlegend=False, hoverinfo="none",
                             marker=dict(size=6, opacity=0), selected=dict(marker=dict(opacity=0)),
                             unselected=dict(marker=dict(opacity=0))), **kw)
    return fig


def _fill_traces(r, skim=None, show_fill=True, show_gain_loss=True, showlegend=True, compact=False):
    """Filled areas assigned to each peak (dropline or skim split) and the
    hatched gain/loss regions of a dropline split."""
    c, ig, bal = r.chrom, r.integ, r.balance
    t = c.t
    off = c.baseline_true
    sig = c.signal
    base_int = ig.raw["baseline"]
    out = []
    if not ig.integrable:
        return out
    if show_fill and skim is None:
        for (a, b, col, name, val) in [(ig.start_time, ig.drop_time, F_P1, "Reported P1", bal.int_pct1),
                                       (ig.drop_time, ig.end_time, F_P2, "Reported P2", bal.int_pct2)]:
            xs, ys = _segment(t, sig, a, b)
            _, bs = _segment(t, base_int, a, b)
            px_, py_ = _polygon(xs, ys, bs)
            out.append(go.Scatter(x=px_, y=py_, fill="toself", fillcolor=col, mode="lines",
                                  line=dict(width=0), name=f"{name} {val:.3f} %" if not compact else name,
                                  hoverinfo="skip", legendgroup="fill", showlegend=showlegend and not compact))
    elif show_fill:
        # parent: from baseline up to the signal, but only up to the skim curve inside the skim region
        xs, ys = _segment(t, sig, ig.start_time, ig.end_time)
        bs = np.interp(xs, t, base_int)
        sk_top = np.interp(xs, skim.curve_t, skim.curve_y) + bs
        inside = (xs >= skim.curve_t[0]) & (xs <= skim.curve_t[-1])
        top = np.where(inside, np.minimum(ys, sk_top), ys)
        # include the skim end points exactly
        xs2 = np.unique(np.concatenate([xs, skim.curve_t]))
        top2 = np.interp(xs2, xs, top)
        ins2 = (xs2 >= skim.curve_t[0]) & (xs2 <= skim.curve_t[-1])
        top2[ins2] = np.minimum(np.interp(xs2[ins2], t, sig),
                                np.interp(xs2[ins2], skim.curve_t, skim.curve_y) + np.interp(xs2[ins2], t, base_int))
        px_, py_ = _polygon(xs2, top2, np.interp(xs2, t, base_int))
        parent = 2 if skim.rider == 1 else 1
        pcol, rcol = (F_P1, F_P2) if parent == 1 else (F_P2, F_P1)
        pct = {1: skim.pct1, 2: skim.pct2}
        out.append(go.Scatter(x=px_, y=py_, fill="toself", fillcolor=pcol, mode="lines", line=dict(width=0),
                              name=f"Reported P{parent} {pct[parent]:.3f} %" if not compact else f"Reported P{parent}",
                              hoverinfo="skip", legendgroup="fill", showlegend=showlegend))
        rx = skim.curve_t
        rb = np.interp(rx, t, base_int)
        rtop = np.interp(rx, t, sig)
        px_, py_ = _polygon(rx, rtop, skim.curve_y + rb)
        out.append(go.Scatter(x=px_, y=py_, fill="toself", fillcolor=rcol.replace("0.16", "0.32"), mode="lines",
                              line=dict(width=0),
                              name=(f"Reported P{skim.rider} (rider, above skim) {pct[skim.rider]:.3f} %"
                                    if not compact else f"Reported P{skim.rider} (rider)"),
                              hoverinfo="skip", legendgroup="fill", showlegend=showlegend))
    if show_gain_loss and skim is None:
        xs, y1 = _segment(t, c.p1 + off, ig.drop_time, ig.end_time)
        _, b1 = _segment(t, off, ig.drop_time, ig.end_time)
        px_, py_ = _polygon(xs, y1, b1)
        out.append(go.Scatter(
            x=px_, y=py_, fill="toself", mode="lines", line=dict(width=0.6, color=C_P1),
            fillcolor="rgba(37,125,224,0.10)",
            fillpattern=dict(shape="/", fgcolor=C_P1, size=7, solidity=0.25),
            name=f"P1 → P2 (lost by P1) {bal.pct_of_total(bal.lost1):.3f} %" if not compact else "P1 → P2",
            hoverinfo="skip", legendgroup="gl", showlegend=showlegend))
        xs, y2 = _segment(t, c.p2 + off, ig.start_time, ig.drop_time)
        _, b2 = _segment(t, off, ig.start_time, ig.drop_time)
        px_, py_ = _polygon(xs, y2, b2)
        out.append(go.Scatter(
            x=px_, y=py_, fill="toself", mode="lines", line=dict(width=0.6, color=C_P2),
            fillcolor="rgba(244,114,48,0.10)",
            fillpattern=dict(shape="\\", fgcolor=C_P2, size=7, solidity=0.25),
            name=f"P2 → P1 (gained by P1) {bal.pct_of_total(bal.gained1):.3f} %" if not compact else "P2 → P1",
            hoverinfo="skip", legendgroup="gl", showlegend=showlegend))
    return out


def _area_labels(fig, r, skim=None, scale: float = 1.0):
    """Write the reported % of each peak (and its bias, pp and relative) next to its apex."""
    c, b = r.chrom, r.balance
    pct = (skim.pct1, skim.pct2) if skim is not None else (b.int_pct1, b.int_pct2)
    theo = (b.theo_pct1, b.theo_pct2)
    fs = font_scale()

    def f(x):
        return f"{x:.3g}" if abs(x) < 0.1 else f"{x:.2f}"
    for k, (prof, col) in enumerate([(c.p1, C_P1), (c.p2, C_P2)]):
        if theo[k] <= 0:
            continue
        i = int(np.argmax(prof))
        x, y = float(c.t[i]), float(c.signal[i])
        bias = pct[k] - theo[k]
        rel = 100.0 * bias / theo[k]
        fig.add_annotation(
            x=x, y=y, yshift=10, text=(f"<b>P{k + 1} reported {f(pct[k] * scale)} %</b><br>"
                                       f"<span style='font-size:{round(11 * fs)}px'>true {f(theo[k] * scale)} % · "
                                       f"{bias * scale:+.2g} pp ({rel:+.1f} %)</span>"),
            showarrow=False, yanchor="bottom", xanchor="right" if k == 0 else "left",
            font=dict(color=col, size=round(13 * fs)), bgcolor="rgba(255,255,255,0.8)", borderpad=2)


STEP_CAPTIONS = {
    1: "What the detector records: one summed signal.",
    2: "The two true peaks hidden in it (shaded): where they overlap, the signal belongs to both.",
    3: "Where the integrator puts the boundary, using the summed signal only.",
    4: "What crosses the boundary: the hatched parts are counted in the other peak.",
    5: "What is reported: the area on each side of the boundary, against the true amounts.",
}


def chromatogram_figure(r, opt: Optional[DisplayOptions] = None, title: Optional[str] = None,
                        skim=None, previous=None, auto_drop_time: Optional[float] = None,
                        clickable: bool = False) -> go.Figure:
    """Main interactive chromatogram for one SimulationResult.

    skim: optional SkimResult - draw the skim split instead of the dropline;
    previous: optional SimulationResult drawn faintly (signal + dropline);
    auto_drop_time: reference line for the automatic dropline (manual mode).
    """
    opt = opt or DisplayOptions()
    step = int(opt.step or 0)
    if step:
        opt = replace(opt, show_p1=step >= 2, show_p2=step >= 2, show_signal=True, show_baseline=step >= 3,
                      show_dropline=step >= 3, show_maxima=step == 3, show_gain_loss=step == 4,
                      show_integrated_fill=step >= 5, label_areas=step >= 5, show_zero_bias_ref=False,
                      show_noise_free=False, show_previous=False)
        previous = None
    c, ig, bal = r.chrom, r.integ, r.balance
    t = c.t
    off = c.baseline_true
    sig = c.signal
    base_int = ig.raw["baseline"]
    fig = go.Figure()
    if step == 2:
        for prof, col, nm in ((c.p1, "rgba(37,125,224,0.14)", "P1"), (c.p2, "rgba(244,114,48,0.14)", "P2")):
            fig.add_trace(go.Scatter(x=t, y=prof + off, mode="lines", line=dict(width=0), fill="tozeroy",
                                     fillcolor=col, hoverinfo="skip", showlegend=False, name=nm))

    for tr in _fill_traces(r, skim, opt.show_integrated_fill, opt.show_gain_loss and skim is None,
                           compact=opt.label_areas):
        fig.add_trace(tr)

    if previous is not None and opt.show_previous:
        pc, pig = previous.chrom, previous.integ
        fig.add_trace(go.Scatter(x=pc.t, y=pc.signal, mode="lines", name="Previous signal",
                                 line=dict(color=C_GHOST, width=1.6), legendgroup="prev",
                                 hovertemplate="previous %{y:.2f} mAU"))
    if opt.show_baseline:
        fig.add_trace(go.Scatter(x=t, y=base_int, mode="lines", name="Integration baseline",
                                 line=dict(color=C_BASE, width=1.5),
                                 hovertemplate="%{y:.2f} mAU"))
    if opt.show_p1:
        fig.add_trace(go.Scatter(x=t, y=c.p1 + off, mode="lines", name="Peak 1 true profile",
                                 line=dict(color=C_P1, width=2), hovertemplate="%{y:.2f} mAU"))
    if opt.show_p2:
        fig.add_trace(go.Scatter(x=t, y=c.p2 + off, mode="lines", name="Peak 2 true profile",
                                 line=dict(color=C_P2, width=2), hovertemplate="%{y:.2f} mAU"))
    if opt.show_noise_free and r.params.noise_sd > 0:
        fig.add_trace(go.Scatter(x=t, y=c.combined_true, mode="lines", name="Combined (noise-free)",
                                 line=dict(color="#7a7a7a", width=1.2, dash="dot"), hovertemplate="%{y:.2f} mAU"))
    if opt.show_signal:
        fig.add_trace(go.Scatter(x=t, y=sig, mode="lines", name="Combined signal",
                                 line=dict(color=C_SIG, width=2), hovertemplate="%{y:.2f} mAU"))

    ymax = float(np.nanmax(sig))
    ymin = float(min(np.nanmin(sig), np.nanmin(base_int)))
    ytop = ymax * 1.04 if ymax > 0 else ymax
    if previous is not None and opt.show_previous and previous.integ.integrable and opt.show_dropline:
        ptd = previous.integ.drop_time
        fig.add_trace(go.Scatter(x=[ptd, ptd], y=[float(np.interp(ptd, t, base_int)), ytop], mode="lines",
                                 name=f"Previous dropline {ptd:.4f} min", legendgroup="prev",
                                 line=dict(color="#9c9c9c", width=1.6, dash="dot"),
                                 hovertemplate=f"Previous dropline {ptd:.4f} min<extra></extra>"))
    if auto_drop_time is not None and np.isfinite(auto_drop_time) and opt.show_dropline:
        fig.add_trace(go.Scatter(x=[auto_drop_time] * 2, y=[float(np.interp(auto_drop_time, t, base_int)), ytop],
                                 mode="lines", name=f"Automatic dropline {auto_drop_time:.3f} min",
                                 line=dict(color=C_DROP, width=1.5, dash="dash"), opacity=0.7,
                                 hovertemplate=f"Automatic dropline {auto_drop_time:.4f} min<extra></extra>"))
    if ig.integrable and opt.show_dropline:
        yb = float(np.interp(ig.drop_time, t, base_int))
        ys = float(np.interp(ig.drop_time, t, sig))
        manual = ig.status == STATUS_MANUAL
        if skim is not None:
            bx = np.interp(skim.curve_t, t, base_int)
            fig.add_trace(go.Scatter(x=skim.curve_t, y=skim.curve_y + bx, mode="lines",
                                     name=f"{METHOD_LABELS[skim.method]} line",
                                     line=dict(color=C_DROP, width=2.5, dash="dash"),
                                     hovertemplate=f"{METHOD_LABELS[skim.method]}<br>%{{x:.4f}} min, %{{y:.4f}} mAU<extra></extra>"))
        else:
            lab = "Manual dropline" if manual else "Dropline"
            fig.add_trace(go.Scatter(x=[ig.drop_time, ig.drop_time], y=[yb, ytop if ymax > 0 else ys],
                                     mode="lines", name=f"{lab} {ig.drop_time:.3f} min",
                                     line=dict(color=C_MANUAL if manual else C_DROP, width=2.5,
                                               dash="dashdot" if manual else "dash"),
                                     hovertemplate=f"{lab} {ig.drop_time:.4f} min<extra></extra>"))
        if not manual:
            fig.add_trace(go.Scatter(x=[ig.drop_time], y=[ys], mode="markers",
                                     name=f"{ig.status_label} point",
                                     marker=dict(symbol="diamond", size=11, color=C_DROP,
                                                 line=dict(color="white", width=2)),
                                     hovertemplate=(f"{ig.status_label} point<br>t = {ig.drop_time:.4f} min"
                                                    f"<br>signal = {ys:.4f} mAU<extra></extra>")))
        for tt, lab in [(ig.start_time, "Integration start"), (ig.end_time, "Integration end")]:
            fig.add_trace(go.Scatter(x=[tt], y=[float(np.interp(tt, t, base_int))], mode="markers",
                                     name=lab, showlegend=False,
                                     marker=dict(symbol="line-ns", size=14, line=dict(color=C_BASE, width=2)),
                                     hovertemplate=f"{lab}: {tt:.4f} min<extra></extra>"))

    if opt.show_maxima:
        xs_, ys_, txt = [], [], []
        xs_.append(ig.main_apex_time)
        ys_.append(float(np.interp(ig.main_apex_time, t, sig)))
        txt.append("Main maximum")
        if ig.status == STATUS_VALLEY and np.isfinite(ig.second_time):
            xs_.append(ig.second_time)
            ys_.append(float(np.interp(ig.second_time, t, sig)))
            txt.append("Second maximum")
        fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="markers", name="Detected maxima",
                                 marker=dict(symbol="triangle-down", size=11, color=C_SIG,
                                             line=dict(color="white", width=1.5)),
                                 text=txt, hovertemplate="%{text}<br>t = %{x:.4f} min<br>%{y:.4f} mAU<extra></extra>"))

    if opt.show_zero_bias_ref and np.isfinite(r.zero_bias_time):
        fig.add_trace(go.Scatter(x=[r.zero_bias_time] * 2, y=[ymin, ymax * 1.04], mode="lines",
                                 name=f"Zero-bias split (needs the true peaks) {r.zero_bias_time:.4f} min",
                                 line=dict(color=C_REF, width=1.8, dash="dot"),
                                 hovertemplate="Zero-bias reference %{x:.4f} min<extra></extra>"))

    if opt.label_areas and ig.integrable:
        _area_labels(fig, r, skim, opt.report_scale)
    if step == 4 and ig.integrable and skim is None:
        fs = font_scale()
        o = float(np.mean(off)) if np.ndim(off) else float(off)
        # P1 -> P2 lies right of the dropline, P2 -> P1 left of it: point the labels outwards
        for (a, b_, prof, col, txt, ax, ay) in ((ig.drop_time, ig.end_time, c.p1, C_P1,
                                                 f"P1 → P2: {bal.pct_of_total(bal.lost1) * opt.report_scale:.3g} %",
                                                 70, -60),
                                                (ig.start_time, ig.drop_time, c.p2, C_P2,
                                                 f"P2 → P1: {bal.pct_of_total(bal.gained1) * opt.report_scale:.3g} %",
                                                 -70, -30)):
            m = (t >= a) & (t <= b_)
            if m.sum() < 2:
                continue
            i = np.flatnonzero(m)[int(np.argmax(prof[m]))]
            fig.add_annotation(x=float(t[i]), y=float(prof[i] + o), text=f"<b>{txt}</b>", showarrow=True,
                               arrowhead=2, arrowcolor=col, ax=ax * fs, ay=ay * fs,
                               font=dict(color=col, size=round(13 * fs)), bgcolor="rgba(255,255,255,0.85)")
    if step:
        fs = font_scale()
        fig.add_annotation(xref="paper", yref="paper", x=0.0, y=1.0, xanchor="left", yanchor="top",
                           text=f"<b>Step {step} of 5</b> · {STEP_CAPTIONS.get(step, '')}", showarrow=False,
                           align="left", font=dict(size=round(13 * fs), color=C_TEXT),
                           bgcolor="rgba(255,255,255,0.9)", bordercolor="#d0d0d0", borderwidth=1, borderpad=5)
    if clickable:
        add_click_layer(fig, t, sig)
    _layout(fig, opt.height, title, opt.hovermode)
    fig.update_xaxes(title_text="Retention time (min)")
    fig.update_yaxes(title_text="Signal (mAU)")
    xr, yr = zoom_range(r, opt.zoom)
    if xr:
        fig.update_xaxes(range=xr)
    if yr:
        fig.update_yaxes(range=yr)
    fig.update_layout(uirevision=opt.uirevision)
    return fig


def derivative_figure(r, height: int = 620) -> go.Figure:
    """Diagnostic: smoothed signal, first and second derivatives."""
    ig = r.integ
    raw = ig.raw
    t = r.chrom.t
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Smoothed, baseline-corrected signal",
                                        "First derivative d1 (slope)", "Second derivative d2 (curvature)"))
    fig.add_trace(go.Scatter(x=t, y=raw["smoothed"], name="Smoothed signal", line=dict(color=C_SIG, width=1.8)), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=raw["d1"], name="d1", line=dict(color="#257de0", width=1.8)), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=raw["d2"], name="d2", line=dict(color="#6a4ce2", width=1.8)), 3, 1)
    sd1 = float(raw["noise_sd_d1"]) * r.settings.noise_k
    if sd1 > 0:
        for sgn in (1, -1):
            fig.add_hline(y=sgn * sd1, line=dict(color=C_BASE, dash="dot", width=1), row=2, col=1)
    for row in (2, 3):
        fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1), row=row, col=1)
    if ig.integrable:
        for row in (1, 2, 3):
            fig.add_vline(x=ig.drop_time, line=dict(color=C_DROP, dash="dash", width=2), row=row, col=1)
        if ig.status == STATUS_SHOULDER and np.isfinite(ig.second_time):
            fig.add_trace(go.Scatter(x=[ig.second_time], y=[float(np.interp(ig.second_time, t, raw["d1"]))],
                                     mode="markers", name="Shoulder slope maximum",
                                     marker=dict(symbol="circle-open", size=12, color=C_DROP, line=dict(width=2))), 2, 1)
            fig.add_trace(go.Scatter(x=[ig.drop_time], y=[float(np.interp(ig.drop_time, t, raw["d1"]))],
                                     mode="markers", name="Slope minimum (dropline)",
                                     marker=dict(symbol="diamond", size=11, color=C_DROP)), 2, 1)
    fig.add_trace(go.Scatter(x=[ig.main_apex_time], y=[float(np.interp(ig.main_apex_time, t, raw["smoothed"]))],
                             mode="markers", name="Main maximum",
                             marker=dict(symbol="triangle-down", size=10, color=C_SIG)), 1, 1)
    _layout(fig, height)
    fig.update_layout(margin=dict(t=80), legend=dict(y=1.06))
    fig.update_xaxes(title_text="Retention time (min)", row=3, col=1)
    fig.update_yaxes(title_text="mAU", row=1, col=1)
    fig.update_yaxes(title_text="mAU/min", row=2, col=1)
    fig.update_yaxes(title_text="mAU/min²", row=3, col=1)
    xr, _ = zoom_range(r, "Peak cluster")
    fig.update_xaxes(range=xr)
    return fig


def method_panels_figure(r, skims: dict, height: int = 380) -> go.Figure:
    """Small multiples: the same cluster split by dropline, tangent skim and
    exponential skim (shared axes)."""
    ig = r.integ
    th1 = r.balance.theo_pct1
    panels = [(METHOD_DROPLINE, None, r.balance.int_pct1)]
    for m in (METHOD_TANGENT, METHOD_EXPONENTIAL):
        sk = skims.get(m)
        if sk is not None:
            panels.append((m, sk, sk.pct1))
    titles = [f"<b>{METHOD_LABELS[m]}</b><br>P1 {p:.3f} % · bias {p - th1:+.3f} pp" for m, _, p in panels]
    fig = make_subplots(rows=1, cols=len(panels), subplot_titles=titles, horizontal_spacing=0.04)
    t = r.chrom.t
    base_int = ig.raw["baseline"]
    for j, (m, sk, _) in enumerate(panels, start=1):
        for tr in _fill_traces(r, sk, True, False, showlegend=(j == 1), compact=True):
            tr.legendgroup = tr.name
            fig.add_trace(tr, 1, j)
        fig.add_trace(go.Scatter(x=t, y=r.chrom.signal, mode="lines", line=dict(color=C_SIG, width=1.6),
                                 name="Combined signal", showlegend=(j == 1), legendgroup="sig",
                                 hovertemplate="%{x:.4f} min<br>%{y:.4f} mAU<extra></extra>"), 1, j)
        if sk is None:
            td = ig.drop_time
            fig.add_trace(go.Scatter(x=[td, td], y=[float(np.interp(td, t, base_int)), float(np.interp(td, t, r.chrom.signal))],
                                     mode="lines", line=dict(color=C_DROP, width=2.2, dash="dash"),
                                     name="Split line", showlegend=(j == 1), legendgroup="split",
                                     hoverinfo="skip"), 1, j)
        else:
            fig.add_trace(go.Scatter(x=sk.curve_t, y=sk.curve_y + np.interp(sk.curve_t, t, base_int), mode="lines",
                                     line=dict(color=C_DROP, width=2.2, dash="dash"), name="Split line",
                                     showlegend=False, legendgroup="split", hoverinfo="skip"), 1, j)
    xr, _ = zoom_range(r, "Peak cluster")
    y0 = float(min(np.nanmin(r.chrom.signal), np.nanmin(base_int)))
    y1 = float(np.nanmax(r.chrom.signal))
    pad = 0.05 * (y1 - y0 if y1 > y0 else 1.0)
    _layout(fig, height, hovermode="closest")
    # explicit ranges on every panel (plotly.js mis-autoranges matched subplot axes)
    fig.update_xaxes(range=xr, matches="x", title_text="Retention time (min)")
    fig.update_yaxes(range=[y0 - pad, y1 + pad], matches="y")
    fig.update_yaxes(title_text="Signal (mAU)", row=1, col=1)
    for j in range(2, len(panels) + 1):
        fig.update_yaxes(showticklabels=False, row=1, col=j)
    fig.update_layout(margin=dict(t=95), legend=dict(y=-0.25, yanchor="top"))
    fig.update_annotations(font=dict(size=13))
    return fig


def dropline_position_figure(scan: pd.DataFrame, auto_time=None, manual_time=None, zero_time=None,
                             height: int = 320, clickable: bool = False, relative: bool = False) -> go.Figure:
    """Peak 1 bias (pp, or % of peak 1 with ``relative``) as a function of where the dropline is placed."""
    if relative:
        theo = float((scan["int_pct1"] - scan["bias1"]).median())
        scan = scan.assign(bias1=100.0 * scan["bias1"] / theo if theo > 0 else np.nan)
    u = "% of P1" if relative else "pp"
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1))
    fig.add_trace(go.Scatter(
        x=scan["drop_time"], y=scan["bias1"], mode="lines", line=dict(color=C_SIG, width=2),
        name="P1 bias vs dropline position", customdata=scan[["int_pct1"]].to_numpy(),
        hovertemplate="dropline %{x:.4f} min<br>P1 reported %{customdata[0]:.3f} %<br>bias %{y:+.3f} " + u + "<extra></extra>"))

    def mark(x, name, col, sym):
        if x is None or not np.isfinite(x):
            return
        y = float(np.interp(x, scan["drop_time"], scan["bias1"]))
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", name=f"{name} ({x:.4f} min, {y:+.3f} {u})",
                                 marker=dict(symbol=sym, size=12, color=col, line=dict(color="white", width=1.5)),
                                 hovertemplate=f"{name}<br>%{{x:.4f}} min<br>bias %{{y:+.3f}} {u}<extra></extra>"))

    mark(auto_time, "Automatic", C_DROP, "diamond")
    mark(manual_time, "Manual", C_MANUAL, "circle")
    mark(zero_time, "Zero bias", C_REF, "x")
    if clickable:
        add_click_layer(fig, scan["drop_time"], scan["bias1"])
    _layout(fig, height, hovermode="x" if clickable else "closest")
    # default view: the neighbourhood of the marked positions (double-click shows the full curve)
    x = scan["drop_time"].to_numpy()
    b = scan["bias1"].to_numpy()
    marks = [v for v in (auto_time, manual_time, zero_time) if v is not None and np.isfinite(v)]
    mb = [abs(float(np.interp(v, x, b))) for v in marks]
    band = max(3.0 * max(mb, default=0.0), 5.0 if relative else 0.5)
    inside = np.flatnonzero(np.abs(b) <= 1.5 * band)
    if inside.size > 1:
        xa, xb = x[inside[0]], x[inside[-1]]
        if marks:
            xa, xb = min(xa, min(marks)), max(xb, max(marks))
        padx = 0.1 * (xb - xa)
        fig.update_xaxes(range=[xa - padx, xb + padx])
    fig.update_yaxes(title_text=f"P1 bias ({u})", range=[-band, band])
    fig.update_xaxes(title_text="Dropline position (min)")
    fig.update_layout(legend=dict(y=-0.3, yanchor="top"), margin=dict(b=40))
    return fig


def min_rs_figure(df: pd.DataFrame, tolerance: float, relative: bool, min_rs: pd.DataFrame,
                  height: int = 420) -> go.Figure:
    """|P1 bias| versus resolution for each split method, with the tolerance
    and the minimum resolution of each method."""
    col = "rel_bias1_pct" if relative else "abs_bias1"
    unit = "% of P1 area" if relative else "pp"
    fig = go.Figure()
    d0 = df[df["method"] == METHOD_DROPLINE].sort_values("resolution")
    if d0.empty:
        d0 = df[df["method"] == df["method"].iloc[0]].sort_values("resolution")
    ni = d0[d0["status_code"] == STATUS_NON_INTEGRABLE]["resolution"].to_numpy()
    if ni.size:
        step = float(np.median(np.diff(d0["resolution"]))) if len(d0) > 1 else 0.01
        # contiguous runs of non-integrable resolutions
        runs = np.split(ni, np.flatnonzero(np.diff(ni) > 1.5 * step) + 1)
        for k, run in enumerate(runs):
            fig.add_vrect(x0=run[0] - step / 2, x1=run[-1] + step / 2, fillcolor="#e8e8e8", line_width=0,
                          layer="below")
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Non-integrable",
                                 marker=dict(symbol="square", size=12, color="#d9d9d9")))
    floor = 1e-4
    for m, g in df.groupby("method", sort=False):
        g = g.sort_values("resolution")
        y = np.where(g["status_code"] != STATUS_NON_INTEGRABLE, g[col].clip(lower=floor), np.nan)
        mr = min_rs[min_rs["method"] == m]["min_rs"]
        mr = float(mr.iloc[0]) if len(mr) else np.nan
        lab = f"{METHOD_LABELS[m]} — min Rs {mr:.2f}" if np.isfinite(mr) else f"{METHOD_LABELS[m]} — not reached"
        fig.add_trace(go.Scatter(x=g["resolution"], y=y, mode="lines", name=lab,
                                 line=dict(color=METHOD_COLORS[m], width=2.4),
                                 customdata=np.c_[g["int_pct1"], g["bias1"]],
                                 hovertemplate=(f"{METHOD_LABELS[m]}<br>Rs %{{x:.2f}}<br>P1 integrated %{{customdata[0]:.4f}} %"
                                                f"<br>bias %{{customdata[1]:+.4f}} pp<extra></extra>")))
        if np.isfinite(mr):
            fig.add_vline(x=mr, line=dict(color=METHOD_COLORS[m], width=1.5, dash="dot"))
    fig.add_hline(y=tolerance, line=dict(color=C_TEXT, width=1.5, dash="dash"),
                  annotation_text=f"tolerance {tolerance:g} {unit}", annotation_position="top right")
    _layout(fig, height, hovermode="x unified")
    fig.update_yaxes(type="log", title_text=f"|P1 bias| ({unit})", exponentformat="power")
    fig.update_xaxes(title_text="Resolution Rs (half height)")
    fig.update_layout(legend=dict(y=-0.24, yanchor="top"), margin=dict(b=70))
    return fig


SEQ_BIAS = [[0.0, "#fbf3e9"], [0.35, "#f9c78f"], [0.65, "#e8783a"], [1.0, "#7a2a07"]]


def design_space_figure(df: pd.DataFrame, tolerance: float, relative: bool, min_rs: Optional[pd.DataFrame] = None,
                        height: int = 520) -> go.Figure:
    """Design-space map for one method and one As2: |P1 bias| over
    resolution (x) x P1 area (y, log), non-integrable cells grey, the
    tolerance contour and the minimum-resolution line."""
    col = "rel_bias1_pct" if relative else "abs_bias1"
    unit = "% of P1" if relative else "pp"
    piv = df.pivot(index="p1_area_pct", columns="resolution", values=col).sort_index().sort_index(axis=1)
    st = df.pivot(index="p1_area_pct", columns="resolution", values="status_code").reindex_like(piv)
    rs = piv.columns.to_numpy(float)
    ar = piv.index.to_numpy(float)
    ly = np.log10(ar)
    Z = piv.to_numpy(float)
    integ = st.to_numpy() != STATUS_NON_INTEGRABLE
    zl = np.log10(np.clip(Z, 1e-4, None))
    zl = np.where(integ, zl, np.nan)
    zmin, zmax = -3.0, 1.5
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=rs, y=ly, z=np.where(integ, np.nan, 1.0), colorscale=[[0, "#cfcfcf"], [1, "#cfcfcf"]],
                             showscale=False, hoverinfo="skip", name="Non-integrable"))
    ticks = [-3, -2, -1, 0, 1]
    fig.add_trace(go.Heatmap(
        x=rs, y=ly, z=zl, zmin=zmin, zmax=zmax, colorscale=SEQ_BIAS,
        colorbar=dict(title=dict(text=f"|P1 bias|<br>({unit})", side="top"), tickvals=ticks,
                      ticktext=[f"{10.0 ** v:g}" for v in ticks], len=0.85, thickness=14),
        customdata=np.dstack([np.broadcast_to(ar[:, None], Z.shape), Z]),
        hovertemplate=("Rs %{x:.2f}<br>P1 area %{customdata[0]:.3g} %<br>|bias| %{customdata[1]:.4f} "
                       + unit + "<extra></extra>"), name="|bias|"))
    lt = np.log10(max(tolerance, 1e-4))
    zc = np.where(integ, zl, zmax)    # treat non-integrable as failing for the contour
    fig.add_trace(go.Contour(x=rs, y=ly, z=zc, contours=dict(start=lt, end=lt, size=1, coloring="none"),
                             line=dict(color="#00a383", width=3), showscale=False, hoverinfo="skip",
                             name=f"|bias| = {tolerance:g} {unit}", showlegend=True))
    if min_rs is not None and len(min_rs):
        m = min_rs.sort_values("p1_area_pct")
        fig.add_trace(go.Scatter(x=m["min_rs"], y=np.log10(m["p1_area_pct"]), mode="lines+markers",
                                 line=dict(color=C_TEXT, width=2, dash="dash"), marker=dict(size=5),
                                 name="Minimum Rs (all higher Rs pass)",
                                 hovertemplate="min Rs %{x:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Non-integrable",
                             marker=dict(symbol="square", size=12, color="#cfcfcf")))
    _layout(fig, height, hovermode="closest")
    yt = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if ar.min() * 0.99 <= v <= ar.max() * 1.01]
    fig.update_yaxes(title_text="Peak 1 true area (%)", tickvals=np.log10(yt), ticktext=[f"{v:g}" for v in yt],
                     showgrid=False)
    fig.update_xaxes(title_text="Resolution Rs (half height)", showgrid=False, showspikes=False)
    fig.update_layout(legend=dict(y=-0.15, yanchor="top"), margin=dict(b=40))
    return fig


def sensitivity_figure(df: pd.DataFrame, variable_label: str, current: float, current_y: float,
                       current_rs: float, show_rs: bool = True, height: int = 360, ycol: str = "bias1",
                       ytitle: str = "Peak 1 bias (pp)", yunit: str = "pp", true_col: Optional[str] = None,
                       limit: Optional[float] = None, limit_label: str = "") -> go.Figure:
    """One quantity of the peak of interest (``ycol``: bias in pp, relative bias or the
    reported %) and the actual Rs (right axis) against one variable; the current
    chromatogram is marked.  For the reported %, ``true_col`` draws the true value
    and ``limit`` a specification limit.  Non-integrable points are gaps,
    shoulder points are drawn hollow."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    d = df.sort_values("value")
    y = d[ycol]
    fmt = "+.3f" if yunit != "%" or true_col is None else ".3f"
    if true_col is None:
        fig.add_hline(y=0, line=dict(color=C_GRID, width=1.5))
    else:
        fig.add_trace(go.Scatter(x=d["value"], y=d[true_col], mode="lines", name="True value",
                                 line=dict(color=C_TEXT2, width=1.6, dash="dot"),
                                 hovertemplate="%{x:.3g}<br>true %{y:.3f} %<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=d["value"], y=y, mode="lines", name=ytitle,
                             line=dict(color=C_P1, width=2.5),
                             customdata=np.c_[d["int_pct1"], d["integration_type"]],
                             hovertemplate=(f"%{{x:.3g}}<br>%{{y:{fmt}}} {yunit}<br>P1 reported %{{customdata[0]:.3f}} %"
                                            "<br>%{customdata[1]}<extra></extra>")), secondary_y=False)
    sh = d[d["integration_type"] == "Shoulder"]
    if len(sh):
        fig.add_trace(go.Scatter(x=sh["value"], y=sh[ycol], mode="markers", name="Shoulder split",
                                 marker=dict(symbol="circle-open", size=7, color=C_P1), hoverinfo="skip"),
                      secondary_y=False)
    ni = d[d["integration_type"] == "Non-integrable"]
    if len(ni):
        y0 = np.zeros(len(ni)) if true_col is None else ni[true_col].to_numpy(float)
        fig.add_trace(go.Scatter(x=ni["value"], y=y0, mode="markers", name="Non-integrable",
                                 marker=dict(symbol="x-thin", size=8, line=dict(color="#a0a0a0", width=2)),
                                 hovertemplate="%{x:.3g}: non-integrable<extra></extra>"), secondary_y=False)
    if limit is not None and np.isfinite(limit):
        fig.add_hline(y=limit, line=dict(color="#d03b3b", width=2, dash="dash"),
                      annotation=dict(text=limit_label or f"limit {limit:g} %", font=dict(color="#d03b3b")),
                      annotation_position="top left")
    if show_rs:
        fig.add_trace(go.Scatter(x=d["value"], y=d["actual_rs"], mode="lines", name="Actual Rs (right axis)",
                                 line=dict(color=C_TEXT2, width=1.6, dash="dashdot"), opacity=0.6,
                                 hovertemplate="%{x:.3g}<br>Rs %{y:.2f}<extra></extra>"), secondary_y=True)
    if np.isfinite(current):
        fig.add_vline(x=current, line=dict(color=C_DROP, width=1.5, dash="dash"))
        if np.isfinite(current_y):
            fig.add_trace(go.Scatter(x=[current], y=[current_y], mode="markers", name="Current chromatogram",
                                     marker=dict(size=12, color=C_DROP, line=dict(color="white", width=2)),
                                     hovertemplate=f"current<br>%{{y:{fmt}}} {yunit}<extra></extra>"),
                          secondary_y=False)
    _layout(fig, height, hovermode="closest")
    fig.update_xaxes(title_text=variable_label)
    fig.update_yaxes(title_text=ytitle, secondary_y=False, zeroline=False)
    fig.update_yaxes(title_text="Actual Rs", secondary_y=True, showgrid=False, rangemode="tozero")
    fig.update_layout(legend=dict(y=-0.25, yanchor="top"), margin=dict(b=40))
    return fig


def grid_map_figure(df: pd.DataFrame, xlabel: str, ylabel: str, current=None, tolerance: Optional[float] = None,
                    log_y: bool = False, log_x: bool = False, height: int = 520, zcol: str = "bias1",
                    ztitle: str = "P1 bias (pp)", zunit: str = "pp") -> go.Figure:
    """Signed P1 bias over two variables (diverging colours, white = 0),
    non-integrable cells grey, optional |bias| = tolerance contours, current
    point marked."""
    piv = df.pivot(index="y", columns="x", values=zcol).sort_index().sort_index(axis=1)
    stp = df.pivot(index="y", columns="x", values="status_code").reindex_like(piv)
    tpe = df.pivot(index="y", columns="x", values="integration_type").reindex_like(piv)
    pct = df.pivot(index="y", columns="x", values="int_pct1").reindex_like(piv)
    xs, ys = piv.columns.to_numpy(float), piv.index.to_numpy(float)
    xp = np.log10(xs) if log_x else xs
    yp = np.log10(ys) if log_y else ys
    Z = piv.to_numpy(float)
    integ = stp.to_numpy() != STATUS_NON_INTEGRABLE
    lim = float(np.nanpercentile(np.abs(Z), 98)) if np.isfinite(Z).any() else 1.0
    lim = max(lim, 1e-3)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=xp, y=yp, z=np.where(integ, np.nan, 1.0), colorscale=[[0, "#d4d4d4"], [1, "#d4d4d4"]],
                             showscale=False, hoverinfo="skip"))
    fig.add_trace(go.Heatmap(
        x=xp, y=yp, z=Z, zmin=-lim, zmax=lim, zmid=0, colorscale=[[0, "#1f5fae"], [0.5, "#f7f7f7"], [1, "#c4511a"]],
        colorbar=dict(title=dict(text=ztitle, side="top"), len=0.85, thickness=14),
        customdata=np.dstack([np.broadcast_to(xs[None, :], Z.shape), np.broadcast_to(ys[:, None], Z.shape),
                              pct.to_numpy(float), tpe.to_numpy(object)]),
        hovertemplate=(f"{xlabel} %{{customdata[0]:.3g}}<br>{ylabel} %{{customdata[1]:.3g}}<br>"
                       f"bias %{{z:+.3f}} {zunit}<br>P1 reported %{{customdata[2]:.3f}} %<br>%{{customdata[3]}}<extra></extra>")))
    if tolerance:
        A = np.where(integ, np.abs(Z), 1e9)
        fig.add_trace(go.Contour(x=xp, y=yp, z=A, contours=dict(start=tolerance, end=tolerance, size=1,
                                                                coloring="none"),
                                 line=dict(color="#00a383", width=3), showscale=False, hoverinfo="skip",
                                 name=f"|bias| = {tolerance:g} {zunit}", showlegend=True))
    if current is not None and all(np.isfinite(current)):
        cx = np.log10(current[0]) if log_x else current[0]
        cy = np.log10(current[1]) if log_y else current[1]
        fig.add_trace(go.Scatter(x=[cx], y=[cy], mode="markers", name="Current chromatogram",
                                 marker=dict(symbol="x", size=14, color=C_TEXT, line=dict(color="white", width=1.5)),
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Non-integrable",
                             marker=dict(symbol="square", size=12, color="#d4d4d4")))
    _layout(fig, height, hovermode="closest")

    def _ticks(vals):
        cand = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if vals.min() * 0.99 <= v <= vals.max() * 1.01]
        return dict(tickvals=np.log10(cand), ticktext=[f"{v:g}" for v in cand])
    fig.update_xaxes(title_text=xlabel, showgrid=False, showspikes=False, **(_ticks(xs) if log_x else {}))
    fig.update_yaxes(title_text=ylabel, showgrid=False, **(_ticks(ys) if log_y else {}))
    fig.update_layout(legend=dict(y=-0.15, yanchor="top"), margin=dict(b=40))
    return fig


DECISION_COLORS = {"correct_pass": "#cfe9d6", "correct_fail": "#d9dde8", "false_fail": "#f6c46a",
                   "false_pass": "#e0474c", "no_result": "#bdbdbd"}
DECISION_NAMES = {"correct_pass": "Correct: complies", "correct_fail": "Correct: does not comply",
                  "false_fail": "Wrong: false fail", "false_pass": "Wrong: false pass",
                  "no_result": "No result (not integrable)"}


def decision_map_figure(df: pd.DataFrame, codes, xlabel: str, ylabel: str, current=None, log_y: bool = False,
                        log_x: bool = False, height: int = 520, spec_text: str = "") -> go.Figure:
    """Map of the specification decision over two variables: would the reported
    value lead to the same decision as the true value?  ``codes`` holds one
    outcome code (analysis_engine.SPEC_OUTCOMES) per row of ``df``."""
    order = list(DECISION_COLORS)
    d = df.assign(code=np.asarray(codes, dtype=object))
    d["z"] = [order.index(c) for c in d["code"]]
    piv = d.pivot(index="y", columns="x", values="z").sort_index().sort_index(axis=1)
    pct = d.pivot(index="y", columns="x", values="rep_report").reindex_like(piv)
    tru = d.pivot(index="y", columns="x", values="true_report").reindex_like(piv)
    xs, ys = piv.columns.to_numpy(float), piv.index.to_numpy(float)
    xp = np.log10(xs) if log_x else xs
    yp = np.log10(ys) if log_y else ys
    Z = piv.to_numpy(float)
    n = len(order)
    cs = []
    for k, c in enumerate(order):
        cs += [[k / n, DECISION_COLORS[c]], [(k + 1) / n, DECISION_COLORS[c]]]
    names = np.array([DECISION_NAMES[c] for c in order], dtype=object)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        x=xp, y=yp, z=Z + 0.5, zmin=0, zmax=n, colorscale=cs, showscale=False,
        customdata=np.dstack([np.broadcast_to(xs[None, :], Z.shape), np.broadcast_to(ys[:, None], Z.shape),
                              pct.to_numpy(float), tru.to_numpy(float), names[Z.astype(int)]]),
        hovertemplate=(f"{xlabel} %{{customdata[0]:.3g}}<br>{ylabel} %{{customdata[1]:.3g}}<br>"
                       "reported %{customdata[2]:.3f} % · true %{customdata[3]:.3f} %<br>"
                       "<b>%{customdata[4]}</b><extra></extra>")))
    present = set(d["code"])
    for c in order:
        if c in present:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=DECISION_NAMES[c],
                                     marker=dict(symbol="square", size=13, color=DECISION_COLORS[c])))
    if current is not None and all(np.isfinite(current)):
        cx = np.log10(current[0]) if log_x else current[0]
        cy = np.log10(current[1]) if log_y else current[1]
        fig.add_trace(go.Scatter(x=[cx], y=[cy], mode="markers", name="Current chromatogram",
                                 marker=dict(symbol="x", size=14, color=C_TEXT, line=dict(color="white", width=1.5)),
                                 hoverinfo="skip"))
    _layout(fig, height, title=spec_text or None, hovermode="closest")

    def _ticks(vals):
        cand = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if vals.min() * 0.99 <= v <= vals.max() * 1.01]
        return dict(tickvals=np.log10(cand), ticktext=[f"{v:g}" for v in cand])
    fig.update_xaxes(title_text=xlabel, showgrid=False, showspikes=False, **(_ticks(xs) if log_x else {}))
    fig.update_yaxes(title_text=ylabel, showgrid=False, **(_ticks(ys) if log_y else {}))
    fig.update_layout(legend=dict(y=-0.15, yanchor="top"), margin=dict(b=40))
    return fig


def tornado_figure(df: pd.DataFrame, limit: Optional[float] = None, limit_label: str = "",
                   height: Optional[int] = None) -> go.Figure:
    """Reported % of the peak of interest when each input moves down (blue) or up
    (orange) by its step; vertical lines: current reported value, true value and
    the specification limit."""
    rep0, true0, peak = df.attrs["reported"], df.attrs["true"], df.attrs["peak"]
    d = df.iloc[::-1]
    span = float(np.nanmax(np.abs(d[["delta_low", "delta_high"]].to_numpy(float)))) if len(d) else 0.0
    span = span if np.isfinite(span) and span > 0 else 1.0
    labels = [f"{a} ({b})" for a, b in zip(d["input"], d["step"])]
    fig = go.Figure()
    for side, col, nm in (("low", C_P1, "Input decreased"), ("high", C_P2, "Input increased")):
        delta = d[f"delta_{side}"].to_numpy(float)
        val = d[f"reported_{side}"].to_numpy(float)
        rel = d[f"rel_bias_{side}"].to_numpy(float)
        txt = [f"{v}" for v in d[f"{side}_value"]]
        shown_txt = [t if np.isfinite(dl) and abs(dl) >= 0.12 * span else "" for t, dl in zip(txt, delta)]
        fig.add_trace(go.Bar(
            y=labels, x=np.nan_to_num(delta), base=rep0, orientation="h", name=nm, marker_color=col,
            opacity=0.85, text=shown_txt, textposition="outside", cliponaxis=False,
            customdata=np.c_[val, delta, rel, d[f"type_{side}"].to_numpy(object), txt],
            hovertemplate=("%{y}<br>input = %{customdata[4]}<br>reported %{customdata[0]:.4f} % "
                           "(%{customdata[1]:+.4f} pp)<br>bias %{customdata[2]:+.2f} % of the peak<br>"
                           "%{customdata[3]}<extra>" + nm + "</extra>")))
        bad = ~np.isfinite(val)
        if bad.any():
            fig.add_trace(go.Scatter(y=np.array(labels)[bad], x=[rep0] * int(bad.sum()), mode="markers",
                                     marker=dict(symbol="x-thin", size=12, line=dict(color="#7a7a7a", width=2)),
                                     name="No result", showlegend=side == "low", hoverinfo="skip"))
    fs = font_scale()
    marks = [(rep0, C_SIG, "solid", f"reported {rep0:.3g} %"), (true0, C_TEXT2, "dot", f"true {true0:.3g} %")]
    if limit is not None and np.isfinite(limit):
        marks.append((limit, "#d03b3b", "dash", limit_label or f"limit {limit:g} %"))
    # labels above the plot, alternating heights so close lines stay readable
    for j, (x, col, dash, txt) in enumerate(sorted(marks, key=lambda m: m[0])):
        fig.add_vline(x=x, line=dict(color=col, width=2 if dash != "dot" else 1.5, dash=dash))
        fig.add_annotation(x=x, y=1.0, yref="paper", yanchor="bottom", yshift=2 + 15 * (j % 2), text=txt,
                           showarrow=False, font=dict(size=round(11 * fs), color=col))
    _layout(fig, height or 130 + 46 * len(df), hovermode="closest")
    fig.update_layout(barmode="overlay", bargap=0.35, margin=dict(t=int(48 * fs), b=int(95 * fs)),
                      legend=dict(orientation="h", y=-0.2 - 0.03 * (6 - min(len(df), 6)), yanchor="top",
                                  x=0, xanchor="left"))
    fig.update_xaxes(title_text=f"Reported % area of peak {peak}")
    fig.update_yaxes(showgrid=False)
    return fig


def percent_comparison_figure(bal, height: int = 330) -> go.Figure:
    """Theoretical vs integrated % area, one panel per peak (separate scales)."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Peak 1", "Peak 2"), horizontal_spacing=0.18)
    for col, (th, it, colr) in enumerate([(bal.theo_pct1, bal.int_pct1, C_P1),
                                         (bal.theo_pct2, bal.int_pct2, C_P2)], start=1):
        fig.add_trace(go.Bar(x=["Theoretical", "Integrated"], y=[th, it],
                             marker=dict(color=[colr, colr], pattern=dict(shape=["", "/"], fgcolor="white"),
                                         line=dict(color="white", width=2)),
                             text=[f"{th:.3f} %", f"{it:.3f} %" if np.isfinite(it) else "n/a"],
                             textposition="outside", cliponaxis=False, showlegend=False,
                             hovertemplate="%{x}: %{y:.4f} %<extra></extra>"), 1, col)
        hi = np.nanmax([th, it if np.isfinite(it) else 0])
        fig.update_yaxes(range=[0, hi * 1.25 + 1e-9], title_text="% area", row=1, col=col)
    _layout(fig, height, hovermode="closest")
    fig.update_layout(bargap=0.45)
    return fig


def waterfall_figure(bal, peak: int = 1, height: int = 360) -> go.Figure:
    """Decomposition of the integrated % area of one peak (exact sum)."""
    T = bal.theo_total
    It = bal.int_total
    if peak == 1:
        th, lost, gain, out, res, I = bal.theo_area1, bal.lost1, bal.gained1, bal.outside1, bal.residual1, bal.int_area1
        other = "Peak 2"
        colr = C_P1
    else:
        th, lost, gain, out, res, I = bal.theo_area2, bal.lost2, bal.gained2, bal.outside2, bal.residual2, bal.int_area2
        other = "Peak 1"
        colr = C_P2
    norm = 100.0 * I / It - 100.0 * I / T
    steps = [("Theoretical", 100 * th / T, "absolute"),
             (f"Lost to {other}", -100 * lost / T, "relative"),
             (f"Gained from {other}", 100 * gain / T, "relative"),
             ("Outside limits", -100 * out / T, "relative"),
             ("Baseline / noise", 100 * res / T, "relative"),
             ("Normalisation", norm, "relative"),
             ("Integrated", 100 * I / It, "total")]
    fig = go.Figure(go.Waterfall(
        x=[s[0] for s in steps], y=[s[1] if s[2] != "total" else 0 for s in steps],
        measure=[s[2] for s in steps],
        text=[f"{s[1]:+.4f}" if s[2] == "relative" else f"{s[1]:.4f} %" for s in steps],
        textposition="outside", cliponaxis=False,
        connector=dict(line=dict(color="#bdbdbd", width=1)),
        increasing=dict(marker=dict(color="#00a383")), decreasing=dict(marker=dict(color="#c4511a")),
        totals=dict(marker=dict(color=colr)),
        hovertemplate="%{x}: %{text}<extra></extra>"))
    _layout(fig, height, title=f"Peak {peak}: from true to reported % area (percentage points)",
            hovermode="closest")
    fig.update_yaxes(title_text="% of area")
    vals = np.cumsum([s[1] for s in steps[:-1]])
    lo, hi = float(min(vals.min(), steps[-1][1])), float(max(vals.max(), steps[-1][1]))
    span = max(hi - lo, 1e-6)
    fig.update_yaxes(range=[0.0 if lo >= 0 else lo - 0.6 * span, hi + 0.35 * max(span, hi - min(lo, 0.0))])
    return fig


def _split_summary(r, split=None):
    """(method label, P1 bias) of a result shown with an optional skim split."""
    if split is not None:
        from integration_engine import METHOD_LABELS as _ML
        return _ML[split.method], split.pct1 - r.balance.theo_pct1
    return r.integ.status_label, r.balance.bias1


def comparison_figure(results: Sequence, shared_axes: bool = True, ncols: int = 2,
                      show_fills: bool = True, height_per_row: int = 330, splits: Optional[Sequence] = None
                      ) -> go.Figure:
    """Small multiples. ``splits``: per result None (dropline, automatic or manual) or a SkimResult."""
    n = len(results)
    splits = list(splits) if splits is not None else [None] * n
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    titles = []
    for r, sp in zip(results, splits):
        meth, b1 = _split_summary(r, sp)
        bias = f"{b1:+.3f} pp" if np.isfinite(b1) else "n/a"
        titles.append(f"<b>{r.label}</b><br><span style='font-size:11px'>{meth} · "
                      f"Rs {r.actual_rs:.2f} · P1 bias {bias}</span>")
    # Axes are linked with 'matches' and explicit ranges (make_subplots' shared "all" axes combined with an
    # explicit x range trigger a plotly.js autorange fallback to [-1, 4]).
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles,
                        vertical_spacing=min(0.3, 0.22 / max(1, nrows - 1) + 0.08) if nrows > 1 else 0.1,
                        horizontal_spacing=0.07)
    for k, r in enumerate(results):
        row, col = k // ncols + 1, k % ncols + 1
        c, ig = r.chrom, r.integ
        t = c.t
        off = c.baseline_true
        first = k == 0
        sp = splits[k]
        if ig.integrable and show_fills and sp is not None:
            for tr in _fill_traces(r, skim=sp, show_gain_loss=False, showlegend=False, compact=True):
                fig.add_trace(tr, row, col)
        elif ig.integrable and show_fills:
            for a, b, fc, nm in [(ig.start_time, ig.drop_time, F_P1, "Integrated P1"),
                                 (ig.drop_time, ig.end_time, F_P2, "Integrated P2")]:
                xs, ys = _segment(t, c.signal, a, b)
                _, bs = _segment(t, ig.raw["baseline"], a, b)
                px_, py_ = _polygon(xs, ys, bs)
                fig.add_trace(go.Scatter(x=px_, y=py_, fill="toself", fillcolor=fc, line=dict(width=0),
                                         name=nm, legendgroup=nm, showlegend=first, hoverinfo="skip"), row, col)
        fig.add_trace(go.Scatter(x=t, y=c.p1 + off, line=dict(color=C_P1, width=1.6), name="Peak 1 true profile",
                                 legendgroup="p1", showlegend=first, hovertemplate="P1 %{y:.3f}<extra></extra>"), row, col)
        fig.add_trace(go.Scatter(x=t, y=c.p2 + off, line=dict(color=C_P2, width=1.6), name="Peak 2 true profile",
                                 legendgroup="p2", showlegend=first, hovertemplate="P2 %{y:.3f}<extra></extra>"), row, col)
        fig.add_trace(go.Scatter(x=t, y=c.signal, line=dict(color=C_SIG, width=1.8), name="Combined signal",
                                 legendgroup="sig", showlegend=first,
                                 hovertemplate="t %{x:.4f}<br>signal %{y:.3f}<extra></extra>"), row, col)
        if ig.integrable and sp is not None:
            bx = np.interp(sp.curve_t, t, ig.raw["baseline"])
            fig.add_trace(go.Scatter(x=sp.curve_t, y=sp.curve_y + bx, mode="lines",
                                     line=dict(color=C_DROP, width=2, dash="dash"), name="Skim",
                                     legendgroup="skim", showlegend=True if k == next(
                                         i for i, q in enumerate(splits) if q is not None) else False,
                                     hoverinfo="skip"), row, col)
        elif ig.integrable:
            ymax = float(np.nanmax(c.signal))
            manual = ig.status == STATUS_MANUAL
            fig.add_trace(go.Scatter(x=[ig.drop_time] * 2, y=[float(off[0]), ymax], mode="lines",
                                     line=dict(color=C_MANUAL if manual else C_DROP, width=2,
                                               dash="dashdot" if manual else "dash"),
                                     name="Manual dropline" if manual else "Dropline",
                                     legendgroup="manual" if manual else "drop",
                                     showlegend=k == next(i for i, q in enumerate(results)
                                                          if q.integ.integrable and q.integ.status == ig.status
                                                          and splits[i] is None),
                                     hovertemplate=f"Dropline {ig.drop_time:.4f} min<extra></extra>"), row, col)
    fig_h = max(420, nrows * height_per_row + 170)
    _layout(fig, fig_h, hovermode="closest")
    fig.update_annotations(font_size=12)
    plot_h = fig_h - 90 - 120
    fig.update_layout(margin=dict(t=90, b=120),
                      legend=dict(orientation="h", yanchor="top", y=-70.0 / plot_h, xanchor="left", x=0))
    fig.update_xaxes(title_text="Retention time (min)", row=nrows)
    fig.update_yaxes(title_text="Signal (mAU)", col=1)
    if shared_axes:
        lo = min(float(r.integ.start_time) for r in results if np.isfinite(r.integ.start_time))
        hi = max(float(r.integ.end_time) for r in results if np.isfinite(r.integ.end_time))
        pad = 0.1 * (hi - lo)
        ymin = min(float(np.nanmin(r.chrom.signal)) for r in results)
        ymax = max(float(np.nanmax(r.chrom.signal)) for r in results)
        span = max(ymax - ymin, 1e-9)
        fig.update_xaxes(range=[lo - pad, hi + pad], matches="x")
        fig.update_yaxes(range=[ymin - 0.04 * span, ymax + 0.06 * span], matches="y")
    return fig


def width_overlay_figure(results: Sequence, labels: Sequence[str], height: int = 440) -> go.Figure:
    """Combined signals for several widths (sequential single-hue ramp)."""
    n = len(results)
    ramp = ["#a9cdf6", "#78afee", "#4a90e4", "#257de0", "#1a5fb0", "#11427d", "#0a2a52"]
    idx = np.linspace(0, len(ramp) - 1, n).round().astype(int) if n > 1 else [3]
    fig = go.Figure()
    for r, lab, i in zip(results, labels, idx):
        fig.add_trace(go.Scatter(x=r.chrom.t, y=r.chrom.signal, name=lab, line=dict(color=ramp[i], width=2),
                                 hovertemplate=f"{lab}<br>t %{{x:.4f}}<br>%{{y:.3f}} mAU<extra></extra>"))
        if r.integ.integrable:
            fig.add_trace(go.Scatter(x=[r.integ.drop_time] * 2,
                                     y=[0, float(np.interp(r.integ.drop_time, r.chrom.t, r.chrom.signal))],
                                     mode="lines", line=dict(color=ramp[i], width=1.5, dash="dash"),
                                     showlegend=False, hoverinfo="skip"))
    _layout(fig, height, hovermode="closest")
    fig.update_xaxes(title_text="Retention time (min)")
    fig.update_yaxes(title_text="Signal (mAU)")
    return fig


def sweep_figure(df_a: pd.DataFrame, df_b: pd.DataFrame, ycol: str, ytitle: str, current_scale: float,
                 height: int = 330) -> go.Figure:
    fig = go.Figure()
    for df, name, colr, dash in [(df_a, "Mode A · fixed retention times", "#257de0", "solid"),
                                 (df_b, "Mode B · fixed target resolution", "#f47230", "dash")]:
        fig.add_trace(go.Scatter(x=df["width_scale"], y=df[ycol], mode="lines+markers", name=name,
                                 line=dict(color=colr, width=2, dash=dash), marker=dict(size=6),
                                 customdata=df[["integration_type"]].values,
                                 hovertemplate="scale %{x:.2f}<br>%{y:.4f}<br>%{customdata[0]}<extra>" + name + "</extra>"))
    fig.add_vline(x=current_scale, line=dict(color=C_DROP, dash="dot", width=1.5))
    _layout(fig, height, hovermode="x unified")
    fig.update_xaxes(title_text="Width scale (× reference FWHM)")
    fig.update_yaxes(title_text=ytitle)
    return fig


# ---------------------------------------------------------------------------
# Monte Carlo dashboard
# ---------------------------------------------------------------------------
def binned_stats(df: pd.DataFrame, x: str, edges, y: str = "bias1") -> pd.DataFrame:
    cats = pd.cut(df[x], bins=edges, include_lowest=True)
    g = df.groupby(cats, observed=False)[y]
    out = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std(),
                        "p05": g.quantile(0.05), "p95": g.quantile(0.95), "median": g.median()})
    out["center"] = 0.5 * (np.asarray(edges[:-1]) + np.asarray(edges[1:]))
    return out.reset_index(drop=True)


def binned_bias_figure(df: pd.DataFrame, x: str, edges, xtitle: str, by_type: bool = False,
                       height: int = 360, unit: str = "pp") -> go.Figure:
    fig = go.Figure()
    groups = [("All integrated", df, "#2b2b2b")]
    if by_type:
        groups = [("Valley", df[df.status_code == STATUS_VALLEY], STATUS_COLORS["Valley"]),
                  ("Shoulder", df[df.status_code == STATUS_SHOULDER], STATUS_COLORS["Shoulder"])]
    for name, sub, colr in groups:
        if sub.empty:
            continue
        st = binned_stats(sub, x, edges)
        st = st[st["n"] > 0]
        rgba = _rgba(colr, 0.15)
        fig.add_trace(go.Scatter(x=np.concatenate([st["center"], st["center"][::-1]]),
                                 y=np.concatenate([st["p95"], st["p05"][::-1]]), fill="toself", fillcolor=rgba,
                                 mode="lines", line=dict(width=0), name=f"{name}: 5–95th percentile", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=st["center"], y=st["mean"], mode="lines+markers", name=f"{name}: mean",
                                 line=dict(color=colr, width=2), marker=dict(size=6),
                                 customdata=np.c_[st["n"], st["sd"], st["median"]],
                                 hovertemplate=("%{x:.3f}<br>mean %{y:.4f} " + unit + "<br>median %{customdata[2]:.4f}"
                                                "<br>SD %{customdata[1]:.4f}<br>n = %{customdata[0]:,}<extra>"
                                                + name + "</extra>")))
    fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1))
    _layout(fig, height, hovermode="closest")
    fig.update_xaxes(title_text=xtitle)
    fig.update_yaxes(title_text="Peak 1 bias (percentage points)" if unit == "pp" else "Peak 1 bias (% of peak 1)")
    return fig


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def box_by_category_figure(df: pd.DataFrame, cat: str, xtitle: str, height: int = 360,
                           color_map: Optional[dict] = None, unit: str = "pp") -> go.Figure:
    """Pre-computed box plots (quartiles, 5/95th percentile whiskers)."""
    fig = go.Figure()
    for key, sub in df.groupby(cat, observed=True):
        b = sub["bias1"].astype(float)
        if b.empty:
            continue
        q = b.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).values
        lab = f"{key:.1f}" if isinstance(key, (float, np.floating)) else str(key)
        colr = (color_map or {}).get(str(key), "#257de0")
        fig.add_trace(go.Box(x=[f"{lab}<br>n = {len(b):,}"], q1=[q[1]], median=[q[2]], q3=[q[3]],
                             lowerfence=[q[0]], upperfence=[q[4]], mean=[b.mean()], name=lab, marker_color=colr,
                             line=dict(width=1.5), fillcolor=_rgba(colr, 0.25), boxpoints=False, width=0.55))
    fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1))
    _layout(fig, height, hovermode="closest")
    fig.update_layout(showlegend=False, boxmode="overlay")
    fig.update_xaxes(title_text=xtitle, type="category", tickangle=0, tickfont=dict(size=11))
    fig.update_yaxes(title_text=f"Peak 1 bias ({unit}) · whiskers 5–95th pct")
    return fig


def success_rate_figure(all_df: pd.DataFrame, edges, height: int = 360) -> go.Figure:
    cats = pd.cut(all_df["resolution"], bins=edges, include_lowest=True)
    ct = pd.crosstab(cats, all_df["status_code"])
    for code in (0, 1, 2):
        if code not in ct.columns:
            ct[code] = 0
    n = ct.sum(axis=1)
    centers = 0.5 * (np.asarray(edges[:-1]) + np.asarray(edges[1:]))
    centers = centers[: len(ct)]
    fig = go.Figure()
    for code, name in [(1, "Valley"), (2, "Shoulder"), (0, "Non-integrable")]:
        pct = 100.0 * ct[code].values / np.maximum(n.values, 1)
        fig.add_trace(go.Bar(x=centers, y=pct, name=name, marker=dict(color=STATUS_COLORS[name],
                                                                       line=dict(color="white", width=1)),
                             customdata=np.c_[ct[code].values, n.values],
                             hovertemplate=f"{name}: %{{y:.2f}} %<br>%{{customdata[0]:,}} of %{{customdata[1]:,}}<extra></extra>"))
    _layout(fig, height, hovermode="x unified")
    fig.update_layout(barmode="stack", bargap=0.08)
    fig.update_xaxes(title_text="Resolution (Rs, bin centre)")
    fig.update_yaxes(title_text="% of simulations", range=[0, 100])
    return fig


def heatmap_figure(df: pd.DataFrame, rs_edges, area_edges, stat: str = "mean", min_n: int = 20,
                   height: int = 460, unit: str = "pp") -> go.Figure:
    rc = pd.cut(df["resolution"], bins=rs_edges, include_lowest=True)
    ac = pd.cut(df["p1_area_pct"], bins=area_edges, include_lowest=True)
    g = df.groupby([ac, rc], observed=False)["bias1"]
    val = (g.mean() if stat == "mean" else g.apply(lambda s: s.abs().mean())).unstack()
    n = g.size().unstack()
    z = val.values.astype(float)
    z[n.values < min_n] = np.nan
    xc = 0.5 * (np.asarray(rs_edges[:-1]) + np.asarray(rs_edges[1:]))
    yc = 0.5 * (np.asarray(area_edges[:-1]) + np.asarray(area_edges[1:]))
    zmax = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    if stat == "mean":
        cs, zmin, zmx, title = DIVERGING, -zmax, zmax, f"Mean P1 bias ({unit})"
    else:
        cs, zmin, zmx, title = [[0, "#f2f2f2"], [1, "#11427d"]], 0, zmax, f"Mean |P1 bias| ({unit})"
    fig = go.Figure(go.Heatmap(x=xc, y=yc, z=z, colorscale=cs, zmin=zmin, zmax=zmx,
                               customdata=n.values, colorbar=dict(title=dict(text=title, side="right")),
                               hovertemplate="Rs %{x:.3f}<br>P1 area %{y:.2f} %<br>" + title +
                                             " %{z:.4f}<br>n = %{customdata:,}<extra></extra>",
                               xgap=1, ygap=1))
    _layout(fig, height, hovermode="closest")
    fig.update_xaxes(title_text="Resolution (Rs)", showspikes=False)
    fig.update_yaxes(title_text="Peak 1 true area (%)")
    return fig


def histogram_figure(values: np.ndarray, title: str, xtitle: str, nbins: int = 120, log_y: bool = False,
                     clip_pct: float = 0.5, color: str = "#257de0", height: int = 340) -> go.Figure:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    fig = go.Figure()
    if v.size:
        lo, hi = np.percentile(v, [clip_pct, 100 - clip_pct])
        if hi <= lo:
            lo, hi = v.min() - 1e-6, v.max() + 1e-6
        counts, edges = np.histogram(v, bins=nbins, range=(lo, hi))
        centers = 0.5 * (edges[:-1] + edges[1:])
        fig.add_trace(go.Bar(x=centers, y=counts, width=np.diff(edges) * 0.92, marker_color=color,
                             hovertemplate="%{x:.4f}<br>count %{y:,}<extra></extra>", showlegend=False))
        out = int(((v < lo) | (v > hi)).sum())
        fig.add_annotation(text=f"n = {v.size:,} · {out:,} values outside the displayed "
                                f"{clip_pct:g}–{100 - clip_pct:g}th percentile range",
                           xref="paper", yref="paper", x=0, y=1.08, showarrow=False,
                           font=dict(size=11, color=C_TEXT2), xanchor="left")
    _layout(fig, height, title=title, hovermode="closest")
    fig.update_xaxes(title_text=xtitle)
    fig.update_yaxes(title_text="Count", type="log" if log_y else "linear")
    return fig


# ---------------------------------------------------------------------------
# PNG export (matplotlib)
# ---------------------------------------------------------------------------
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": 0.6})
    return plt


def _draw_mpl(ax, r, opt: DisplayOptions, xr=None, yr=None, legend=True, compact=False, skim=None,
              previous=None, auto_drop_time=None):
    c, ig, bal = r.chrom, r.integ, r.balance
    t = c.t
    off = c.baseline_true
    base_int = ig.raw["baseline"]
    if previous is not None and opt.show_previous:
        ax.plot(previous.chrom.t, previous.chrom.signal, color="#9c9c9c", lw=1.1, alpha=0.6, label="Previous signal")
        if previous.integ.integrable and opt.show_dropline:
            ax.axvline(previous.integ.drop_time, color="#9c9c9c", ls=":", lw=1.2,
                       label=f"Previous dropline {previous.integ.drop_time:.4f} min")
    if ig.integrable and skim is not None:
        bx = np.interp(skim.curve_t, t, base_int)
        sy = skim.curve_y + bx
        par = 2 if skim.rider == 1 else 1
        cpar, crid = (C_P1, C_P2) if par == 1 else (C_P2, C_P1)
        pct = {1: skim.pct1, 2: skim.pct2}
        if opt.show_integrated_fill:
            m = _sel(t, ig.start_time, ig.end_time)
            top = c.signal[m].copy()
            ins = (t[m] >= skim.curve_t[0]) & (t[m] <= skim.curve_t[-1])
            top[ins] = np.minimum(top[ins], np.interp(t[m][ins], skim.curve_t, sy))
            ax.fill_between(t[m], base_int[m], top, color=cpar, alpha=0.16, lw=0,
                            label=f"Integrated P{par} ({pct[par]:.3f} %)")
            ax.fill_between(skim.curve_t, sy, np.interp(skim.curve_t, t, c.signal), color=crid, alpha=0.32, lw=0,
                            label=f"Integrated P{skim.rider}, rider ({pct[skim.rider]:.3f} %)")
        if opt.show_dropline:
            from integration_engine import METHOD_LABELS as _ML
            ax.plot(skim.curve_t, sy, color=C_DROP, ls="--", lw=1.6, label=_ML[skim.method])
    if ig.integrable and opt.show_integrated_fill and skim is None:
        m1 = _sel(t, ig.start_time, ig.drop_time)
        m2 = _sel(t, ig.drop_time, ig.end_time)
        ax.fill_between(t[m1], base_int[m1], c.signal[m1], color=C_P1, alpha=0.16, lw=0,
                        label=f"Integrated P1 ({bal.int_pct1:.3f} %)")
        ax.fill_between(t[m2], base_int[m2], c.signal[m2], color=C_P2, alpha=0.16, lw=0,
                        label=f"Integrated P2 ({bal.int_pct2:.3f} %)")
    if ig.integrable and opt.show_gain_loss and not compact and skim is None:
        ml = _sel(t, ig.drop_time, ig.end_time)
        mg = _sel(t, ig.start_time, ig.drop_time)
        ax.fill_between(t[ml], off[ml], c.p1[ml] + off[ml], facecolor="none", edgecolor=C_P1, hatch="////",
                        lw=0, label=f"P1 → P2 (lost by P1) {bal.pct_of_total(bal.lost1):.3f} %")
        ax.fill_between(t[mg], off[mg], c.p2[mg] + off[mg], facecolor="none", edgecolor=C_P2, hatch="\\\\\\\\",
                        lw=0, label=f"P2 → P1 (gained by P1) {bal.pct_of_total(bal.gained1):.3f} %")
    if opt.show_baseline:
        ax.plot(t, base_int, color=C_BASE, lw=1.0, label="Integration baseline")
    if opt.show_p1:
        ax.plot(t, c.p1 + off, color=C_P1, lw=1.4, label="Peak 1 true profile")
    if opt.show_p2:
        ax.plot(t, c.p2 + off, color=C_P2, lw=1.4, label="Peak 2 true profile")
    if opt.show_signal:
        ax.plot(t, c.signal, color=C_SIG, lw=1.5, label="Combined signal")
    if auto_drop_time is not None and np.isfinite(auto_drop_time) and opt.show_dropline:
        ax.axvline(auto_drop_time, color=C_DROP, ls="--", lw=1.0, alpha=0.7,
                   label=f"Automatic dropline {auto_drop_time:.4f} min")
    if ig.integrable and opt.show_dropline and skim is None:
        manual = ig.status == STATUS_MANUAL
        ax.axvline(ig.drop_time, color=C_MANUAL if manual else C_DROP, ls="-." if manual else "--", lw=1.6,
                   label=(f"Manual dropline {ig.drop_time:.4f} min" if manual else
                          f"Dropline ({ig.status_label.lower()}) {ig.drop_time:.4f} min"))
    if opt.show_zero_bias_ref and np.isfinite(r.zero_bias_time) and not compact:
        ax.axvline(r.zero_bias_time, color=C_REF, ls=":", lw=1.2, label="Zero-bias reference")
    if xr:
        ax.set_xlim(xr)
    if yr:
        ax.set_ylim(yr)
    ax.set_xlabel("Retention time (min)")
    ax.set_ylabel("Signal (mAU)")
    if legend:
        ax.legend(fontsize=7, frameon=False, loc="upper right")


def chromatogram_png(r, opt: Optional[DisplayOptions] = None, dpi: int = 200, skim=None, previous=None,
                     auto_drop_time=None) -> bytes:
    plt = _mpl()
    opt = opt or DisplayOptions()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xr, yr = zoom_range(r, opt.zoom)
    _draw_mpl(ax, r, opt, xr, yr, skim=skim, previous=previous, auto_drop_time=auto_drop_time)
    b = r.balance
    p = r.params
    if skim is not None:
        from integration_engine import METHOD_LABELS as _ML
        meth, ip1 = _ML[skim.method], skim.pct1
    else:
        meth, ip1 = r.integ.status_label, b.int_pct1
    ttl = (f"{r.label or 'Custom parameters'} — {meth}; P1 theo {b.theo_pct1:.3f} % / "
           f"integrated {ip1:.3f} %; bias {ip1 - b.theo_pct1:+.4f} pp; Rs (actual) {r.actual_rs:.3f}; "
           f"As₂ {p.symmetry2:.2f}")
    ax.set_title(ttl, fontsize=8.5, loc="left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def comparison_png(results: Sequence, shared_axes: bool = True, ncols: int = 2, dpi: int = 170,
                   splits: Optional[Sequence] = None) -> bytes:
    plt = _mpl()
    n = len(results)
    splits = list(splits) if splits is not None else [None] * n
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.4 * nrows), squeeze=False,
                             sharex=shared_axes, sharey=shared_axes)
    opt = DisplayOptions(show_gain_loss=False, show_baseline=False)
    for k, r in enumerate(results):
        ax = axes[k // ncols][k % ncols]
        _draw_mpl(ax, r, opt, legend=(k == 0), compact=True, skim=splits[k])
        meth, b1 = _split_summary(r, splits[k])
        bias = f"{b1:+.3f} pp" if np.isfinite(b1) else "n/a"
        ax.set_title(f"{r.label}\n{meth} · Rs {r.actual_rs:.2f} · P1 bias {bias}", fontsize=8, loc="left")
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    if shared_axes:
        lo = min(float(r.integ.start_time) for r in results)
        hi = max(float(r.integ.end_time) for r in results)
        pad = 0.1 * (hi - lo)
        axes[0][0].set_xlim(lo - pad, hi + pad)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Animation (one variable changes): Plotly frames + GIF / MP4 export
# ---------------------------------------------------------------------------
TRAIL_FRAMES = 8          # earlier frames drawn as a faint trail
ANIM_MAX_POINTS = 400     # points per curve in the interactive animation (GIF/MP4 use every sample)


def _anim_regions(r, split):
    """Polygons of the areas assigned to peak 1 and peak 2 and the split line, for one frame.

    Returns dict with 'p1', 'p2', 'line' -> (x, y) arrays (empty when non-integrable)."""
    c, ig = r.chrom, r.integ
    t, sig = c.t, c.signal
    empty = (np.array([]), np.array([]))
    if not ig.integrable:
        return {"p1": empty, "p2": empty, "line": empty}
    base_int = ig.raw["baseline"]
    if split is None:
        out = {}
        for key, a, b in (("p1", ig.start_time, ig.drop_time), ("p2", ig.drop_time, ig.end_time)):
            xs, ys = _segment(t, sig, a, b)
            _, bs = _segment(t, base_int, a, b)
            out[key] = _polygon(xs, ys, bs)
        yd = float(np.interp(ig.drop_time, t, sig))
        bd = float(np.interp(ig.drop_time, t, base_int))
        out["line"] = (np.array([ig.drop_time, ig.drop_time]), np.array([bd, yd]))
        return out
    xs, ys = _segment(t, sig, ig.start_time, ig.end_time)
    xs = np.unique(np.concatenate([xs, split.curve_t]))
    ys = np.interp(xs, t, sig)
    bs = np.interp(xs, t, base_int)
    inside = (xs >= split.curve_t[0]) & (xs <= split.curve_t[-1])
    top = ys.copy()
    top[inside] = np.minimum(ys[inside], np.interp(xs[inside], split.curve_t, split.curve_y) + bs[inside])
    parent = 2 if split.rider == 1 else 1
    rx = split.curve_t
    rb = np.interp(rx, t, base_int)
    out = {f"p{parent}": _polygon(xs, top, bs),
           f"p{split.rider}": _polygon(rx, np.interp(rx, t, sig), split.curve_y + rb),
           "line": (rx, split.curve_y + rb)}
    return out


def _anim_text(fr, i):
    r, row = fr.results[i], fr.table.iloc[i]
    unit = f" {fr.unit}" if fr.unit and fr.unit != "×" else ""
    val = f"×{row['value']:.3g}" if fr.unit == "×" else f"{row['value']:.4g}{unit}"
    bias = (f"{row['bias1']:+.3f} pp ({row['rel_bias1']:+.1f} %)" if np.isfinite(row["bias1"]) and "rel_bias1" in row
            else (f"{row['bias1']:+.3f} pp" if np.isfinite(row["bias1"]) else "n/a"))
    p1 = f"{row['int_pct1']:.3f} %" if np.isfinite(row["int_pct1"]) else "not integrated"
    return (f"{fr.label} = {val}   ·   Rs {row['actual_rs']:.3f}   ·   {row['integration_type']}   ·   "
            f"P1 {p1} (true {row['theo_pct1']:.3g} %)   ·   P1 bias {bias}")


ANIM_Y_FIXED, ANIM_Y_FIT, ANIM_Y_MINOR = "fixed", "fit", "minor"
ANIM_Y_LABELS = {ANIM_Y_FIXED: "Fixed (tallest frame)", ANIM_Y_FIT: "Fit each frame",
                 ANIM_Y_MINOR: "Zoom on the smaller peak (each frame)"}


def anim_y_tops(fr, y_mode: str) -> np.ndarray:
    """Upper y limit (above the baseline offset) of the chromatogram panel for every frame."""
    n = len(fr.results)
    x0, x1 = fr.x_range
    if y_mode == ANIM_Y_FIT:
        off = [float(np.mean(r.chrom.baseline_true)) for r in fr.results]
        return np.array([1.08 * (float(np.max(r.chrom.signal[(r.chrom.t >= x0) & (r.chrom.t <= x1)])) - o)
                         for r, o in zip(fr.results, off)])
    if y_mode == ANIM_Y_MINOR:
        return np.array([1.6 * max(min(r.chrom.peak1.height, r.chrom.peak2.height), 1e-9) for r in fr.results])
    return np.full(n, fr.y_max * 1.06)


def animation_figure(fr, height: int = 760, frame_ms: int = 150, trail: bool = True,
                     minor_detail: bool = False, show_profiles: bool = True, y_mode: Optional[str] = None,
                     relative: bool = False) -> go.Figure:
    """Plotly animation: chromatogram (top) and Rs / P1 bias building up (bottom).

    ``y_mode``: fixed (tallest frame), fit (each frame) or minor (smaller peak,
    each frame); ``minor_detail=True`` is the older spelling of a fixed zoom on
    the smaller peak."""
    if y_mode is None:
        y_mode = ANIM_Y_FIXED
    tops = fr.y_minor * np.ones(len(fr.results)) if (minor_detail and y_mode == ANIM_Y_FIXED) \
        else anim_y_tops(fr, y_mode)
    off = fr.results[0].chrom.baseline_true
    off = float(np.mean(off)) if np.ndim(off) else float(off)
    tab = fr.table
    bcol, blab, bu = (("rel_bias1", "P1 bias (% of P1)", "%") if relative and "rel_bias1" in tab
                      else ("bias1", "P1 bias (pp)", "pp"))
    xv = tab["value"].to_numpy()
    fig = make_subplots(rows=2, cols=1, row_heights=[0.68, 0.32], vertical_spacing=0.12,
                        specs=[[{}], [{"secondary_y": True}]])
    x0, x1 = fr.x_range

    def frame_traces(i):
        r = fr.results[i]
        c = r.chrom
        m = np.flatnonzero((c.t >= x0) & (c.t <= x1))
        m = m[::max(1, m.size // ANIM_MAX_POINTS)]          # keep the figure light (many frames)
        t = c.t[m]
        reg = {k: (x[::max(1, x.size // ANIM_MAX_POINTS)], y[::max(1, y.size // ANIM_MAX_POINTS)])
               if k != "line" or x.size > 2 else (x, y) for k, (x, y) in _anim_regions(r, fr.splits[i]).items()}
        trail_x, trail_y = [np.array([])], [np.array([])]
        if trail:
            for j in range(max(0, i - TRAIL_FRAMES), i):
                cj = fr.results[j].chrom
                mj = (cj.t >= x0) & (cj.t <= x1)
                kj = max(1, int(mj.sum()) // (ANIM_MAX_POINTS // 3))
                trail_x += [cj.t[mj][::kj], [np.nan]]
                trail_y += [cj.signal[mj][::kj], [np.nan]]
        trail_x, trail_y = np.concatenate(trail_x), np.concatenate(trail_y)   # NaN = gap between frames
        sl = slice(0, i + 1)
        line_name = "Dropline" if fr.splits[i] is None else "Skim"
        return [
            go.Scatter(x=trail_x, y=trail_y, mode="lines", line=dict(color="rgba(120,120,120,0.25)", width=1),
                       name=f"Last {TRAIL_FRAMES} frames", hoverinfo="skip", showlegend=trail),
            go.Scatter(x=reg["p1"][0], y=reg["p1"][1], fill="toself", fillcolor=F_P1, mode="lines",
                       line=dict(width=0), name="Assigned to peak 1", hoverinfo="skip"),
            go.Scatter(x=reg["p2"][0], y=reg["p2"][1], fill="toself", fillcolor=F_P2, mode="lines",
                       line=dict(width=0), name="Assigned to peak 2", hoverinfo="skip"),
            go.Scatter(x=t, y=c.p1[m] + off, mode="lines", line=dict(color=C_P1, width=1.4, dash="dot"),
                       name="Peak 1 profile", visible=True if show_profiles else "legendonly"),
            go.Scatter(x=t, y=c.p2[m] + off, mode="lines", line=dict(color=C_P2, width=1.4, dash="dot"),
                       name="Peak 2 profile", visible=True if show_profiles else "legendonly"),
            go.Scatter(x=t, y=c.signal[m], mode="lines", line=dict(color=C_SIG, width=2.2), name="Combined signal"),
            go.Scatter(x=reg["line"][0], y=reg["line"][1], mode="lines",
                       line=dict(color=C_DROP, width=2.4, dash="dash"), name=line_name, hoverinfo="skip"),
            go.Scatter(x=xv[sl], y=tab["actual_rs"].to_numpy()[sl], mode="lines+markers",
                       line=dict(color=C_SIG, width=2), marker=dict(size=5), name="Rs (actual)",
                       hovertemplate="%{x:.4g}: Rs %{y:.3f}<extra></extra>"),
            go.Scatter(x=xv[sl], y=tab[bcol].to_numpy()[sl], mode="lines+markers",
                       line=dict(color=C_P1, width=2), marker=dict(size=5), name=blab,
                       hovertemplate="%{x:.4g}: bias %{y:+.4f} " + bu + "<extra></extra>"),
        ]

    _frame_traces = frame_traces

    def frame_traces(i):          # float32 arrays: half the size of the embedded frames
        out = _frame_traces(i)
        for tr in out:
            if tr.x is not None and len(tr.x):
                tr.x = np.asarray(tr.x, dtype=np.float32)
                tr.y = np.asarray(tr.y, dtype=np.float32)
        return out

    for tr in frame_traces(0)[:7]:
        fig.add_trace(tr, row=1, col=1)
    tr = frame_traces(0)
    fig.add_trace(tr[7], row=2, col=1, secondary_y=False)
    fig.add_trace(tr[8], row=2, col=1, secondary_y=True)
    # faint full curves (static) so the bottom panel shows where the animation is heading
    fig.add_trace(go.Scatter(x=xv, y=tab["actual_rs"], mode="lines", line=dict(color="rgba(43,43,43,0.18)", width=1),
                             hoverinfo="skip", showlegend=False), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=xv, y=tab[bcol], mode="lines", line=dict(color="rgba(37,125,224,0.22)", width=1),
                             hoverinfo="skip", showlegend=False), row=2, col=1, secondary_y=True)
    names = [f"{v:.6g}" for v in xv]
    frames = []
    for i in range(len(xv)):
        frames.append(go.Frame(data=frame_traces(i), traces=list(range(9)), name=names[i],
                               layout=go.Layout(annotations=[_anim_annotation(_anim_text(fr, i))],
                                                yaxis=dict(range=[off - 0.02 * tops[i], off + tops[i]]))))
    fig.frames = frames
    _layout(fig, height, hovermode="closest")
    ymax = float(tops[0])
    fig.update_xaxes(range=[x0, x1], title_text="Retention time (min)", row=1, col=1)
    fig.update_yaxes(range=[off - 0.02 * ymax, off + ymax], title_text="Signal (mAU)", row=1, col=1)
    pad = 0.04 * (xv.max() - xv.min() or 1)
    unit = f" ({fr.unit})" if fr.unit and fr.unit != "×" else ""
    fig.update_xaxes(range=[xv.min() - pad, xv.max() + pad], title_text=fr.label + unit, row=2, col=1)
    rs = tab["actual_rs"].to_numpy()
    fig.update_yaxes(range=[0, max(2.2, (float(np.nanmax(rs)) if np.isfinite(rs).any() else 0.0) * 1.08)], title_text="Rs (actual)", row=2, col=1,
                     secondary_y=False)
    b = tab[bcol].to_numpy()
    bmax = float(np.nanmax(np.abs(b))) if np.isfinite(b).any() else 1.0
    bmax = max(bmax * 1.15, 0.01)
    fig.update_yaxes(range=[-bmax, bmax], title_text=blab, row=2, col=1, secondary_y=True,
                     showgrid=False, color=C_P1, zeroline=True, zerolinecolor="rgba(37,125,224,0.35)",
                     tickmode="auto", nticks=6)
    play = dict(frame=dict(duration=frame_ms, redraw=True), fromcurrent=True, transition=dict(duration=0),
                mode="immediate")
    fig.update_layout(
        annotations=[_anim_annotation(_anim_text(fr, 0))],
        margin=dict(l=70, r=70, t=70, b=150),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.13, xanchor="left", yanchor="top",
                          pad=dict(r=8, t=0), showactive=False,
                          buttons=[dict(label="▶ Play", method="animate", args=[None, play]),
                                   dict(label="❚❚ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                           mode="immediate", transition=dict(duration=0))])])],
        sliders=[dict(active=0, x=0.16, len=0.84, y=-0.1, yanchor="top", pad=dict(t=0, b=0),
                      currentvalue=dict(prefix=fr.label + " = ", font=dict(size=13)),
                      steps=[dict(label=f"{v:.4g}", method="animate",
                                  args=[[n], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                  transition=dict(duration=0))]) for v, n in zip(xv, names)])])
    return fig


def _anim_annotation(text):
    return dict(text=text, xref="paper", yref="paper", x=0, y=1.0, xanchor="left", yanchor="bottom",
                showarrow=False, font=dict(size=13, color=C_TEXT), bgcolor="rgba(255,255,255,0.85)")


def _anim_mpl_frames(fr, i_list, size=(9.0, 5.6), dpi=100, trail=True, minor_detail=False, show_profiles=True,
                     y_mode: Optional[str] = None, relative: bool = False):
    """Yield one RGB PIL image per frame index in ``i_list`` (matplotlib rendering)."""
    from PIL import Image
    plt = _mpl()
    fig = plt.figure(figsize=size, dpi=dpi)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.3, 1], hspace=0.42)
    ax, axb = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    axr = axb.twinx()
    tab = fr.table
    xv = tab["value"].to_numpy()
    rs = tab["actual_rs"].to_numpy()
    bcol, blab = (("rel_bias1", "P1 bias (% of P1)") if relative and "rel_bias1" in tab else ("bias1", "P1 bias (pp)"))
    b = tab[bcol].to_numpy()
    bmax = max((float(np.nanmax(np.abs(b))) if np.isfinite(b).any() else 1.0) * 1.15, 0.01)
    x0, x1 = fr.x_range
    off0 = fr.results[0].chrom.baseline_true
    off0 = float(np.mean(off0)) if np.ndim(off0) else float(off0)
    y_mode = y_mode or ANIM_Y_FIXED
    tops = fr.y_minor * np.ones(len(fr.results)) if (minor_detail and y_mode == ANIM_Y_FIXED) \
        else anim_y_tops(fr, y_mode)
    unit = f" ({fr.unit})" if fr.unit and fr.unit != "×" else ""
    try:
        for i in i_list:
            for a in (ax, axb, axr):
                a.cla()
            r = fr.results[i]
            c = r.chrom
            m = (c.t >= x0) & (c.t <= x1)
            if trail:
                for j in range(max(0, i - TRAIL_FRAMES), i):
                    cj = fr.results[j].chrom
                    mj = (cj.t >= x0) & (cj.t <= x1)
                    age = (i - j) / TRAIL_FRAMES
                    ax.plot(cj.t[mj], cj.signal[mj], color="#7a7a7a", alpha=0.32 * (1 - age) + 0.04, lw=0.8)
            reg = _anim_regions(r, fr.splits[i])
            for key, col in (("p1", C_P1), ("p2", C_P2)):
                if reg[key][0].size:
                    ax.fill(reg[key][0], reg[key][1], color=col, alpha=0.2, lw=0,
                            label=f"Assigned to peak {key[1]}")
            if show_profiles:
                ax.plot(c.t[m], c.p1[m] + off0, color=C_P1, lw=1.1, ls=":", label="Peak 1 profile")
                ax.plot(c.t[m], c.p2[m] + off0, color=C_P2, lw=1.1, ls=":", label="Peak 2 profile")
            ax.plot(c.t[m], c.signal[m], color=C_SIG, lw=1.8, label="Combined signal")
            if reg["line"][0].size:
                ax.plot(reg["line"][0], reg["line"][1], color=C_DROP, lw=2, ls="--",
                        label="Dropline" if fr.splits[i] is None else "Skim")
            ax.set_xlim(x0, x1)
            ax.set_ylim(off0 - 0.02 * tops[i], off0 + tops[i])
            ax.set_xlabel("Retention time (min)")
            ax.set_ylabel("Signal (mAU)")
            ax.legend(loc="upper right", fontsize=7.5, frameon=False)
            ax.set_title(_anim_text(fr, i).replace("   ·   ", " · "), fontsize=8.6, loc="left")
            sl = slice(0, i + 1)
            axb.plot(xv, rs, color=C_SIG, alpha=0.18, lw=1)
            axb.plot(xv[sl], rs[sl], color=C_SIG, lw=1.8, marker="o", ms=3, label="Rs (actual)")
            axr.plot(xv, b, color=C_P1, alpha=0.22, lw=1)
            axr.plot(xv[sl], b[sl], color=C_P1, lw=1.8, marker="o", ms=3, label=blab)
            axr.axhline(0, color=C_P1, lw=0.6, alpha=0.4)
            pad = 0.04 * (xv.max() - xv.min() or 1)
            axb.set_xlim(xv.min() - pad, xv.max() + pad)
            axb.set_ylim(0, max(2.2, (float(np.nanmax(rs)) if np.isfinite(rs).any() else 0.0) * 1.08))
            axr.set_ylim(-bmax, bmax)
            axb.set_xlabel(fr.label + unit)
            axb.set_ylabel("Rs (actual)")
            axr.yaxis.tick_right()
            axr.yaxis.set_label_position("right")
            axr.set_ylabel(blab, color=C_P1)
            axr.tick_params(axis="y", colors=C_P1)
            axr.grid(False)
            axr.spines["right"].set_visible(True)
            h1, l1 = axb.get_legend_handles_labels()
            h2, l2 = axr.get_legend_handles_labels()
            axb.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7.5, frameon=False,
                       ncol=2, borderaxespad=0.2)
            fig.canvas.draw()
            img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba(), "raw",
                                   "RGBA", 0, 1).convert("RGB")
            yield img
    finally:
        plt.close(fig)


def _anim_order(n, bounce):
    order = list(range(n))
    if bounce and n > 2:
        order += list(range(n - 2, 0, -1))
    return order


def animation_gif(fr, frame_ms: int = 150, hold_last_ms: int = 1200, bounce: bool = False,
                  size=(9.0, 5.6), dpi: int = 100, **kw) -> bytes:
    """Animated GIF (Pillow) of the animation frames; loops forever."""
    from PIL import Image
    order = _anim_order(len(fr.results), bounce)
    imgs = list(_anim_mpl_frames(fr, order, size=size, dpi=dpi, **kw))
    pal = imgs[0].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    durations = [frame_ms] * len(frames)
    last = len(fr.results) - 1
    for k, i in enumerate(order):
        if i == last or (bounce and i == 0 and k == 0):
            durations[k] = max(frame_ms, hold_last_ms)
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   disposal=1, optimize=False)
    return buf.getvalue()


def ffmpeg_available() -> bool:
    import shutil
    return shutil.which("ffmpeg") is not None


def animation_mp4(fr, frame_ms: int = 150, bounce: bool = False, size=(9.0, 5.6), dpi: int = 100, **kw) -> bytes:
    """H.264 MP4 of the animation (needs the ffmpeg program on the PATH)."""
    import subprocess
    import tempfile
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg is not installed")
    order = _anim_order(len(fr.results), bounce)
    imgs = list(_anim_mpl_frames(fr, order, size=size, dpi=dpi, **kw))
    w, h = imgs[0].size
    fps = 1000.0 / max(frame_ms, 10)
    with tempfile.TemporaryDirectory() as d:
        out = f"{d}/anim.mp4"
        # raw RGB frames through a pipe (no intermediate PNG files)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{w}x{h}", "-framerate", f"{fps:.4f}", "-i", "-",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", out],
                       input=b"".join(im.tobytes() for im in imgs), check=True)
        with open(out, "rb") as fh:
            return fh.read()
