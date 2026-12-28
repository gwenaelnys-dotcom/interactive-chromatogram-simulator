# Interactive Chromatogram Simulator and Integration Explorer

An interactive Python/Streamlit application for simulating two overlapping chromatographic
peaks, integrating them by perpendicular dropline (valley → shoulder → non-integrable), and
quantifying exactly how much area is transferred between peak 1 and peak 2 and how that biases
the reported % area.

> This is a **mathematical model**. It is not experimentally validated chromatographic
> behaviour.

---

## 1. Installation and launch

Requires Python ≥ 3.10 (tested with Python 3.13).

```bash
cd chromatogram_simulator
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The application opens at <http://localhost:8501>.

Optional command-line tools:

```bash
python validation.py                                     # scientific validation (writes validation_report.txt)
python simulation_engine.py --n 1000000 --seed 20261211 --out mc_results/my_run   # Monte Carlo without the UI
```

## 2. Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface (8 tabs, teaching/full mode, parameter panel) |
| `chromatogram_engine.py` | Bi-Gaussian peak model, parameters, resolution, profile measurements |
| `integration_engine.py` | Signal-only valley/shoulder detection and perpendicular-dropline integration (vectorised; one engine for the explorer and the Monte Carlo); tangent and exponential skims |
| `analysis_engine.py` | Area balance, gain/loss decomposition, bias, transfer matrix, overlap; manual dropline, bias vs dropline position, peak-to-valley ratio, S/N |
| `simulation_engine.py` | Single simulation, 27 scenarios, width sweeps, method comparison, Rs × area × As₂ scans and minimum-Rs search, batched Monte Carlo, traceability reports, CLI |
| `visualization.py` | Plotly figures and matplotlib PNG export |
| `validation.py` | Validation suite for section 14 of the specification |
| `validation_report.txt` | Output of the last validation run (328 checks, all passed) |
| `examples/` | Example exports: PNG (dropline and tangent skim), chromatogram CSV, results CSV, traceability report, minimum-Rs requirement table |
| `mc_results/run_reference_n1000000_seed20261211/` | Summary, configuration and traceability report of the reference Monte Carlo run of 1,000,000 chromatograms (the per-simulation CSVs are not in the repository; see section 7) |

## 3. Using the application

The app explains how every input (resolution, peak sizes, widths, shapes, the split method)
leads to the **reportable result**, the % area of each peak, and whether that result would lead
to the right decision against a specification limit.

**Terms used throughout.** *True %* is the share set in the model (also called theoretical);
*reported %* is what the integrator gives (also called integrated). **Bias = reported − true**,
in percentage points (pp): a peak missing area has a negative bias. The **relative bias** is
the same difference as a percentage of the peak's own true amount (−1 pp on a 10 % peak is
−10 %). Both are always shown; the sidebar switch **Bias in charts** chooses which one the
charts plot (default pp).

**Teaching / Full mode** (top of the sidebar). *Teaching* (default) shows the controls and tabs
needed to explore the relationships. *Full* adds the integration thresholds, sampling interval,
time window, total area, noise seed, the derivative diagnostics and measurement tables, and the
Monte Carlo and Statistics tabs. Values entered in Full mode are kept when you switch back.

**Toolbar** (next to the title):

* **↶ / ↷**: undo and redo parameter changes (the last 60 steps, including the split method and
  manual dropline).
* **🔗**: a link that reopens the app with exactly these parameters, thresholds and split
  method (`?s=`), plus the reporting settings: peak of interest, pair share and specification
  limit (`&r=`). The address bar is kept up to date, so the current link can also be copied
  from it or bookmarked.
* **📖**: glossary of the terms used in the app.
* **Presenter**: large fonts in the page and in every chart, for projecting. The title then sits
  on its own line above the toolbar. Collapse the sidebar with « for a wider chart.
* **Full precision**: off by default (values rounded to 2 decimals, small biases to 2
  significant digits); on shows 4 decimals. Exports always keep full precision.

The **tabs** are only computed when opened, so the app stays fast and the Monte Carlo results
are loaded only when the Monte Carlo or Statistics tab is first opened.

### Parameter panel (sidebar)

Drives every tab; all changes recompute the chromatogram immediately. The sections are ordered
by how strongly they act on the result.

* **Start from a case**: eight ready-made situations, each with a one-line note on what to look
  at: baseline separated (Rs 2.0), the usual criterion (Rs 1.5), small peak before a large one
  (Rs 1.0, the default), shoulder without valley (Rs 0.8), impurity after a tailing main peak
  (As₁ 1.5, peak of interest = peak 2), fronting neighbour, peak 2 twice as broad, and a
  non-integrable pair. Changing any parameter afterwards turns the case into custom parameters.
* **📋 Enter my chromatogram**: type what your data system reports (section *Data entry* below).
* **1 · Separation**: either a **target Rs** (t₂ computed; presets 0.5, 0.8, 1, 1.2, 1.5, 2) or
  **fixed retention times** (Rs computed). Switching keeps the chromatogram continuous.
* **2 · Peak sizes**: peak 1 % area (slider and exact field, which always agree; peak 2 =
  100 − peak 1). **⇄ Swap the two peaks** exchanges area, width and symmetry (retention times
  stay), e.g. to turn "small impurity before a large peak" into "large tailing peak followed by
  a small impurity".
* **3 · Widths and shapes**: for each peak a width FWHM (0.002–5 min; the slider range follows
  the value) and a symmetry factor As (0.60–2.50; < 1 fronting, > 1 tailing). **Scale both
  widths** ×0.8 / ×0.9 / ×1.1 / ×1.25. *More shape options* holds the width link (independent,
  equal, locked ratio) and the tailing convention (section 4).
* **4 · Measurement**: baseline offset (default 0) and optional Gaussian noise (off by default);
  in Full mode also total area, sampling interval, time window and the noise seed.
* **5 · Reporting and specification**: the **peak of interest** (its result is shown first and
  the limit applies to it); the **share of the two peaks in the total area** (100 % when the
  chromatogram has only these two peaks; e.g. 60 % if other peaks make up 40 % of the total, so
  the reported values are expressed on the same basis as your report); and an optional
  **specification limit**: NMT (≤) or NLT (≥), its value, and the number of decimals reported.
* **Integration thresholds** (Full mode): every detection criterion, recorded in the reports.
* **◀ Scenario / Scenario ▶** step through the 27 predefined scenarios, **Reset** restores the
  defaults, **➕ My scenarios** saves the current case for the Compare tab.

### Data entry: start from your own chromatogram

Open **📋 Enter my chromatogram** and type, for the two peaks: retention times; widths as FWHM,
tangent (base) width or plate number N; shapes as As (symmetry/tailing factor) or b/a; the
reported % areas as printed on your report; and optionally the Rs your system reports. You can
also say which split your system used (dropline or skim). **Apply to the model** then:

1. converts the widths to FWHM (for this peak model FWHM = 0.5887 × tangent width and
   FWHM = tR·√(5.54/N)) and b/a to As (As = (b/a + 1)/2);
2. keeps the retention times fixed and the widths as entered (constant-FWHM convention);
3. sets the pair share from your two reported values (their sum);
4. finds the **true** peak 1 amount for which the model reports exactly your reported value
   (a search over the true amount, then a root finder), and loads that chromatogram.

A banner then compares your reported value, the model's reported value and the inferred true
value, and the model's Rs with the one you entered. From there, every control, the tornado
chart and the sensitivity curve show how *small changes* to your method would move the
reportable result relative to your limit. **Clear** returns to the starting case.

What it cannot know: measured widths of overlapping peaks are themselves distorted by the
overlap; your data system's detection thresholds and baseline differ from the model's; other
peaks enter only through the pair share. If no true amount reproduces your reported value
(for example, the model cannot detect a shoulder that your system split), the banner says so
and gives the range the model can reproduce.

### Tab 1, Explorer

* **Split method shown**: *Automatic dropline* (the integrator's decision), *Manual dropline*,
  *Tangent skim* or *Exponential skim*. Clicking anywhere on the chromatogram places a manual
  dropline there; a slider refines it.
* **Result card** (top): the reported % of each peak in large type, its true %, and the bias in
  pp and as % of the peak (peak of interest first). The third box shows how the split was made
  (valley, shoulder, skim, manual, non-integrable) and, with a limit set, the **decision**:
  reported value rounded as on the report, true value rounded the same way, and whether the
  decision is right, a **false pass** (complies on the report but not in truth) or a **false
  fail** (the reverse), with the room left to the limit.
* **Explain step by step**: five steps build the chart up from the recorded signal to the
  reported value: *1 Signal* (all the integrator sees) → *2 True peaks* (what is under it) →
  *3 Boundary* (where the integrator splits) → *4 Transfer* (the parts of each peak counted in
  the other, labelled) → *5 Result* (reported vs true). ◀ ▶ step through them; *Off* returns to
  the chosen view.
* **The chromatogram**. **View** presets keep it readable: *Signal* (what the
  integrator sees), *Areas* (true profiles and the areas assigned to each peak, default),
  *Gain / loss* (hatched: the part of each peak counted in the other), *Everything*, or *Custom*
  (choose the layers). The reported %, true % and bias of each peak are written on the chart.
  **Zoom**: cluster, dropline region, small peak (y × 10) or full window. **Previous** draws the
  previous chromatogram faintly with a one-line summary of what changed; **Keep zoom** keeps your
  zoom when parameters change.
* **Headline**: one sentence stating the result and its cause, e.g. "Peak 1 is reported 13.9 %
  low (4.31 % instead of 5.00 %) because its tail beyond the valley dropline (0.81 % of the total
  area) is counted as peak 2, and only 0.12 % of peak 2 comes back the other way."
* **Result chain**: five boxes from input to result: what is injected → how the peaks overlap
  (share of the smaller peak lying under the other) → where the integrator splits → what crosses
  the split → what is reported. **Show on chart** jumps to the matching step.
* **Metrics**: integration type, actual Rs, dropline and zero-bias position (or skim split),
  net transfer.
* **💬 What happened?**: a plain-language explanation generated from the current result:
  how well the peaks are separated, how the boundary was found (valley, shoulder, manual, or no
  split), how much of each peak went to the other, the bias and what it means for the peak's own
  amount, the reasons (size difference, fronting or tailing towards the other peak) and how far
  the boundary is from the unbiased (zero-bias) position. **❓ What am I looking at?** explains
  the chart.
* **🌪 Which input moves the reported result most?** (tornado chart): each input is moved down
  and up by a small step, everything else unchanged: Rs ±0.1, the smaller peak's true amount
  ±10 %, As₁ and As₂ ±0.1, FWHM₁ and FWHM₂ ±10 % (step sizes adjustable). Every bar is a
  complete chromatogram integrated with the split shown (automatic dropline or skim). Bars are
  sorted by effect, the reported, true and limit values are drawn as lines, and the table gives
  each value, its bias (pp and relative) and its decision against the limit. With the true
  amount included, the chart also shows how the method's error compares with a real ±10 %
  change in the sample.
* **📈 How does the result depend on…**: pick Rs, peak 1 area, As₁, As₂, both widths, FWHM₁ or
  FWHM₂ and see the **reported %** of the peak of interest (with its true value and the limit),
  or its **bias** (pp or relative), over the whole range, with actual Rs and the current
  chromatogram marked. Each point is a complete chromatogram integrated like the one above.
* **🎓 Challenge mode** (analyst view): the true peaks and true areas are hidden, as for a real
  integrator, and the sidebar parameters are locked away. Click where you would put the
  dropline, then **Reveal**: the true profiles, the parts your boundary moved, and a table
  comparing your dropline, the integrator's and the zero-bias position (time, reported %,
  bias). **🎲 New random chromatogram** draws random areas, widths, symmetries and resolution.
* System suitability indicators (Rs, peak-to-valley ratio, S/N, S/N = 3/10 levels), area
  gain/loss table (true and reported values, bias in pp and relative), true vs reported bars and
  waterfall, integration method comparison,
  bias vs dropline position, and (Full mode) derivative diagnostics, transfer matrix, profile
  measurements and the full result table.
* Exports: PNG, chromatogram CSV, parameters/results CSV, traceability TXT (which now also
  records the reportable result, the specification decision and, if used, the entered
  chromatogram and the inferred true value).

### Tab 2, Compare

Previous/next/selector over the 27 predefined scenarios (P1 2, 5, 10 % × As₂ 0.8, 1.0, 1.2 ×
Rs 0.8, 1.0, 1.5). **My scenarios**: save your own cases with **➕ Add to my scenarios** (full
parameter set, thresholds and split method, including a manual dropline position), step
through, rename, reorder, load or delete them, and save/load the list as a JSON file. The
**side-by-side comparison** draws any mix of predefined and own scenarios on shared axes, with
a results table, a **What differs** table and PNG/CSV export.

### Tab 3, Width & Rs

Scale the peak widths. **Mode A** keeps the retention times (Rs changes); **Mode B** keeps the
target Rs (t₂ moves). Reference and modified chromatograms side by side, sweeps of actual Rs,
overlap and peak 1 bias for both modes, and an overlay at several widths.

### Tab 4, Animation

One variable changes while everything else comes from the panel: both widths, FWHM₁, FWHM₂,
As₁, As₂, target Rs, t₂ or the P1 area. Four presets: broadening at fixed tR, peak 2 tailing,
peak 1 tailing (front fixed) and separation from Rs 0.6 to 2.0. For widths and symmetries you
choose fixed retention times (Rs changes) or fixed Rs (t₂ moves), for symmetries also the
tailing convention. **Y axis**: *fixed* (tallest frame, heights comparable), *fit each frame*
(shapes always fill the panel) or *zoom on the smaller peak*. The interactive chart has ▶ Play
and a frame slider; the lower panel builds up Rs and P1 bias. **Create GIF** (three sizes,
optional back-and-forth) and **Create MP4** (when `ffmpeg` is installed) use the same y-axis
choice; the frame table downloads as CSV.

### Tab 5, Maps

* **Two-variable bias map**: the signed peak 1 bias over any two of Rs, peak 1 area, As₁, As₂
  and the width ratio FWHM₂/FWHM₁ (everything else from the panel), for the dropline or a skim.
  Blue = underestimated, red = overestimated, grey = non-integrable, a contour at a chosen
  |bias|, the current chromatogram marked, and **Open in Explorer** for any point.
  **Colour by** *Bias* (pp or relative, following the sidebar switch) or *Decision against the
  limit*: each cell shows whether the reported value of the peak of interest leads to the right
  decision (correct pass/fail) or a wrong one (false pass, false fail), with a count of the wrong
  decisions.
* **How much resolution is enough?**: tolerance on peak 1 (absolute pp or relative %),
  minimum-resolution calculator (lowest Rs from which every higher Rs passes, per method),
  requirement table (P1 0.05–50 % × As₂ 0.7–1.4) and the design-space map of |bias| over Rs ×
  P1 area with the tolerance contour.

### Tab 6, Monte Carlo (Full mode)

Configure and run the batch simulation (default 1,000,000 chromatograms, seed 20261211) with a
progress bar, load saved runs and download the summary, the by-resolution and by-symmetry
tables, the traceability report, the configuration, the per-simulation CSVs or a ZIP.

### Tab 7, Statistics (Full mode)

Filter by resolution, peak 1 area, As₂ and integration type. Bias vs Rs, vs peak 1 area and vs
As₂, valley vs shoulder bias, integration outcome vs Rs, bias by integration type, a heatmap
of mean bias over Rs × peak 1 area and the bias distributions, with sample sizes. **Open in
Explorer** regenerates any single simulation from the documented seed.
The bias plots follow the sidebar switch *Bias in charts* (pp or % of peak 1); the summary
metrics show the mean bias in pp and the median relative bias.

### Tab 8, Guide

Glossary, suggested explorations for a lesson, and the equations, assumptions and thresholds.

## 4. Mathematical model

**Peak shape**: bi-Gaussian (split Gaussian) with apex at tR, leading SD σL and trailing SD σR:

```
y(t) = h·exp(−(t−tR)²/(2σL²))  for t < tR
y(t) = h·exp(−(t−tR)²/(2σR²))  for t ≥ tR
Area A = h·√(π/2)·(σL+σR)      FWHM W = √(2 ln2)·(σL+σR)
```

* **Width parameter** = FWHM. At a fixed FWHM, the area and height do not depend on symmetry.
* **Symmetry parameter** = Ph. Eur. 2.2.46 / USP symmetry factor `As = W0.05/(2d)`. For this
  model `As = (σL+σR)/(2σL)`, i.e. **σR/σL = 2·As − 1**, which is also the asymmetry factor
  b/a.
  As = 1.0 is symmetric, As < 1 is fronting, As > 1 is tailing. The controls allow 0.6–2.5
  (σR/σL from 0.2 to 4.0) for both peaks; the Monte Carlo uses As₁ = 1 and As₂ 0.7–1.4
  (σR/σL 0.4 to 1.8), as specified.
* **Tailing convention** (both peaks): with *constant FWHM* (default, and always in the Monte
  Carlo) the entered FWHM is kept and As only moves width between the leading and trailing
  side, so half-height Rs does not depend on As. With *constant leading half-width* the
  leading SD is that of a Gaussian of the entered width, `σL = W/(2√(2 ln2))`, and
  `σR = (2·As − 1)·σL`; the actual FWHM is `W·As`, and Rs (fixed retention times) falls as
  tailing increases. Target-Rs mode then uses the actual FWHM, so t₂ moves to keep Rs. Areas
  are exact in both conventions.
* **Resolution** (half-height): `Rs = √(2 ln2)·(t2−t1)/(W1+W2) ≈ 1.1774·Δt/(W1+W2)`
  (Ph. Eur. rounds this to 1.18). For bi-Gaussian peaks it equals the tangent (USP) value.
  Target mode places `t2 = t1 + Rs·(W1+W2)/1.1774`.
* **Actual resolution** is re-measured on the generated individual profiles. The apex comes
  from one-sided log-parabola fits, which are insensitive to the curvature jump at an
  asymmetric apex. Half-height crossings use local cubic interpolation, and the tangents are
  taken at the inflection points. The agreement is better than 0.003 % at 50 points/FWHM.
* Theoretical areas are exact: `A1 = A_tot·%1/100` and `A2 = A_tot − A1`.

## 5. Integration algorithm and thresholds

The integrator sees **only the recorded signal**. It never uses the theoretical areas or the
individual profiles.

| Step | Rule | Default |
|---|---|---|
| Baseline | median of first + last 5 % of the window (flat; linear optional) | 5 % |
| Noise | robust SD = 1.4826·MAD of the baseline regions (signal, d1, d2) | – |
| Significance factor | k × robust SD | k = 4 |
| Smoothing/derivatives | Savitzky–Golay, cubic, window = 0.25 × FWHM estimated from the signal (2 × narrower half-width of the main maximum), ≥ 5 points | 0.25 |
| **Valley** (priority 1) | second local maximum with height ≥ max(k·σ, 0.1 % H) and dip (prominence) ≥ max(0.1 % of the smaller maximum, k·σ); dropline at the valley minimum (centre of a flat baseline plateau if baseline-resolved) | 0.1 % |
| **Shoulder** (priority 2) | no valley; on one flank the oriented slope (d1, or −d1 on the trailing flank) has two maxima separated by a slope minimum (d2 changes sign twice). Depth of the slope dip ≥ 5 % of the smaller slope maximum and ≥ k·σ(d1); secondary slope maximum ≥ 0.5 % of the flank's maximum slope. Dropline at the slope minimum (point of minimum \|slope\|, d2 = 0) | 5 % |
| **Non-integrable** (priority 3) | otherwise. The reason is reported, and no result is forced | – |
| Integration limits | from the outermost component, walk outward until the smoothed signal < max(k·σ, 0.01 % H) | 0.01 % |
| Areas | trapezoidal rule with exact linear interpolation at the fractional dropline | – |

The dropline is never placed by any other rule (for example halfway between the maxima).

### Alternative splits and indicators

* **Manual dropline**: same baseline and integration limits as the automatic result; only the
  boundary moves. Results are labelled *Manual dropline* everywhere (what-if, not an integrator
  decision).
* **Tangent / exponential skim**: the rider is the component without the tallest maximum. The
  skim starts at the separation point the integrator found (valley minimum or shoulder slope
  minimum) on the smoothed signal and ends where it touches the signal beyond the rider's
  maximum. Tangent: the straight line with the smallest slope, min (z(t) − z_P)/|t − t_P|.
  Exponential: the same construction on ln z. Rider area = ∫(z − skim); parent = cluster −
  rider. When the separation point lies at the baseline the skims equal the dropline.
* **p/v** = H_p/H_v (minor-peak height and valley height above the baseline, smoothed signal);
  defined only for valleys; ∞ when the valley reaches the baseline.
* **S/N** = 2H/h, H = theoretical peak height, h = peak-to-peak noise of a simulated blank
  (same SD, seed = noise seed + 7919) over 5 × FWHM. Levels at S/N = 3/10 = %area × 3/(S/N),
  %area × 10/(S/N), assuming a linear detector and the same peak shape.
* **Minimum Rs**: lowest scanned Rs from which every higher scanned Rs is acceptable (integrable
  and within tolerance), interpolated linearly between the last failing and first passing grid
  points when both are integrable.

## 6. Area accounting and bias

With integration start `ts`, dropline `td` and end `te`:

```
lost₁   = ∫td→te p1   (P1 signal assigned to P2)  = gained₂
gained₁ = ∫ts→td p2   (P2 signal assigned to P1)  = lost₂
I1 = T1 − lost₁ + gained₁ − outside₁ + residual₁        (exact identity)
bias_k     = reported %_k − true %_k        (percentage points; < 0 = underestimated)
rel_bias_k = 100 · bias_k / true %_k         (% of the peak's own true amount)
```

* Integrated % values are normalised to the integrated total, so `bias₂ = −bias₁`.
* Sign: a peak that is missing area has a **negative** bias. A peak 1 of 10 % reported as 9 %
  has a bias of −1 pp (and peak 2 +1 pp). Positive means overestimated. (Up to v1.2 the
  opposite sign was used; Monte Carlo runs saved by those versions are converted when loaded.)
* The bias is split into the **net transfer** part, `100·(gained₁ − lost₁)/(T1+T2)`, and an
  "other" part (truncation, baseline estimation, noise, normalisation).
* **Absolute** areas (mAU·min) and **normalised %** areas are always labelled separately.
* **Pair share s** (sidebar, Reporting): reported and true values on the report basis are the
  pair values × s/100, and so is the bias in pp; the relative bias does not change.
* **Specification decision**: the reported value and the true value are both rounded half up to
  the reported number of decimals and compared with the limit (NMT: ≤, NLT: ≥). Outcomes:
  correct pass, correct fail, **false pass** (reported complies, true does not), **false fail**
  (reported does not comply, true does), or no result (non-integrable). The *Maps* tab can
  colour the Rs × peak-area map by this outcome.

## 7. Monte Carlo

* 1,000,000 chromatograms. Peak 1 area U(0, 100) %; peak 2 = 100 − peak 1; Rs U(0.8, 2.0);
  As₁ = 1.0; As₂ ∈ {0.7, …, 1.4} equiprobable.
* FWHM 0.1 min for both peaks, 40 points/FWHM, noise-free, flat baseline. All of these can be
  changed in the UI or the CLI.
* Random seed **20261211** (`numpy.random.default_rng`, PCG64). All inputs are drawn up front,
  so the results do not depend on the batch size.
* Processed in batches of 5,000. Signals are discarded after each batch, and only the
  per-simulation results are written (CSV, appended batch by batch).
* Output files:
  * `mc_successful.csv` and `mc_rejected.csv`;
  * `mc_summary.csv`, `mc_by_resolution.csv` and `mc_by_symmetry.csv`;
  * `mc_config.json`;
  * `mc_traceability_report.txt`, which records versions, seed, design, model, thresholds,
    consistency checks, summaries and SHA-256 checksums.
* Performance (reference machine, 4 cores): 1,000,000 chromatograms in **≈ 125 s**, peak
  memory ≈ 0.8 GB.

Reference run, from `mc_results/run_reference_n1000000_seed20261211/mc_traceability_report.txt`:

| | Value |
|---|---|
| Integration success | 99.17 % (valley 97.06 %, shoulder 2.11 %, non-integrable 0.83 %) |
| Mean \|P1 bias\|, all integrated | 0.377 pp (valley 0.322 pp, shoulder 2.92 pp) |
| Mean \|P1 bias\| at Rs 0.8–0.9 vs 1.9–2.0 | 2.04 pp vs 0.004 pp |
| Gain/loss identity residual | 1.4 × 10⁻¹⁴ mAU·min |
| Actual vs nominal Rs (2,000 sampled) | max deviation 1.9 × 10⁻⁶ |

The reference run's per-simulation files (`mc_successful.csv`, ~200 MB, and `mc_rejected.csv`) are
not stored in the repository (GitHub's 100 MB file limit). To restore them and use the Statistical
Analysis tab, run the same study again; with the same seed the results are identical:

```
python simulation_engine.py --n 1000000 --seed 20261211 --out mc_results/run_reference_n1000000_seed20261211
```

or start a run from the Monte Carlo tab.

## 8. Validation

`python validation.py` runs the cases from section 14 of the specification:

* clearly separated peaks;
* a distinct valley;
* a shoulder without a valley;
* indistinguishable peaks;
* strongly unequal areas;
* different widths;
* As₂ 0.7–1.4 and As₁ 0.7–2.5;
* Rs 0.6–3.0;
* fixed retention times, a baseline offset, and noise replicates.

For each case it checks the following, as independently of the implementation as possible:

* generated areas against closed-form erf integrals;
* actual vs nominal Rs (half-height and tangent);
* the dropline position, against `scipy.signal.find_peaks` for valleys and an independent
  `np.gradient` for shoulders;
* integrated areas against exact erf integrals;
* the bias sign convention, and bias₁ = −bias₂;
* area lost by P1 = area gained by P2;
* that the Monte Carlo batch engine and the interactive engine give identical results;
* manual dropline: identical to the automatic result at the automatic position, gain = loss and
  I₁ + I₂ = cluster area at every position, the bias curve matches, ≈ 0 net transfer at the
  zero-bias time;
* skims: area conservation, the skim never rises above the signal and touches it at the tangent
  point, identical to the dropline for baseline-resolved peaks;
* p/v against an independent `find_peaks` evaluation, S/N recomputed independently;
* the Rs scans against the single-chromatogram engine (all methods), and the minimum-Rs rule;
* tailing convention: measured FWHM₂ = entered FWHM (constant FWHM, Rs independent of As) or
  FWHM × As with an unchanged leading σ (constant leading), Rs falling strictly with As, exact
  area, Rs = target in target mode, and default results unchanged from v1.1;
* animation: common time axis, each frame identical to a direct simulation, Rs × width scale
  constant at fixed tR, Rs following an animated target, and the GIF / MP4 / Plotly frame counts;
* my scenarios: file round trip, re-simulation identical to the explorer for every split
  method, clipping of a manual time, rejection of malformed files, and the differences table;
* bias sign: a peak reported at 9 % instead of 10 % has a bias of exactly −1 pp;
* reporting (v1.5): relative bias formula and its independence from the pair share, the
  headline sign and size, the result chain, every step of the step-by-step chart, round-half-up,
  every NMT/NLT decision outcome with the pair share, scalar = vectorised decisions, tornado bars
  equal to direct simulations, width (tangent, plates) and shape (b/a) conversions, data entry
  keeping times/widths/shapes, and the inversion recovering the true amount with a round trip;
* teaching features: peak 1 asymmetry (exact areas, FWHM in both conventions, a tailing peak 1
  losing more area), peak swap (involution, shapes exchanged, Rs kept), sensitivity curve and
  two-variable map points identical to direct simulations (dropline and skims), share-link
  round trip and rejection of invalid links, the explanation stating the right integration
  type, bias value and sign, and the animation y-axis modes.

The current status is **350/350 checks passed** (`validation_report.txt`).

## 9. Assumptions and limitations

* Bi-Gaussian peaks are a convenient analytical model; real tailing often follows an
  exponentially modified Gaussian. A new shape can be added in `chromatogram_engine.py`: add a
  profile function and use it in `PeakSpec.profile` / `generate_batch`.
* Flat baseline, linear detector, white Gaussian noise, no drift. The integrator is a
  documented, simplified rule set, not a replica of any commercial chromatography data system.
* With noise, the integration-limit threshold (k·σ) truncates the peak tails. The waterfall
  shows this as "outside limits".
* The two-component assumption is built into the integrator (at most one dropline). Other
  peaks enter only through the pair share in the Reporting section.
* Data entry builds a model chromatogram that reproduces your reported value under this model's
  integration rules; the inferred true value is a model estimate, not a measurement.
