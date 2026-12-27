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
| `app.py` | Streamlit user interface (8 tabs + parameter panel) |
| `chromatogram_engine.py` | Bi-Gaussian peak model, parameters, resolution, profile measurements |
| `integration_engine.py` | Signal-only valley/shoulder detection and perpendicular-dropline integration (vectorised; one engine for the explorer and the Monte Carlo); tangent and exponential skims |
| `analysis_engine.py` | Area balance, gain/loss decomposition, bias, transfer matrix, overlap; manual dropline, bias vs dropline position, peak-to-valley ratio, S/N |
| `simulation_engine.py` | Single simulation, 27 scenarios, width sweeps, method comparison, Rs × area × As₂ scans and minimum-Rs search, batched Monte Carlo, traceability reports, CLI |
| `visualization.py` | Plotly figures and matplotlib PNG export |
| `validation.py` | Validation suite for section 14 of the specification |
| `validation_report.txt` | Output of the last validation run (303 checks, all passed) |
| `examples/` | Example exports: PNG (dropline and tangent skim), chromatogram CSV, results CSV, traceability report, minimum-Rs requirement table |
| `mc_results/run_reference_n1000000_seed20261211/` | Summary, configuration and traceability report of the reference Monte Carlo run of 1,000,000 chromatograms (the per-simulation CSVs are not in the repository; see section 7) |

## 3. Using the application

**Parameter panel (sidebar)**: drives tabs 1–5. All changes recompute the chromatogram and
integration immediately.

* Peak 1: theoretical % area (slider + exact field), t₁; Gaussian (As = 1.0, fixed).
* Peak 2: % area = 100 − peak 1; symmetry factor As₂ from 0.7 to 1.4 in steps of 0.1, and the
  **tailing convention** (see section 4): *Constant FWHM* (default; As only redistributes the
  entered width) or *Constant leading half-width* (the front is kept, only the tail grows, the
  actual FWHM₂ becomes FWHM₂ × As₂ and Rs falls with tailing).
* Peak widths (FWHM, 0.02–0.50 min, step 0.001): a **width link** sets how the two sliders
  interact. *Independent*: each slider moves one peak. *Equal*: both peaks always share one
  width. *Locked ratio*: moving either slider scales both and keeps FWHM₂/FWHM₁. The
  **× 0.8 / × 0.9 / × 1.1 / × 1.25** buttons scale both widths at once. In target-resolution
  mode t₂ follows the widths so Rs is kept; with fixed retention times Rs changes.
* Retention and resolution: either set a **target Rs** (t₂ is computed; presets 0.5, 0.8, 1.0,
  1.2, 1.5 and 2.0) or set **fixed retention times** (Rs is computed). Switching modes keeps
  the chromatogram continuous.
* Acquisition: total area, sampling interval, automatic or manual time window, baseline
  offset (default 0), optional Gaussian noise (off by default) with a seed.
* Integration thresholds (advanced): every detection criterion is editable and is recorded in
  the reports.
* **◀ Scenario / Scenario ▶** steps through the 27 predefined scenarios; **Reset parameters**
  restores the defaults.

**Tab 1, Interactive Explorer**: a large Plotly chromatogram showing the peak 1 and peak 2
theoretical profiles, the combined signal, the integration baseline, the detected maxima, the
valley or shoulder point, the dashed dropline, and the integrated areas. Hatching shows the
**P1 signal assigned to P2** (lost by P1) and the **P2 signal assigned to P1** (gained by
P1).
Layers can be toggled with the pills or the legend. Zoom presets are: peak cluster, dropline
region, minor-peak detail (y × 10) and full window. "Keep my zoom" keeps your zoom/pan when
parameters change.

* **Split method shown**: *Automatic dropline* (the integrator's decision), *Manual dropline*,
  *Tangent skim* or *Exponential skim*. The metrics, the fills on the chart and the exports
  follow the selected method.
* **Click to place the dropline**: click anywhere on the chromatogram (or on a point of the
  bias-vs-position curve) and a manual dropline is put at that retention time; the view switches
  to *Manual dropline* if needed. Box-zoom by dragging still works. The click position is the
  nearest sampled time; the slider refines it. Clicking twice on exactly the same sample
  deselects it, so a second click is needed to place it there again.
* **Manual dropline**: a slider moves the boundary between the integration limits (same
  baseline and limits as the automatic integration). Buttons reset it to the automatic
  position or snap it to the theoretical zero-bias point. The automatic dropline stays visible
  as a faint reference, and a curve shows the peak 1 bias for every possible dropline position.
  By default the manual line restarts at the automatic dropline when the chromatogram changes;
  "Keep this position" holds it at a fixed retention time instead.
* **Previous chromatogram**: after every parameter change the previous signal and dropline are
  drawn in faint grey, and a line under the chart summarises what changed (dropline position,
  P1 integrated %, bias, Rs, integration type). Toggle it with the *Previous chromatogram*
  layer.
* **System suitability indicators**: resolution, peak-to-valley ratio p/v, S/N of both peaks
  (Ph. Eur. 2.2.46 definitions) and the % levels at S/N = 3 and 10. S/N is infinite until noise
  is switched on.

Below the chart:

* the gain/loss table (perpendicular splits);
* the transfer matrix;
* theoretical vs integrated % bars;
* a waterfall from the theoretical % to the integrated % (lost, gained, outside limits,
  baseline/noise, normalisation);
* **integration method comparison**: the cluster split by dropline, tangent skim and
  exponential skim side by side, with a table of P1 %, P2 % and bias for each method, the
  manual dropline (if used) and the zero-bias reference;
* derivative diagnostics (smoothed signal, d1, d2);
* profile measurements;
* exports: PNG, chromatogram CSV, parameters/results CSV, traceability TXT.

**Tab 2, Scenario Comparison**: previous/next/selector over the 27 scenarios (P1 area 2, 5,
10 % × As₂ 0.8, 1.0, 1.2 × Rs 0.8, 1.0, 1.5), the current scenario card, and a table of all 27
scenarios.

* **My scenarios**: your own cases instead of (or as well as) the predefined ones. **➕ Add to my
  scenarios** (sidebar, Interactive Explorer, or this tab, with an optional name; otherwise a
  name is generated from P1 %, As₂, Rs and widths) stores the complete parameter set, the
  integration thresholds and the split method shown in the explorer: automatic dropline,
  manual dropline (with its position), tangent or exponential skim. Step through them with
  Previous/Next or the selector (each loads into the panel and the explorer), rename, reorder,
  load or delete them, and **save the list as a JSON file** to keep it between sessions or
  share it; **Load scenarios from a file** adds to or replaces the list (the file is checked
  and invalid scenarios are refused with a message).
* **Side-by-side comparison** of any mix of predefined scenarios and my scenarios (each shown
  with its own split method), shared axes by default, a results table, a **"What differs"**
  table listing only the inputs that differ between the selected chromatograms (including
  split method, tailing convention and thresholds), and PNG/CSV export.

**Tab 3, Peak Width & Resolution**: scale the peak 1 and/or peak 2 widths. **Mode A** keeps the
retention times, so the actual Rs changes. **Mode B** keeps the target Rs, so t₂ moves.
A **both peaks** scale multiplies the two widths together (on top of the individual scales).
Reference and modified chromatograms are shown side by side. Sweeps compare both modes for
actual Rs, theoretical overlap and peak 1 bias. Includes an overlay at several widths.

**Tab 4, Animation**: one variable changes while everything else comes from the parameter
panel: both widths (scale factor), FWHM₁, FWHM₂, As₂, target Rs, t₂ or the P1 area. Choose the
range and the number of frames (5–80). For widths and As₂ you choose whether the retention
times stay fixed (Rs changes) or the resolution stays fixed (t₂ moves); for As₂ also the
tailing convention (constant leading half-width by default here, so that tailing visibly
degrades Rs). Three presets set up the classic cases: peak broadening at fixed tR, peak 2
tailing with the front fixed, and separation from Rs 0.6 to 2.0.

* The interactive chart has ▶ Play / Pause and a frame slider. All frames share the same time
  window, sampling and axes. Each frame shows the areas assigned to each peak, the dropline
  (or skim), the individual profiles and a fading trail of the previous 8 frames; the lower
  panel builds up Rs and the P1 bias against the animated variable. The split method can be
  the dropline or a tangent / exponential skim.
* **Create GIF** renders an animated GIF (900 × 560, 1200 × 746 or 700 × 436 px; loops; the
  last frame is held 1.2 s; optional back-and-forth). **Create MP4** is offered when the
  `ffmpeg` program is installed. The frame table (Rs, integration type, dropline, P1 %, bias)
  downloads as CSV.
* The interactive chart thins each curve to about 400 points to keep the page light; the GIF
  and MP4 use every sample.

**Tab 5, Method Development**: how much resolution is enough? Noise-free scans with the
panel's widths, t₁, sampling interval and thresholds, integrated by the same engine.

* Tolerance on peak 1: absolute (percentage points) or relative (% of the P1 amount).
* **Minimum-resolution calculator**: for a P1 area and As₂, the lowest Rs (scanned 0.30–3.00
  in steps of 0.01) from which every higher Rs is integrable and within the tolerance, for each
  split method; |bias| vs Rs plot with the non-integrable range shaded. *Open in explorer at
  this Rs* loads the condition into the panel.
* **Requirement table** (on demand): minimum Rs for P1 0.05–50 % × As₂ 0.7–1.4, CSV export.
* **Design-space map**: |P1 bias| over Rs × P1 area (log scale, 0.05–50 %) for one method and
  As₂, with the tolerance contour, the minimum-Rs line and the non-integrable region; CSV export.

**Tab 6, Monte Carlo Simulation**: configure the run (default 1,000,000 chromatograms, seed
20261211) and execute it with a progress bar. You can then load saved runs and download the
summary, by-resolution and by-symmetry tables, the traceability report, the configuration, the
successful and rejected per-simulation CSVs, or a ZIP of everything.

**Tab 7, Statistical Analysis**: filter by resolution range, peak 1 area range, peak 2
symmetry and integration type. Plots cover:

* bias vs Rs;
* bias vs peak 1 area;
* bias vs As₂;
* valley vs shoulder bias;
* integration outcome vs Rs;
* bias by integration type;
* a heatmap of mean bias (or mean |bias|) over Rs × peak 1 area;
* distributions of bias and |bias|.

Sample sizes are shown everywhere. Success rates (all simulations) are kept separate from bias
statistics (integrated simulations only). **Open in Interactive Explorer** regenerates any
single simulation on demand from the documented seed, so the 1,000,000 runs are never repeated.

**Tab 8, Model & Methods**: equations and assumptions.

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
  As = 1.0 is symmetric, As < 1 is fronting, As > 1 is tailing. Range 0.7–1.4 means σR/σL from
  0.4 to 1.8.
* **Tailing convention** (peak 2): with *constant FWHM* (default, and always in the Monte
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
bias_k = integrated %_k − theoretical %_k   (percentage points; < 0 = underestimated)
```

* Integrated % values are normalised to the integrated total, so `bias₂ = −bias₁`.
* Sign: a peak that is missing area has a **negative** bias. A peak 1 of 10 % reported as 9 %
  has a bias of −1 pp (and peak 2 +1 pp). Positive means overestimated. (Up to v1.2 the
  opposite sign was used; Monte Carlo runs saved by those versions are converted when loaded.)
* The bias is split into the **net transfer** part, `100·(gained₁ − lost₁)/(T1+T2)`, and an
  "other" part (truncation, baseline estimation, noise, normalisation).
* **Absolute** areas (mAU·min) and **normalised %** areas are always labelled separately.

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
* As₂ 0.7–1.4;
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
  method, clipping of a manual time, rejection of malformed files, and the differences table.

The current status is **303/303 checks passed** (`validation_report.txt`).

## 9. Assumptions and limitations

* Bi-Gaussian peaks are a convenient analytical model; real tailing often follows an
  exponentially modified Gaussian. A new shape can be added in `chromatogram_engine.py`: add a
  profile function and use it in `PeakSpec.profile` / `generate_batch`.
* Flat baseline, linear detector, white Gaussian noise, no drift. The integrator is a
  documented, simplified rule set, not a replica of any commercial chromatography data system.
* With noise, the integration-limit threshold (k·σ) truncates the peak tails. The waterfall
  shows this as "outside limits".
* The two-component assumption is built into the integrator (at most one dropline).
