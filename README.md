# Longitudinal Gaussian mixtures and Neural ODEs

Research code for fitting a shared Gaussian mixture dictionary by maximum
mean discrepancy (MMD), followed by participant-specific neural ODEs for
the time-varying mixture weights. Includes PEDAP glucose-monitoring data
analyses and synthetic experiments.


## Key Results

- **Large-scale longitudinal data:** 2.3 million glucose sensor observations
  from 102 participants in a randomized clinical trial, comprising 1,169
  weekly observation blocks.
- **Continuous-time distributional modeling:** joint estimation of a shared
  Gaussian mixture dictionary and participant-specific neural ODE trajectories
  from irregularly observed longitudinal data.
- **Numerical optimization:** GPU-enabled gradient-based optimization,
  constrained quadratic programming, closed-form kernel integrals,
  and memory-efficient blockwise kernel computations.
- **Improved trajectory fitting:** approximately 50% reduction in univariate
  trajectory fitting error using Fourier time features.
- **Statistical inference:** functional two-sample testing using maximum mean
  discrepancy.
- **Reproducible research pipeline:** raw data processing, quality control,
  dataset fingerprinting, experiment caching, and automated tests.

  <table>
  <tr>
    <td width="65%" valign="middle">
      <h2>Recognition</h2>
      <ul>
        <li>
          <strong>Best Student Paper Award</strong>,
          2025 IMS International Conference on
          Statistics and Data Science (ICSDS).
        </li>
        <li>
          Preprint: <a href="https://arxiv.org/abs/2603.24427">
          Continuous-time learning of probability distributions:
          A case study in a digital trial of young children
          with type 1 diabetes</a>.
        </li>
      </ul>
    </td>
    <td width="35%" align="center" valign="middle">
      <img src="assets/distribution_evolution.gif" width="100%"
           alt="Synthetic example of time-varying Gaussian mixtures">
      <br>
      <sub>Gaussian components and their time-varying mixture weights.</sub>
    </td>
  </tr>
</table>

## Clinical application

<p align="center">
  <img src="assets/patient_16.gif" width="32%" alt="Participant 16 (Treatment): weekly CGM histograms, fitted glucose densities and mixture-weight trajectories">
  <img src="assets/patient_26.gif" width="32%" alt="Participant 26 (Treatment): weekly CGM histograms, fitted glucose densities and mixture-weight trajectories">
  <img src="assets/patient_39.gif" width="32%" alt="Participant 39 (Control): weekly CGM histograms, fitted glucose densities and mixture-weight trajectories">
</p>

*Clinical examples: participants 16 and 26 (Treatment) and 39 (Control),
from left to right. Each animation shows observed weekly CGM histograms,
fitted glucose densities and their Gaussian component contributions (top),
and mixture-weight trajectories during follow-up (bottom).*



## How the model works

The input is a sequence of samples collected at observation times. Rather
than fitting an unrelated density at each time, the model uses a shared
dictionary of Gaussian components:

$$
f_t(x)=\sum_{k=1}^{K}\alpha_k(t)\mathcal{N}(x\mid m_k,\Sigma_k).
$$

The component means and covariances stay fixed over time; the mixture
weights describe how the distribution changes. In the clinical application,
the dictionary is also shared across participants, while each participant
has their own weight trajectory.

Fitting has two stages:

1. **Fit the distributions at the observed times.** Maximum mean discrepancy
   (MMD), with a Gaussian kernel, compares each empirical sample with its
   Gaussian mixture. The dictionary and local weights are fitted by
   alternating optimization; with the dictionary fixed, the regularized
   weight problem is a quadratic program on the probability simplex.
2. **Learn continuous-time weight trajectories.** A neural ODE evolves a
   latent state, which is mapped to valid mixture weights by a softmax:

$$
\frac{d u(t)}{dt}=v_\phi(u(t),t),
\qquad \alpha(t)=\operatorname{softmax}(u(t)).
$$

The ODE is trained against the locally fitted weights. It provides a smooth
representation between observation times, from which densities, means and
covariances can be evaluated. In the CGM examples, observations are weekly
samples of glucose alone or of glucose together with its rate of change.

## Setup

```bash
pip install -r requirements.txt
```

Reading the clinical Parquet files also requires a pandas-compatible
Parquet engine, such as `pyarrow`.

## Quick synthetic example and benchmark

The example generates its own data and prints fitted and true mixture weights
in about 11 seconds on an Apple M1 CPU. The benchmark measures runtime and peak
memory for the same fit on CPU and available GPUs (CUDA or Apple MPS).
[Benchmark results and methodology](docs/synthetic_benchmark.md).

```bash
python3 examples/quick_synthetic.py
python3 scripts/benchmark_synthetic.py
```

## Data

`PEDAP_benchmark.zip` contains the three original source files used in the
analysis and every processed part, including the aggregated distributions the
model is fitted on. It is distributed separately from the code. See [dataset description](docs/dataset_description.txt)
for their contents and processing rules.

Extract the single benchmark folder into `data/processed/`:

```text
data/processed/
  pedap_benchmark/
    README.txt
    raw/                          # Three original input files
    rct_followup/                 # Randomized-phase follow-up
    pre_randomization_baseline/   # 14 days before randomization
    weekly_distributions/         # The aggregated distributions the model fits
```

All three parts belong to the same benchmark and use the same participant IDs.
The follow-up is used for longitudinal fitting; the baseline anchors changes
relative to the pre-randomization period. Each part retains its processing
manifest and fingerprint.

`rct_followup/` and `pre_randomization_baseline/` hold one row per sensor
reading: the auditable record. `weekly_distributions/` holds what the model
actually consumes, in long form — the same readings already split into the
weekly blocks `X_t`, at the real observation times, plus the single
pre-randomization block. Univariate and bivariate are separate files rather
than one table with an optional column: d=1 keeps every reading in a block,
while d=2 keeps only the interior centres with genuinely adjacent five-minute
neighbours, so d=2 is a strict subset on different points. There is no separate
index table: block structure comes from grouping on `(PtID, nominal_week_index)`
and each block's coverage from `pedap_weekly_qc.csv` on the same key. The
bivariate tables carry `UsesImputedNeighbour` per point, so the "exclude
HIGH/LOW derivatives" sensitivity is a row filter.

To rebuild from the original files included in the ZIP, run:

```bash
python scripts/build_pedap_dataset.py --raw-dir data/processed/pedap_benchmark/raw
python scripts/build_pedap_baseline_dataset.py --raw-dir data/processed/pedap_benchmark/raw
python scripts/build_pedap_distributions.py --force
```

The third script re-derives the distributions from the first two. It does not
restate a single convention: it calls `load.load_patient_weeks` and
`Analysis.baseline_projection.baseline_points`, and checks every block it
writes against those arrays before saving, so the artefact cannot drift from
the code path the fits use.

## Run

```bash
python main.py --analysis-mode cgm_univariate
python main.py --analysis-mode cgm_bivariate
python main.py --analysis-mode synthetic_d1
python main.py --analysis-mode synthetic_d10
```

Clinical analyses use the PEDAP RCT dataset.
Model settings are in `input.py`. Clinical fits use five shared components
and participant-specific weight trajectories. Compatible saved fits may be
reused; fitting can be computationally expensive.

## Code structure

- `Core/`, `Run/`, `Utils/`: estimation, training and numerical evaluation.
- `Visualization/`: plotting and experiment logging.
- `PEDAP/`: the single authoritative implementation of every PEDAP/SAP
  convention (follow-up window, HIGH/LOW imputation, weekly blocks, the
  72-hour rule, the dataset fingerprint), with no dependency on the modelling
  code. `scripts/build_pedap_*.py`: the dataset builders that apply them.
- `load.py`: processed-data loading and weekly observations.
- `docs/`: dataset description and local experiment reference.
- `Analysis/`: clinical summaries, inference and figures;
  `Medical_DataAnalysis.ipynb` provides the analysis notebook.

`Core/test_mmd.py` and `Utils/test_utils.py` contain numerical evaluation
functions used by the experiments and plots; they are part of the code.

## Outputs

Fitted parameters and trajectories are saved under `Results_paper/`.
The analysis notebook writes its figures to `figures_paper/`, organized by
representation and experiment. Figures are vector PDF only, authored at
final printed size for AOAS; see `Analysis/paper_style.py`.
Select your saved experiment in the notebook before running the analyses.

Datasets, fitted results, generated figures and shareable archives
(`exports/`) are excluded from Git. Documentation illustrations in `assets/`
are included so that the README renders on GitHub.

The longitudinal dataset uses Dexcom Clarity, from randomization + 4 days
to the actual Week 13 visit. Usable weeks require 72 hours; missing weeks
remain missing and observation times stay on the clinical timeline.
Clinical fits retain K=5 and the existing ridge; the NODE time basis is
linear time plus two Fourier harmonics (`time_polynomial_degree=1`,
`time_fourier_order=2`), which roughly halves the d=1 trajectory error
relative to the earlier degree-4 polynomial.

Descriptive group curves average only participants whose fitted support
contains each time and save the arm-specific counts. Functional inference
uses a fixed cohort on the widest interval covered by at least 90% of each
arm, chosen solely from supports and treatment labels (85% and 95%
sensitivities). Curves are never extrapolated. The two estimands are absolute
weights and change from a valid pre-randomization baseline, projected onto
the same dictionary with the participant's bandwidth and ridge.

The separate descriptive clinical endpoint compares baseline with pooled
13-week follow-up, requiring 168 hours in both periods and complete cases.

The notebook writes paper figures to `figures_paper/<dimension>/<run>/`.
Run `python -m Analysis.export_figures` to package the active d1/d2 figures.
Historical illustrative NODE sensitivity figures remain in
`figures_paper/sensitivity/`, with their provenance; they are separate from
the primary clinical export. Run checks with `python -m pytest`.

## Local output organization

- `Results_paper/CGM/`: four valid configurations: d=1/d=2, each with polynomial-only or Fourier time inputs. All are retained.
- `Results_paper/Synthetic/`: separate synthetic configurations, also retained.
- `figures_paper/`: per-run summaries, baseline-to-final figures, and the manuscript sensitivity collection.
- `exports/PEDAP_benchmark.zip`: the full dataset package.
- `exports/manuscript/`: the latest main, supplement and figure update, with original drafts and exact diffs.

Raw inputs and processed manifests remain in `data/`. Generated outputs stay local; `.gitignore` excludes them from GitHub. Each saved run retains its full configuration in `fixed_params.json`.

## License

MIT. See [LICENSE](LICENSE).

The PEDAP data are not covered by it: they come from the Jaeb Center for
Health Research and are distributed separately under their own terms.
