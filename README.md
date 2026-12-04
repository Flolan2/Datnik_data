# Data and code: Video-Derived Movement Kinematics Track Putaminal Dopamine Transporter Loss in a Task-Dependent Manner

Lange F, Ebel G, Peach R, Abbas G, Niemi KJ, Guarin DL, Roenn A, Buck A, Wong JK, Volkmann J, Joutsa J, Serfling S, Reich MM.

This repository holds the de-identified data and the analysis code of the manuscript.

> **Privacy note.** The repository contains no raw, identifiable patient data. Raw video recordings and
> [123I]FP-CIT SPECT images are identifiable health data and are not shared here. In all tables the patient
> identifiers are arbitrary codes, and dates (visit, scan, birth) have been removed. Raw data are available
> from the corresponding author (Martin M. Reich, reich_m1@ukw.de) on reasonable request, subject to a
> data-use agreement and the applicable ethical and legal requirements (Ethics Committee of the University
> of Würzburg, approval number 100/24).

## Contents

```
README.md
requirements.txt
data/
  final_merged_data.csv                       Dataset 1 (DaTscan cohort), one row per hand and medication condition
  IV_PCA_Composite_Scores_DaTscanCohort.csv   Dataset 1, composite scores per hand
  intervention_cohorts/                       Datasets 2 (levodopa) and 3 (DBS), one row per patient
  aggregated/                                 feature-level and cohort-level result tables (no individual data)
code/
  reanalysis/                                 scripts behind the numbers of the main text and Figures 1 and 2, with their output tables
  I_ ... VI_, datnik_*.py, prediction/        original analysis pipeline (Supporting Information analyses)
```

## Data

### Dataset 1: `data/final_merged_data.csv`
DaTscan cohort, 35 patients, 112 rows (70 OFF medication, 42 ON medication), semicolon-delimited.

- `Patient ID`: arbitrary code (P01 to P35); use it to cluster by patient.
- `Medication Condition` (off / on), `Hand_Performed`, `Days Since First Visit` (relative offset).
- `Age` (years), `Sex`, `Disease_Duration` (years between symptom onset and DaT-SPECT).
- `Diagnose`: PD = Parkinson's disease (including two patients with juvenile onset), PD+ = atypical parkinsonism,
  ET = essential tremor, DEM = dementia, X = unclear or inconclusive parkinsonism,
  FER = neurodegeneration with brain iron accumulation, DYS = dystonia, PSY = functional movement disorder.
- `ft_*`, `hm_*`: 23 kinematic features per task (finger tapping, hand movements).
- `Contralateral_`, `Ipsilateral_`, `Mean_` x `Caudate`, `Putamen`, `Striatum` x `Raw`, `Z`: DaT-SPECT binding
  (DATQUANT, raw values and age-corrected Z-scores).

### Dataset 1: `data/IV_PCA_Composite_Scores_DaTscanCohort.csv`
One row per hand (70 rows): `Trait_Score` (variability composite) and `State_Score` (speed composite), the two
regressors of the voxelwise analysis.

### Datasets 2 and 3: `data/intervention_cohorts/`
Hand-movement task, 23 kinematic features, one row per patient.

- Dataset 2, levodopa cohort, 122 patients (codes L001 to L122):
  `medication_baseline_hand_opening.csv` (value OFF medication) and
  `medication_raw_effect_hand_opening.csv` (change from OFF to ON medication, ON minus OFF).
- Dataset 3, DBS cohort, 15 patients (codes D01 to D15), average of both hands:
  `all_patients_baseline_values_Bilateral_Average.csv` (value with stimulation OFF) and
  `all_patients_raw_dbs_effect_Bilateral_Average.csv` (change from stimulation OFF to ON, ON minus OFF).

### `data/aggregated/`
Result tables of the pipeline at feature or cohort level, for example the cluster-robust feature-level
associations (`clusterrobust_vs_pooled_bivariate.csv`) shown in Figure 1A.

## Code

### `code/reanalysis/`: main text and Figures 1 and 2
All models: z-standardized ordinary least squares, adjusted for age, standard errors clustered by patient.

| Script | Produces |
|---|---|
| `manuscript_numbers.py` | every number quoted in the main text (`manuscript_numbers.csv`) |
| `sex_sensitivity.py` | the composite models with sex as additional covariate (`sex_sensitivity.csv`) |
| `task_state_within.py` | task split, levodopa and DBS responses by feature, OFF to ON change within Dataset 1 (`task_split_*.csv`, `state_axis_*.csv`, `within_patient_*.csv`, `task_state_within_output.txt`) |
| `robustness_checks.py` | the same key results with other analytic choices (`robustness_checks_output.txt`) |
| `make_figures.py` | Figures 1 and 2 and their source data (`figures_source_data.csv`); stops if a plotted value differs from `manuscript_numbers.csv` |
| `recompute_clusterrobust.py` | cluster-robust feature-level associations |
| `verify_fig3.py`, `verify_fig3_naive.py` | patient-level check of the composites, and the composites built without dopamine information |

Run from the repository root:

```
pip install -r requirements.txt
python code/reanalysis/manuscript_numbers.py . code/reanalysis/manuscript_numbers.csv
python code/reanalysis/sex_sensitivity.py . code/reanalysis/sex_sensitivity.csv
python code/reanalysis/task_state_within.py . code/reanalysis
python code/reanalysis/robustness_checks.py .
python code/reanalysis/make_figures.py . figures
python code/reanalysis/recompute_clusterrobust.py
python code/reanalysis/verify_fig3.py
python code/reanalysis/verify_fig3_naive.py
```

All scripts of the table were run against the tables in `data/` on 4 December 2026 with Python 3.10.12,
numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.15.0, scikit-learn 1.7.2 and matplotlib 3.10.9. The output
tables stored next to the first five scripts are the result of that run.

### Original pipeline
The numbered scripts (`I_` to `VI_`), the `datnik_*.py` modules and `prediction/` are the original pipeline behind
the analyses of the Supporting Information (feature-level associations, comparison with clinical ratings,
supervised composites, trait-state analysis). Their upstream steps start from the raw video-derived files and
from dates and are not runnable from the public tables.

## Not included

- Raw videos and SPECT images (identifiable; on request, see above).
- The voxelwise analysis (Figure 3): it needs the SPECT images and cannot be reproduced from this repository.
  The composite scores that entered it are provided.

## Citation

Please cite the associated article (reference to be added on publication).

## License

The code is released under the MIT License (see `LICENSE`).
The data in `data/` and the result tables in `code/reanalysis/` (`.csv` and `.txt` files) are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0; see `data/LICENSE` and https://creativecommons.org/licenses/by/4.0/).
