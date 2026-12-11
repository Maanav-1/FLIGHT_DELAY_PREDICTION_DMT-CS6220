# Predicting Flight Delays from Schedules and Weather

**CS 6220 Data Mining Techniques, course project.** Report: [`report/CS6220_Final_Report.pdf`](report/CS6220_Final_Report.pdf)

The project has two tasks:

1. **Prediction.** Will a U.S. flight arrive 15 or more minutes late? The model predicts **two hours before
   departure**, using only what is known at that moment.
2. **Outlier detection.** Which airport-days had far more delays and cancellations than normal for that airport?

**Split by time:** train on 2022–2024, tune on 2025, test once on January–August 2026.

## Results

| Model (test: Jan–Aug 2026, 4.6M flights) | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Always "on time" | 0.500 | 0.236 | 0.000 |
| Route's recent late rate | 0.599 | 0.311 | 0.396 |
| Logistic regression | 0.788 | 0.591 | 0.556 |
| Random forest | 0.812 | 0.653 | 0.584 |
| **LightGBM** | **0.830** | **0.690** | **0.609** |

- **No overfitting.** LightGBM scores 0.851 on training rows, 0.832 on held-out training days, 0.829 on 2025 and 0.830 on 2026.
- **Strongest signal.** Whether the incoming aircraft is already running late.
- **Outliers.** 1,653 of 165,266 airport-days were flagged (top 1%). Before seeing any results, I listed 12 real disruptions; 10 of them were detected beyond chance.

## Data

| Dataset | Source | Period |
|---|---|---|
| Flights (34.1M) | [Bureau of Transportation Statistics, On-Time Performance](https://www.transtats.bts.gov/) | Oct 2021 – Aug 2026 |
| Hourly weather, 50 airports | [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml) | Jan 2022 – Aug 2026 |

Both datasets are public. The data is not stored here because it is several GB; the scripts in `src/` download it.

## Repository

```
report/      final report (PDF)
notebooks/   the data and every result, with outputs saved
src/         all code: data download, features, models, evaluation, outliers
slurm/       job scripts for the Northeastern Explorer cluster
results/     outputs: metrics (JSON), tables (CSV), figures (PNG)
```

**Reading order:**
1. [`report/CS6220_Final_Report.pdf`](report/CS6220_Final_Report.pdf): the full write-up
2. [`notebooks/01_data_overview.ipynb`](notebooks/01_data_overview.ipynb): the raw data, explored before modelling
3. [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb): every result table and figure

| Step | File |
|---|---|
| Download and prepare data | `src/download_bts.py`, `src/build_flights.py`, `src/download_weather.py` |
| Build 89 features (with leakage checks) | `src/build_features.py` |
| Train and tune models (tuned on 2025) | `src/train_models.py` |
| Over/underfitting, feature-group ablation | `src/overfitting.py`, `src/ablation.py` |
| Final test scores and error analysis | `src/evaluate.py` |
| Outlier detection | `src/outliers.py`, `src/known_events.csv` |

## Reproduce

```bash
# 1. Data (into data/, not committed)
python src/download_bts.py --start 2021-10 --end 2026-08
python src/build_flights.py
python src/download_weather.py

# 2. Pipeline: runs as Slurm jobs on the Explorer cluster
sbatch slurm/setup_env.sbatch      # Python environment from requirements.txt
bash   slurm/run_all.sh            # features -> 4 models -> overfitting, ablation, evaluation
sbatch slurm/outliers.sbatch       # outlier detection
```
