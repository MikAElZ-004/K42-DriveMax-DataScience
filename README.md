# DRIVEMAX | Historical Video Game Sales Classification

**Research title:** Classifying Historical Video Games by Sales Performance Using Game Attributes and Review Scores: A Comparison of Logistic Regression and Random Forest

Team DRIVEMAX • Introduction to Data Science • College of Information Technology, University of Negros Occidental-Recoletos

## Project overview

This study compares Logistic Regression and Random Forest for retrospective classification of historical video game-platform sales records. It covers missing-data inspection, cleaning, descriptive statistics and figures, Spearman correlation, Kruskal-Wallis and Holm-adjusted pairwise tests, title-separated model development, grouped cross-validation, reserved-test evaluation and permutation feature importance. It is not a future sales forecasting system or evidence of causation.

## Repository structure

```text
README.md
requirements.txt
.python-version
.gitignore
analysis/
  DRIVEMAX_Analysis.ipynb
  reproduce.py
  supplemental_audit.py
  compliance_checks.py
data/
  README.md
  synthetic_schema_example.csv
  Video_Games_Sales_as_at_22_Dec_2016.csv (local copy; publish only if permitted)
results/
  README.md
  [saved aggregate tables and plots]
```

## Data and permissions

Source: [Rush Kirubi, Video Game Sales with Ratings (Kaggle)](https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings). This downloadable package includes the original, unmodified CSV in `data/` for local reproduction. Public redistribution permission remains unverified. Before publishing to GitHub, check the source license and any applicable third-party rights; omit the raw CSV from the public repository unless redistribution is permitted. The `.gitignore` retains a safeguard against accidental Git commits of the raw data. If redistribution is confirmed, you may explicitly add the CSV or upload it through GitHub. See [data instructions](data/README.md) for the filename, checksum and source access. Cleaned row-level data, individual predictions and serialized models are not included. The fictional schema example is not an input to the research.

## Setup and execution (recommended for manuscript reproduction)

Use Python **3.13.5**. Open a terminal at the repository root. Create a virtual environment if desired. Install the recorded analytical dependencies:

```bash
python -m pip install -r requirements.txt
```

The bundled original CSV is located in `data/`. If it is absent from the public repository, obtain it from the source under the applicable terms and save it there. From the repository root run:

```bash
cd analysis
python reproduce.py ../data/Video_Games_Sales_as_at_22_Dec_2016.csv
python supplemental_audit.py drivemax_complete_outputs drivemax_complete_outputs
python compliance_checks.py ../data/Video_Games_Sales_as_at_22_Dec_2016.csv drivemax_complete_outputs
```

The first command runs all 14 notebook sections and saves the additional local model artifacts and sensitivity outputs. The second reproduces supplementary title-group bootstrap and fold checks. The third checks earlier Appendix A summaries against the current data (legacy differences are reported rather than silently corrected). Outputs are written to `analysis/drivemax_complete_outputs/`; do not upload this directory.

## Google Colab / Jupyter alternative

Open `analysis/DRIVEMAX_Analysis.ipynb` in Colab or Jupyter. Upload the bundled original CSV from `data/` when requested in Colab, or copy it beside the notebook before running locally in Jupyter. For Jupyter install the `notebook` package if a notebook interface is not already available. Run the cells in order. Cell 1 reports environment versions; Cell 14 checks manuscript agreement. Colab may use different package versions. Use the pinned local environment for exact comparison, and do not claim an inconsistent Colab run matches the paper. The notebook has its outputs cleared to avoid redistribution of raw records.

## Expected results (previously reproduced manuscript experiment)

- Raw records: 16,719; cleaned descriptive records: 6,893; modeling records: 6,891.
- Training/test records: 5,499 / 1,392; normalized title overlap: 0.
- Training-only 75th percentile cutoff: 0.76 million units.
- Grouped CV F1: Logistic Regression 0.606532; Random Forest 0.631789.

| Model | Test accuracy | Positive-class F1 |
|---|---:|---:|
| Majority-class baseline | 0.7680 | 0.0000 |
| Logistic Regression | 0.7428 | 0.5788 |
| Random Forest | 0.8003 | 0.6029 |

Random Forest has the higher observed F1, but the title-group bootstrap interval for the F1 difference includes zero, so superiority is not conclusive. Review the [aggregate outputs](results/) and [saved audit](results/manuscript_consistency_audit.csv). The current Colab recording used different library versions and showed differences; the saved results here are from the manuscript-aligned run.

## Limitations and responsible use

The retained records are a subset of the historical dataset. Missing-review exclusions, repeated titles, historical coverage and the distinction between units sold and profit limit interpretation. The training-derived target cutoff is fixed across internal validation folds; results should not be interpreted as fully nested target selection or prospective forecasting. Do not publish private data, credentials, row-level exports or model files unless publication permission is established.
