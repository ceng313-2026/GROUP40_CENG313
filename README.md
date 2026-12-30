# CENG313 Course Project: GeoLifeCLEF 2025 (Group 40)

Predict which plant species are present at a given location.
Competition: https://www.kaggle.com/competitions/geolifeclef-2025

## Members
| Name | Student ID |
|---|---|
| Burak Suat Erman | TODO |
| TODO | TODO |
| TODO | TODO |

## Data
The data is not committed. Join the competition on Kaggle, accept the rules, then:

    kaggle competitions download -c geolifeclef-2025
    # unzip into data/

Expected files: `data/GLC25_PA_metadata_train.csv`, `data/GLC25_PA_metadata_test.csv`
and `data/EnvironmentalValues/`.

## How to run

    pip install -r requirements.txt
    jupyter notebook

Run `assignment1_eda_baseline.ipynb` (EDA and baseline) or `assignment2_solution.ipynb`
(improved solution) with "Restart & Run All". The submission is written to
`submissions/submission.csv`.

## Scores (samples-averaged F1)
| Model | Validation (spatial hold-out) | Kaggle public | Kaggle private |
|---|---|---|---|
| Assignment 2 ensemble | 0.316 | TODO | TODO |
