# CENG313 Course Project: GeoLifeCLEF 2025 (Group 40)

Predict which plant species are present at a given location.
Competition: https://www.kaggle.com/competitions/geolifeclef-2025

## Members

| Name             | Student ID  |
| ---------------- | ----------- |
| Burak Suat Erman | 24118080011 |
| Gürhan Aras      | 23118080036 |

## Data

The data is not committed. Join the competition on Kaggle, accept the rules, then:

    kaggle competitions download -c geolifeclef-2025
    # unzip into data/

Expected files: `data/GLC25_PA_metadata_train.csv`, `data/GLC25_PA_metadata_test.csv`,
`data/EnvironmentalValues/` and `data/SatelitePatches/` (the folder name the notebook expects).

## How to run

    pip install -r requirements.txt
    jupyter notebook

Run `assignment1_eda_baseline.ipynb` (EDA and baseline) or `assignment2_solution.ipynb`
(improved solution) with "Restart & Run All". The submission is written to
`submissions/submission.csv`.

## Scores (samples-averaged F1)

| Model                 | Validation (spatial hold-out) | Kaggle public | Kaggle private |
| --------------------- | ----------------------------- | ------------- | -------------- |
| Assignment 2 ensemble | 0.328                         | 0.18238       | 0.16207        |

Please do see submissions/ folder for the .csv file and screenshots.
