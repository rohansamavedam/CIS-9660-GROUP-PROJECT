# NYC Motor Vehicle Collision Fatality Analysis

Python data mining project analyzing whether Ford vehicles are associated with higher odds of fatal crash outcomes in NYC motor vehicle collision records.

![Model Results](assets/model_results.png)

## Overview

This project was completed for **CIS 9660 - Data Mining for Business Analytics**. The analysis uses the NYC Motor Vehicle Collisions dataset to study crash fatality outcomes, with a specific focus on whether Ford vehicles show higher fatal-crash odds compared with non-Ford vehicles.

The workflow includes data cleaning, feature engineering, exploratory summaries, logistic regression modeling, and interpretation of model coefficients and odds ratios.

## Research Question

**Are Ford vehicles associated with higher odds of a fatal crash compared to non-Ford vehicles?**

## Dataset

The original dataset comes from NYC motor vehicle collision records and includes crash time, vehicle type, vehicle make, contributing factors, injury counts, and fatality counts. The cleaned modeling dataset contains engineered variables such as:

- `WHETHER_PERSON_KILLED` - binary fatality indicator
- `WHETHER_FORD` - Ford vehicle indicator
- `CAR_AGE` - vehicle age
- `VEHICLE_OCCUPANTS` - number of occupants
- `WHETHER_MALE` - driver gender indicator
- `WHETER_CAR/SUV` - passenger car/SUV indicator

## Methods

- Cleaned and filtered raw NYC crash records
- Removed irrelevant columns, unrealistic values, and extreme outliers
- Engineered binary modeling variables for fatality, vehicle make, gender, and vehicle class
- Built logistic regression models using `scikit-learn` and `statsmodels`
- Evaluated results with accuracy, ROC-AUC, coefficients, p-values, and odds ratios

## Key Findings

- Fatal crashes are extremely rare in the dataset, making accuracy misleading by itself.
- The final model achieved very high accuracy because most records are non-fatal.
- ROC-AUC provided a more useful view of model performance in the rare-event setting.
- The Ford indicator was not statistically significant in the final model.
- Vehicle type was the strongest signal: cars/SUVs were associated with lower fatality odds than larger or specialized vehicles.

## Repository Structure

```text
.
├── assets/
│   └── model_results.png
├── data/
│   ├── raw/
│   │   └── motor_vehicle_collisions_crashes.csv
│   └── processed/
│       └── clean_data.csv
├── docs/
│   ├── final_presentation.pptx
│   ├── final_report.pdf
│   ├── writeup_1.pdf
│   └── writeup_2.pdf
├── src/
│   ├── fatality_model.py
│   └── raw_crash_exploration.py
├── .gitattributes
├── .gitignore
├── README.md
└── requirements.txt
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the final model:

```bash
python src/fatality_model.py
```

Run raw-data exploration:

```bash
python src/raw_crash_exploration.py
```

## Tech Stack

- Python
- Pandas
- NumPy
- scikit-learn
- statsmodels

## Conclusion

The analysis does not find evidence that Ford vehicles are associated with higher fatal crash odds in this dataset. The clearest relationship comes from vehicle category, where passenger cars and SUVs show lower fatality odds compared with larger or specialized vehicles.
