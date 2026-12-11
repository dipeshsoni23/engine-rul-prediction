# Turbofan Engine Remaining Useful Life (RUL) Prediction

Predictive maintenance project that estimates how many operating cycles a turbofan engine has left before failure, using multivariate sensor time-series data from NASA's C-MAPSS run-to-failure simulation.

## Problem

Engines degrade gradually, and that degradation shows up in sensor readings (temperatures, pressures, speeds) long before failure. Engine lifetimes in this dataset range from 128 to 362 cycles, so a fixed maintenance schedule either wastes useful life or risks unplanned failure. Predicting Remaining Useful Life (RUL) lets maintenance be scheduled at the right time.

## Dataset

- **Source:** [NASA Turbofan Jet Engine Data Set (Kaggle)](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps), subset **FD001**
- **Training set:** 100 engines run to failure, 20,631 rows
- **Test set:** 100 engines with sequences ending before failure, plus true RUL values
- **Columns:** engine ID, cycle, 3 operational settings, 21 sensor readings

## Approach

1. **Exploratory Data Analysis**
   - No missing values; average engine life of 206.3 cycles
   - Identified 7 constant columns (zero variance) plus near-constant sensor `s_6` and noise-level settings, all dropped
   - Kept 14 informative sensors that show clear degradation trends near end of life

2. **Target engineering**
   - RUL = total engine life − current cycle
   - Capped RUL at 125 cycles (piece-wise linear target), since degradation is not visible during the early healthy phase

3. **Time-series feature engineering**
   - Rolling mean and rolling standard deviation over a 10-cycle window per engine for all 14 sensors (28 new features) to smooth sensor noise and capture trends

4. **Performance optimization**
   - Implemented the rolling features twice: a brute-force Python loop and a vectorized `pandas groupby().rolling()` version
   - Verified identical outputs with `np.allclose`

   | Implementation | Time |
   |---|---|
   | Python loops | 8.74 s |
   | Pandas vectorized | 0.16 s |
   | **Speedup** | **~54×** |

5. **Modeling and evaluation**
   - Trained Linear Regression (baseline), Random Forest and XGBoost
   - Evaluated on the last available cycle of each of the 100 test engines

## Results

| Model | RMSE (cycles) | MAE (cycles) | R² |
|---|---|---|---|
| **XGBoost** | **18.96** | **13.25** | **0.776** |
| Random Forest | 19.65 | 13.39 | 0.760 |
| Linear Regression | 21.00 | 16.71 | 0.725 |

XGBoost performed best, predicting remaining life within about 13 cycles on average.

![Actual vs Predicted RUL](images/actual_vs_predicted.png)

## Tech Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, Joblib

## Project Structure

```
engine-rul-prediction/
├── engine_rul_prediction.ipynb   # Full analysis and modeling notebook
├── rul_model.pkl                 # Trained XGBoost model
├── model_features.pkl            # Feature list used by the model
├── images/                       # Plots used in this README
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/dipeshsoni23/engine-rul-prediction.git
cd engine-rul-prediction
pip install -r requirements.txt
jupyter notebook engine_rul_prediction.ipynb
```

Download the dataset from the Kaggle link above and update the `path` variable in the notebook.

## Future Work

- LSTM / 1D-CNN models on sequence windows
- Engine-wise cross-validation for hyperparameter tuning
- Interactive Streamlit app for uploading sensor data and getting RUL predictions
