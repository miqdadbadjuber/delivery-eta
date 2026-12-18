<div align="center">

![Project Banner](assets/banner.png)

# Last-Mile Delivery ETA Prediction

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=flat-square&logo=lightgbm&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

</div>

Predicting urban courier arrival times on a simulated 5,000-order Jakarta delivery log (mean 30.52 mins, std 14.27 mins). Models pair Haversine great-circle distance, cyclical dispatch hour encoding (sine and cosine), kitchen prep duration, multi-order batching, weather, and road congestion inside a single scikit-learn pipeline.

## Distance, Weather, and Urban Delay Patterns

City-wide average speeds overlook localized bottlenecks. Trips in this log span up to 12.79 km (mean 4.41 km), while heavy rain and traffic gridlock push arrival times beyond the upper quartile even on short routes.

<p align="center">
  <img src="assets/distance-eta-analysis.png" alt="Haversine distance and weather effects on delivery ETA" width="760">
</p>

Great-circle distance is computed from WGS84 pickup and drop-off coordinates (`restaurant_lat`, `restaurant_lon`, `delivery_lat`, `delivery_lon`) using Earth radius R = 6371.0 km, while dispatch hour maps onto continuous `hour_sin` and `hour_cos` terms so midnight wraparound introduces no artificial step for linear models.

## Model Benchmark on the 20% Holdout Set

Ridge Regression, Random Forest, and LightGBM share the same 80/20 split and `ColumnTransformer` preprocessing (standard scaling on 8 numeric features, one-hot encoding on `weather_condition`, `traffic_density`, and `vehicle_type`). Beyond MAE, RMSE, and R2, each model is graded by operational SLA accuracy: the share of predictions falling within +-5 minutes of actual arrival.

| Model | MAE (mins) | RMSE (mins) | R2 | Within +-5 Min SLA |
| :--- | :---: | :---: | :---: | :---: |
| Ridge Regression | 3.652 | 4.786 | 0.8849 | 74.3% |
| Random Forest | 3.498 | 4.733 | 0.8874 | 77.1% |
| LightGBM Regressor | 3.022 | 3.943 | 0.9219 | 81.2% |

<p align="center">
  <img src="assets/model-benchmark-comparison.png" alt="MAE and SLA comparison across Ridge, Random Forest, and LightGBM" width="740">
</p>

LightGBM lowers MAE by 0.63 minutes (17.2%) below Ridge Regression and places 81.2% of holdout deliveries inside the +-5 minute SLA window because boosted trees capture non-linear interactions across vehicle type, batch count, and traffic severity.

## Where Prediction Errors Concentrate

Holdout residuals center cleanly around zero, though variance expands on trips exceeding 50 minutes where parking, building security check-ins, and intersection queues add unmeasured wait time.

<p align="center">
  <img src="assets/residual-diagnostics.png" alt="Actual vs predicted ETA and residual distribution" width="760">
</p>

Breaking down the 1,000 test deliveries by traffic condition highlights where buffer windows widen:

| Traffic Density | Holdout Orders | Mean Actual ETA | LightGBM MAE | Within +-5 Min SLA |
| :--- | :---: | :---: | :---: | :---: |
| Low | 206 | 24.67 mins | 2.68 mins | 84.47% |
| Medium | 315 | 28.47 mins | 2.84 mins | 81.59% |
| High | 333 | 31.56 mins | 3.14 mins | 81.68% |
| Jam | 146 | 40.71 mins | 3.64 mins | 74.66% |

Under Low traffic, 84.47% of estimates land within 5 minutes of actual drop-off. During Jam periods, mean delivery duration rises to 40.71 minutes and SLA accuracy drops to 74.66%.

## Split Drivers and Dataset Schema

<p align="center">
  <img src="assets/feature-importance.png" alt="LightGBM feature split importance" width="640">
</p>

<details>
<summary>Dataset columns (5,000 simulated orders in dataset/delivery_eta_dataset.csv)</summary>

<br>

| Column | Type | Description |
| :--- | :--- | :--- |
| order_id | Integer | Order identifier (10001 to 15000) |
| restaurant_lat, restaurant_lon | Float | Pickup WGS84 coordinates in Jakarta bounding box |
| delivery_lat, delivery_lon | Float | Drop-off WGS84 coordinates |
| haversine_distance_km | Float | Great-circle trip distance in km (0.44 to 12.79) |
| order_hour | Integer | Dispatch hour (0 to 23), encoded as hour_sin and hour_cos |
| is_weekend | Binary | Weekend indicator (1 for Saturday or Sunday) |
| is_peak_hour | Binary | Mealtime rush flag |
| weather_condition | Categorical | Clear, Cloudy, Rain, Heavy Rain |
| traffic_density | Categorical | Low, Medium, High, Jam |
| vehicle_type | Categorical | Motorcycle, Scooter, Car |
| driver_rating | Float | Courier rating (4.17 to 5.00) |
| prep_time_mins | Float | Kitchen preparation duration (4.00 to 28.00 mins) |
| multiple_deliveries | Integer | Concurrent batched orders (0, 1, or 2) |
| delivery_time_mins | Float | Target door-to-door arrival time (10.00 to 95.00 mins) |

</details>

## Setup & Reproduction

```bash
pip install -r requirements.txt
jupyter notebook delivery_eta.ipynb
```

Running [delivery_eta.ipynb](delivery_eta.ipynb) regenerates all charts in `assets/` and saves the fitted regressor pipeline to `models/delivery_eta_pipeline.joblib`.

LICENSE: [MIT](LICENSE)
