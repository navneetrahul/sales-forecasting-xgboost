# Sales Forecasting with XGBoost

Forecasting monthly store revenue with an XGBoost regressor, built on a superstore sales dataset (2014–2017).

## What's inside

| File | Description |
|------|-------------|
| `sales_forcasting.ipynb` | Main notebook: EDA, feature engineering, training, evaluation and a 12-month forecast |
| `sales_data.csv` | Order-level sales data (order date, region, category, sales, quantity, discount, profit) |
| `xgb_sales_forecasting.pkl` | Trained XGBoost model saved with `joblib` |

## Approach

1. **EDA**: summary stats on sales, quantity, discount and profit; convert `Order Date` to datetime.
2. **Monthly aggregation**: resample order-level sales to monthly revenue.
3. **Feature engineering**: year, month, quarter, lag features and a rolling mean of monthly sales.
4. **Time-based split**: train on 2014–2016 (36 months), test on 2017 (12 months).
5. **Model**: `XGBRegressor`, evaluated with MAE, RMSE and R².
6. **Forecast**: recursive forecasting of the next 12 months, where each prediction is fed back in as the lag for the next month.

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook sales_forcasting.ipynb
```

Load the saved model:

```python
import joblib
model = joblib.load("xgb_sales_forecasting.pkl")
```
