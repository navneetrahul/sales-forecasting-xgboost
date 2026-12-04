# Sales Forecasting with XGBoost

Forecasting monthly furniture revenue with an XGBoost regressor, tested against simple baselines and with a true 12-month recursive backtest. Data: Superstore sales, Furniture category, Jan 2014 - Dec 2017 (2,121 orders, aggregated to 48 months).

## Results

Train 2015-2016 (24 months; 2014 is used only to build the 12-month lag), test 2017 (12 months).
WAPE = total absolute error / total actual sales.

| Forecast for 2017 | WAPE |
|---|---|
| Naive (last month's sales) | 46.3% |
| **Seasonal naive (same month last year)** | **20.9%** |
| XGBoost, one month ahead (real lags) | 22.6% |
| SARIMA (0,0,0)(0,1,1,12), 12 months ahead | 20.9% |
| Holt-Winters (additive trend + seasonality), 12 months ahead | 21.0% |
| XGBoost, true 12-month recursive forecast | 21.9% |
| Best of 12 XGBoost variants (depth 1-3, with/without `year`, level vs growth target) | 21.1% |
| SARIMA (0,1,1)(0,1,1,12) "airline", 12 months ahead | 54.1% |

**Takeaway:** with only 24 training months, XGBoost roughly matches "same month last year", Holt-Winters and SARIMA, but does not beat them. Changing only the random seed moves its WAPE between 20.1% and 22.6%, so the differences between variants are noise. The standard airline SARIMA fails on this short series, which shows how fragile order choice is with 36 months. In practice I would ship the seasonal-naive forecast, or Holt-Winters if prediction intervals are needed. XGBoost needs more history, finer-grained data, many series in one model, or extra drivers (discounts, promotions) to add value.

![2017 backtest](images/backtest_2017.png)

![2018 forecast](images/forecast_2018.png)

## What's inside

| File | Description |
|------|-------------|
| `sales_forecasting.ipynb` | Main notebook: EDA, feature engineering, training, baselines, 12-month backtest, 2018 forecast |
| `sales_data.csv` | Order-level sales data (order date, region, category, sales, quantity, discount, profit) |
| `xgb_sales_forecasting.pkl` | Final XGBoost model, retrained on 2015-2017, saved with `joblib` |
| `images/` | Charts used in this README |

## Approach

1. **EDA**: summary stats on sales, quantity, discount and profit; convert `Order Date` to datetime.
2. **Monthly aggregation**: `resample('ME')` to a gap-free monthly revenue series.
3. **Feature engineering**: year, month, quarter, lags (1, 2, 3, 12 months), and the 3-month rolling mean and std of past sales.
4. **Time-based split**: train on 2015-2016, test on 2017. No random split, so no future data leaks into training.
5. **Model**: `XGBRegressor` (100 trees, depth 3, learning rate 0.05), evaluated with MAE, RMSE, R² and WAPE.
6. **Baselines and variants**: naive and seasonal naive; XGBoost with and without `year`, depth 1-3, level vs growth (`Sales / lag_12`) target; a 10-seed stability check.
7. **True 12-month backtest**: train up to Dec 2016, forecast all of 2017 recursively (each prediction becomes the next month's lag), then compare with actual 2017.
8. **Classical models**: Holt-Winters and SARIMA fitted on 2014-2016 and scored on the same 12-month test.
9. **Forecast**: retrain on all of 2015-2017 and forecast Jan-Dec 2018 recursively.

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook sales_forecasting.ipynb
```

Load the saved model:

```python
import joblib
model = joblib.load("xgb_sales_forecasting.pkl")
```
