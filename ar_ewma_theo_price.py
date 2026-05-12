import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from datetime import date
from sklearn.metrics import mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss
from arch.unitroot import PhillipsPerron
from tqdm import trange

import warnings
warnings.filterwarnings('ignore')

def get_best_ewma_alpha(series, verbose = True): # best alpha optimizing mse
    alphas = np.linspace(0.01, 0.99, 100) # choices of alpha to test
    best_alpha = None
    best_mse = np.inf
    series = series.iloc[:len(series)//2] 
    for alpha in alphas:
        ewma = series.ewm(alpha=alpha, adjust=False).mean()
        pred = ewma.shift(1)
        valid = pred.notna() # na masks
        mse = mean_squared_error(
            series[valid],
            pred[valid]
        )
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha
    
    if verbose:
        print(f"Best alpha: {best_alpha:.2f} with MSE: {best_mse:.4f}")
    return best_alpha

def plot(series, fitted, title):
    resid = series - fitted

    fig, axes = plt.subplots(3, 2, figsize=(14, 8))
        
    axes[0, 0].plot(series, label="True Values")
    axes[0, 0].plot(fitted, label="Fitted Values")
    axes[0, 0].set_title("Actual vs Fitted")
    axes[0, 0].legend()
    axes[0, 1].plot(resid, label="Residuals", color='red')
    axes[0, 1].set_title("Residuals")
    axes[0, 1].legend()
    plot_acf(resid.dropna(), lags=30, ax=axes[1, 0])
    axes[1, 0].set_title("ACF of Residuals")
    plt.legend()
    plot_pacf(resid.dropna(), lags=30, ax=axes[1, 1])
    axes[1, 1].set_title("PACF of Residuals")
    plt.legend()
    plot_acf(resid**2, lags=30, ax=axes[2, 0])
    axes[2, 0].set_title("ACF of Squared Residuals")
    plt.legend()
    plot_pacf(resid**2, lags=30, ax=axes[2, 1])
    axes[2, 1].set_title("PACF of Squared Residuals")
    plt.legend()
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def month_days(m, y):
    if m in ["01", "03", "05", "07", "08", "10", "12"]:
        return 31
    elif m in ["4", "6", "9", "11"]:
        return 30
    elif (int(y)%4==0) and (int(y)%400!=0):
        return 29
    else:
        return 28

    


dam_data = pd.read_csv("data/dam_daily.csv", index_col=0)
dam_data.index = pd.to_datetime(dam_data.index)
dam_data = dam_data.loc[date(2024,1,1):]
dam_data_ = dam_data.copy()
dam_data_["month"] = dam_data.index.strftime("%m")
dam_data_["year"] = dam_data.index.strftime("%Y")

dam_data = dam_data[["volume", "vwap"]]
for col in dam_data.columns:
    print(f"Testing stationarity for {col}:")
    adf_result = adfuller(np.log(dam_data[col]))
    print(f"ADF p-value: {adf_result[1]:.4f}")
    pp_result = PhillipsPerron(np.log(dam_data[col]), trend="ct").pvalue
    print(f"Phillips-Perron p-value: {pp_result:.4f}")
    kpss_result = kpss(np.log(dam_data[col]),regression="ct")
    print(f"KPSS p-value: {kpss_result[1]}")
    print()

# Rolling AR(1) fit
window = 50
fitted = []
fitted2 = []

series = np.log(dam_data.volume)
series2 = np.log(dam_data.vwap)

for i in trange(window, len(series)):
    train = series[i-window:i]
    # model = AutoReg(train, lags=1, old_names=False).fit()
    model = ARIMA(train, order=(2,0,2)).fit()
    pred = model.predict(start=i, end=i)
    fitted.append(pred.iloc[0])


    train2 = series2[i-window:i]
    # model2 = AutoReg(train2, lags=1, old_names=False,).fit()
    model2 = ARIMA(train2,order=(1,0,1)).fit()
    pred2 = model2.predict(start=i, end=i)
    fitted2.append(pred2.iloc[0])


fitted_series = pd.Series(fitted, index=series.index[window:])
fitted2_series = pd.Series(fitted2, index=series2.index[window:])
trunc_series = series.iloc[window:]
trunc_series2 = series2.iloc[window:]

print(pd.concat([trunc_series, fitted_series, fitted2_series], axis=1).corr())

alpha1 = get_best_ewma_alpha(series)
ewma = series.ewm(alpha=alpha1, adjust=False).mean()
ewma_pred = ewma.shift(1) # Shift by 1 so prediction uses only past info
ewma_pred = ewma_pred.loc[fitted_series.index]

# dam_data["dow"] = dam_data.index.dayofweek
# seasonality = dam_data["2024-01-01":"2024-12-31"].groupby("dow")["vwap"].mean()
# dam_data["seasonal"] = dam_data["dow"].map(seasonality)
# dam_data["resid"] = (dam_data["vwap"] - dam_data["seasonal"])
# series2_ = dam_data["resid"]
alpha2 = get_best_ewma_alpha(series2)
ewma2 = series2.ewm(alpha=alpha2, adjust=False).mean()
ewma_pred2 = ewma2.shift(1) # Shift by 1 so prediction uses only past info
ewma_pred2 = ewma_pred2.loc[fitted2_series.index]


plot(trunc_series, fitted_series, "Rolling ARMA Fit for Volume")
plot(trunc_series2, fitted2_series, "Rolling ARMA Fit for VWAP")
plot(trunc_series, ewma_pred, "EWMA Fit for Volume")
plot(trunc_series2, ewma_pred2, "EWMA Fit for VWAP")


def asian_future_price(prices, volumes, month_days, n_sims=5000):
    if len(prices)==0:
        return np.nan

    
    prices = np.array(prices)
    volumes = np.array(volumes)

    realized_num = np.sum(prices * volumes)
    realized_den = np.sum(volumes)

    sigma_r = np.log(prices).std()
    sigma_v = np.log(volumes).std()

    last_price = prices[-1]
    last_volume = volumes[-1]

    remaining_days = month_days - len(prices)
    values = []

    for _ in range(n_sims):

        p = np.log(last_price)
        vol = np.log(last_volume)


        future_num = 0
        future_den = 0
        for i in range(remaining_days):
            r_t = alpha2 * p + sigma_r * np.random.randn()
            v_t = alpha1 * vol + sigma_v * np.random.randn()

            future_num += np.exp(r_t) * np.exp(v_t)
            future_den += np.exp(v_t)
            p = r_t
            vol = v_t

        vwap = (realized_num + future_num) / (realized_den + future_den)
        values.append(vwap)

    return np.mean(values)


def generate_theoretical_prices(df, n_sims=5000 ):
     
    results = []

    for i in trange(2, len(df) + 1):

        partial = df.iloc[:i]
        partial = partial[partial.month == df.iloc[i-1]["month"]]
        partial = partial[partial.year == df.iloc[i-1]["year"]]

        if len(partial.index)>=7:
            theoretical_price = asian_future_price(
            prices=partial["vwap"].values,
            volumes=partial["volume"].values,
            month_days=month_days(df.iloc[i-1]["month"], df.iloc[i-1]["year"]),
            n_sims=n_sims,
        )
            results.append({
                "date": partial.index[-1],
                "days_observed": len(partial),
                "spot_price": partial.iloc[-1]["vwap"],
                "close": theoretical_price,
            })
        else:
            results.append({
                "date": partial.index[-1],
                "days_observed": len(partial),
                "spot_price": partial.iloc[-1]["vwap"],
                "close": np.nan,
            })

    return pd.DataFrame(results)
# print(dam_data_.head(5))
elecdmbl = pd.read_csv("data/ELECDMBL_0_till_10mar.csv", index_col="date")
elecdmbl.index = pd.to_datetime(pd.to_datetime(elecdmbl.index).strftime("%Y-%m-%d"))
# pd.merge(generate_theoretical_prices(dam_data_), elecdmbl, by="date", how="outer").to_csv("data/theo.csv")
theo = generate_theoretical_prices(dam_data_)
theo = theo.set_index("date")
theo.index = pd.to_datetime(theo.index)
theo = pd.merge(theo, elecdmbl, right_index=True, left_index=True, how = "inner", suffixes=("","_elecdmbl"))[["spot_price", "close", "close_elecdmbl"]]
theo["elecdmbl_lag"] = elecdmbl.close.shift(1)
for idx, row in theo.iterrows():
    if pd.isna(row["close"]):
        theo.loc[idx,"close"] = theo.loc[idx,"elecdmbl_lag"]
theo.to_csv("data/theo.csv")

# # # Plot
# # plt.figure(figsize=(12, 5))
# # plt.plot(series, label="Actual", color='orange')
# # plt.plot(fitted_series, label="Rolling AR(1) Fitted", linewidth=2, color='green')
# # plt.plot(ewma_pred, label="EWMA Fitted", linewidth=2, color='red')
# # plt.legend()
# # plt.title("Rolling AR(1) Fitted Values")
# # plt.show()