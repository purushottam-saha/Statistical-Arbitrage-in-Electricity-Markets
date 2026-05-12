import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import date
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.api import add_constant
from statsmodels.regression.linear_model import OLS
from statsmodels.formula.api import ols as olsapi

dam_data = pd.read_csv("data/dam_daily.csv",index_col=0)
dam_data.index = pd.to_datetime(dam_data.index).date
dam_data = dam_data.loc[date(2024,1,1):]
# print(dam_data.describe())

X = add_constant(pd.DataFrame(np.stack([np.arange(1,len(dam_data)), np.arange(1,len(dam_data)) % 7, dam_data.volume.values[:-1]], axis=1), columns=['time', 'seasonal', 'L1'], index=dam_data.index[1:]))
Y = pd.Series(dam_data.volume.values[1:], index=dam_data.index[1:], name='volume')
# print(X)
# print(Y)
pred_window = 200
# model = OLS(Y.iloc[:-pred_window], add_constant(X.iloc[:-pred_window])).fit()
# print(model.summary())
# dam_data.vwap.plot(label="VWAP", legend = True)
# predicts = model.predict(add_constant(X))
# predicts.plot(label="Fitted Values", legend=True)
# plt.legend()
# plt.show()

model = olsapi("volume ~ time + C(seasonal) + L1", data=pd.concat([Y, X], axis=1).iloc[:-pred_window]).fit()
print(model.summary())
dam_data.volume.plot(label="volume", legend = True)
predicts = model.predict(add_constant(X))
predicts.plot(label="Fitted Values", legend=True)
plt.legend()
plt.show()


resids = (Y - model.predict(X))
oos_resids = resids.iloc[-pred_window:]
plt.plot(resids, label="Residuals")
plt.legend()
plt.show()

oos_r2 = 1 - (np.sum(oos_resids**2) / np.sum((Y.iloc[-pred_window:] - Y.iloc[-pred_window:].mean())**2))
print(f"Out-of-sample R^2: {oos_r2:.4f}")


plot_acf(dam_data.vwap, lags=30)
plt.show()
plot_pacf(dam_data.vwap, lags=30)
plt.show()
plot_acf(resids.dropna(), lags=30)
plt.show()
plot_pacf(resids.dropna(), lags=30)
plt.show()
plot_acf(resids**2, lags=30)
plt.show()
plot_pacf(resids**2, lags=30)
plt.show()


from arch import arch_model

model = arch_model(0.1*resids.dropna(), vol='EGarch', p=1, q=1)
results = model.fit(disp='off')
print(results.summary())
results.plot(annualize='D')
plt.show()

print(results.conditional_volatility)
mask = (np.abs(results.conditional_volatility-np.mean(results.conditional_volatility.values)) > 3 * np.std(results.conditional_volatility.values))
print(mask.sum())
# print(resids.index[~mask])

model = arch_model(Y[~mask], X[~mask], mean='LS', lags=1, vol='Garch', p=1, q = 1, dist="t")
results = model.fit(disp='off')
print(results.summary())
results.plot(annualize='D')
plt.show()
mask2 = (np.abs(results.conditional_volatility-np.mean(results.conditional_volatility.values)) > 3 * np.std(results.conditional_volatility.values))


model = arch_model(Y[~mask][~mask2], X[~mask][~mask2], mean='LS', lags=1, vol='Garch', p=1, q = 1, dist="skewt")
results = model.fit(disp='off')
print(results.summary())
results.plot(annualize='D')
plt.show()
