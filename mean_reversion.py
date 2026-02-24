import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ======================
# 1. 下载数据
# ======================
data = yf.download("SPY", start="2010-01-01", auto_adjust=True)

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)
# ======================
# 2. 构建均值回归策略
# ======================
window = 20

data["MA"] = data["Close"].rolling(window).mean()
data["STD"] = data["Close"].rolling(window).std()

data["Z"] = (data["Close"] - data["MA"]) / data["STD"]

data["Signal"] = 0

# 超卖买入
data.loc[data["Z"] < -1, "Signal"] = 1

# 回到均值卖出
data.loc[data["Z"] > 0, "Signal"] = 0

# ======================
# 3. 计算收益
# ======================
data["Market_Return"] = data["Close"].pct_change()

data["Strategy_Return"] = data["Signal"].shift(1) * data["Market_Return"]

# ======================
# 4. 计算累计收益
# ======================
data["Cumulative_Market"] = (1 + data["Market_Return"]).cumprod()
data["Cumulative_Strategy"] = (1 + data["Strategy_Return"]).cumprod()

# ======================
# 5. 评价指标
# ======================
trading_days = 252
total_days = len(data)

annual_return_market = data["Cumulative_Market"].iloc[-1] ** (trading_days / total_days) - 1
annual_return_strategy = data["Cumulative_Strategy"].iloc[-1] ** (trading_days / total_days) - 1

def max_drawdown(cumulative):
    roll_max = cumulative.cummax()
    drawdown = (cumulative - roll_max) / roll_max
    return drawdown.min()

max_dd_market = max_drawdown(data["Cumulative_Market"])
max_dd_strategy = max_drawdown(data["Cumulative_Strategy"])

risk_free_rate = 0

sharpe_market = (data["Market_Return"].mean() * trading_days - risk_free_rate) / \
                (data["Market_Return"].std() * np.sqrt(trading_days))

sharpe_strategy = (data["Strategy_Return"].mean() * trading_days - risk_free_rate) / \
                  (data["Strategy_Return"].std() * np.sqrt(trading_days))

# ======================
# 6. 打印结果
# ======================
print("===== Buy & Hold =====")
print("Annual Return:", round(annual_return_market, 4))
print("Max Drawdown:", round(max_dd_market, 4))
print("Sharpe Ratio:", round(sharpe_market, 4))

print("\n===== Mean Reversion Strategy =====")
print("Annual Return:", round(annual_return_strategy, 4))
print("Max Drawdown:", round(max_dd_strategy, 4))
print("Sharpe Ratio:", round(sharpe_strategy, 4))

# ======================
# 7. 画图
# ======================
plt.figure(figsize=(12,6))
plt.plot(data["Cumulative_Market"], label="Buy & Hold")
plt.plot(data["Cumulative_Strategy"], label="Mean Reversion")
plt.legend()
plt.title("Mean Reversion vs Buy & Hold")
plt.show()