import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ======================
# 1. 下载数据
# ======================
data = yf.download("SPY", start="2010-01-01")

# ======================
# 2. 构建均线策略
# ======================
data["MA20"] = data["Close"].rolling(20).mean()
data["MA50"] = data["Close"].rolling(50).mean()

data["Signal"] = 0
data.loc[data["MA20"] > data["MA50"], "Signal"] = 1

# ======================
# 3. 计算收益
# ======================
data["Market_Return"] = data["Close"].pct_change()

# 使用昨天的信号（避免未来函数）
data["Strategy_Return"] = data["Signal"].shift(1) * data["Market_Return"]

# ======================
# 4. 计算累计收益
# ======================
data["Cumulative_Market"] = (1 + data["Market_Return"]).cumprod()
data["Cumulative_Strategy"] = (1 + data["Strategy_Return"]).cumprod()

# ======================
# 5. 计算评价指标
# ======================
trading_days = 252
total_days = len(data)

# 年化收益
annual_return_market = data["Cumulative_Market"].iloc[-1] ** (trading_days / total_days) - 1
annual_return_strategy = data["Cumulative_Strategy"].iloc[-1] ** (trading_days / total_days) - 1

# 最大回撤
def max_drawdown(cumulative):
    roll_max = cumulative.cummax()
    drawdown = (cumulative - roll_max) / roll_max
    return drawdown.min()

max_dd_market = max_drawdown(data["Cumulative_Market"])
max_dd_strategy = max_drawdown(data["Cumulative_Strategy"])

# 夏普比率（无风险利率设为0）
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

print("\n===== MA20/50 Strategy =====")
print("Annual Return:", round(annual_return_strategy, 4))
print("Max Drawdown:", round(max_dd_strategy, 4))
print("Sharpe Ratio:", round(sharpe_strategy, 4))

# ======================
# 7. 画图
# ======================
plt.figure(figsize=(12,6))
plt.plot(data["Cumulative_Market"], label="Buy & Hold")
plt.plot(data["Cumulative_Strategy"], label="MA20/50 Strategy")
plt.legend()
plt.title("Strategy vs Buy & Hold")
plt.show()