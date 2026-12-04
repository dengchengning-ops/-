# 第一课：双均线策略回测（模拟数据，仅教学演示）
# 金叉（短均线上穿长均线）买入，死叉卖出
import random, math
random.seed(42)
price = 100.0
prices = []
for i in range(250):  # 模拟250个交易日
    price *= (1 + random.gauss(0.0005, 0.015) + 0.002 * math.sin(i / 25))
    prices.append(round(price, 2))

def ma(arr, n, i):
    return sum(arr[i-n+1:i+1]) / n if i >= n-1 else None

cash, shares, trades = 10000.0, 0, 0
equity = []
for i, p in enumerate(prices):
    m5, m20 = ma(prices, 5, i), ma(prices, 20, i)
    pm5, pm20 = ma(prices, 5, i-1), ma(prices, 20, i-1)
    if None not in (m5, m20, pm5, pm20):
        if pm5 <= pm20 and m5 > m20 and shares == 0:
            shares, cash, trades = cash / p, 0, trades + 1  # 金叉买入
        elif pm5 >= pm20 and m5 < m20 and shares > 0:
            cash, shares, trades = shares * p, 0, trades + 1  # 死叉卖出
    equity.append(cash + shares * p)

print(f"双均线策略: 10000 -> {equity[-1]:.0f}, 收益 {(equity[-1]/10000-1)*100:.1f}%, 交易 {trades} 次")
print(f"买入持有:   10000 -> {10000/prices[0]*prices[-1]:.0f}, 收益 {(prices[-1]/prices[0]-1)*100:.1f}%")
# 结论示例：上涨行情里策略可能跑输买入持有，因为反复买卖被来回打脸
