import os, glob
import numpy as np
import pandas as pd
import requests

DATA = os.path.join(os.environ.get("MOTU_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
FEE = 0.000140527      # 매수·매도 수수료
TAX = 0.002            # 매도 세금
SLIP = 0.001           # 체결 미끄러짐 가정 (편도)
TP = 0.15              # +15% 절반 익절
MAX_POS = 3
WINDOW = 23            # 대회 운용일수


def notify(msg):
    try:
        requests.post(
            f"https://api.telegram.org/bot{os.environ['TG_TOKEN']}/sendMessage",
            data={"chat_id": os.environ["TG_CHAT_ID"], "text": msg}, timeout=5)
    except Exception:
        pass


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def load():
    frames = []
    for f in glob.glob(f"{DATA}/ohlcv/*.csv"):
        df = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
        df = df[(df["open"] > 0) & (df["volume"] > 0)]
        if len(df) < 40:
            continue
        c = df["close"]
        # 전일 기준 지표 (당일 정보 사용 금지)
        df["prev_close"] = c.shift(1)
        df["prev_range"] = (df["high"] - df["low"]).shift(1)
        df["prev_value"] = (c * df["volume"]).shift(1)
        df["vol20"] = c.pct_change().rolling(20).std().shift(1)
        ma5, ma20 = c.rolling(5).mean(), c.rolling(20).mean()
        df["trend"] = (ma5 > ma20).shift(1)
        df["rsi"] = rsi(c).shift(1)
        macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        df["macd_ok"] = (macd > macd.ewm(span=9, adjust=False).mean()).shift(1)
        df["code"] = os.path.basename(f)[:6]
        frames.append(df.dropna())
    return pd.concat(frames).reset_index()


def trade_return(row, k, sl):
    target = row.open + k * row.prev_range
    if row.open >= target or row.high < target:
        return None                       # 장중 돌파 없음
    if target >= row.prev_close * 1.27:
        return None                       # 상한가 근처 매수 금지
    entry = target * (1 + SLIP)
    stop = entry * (1 - sl)
    if row.low <= stop:                   # 손절과 익절이 같은 날 닿으면 손절로 가정 (보수적)
        exit_ = stop
    elif row.high >= entry * (1 + TP):
        exit_ = 0.5 * entry * (1 + TP) + 0.5 * row.close
    else:
        exit_ = row.close
    exit_ *= (1 - SLIP)
    return exit_ / entry - 1 - 2 * FEE - TAX


def run(df, k, sl, use_filter):
    daily = []
    for day, g in df.groupby("date"):
        cand = g.nlargest(30, "prev_value").nlargest(10, "vol20")
        if use_filter:
            cand = cand[cand["trend"].astype(bool) & cand["macd_ok"].astype(bool)
                        & cand["rsi"].between(50, 75)]
        rets = []
        for row in cand.itertuples():
            r = trade_return(row, k, sl)
            if r is not None:
                rets.append(r)
            if len(rets) == MAX_POS:
                break
        daily.append((day, sum(rets) / MAX_POS if rets else 0.0, len(rets)))
    out = pd.DataFrame(daily, columns=["date", "ret", "n"]).set_index("date")
    eq = (1 + out["ret"]).cumprod()
    roll = eq / eq.shift(WINDOW) - 1
    trades = out["n"].sum()
    return {
        "k": k, "sl": sl, "filter": use_filter,
        "total": eq.iloc[-1] - 1,
        "mdd": (eq / eq.cummax() - 1).min(),
        "win23_med": roll.median(),
        "win23_best": roll.max(),
        "win23_pos": (roll > 0).mean(),
        "last23": eq.iloc[-1] / eq.iloc[-WINDOW - 1] - 1,
        "trades": int(trades),
    }


def main():
    df = load()
    print(f"종목 {df['code'].nunique()}개, 거래일 {df['date'].nunique()}일")
    res = []
    for use_filter in (True, False):
        for k in (0.3, 0.4, 0.5, 0.6, 0.7):
            for sl in (0.02, 0.03, 0.04, 0.05):
                res.append(run(df, k, sl, use_filter))
    r = pd.DataFrame(res).sort_values("win23_med", ascending=False)
    r.to_csv(f"{DATA}/backtest_result.csv", index=False)

    pd.set_option("display.width", 200)
    show = r.copy()
    for c in ("total", "mdd", "win23_med", "win23_best", "win23_pos", "last23"):
        show[c] = (show[c] * 100).round(1)
    print(show.head(10).to_string(index=False))

    top = show.head(5)
    lines = [f"k{t.k} 손절{int(t.sl*100)}% 필터{'O' if t.filter else 'X'} | "
             f"23일중앙 {t.win23_med}% 최고 {t.win23_best}% 누적 {t.total}% MDD {t.mdd}%"
             for t in top.itertuples()]
    notify("백테스트 완료 (23일 수익률 중앙값 순)\n" + "\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("오류:", e)
        notify(f"백테스트 오류: {e}")
