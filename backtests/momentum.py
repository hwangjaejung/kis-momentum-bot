import os, glob
import numpy as np
import pandas as pd
import requests

DATA = os.path.join(os.environ.get("MOTU_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
FEE, TAX, SLIP = 0.000140527, 0.002, 0.001
N = 3            # 보유 종목 수
LIQ = 100        # 전일 거래대금 상위 N종목만
WINDOW = 23


def notify(msg):
    try:
        requests.post(
            f"https://api.telegram.org/bot{os.environ['TG_TOKEN']}/sendMessage",
            data={"chat_id": os.environ["TG_CHAT_ID"], "text": msg}, timeout=5)
    except Exception:
        pass


def load():
    o, c, v = {}, {}, {}
    for f in glob.glob(f"{DATA}/ohlcv/*.csv"):
        df = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
        df = df[(df["open"] > 0) & (df["volume"] > 0)]
        code = os.path.basename(f)[:6]
        o[code], c[code], v[code] = df["open"], df["close"], df["volume"]
    return pd.DataFrame(o), pd.DataFrame(c), pd.DataFrame(v)


def stats(ret):
    eq = (1 + ret).cumprod()
    roll = eq / eq.shift(WINDOW) - 1
    return {
        "total": eq.iloc[-1] - 1,
        "mdd": (eq / eq.cummax() - 1).min(),
        "win23_med": roll.median(),
        "win23_best": roll.max(),
        "win23_pos": (roll > 0).mean(),
        "last23": eq.iloc[-1] / eq.iloc[-WINDOW - 1] - 1,
    }


def run(o, c, v, L, H, trend):
    oo = (o.shift(-1) / o - 1)            # t일 시가 → t+1일 시가 수익률
    value = c * v
    liquid = value.rank(axis=1, ascending=False) <= LIQ
    mom = c / c.shift(L) - 1
    ok = liquid & (c >= 1000) & mom.notna()
    if trend:
        ok &= c > c.rolling(20).mean()
    score = mom.where(ok)

    dates = c.index
    held, rets = [], []
    for i in range(len(dates) - 2):
        cost = 0.0
        if i % H == 0:                    # t일 종가로 고르고 t+1일 시가에 교체
            new = list(score.iloc[i].nlargest(N).index)
            changed = len(set(new) ^ set(held)) / 2
            cost = changed / N * (2 * FEE + TAX + 2 * SLIP)
            held = new
        if held:
            r = oo.iloc[i + 1][held].fillna(0).mean()
        else:
            r = 0.0
        rets.append(r - cost)
    out = stats(pd.Series(rets, index=dates[1:len(rets) + 1]))
    out.update({"L": L, "H": H, "trend": trend})
    return out


def main():
    o, c, v = load()
    print(f"종목 {c.shape[1]}개, 거래일 {c.shape[0]}일")

    bench = stats((o.shift(-1) / o - 1).mean(axis=1).dropna())
    res = [run(o, c, v, L, H, t)
           for L in (3, 5, 10, 20, 60)
           for H in (1, 3, 5, 10)
           for t in (True, False)]
    r = pd.DataFrame(res).sort_values("win23_med", ascending=False)
    r.to_csv(f"{DATA}/momentum_result.csv", index=False)

    pct = ["total", "mdd", "win23_med", "win23_best", "win23_pos", "last23"]
    show = r.copy()
    show[pct] = (show[pct] * 100).round(1)
    pd.set_option("display.width", 200)
    print("기준(전 종목 동일비중 보유):",
          {k: round(bench[k] * 100, 1) for k in pct})
    print(show.head(15).to_string(index=False))

    lines = [f"{t.L}일모멘텀 {t.H}일보유 추세{'O' if t.trend else 'X'} | "
             f"23일중앙 {t.win23_med}% 플러스확률 {t.win23_pos}% 누적 {t.total}% MDD {t.mdd}%"
             for t in show.head(5).itertuples()]
    notify("모멘텀 백테스트 완료\n"
           f"[기준] 전종목 보유: 누적 {bench['total']*100:.1f}% 23일중앙 {bench['win23_med']*100:.1f}%\n"
           + "\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("오류:", e)
        notify(f"백테스트 오류: {e}")
