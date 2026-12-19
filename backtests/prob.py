import os, glob
import pandas as pd
import requests

DATA = os.path.join(os.environ.get("MOTU_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
COST = 2 * 0.000140527 + 0.002 + 2 * 0.001   # 왕복 수수료+세금+미끄러짐
LIQ = 100
WINDOW = 23
CUTS = (0.10, 0.20, 0.30, 0.50)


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
        k = os.path.basename(f)[:6]
        o[k], c[k], v[k] = df["open"], df["close"], df["volume"]
    return pd.DataFrame(o), pd.DataFrame(c), pd.DataFrame(v)


def run(oo, base_ok, trend_ok, mom, L, H, N, trend):
    ok = base_ok & mom.notna()
    if trend:
        ok &= trend_ok
    score = mom.where(ok)
    held, rets = [], []
    for i in range(len(oo) - 2):
        cost = 0.0
        if i % H == 0:
            new = list(score.iloc[i].nlargest(N).index)
            cost = len(set(new) ^ set(held)) / 2 / N * COST
            held = new
        r = oo.iloc[i + 1][held].fillna(0).mean() if held else 0.0
        rets.append(r - cost)
    eq = (1 + pd.Series(rets)).cumprod()
    roll = (eq / eq.shift(WINDOW) - 1).dropna()
    out = {"L": L, "H": H, "N": N, "trend": trend,
           "med": roll.median(), "total": eq.iloc[-1] - 1,
           "mdd": (eq / eq.cummax() - 1).min(), "pos": (roll > 0).mean()}
    for c in CUTS:
        out[f"p{int(c*100)}"] = (roll > c).mean()
    return out


def main():
    o, c, v = load()
    oo = o.shift(-1) / o - 1
    base_ok = ((c * v).rank(axis=1, ascending=False) <= LIQ) & (c >= 1000)
    trend_ok = c > c.rolling(20).mean()

    roll_b = ((1 + oo.mean(axis=1).dropna()).cumprod())
    roll_b = (roll_b / roll_b.shift(WINDOW) - 1).dropna()
    bench = {f"p{int(x*100)}": round((roll_b > x).mean() * 100) for x in CUTS}

    res = []
    for L in (5, 10, 20, 60):
        mom = c / c.shift(L) - 1
        for H in (3, 5, 10):
            for N in (1, 2, 3, 5):
                for t in (True, False):
                    res.append(run(oo, base_ok, trend_ok, mom, L, H, N, t))
    r = pd.DataFrame(res)
    r.to_csv(f"{DATA}/prob_result.csv", index=False)

    def name(t):
        return f"{t.L}일모멘텀 {t.H}일보유 {t.N}종목 추세{'O' if t.trend else 'X'}"

    msg = [f"수상확률 백테스트 완료 ({len(r)}개 조합)",
           f"[기준] 전종목 보유: " + " ".join(f"{k[1:]}%↑ {val}%" for k, val in bench.items())]
    for x in CUTS:
        col = f"p{int(x*100)}"
        msg.append(f"\n■ 23일 +{int(x*100)}% 넘을 확률 TOP3")
        for t in r.sort_values([col, "med"], ascending=False).head(3).itertuples():
            msg.append(f"{getattr(t, col)*100:.0f}% | {name(t)} (누적 {t.total*100:.0f}%, MDD {t.mdd*100:.0f}%)")
    text = "\n".join(msg)
    print(text)
    notify(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("오류:", e)
        notify(f"백테스트 오류: {e}")
