import os, glob
import numpy as np
import pandas as pd
import requests

DATA = os.path.join(os.environ.get("MOTU_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
COST = 2 * 0.000140527 + 0.002 + 2 * 0.001
LIQ, WINDOW, L = 100, 23, 20
CUTS = (0.10, 0.20, 0.30)


def notify(msg):
    try:
        requests.post(f"https://api.telegram.org/bot{os.environ['TG_TOKEN']}/sendMessage",
                      data={"chat_id": os.environ["TG_CHAT_ID"], "text": msg}, timeout=10)
    except Exception:
        pass


def load():
    uni = pd.read_csv(f"{DATA}/universe.csv", dtype=str)
    o, c, v = {}, {}, {}
    for k in uni["code"]:
        f = f"{DATA}/ohlcv/{k}.csv"
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df = df[(df["open"] > 0) & (df["volume"] > 0)]
        o[k], c[k], v[k] = df["open"], df["close"], df["volume"]
    return uni, pd.DataFrame(o), pd.DataFrame(c), pd.DataFrame(v)


def run(oo, ret, score, mkt_ok, N, H, corr_cap, use_mkt):
    held, rets = [], []
    dates = oo.index
    for i in range(len(dates) - 2):
        cost = 0.0
        if i % H == 0:
            new = []
            if not (use_mkt and not mkt_ok.iloc[i]):
                cand = score.iloc[i].dropna().sort_values(ascending=False).index
                win = ret.iloc[max(0, i - 39):i + 1]
                for k in cand:
                    if corr_cap < 1 and new:
                        cs = win[new].corrwith(win[k])
                        if (cs > corr_cap).any():
                            continue
                    new.append(k)
                    if len(new) == N:
                        break
            cost = len(set(new) ^ set(held)) / 2 / N * COST
            held = new
        r = oo.iloc[i + 1][held].fillna(0).mean() if held else 0.0
        rets.append(r - cost)
    eq = (1 + pd.Series(rets)).cumprod()
    roll = (eq / eq.shift(WINDOW) - 1).dropna()
    out = {"N": N, "H": H, "cc": corr_cap, "mkt": use_mkt,
           "med": roll.median(), "total": eq.iloc[-1] - 1,
           "mdd": (eq / eq.cummax() - 1).min(), "pos": (roll > 0).mean(),
           "recent": eq.iloc[-1] / eq.iloc[-WINDOW - 1] - 1}
    for x in CUTS:
        out[f"p{int(x*100)}"] = (roll > x).mean()
    return out


def main():
    uni, o, c, v = load()
    oo = o.shift(-1) / o - 1
    ret = c.pct_change()
    ok = ((c * v).rank(axis=1, ascending=False) <= LIQ) & (c >= 1000) & (c > c.rolling(20).mean())
    score = (c / c.shift(L) - 1).where(ok)
    kq = [k for k in uni.loc[uni["index"] == "KOSDAQ150", "code"] if k in c.columns]
    idx = (1 + ret[kq].mean(axis=1).fillna(0)).cumprod()      # 코스닥150 동일가중 지수
    mkt_ok = idx > idx.rolling(20).mean()

    res = [run(oo, ret, score, mkt_ok, N, H, cc, m)
           for N in (2, 3, 5) for H in (3, 5)
           for cc in (1.0, 0.7, 0.5) for m in (False, True)]
    r = pd.DataFrame(res)
    r.to_csv(f"{DATA}/improve_result.csv", index=False)

    def name(t):
        return (f"{t.N}종목 {t.H}일 쏠림방지{'X' if t.cc >= 1 else t.cc} 시장필터{'O' if t.mkt else 'X'}")

    base = r[(r.N == 3) & (r.H == 3) & (r.cc >= 1) & (~r.mkt)].iloc[0]
    msg = ["개선안 백테스트 완료 (36개 조합)",
           f"[현재 전략] 3종목 3일: +10% {base.p10*100:.0f}% / +20% {base.p20*100:.0f}% / +30% {base.p30*100:.0f}%"
           f" | 누적 {base.total*100:.0f}% MDD {base.mdd*100:.0f}% 최근23일 {base.recent*100:.0f}%"]
    for x in CUTS:
        col = f"p{int(x*100)}"
        msg.append(f"\n■ 23일 +{int(x*100)}% 넘을 확률 TOP3")
        for t in r.sort_values([col, "med"], ascending=False).head(3).itertuples():
            msg.append(f"{getattr(t, col)*100:.0f}% | {name(t)} (누적 {t.total*100:.0f}%, MDD {t.mdd*100:.0f}%, 최근23일 {t.recent*100:.0f}%)")
    text = "\n".join(msg)
    print(text)
    notify(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("오류:", e)
        notify(f"백테스트 오류: {e}")
