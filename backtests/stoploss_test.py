"""손절 규칙이 목표 수익률 도달 확률을 높이는지 비교

사용법:  python backtests/stoploss_test.py
비교 대상: 손절 없음(2·3종목), 매입가 대비 -5/-7/-10/-15%, 전일 종가 대비 -5/-8/-12% 손절
일봉 저가가 손절가에 닿으면 손절가에 팔렸다고 가정한다(장중 체결을 유리하게 본 가정).
"""
import os
import numpy as np
import pandas as pd
import requests

DATA = os.path.join(os.environ.get("MOTU_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
COST = 2 * 0.000140527 + 0.002 + 2 * 0.001
SELL = 0.000140527 + 0.002 + 0.001
LIQ, WINDOW, CUTS = 100, 7, (0.20, 0.25, 0.30)


def notify(msg):
    try:
        requests.post(f"https://api.telegram.org/bot{os.environ['TG_TOKEN']}/sendMessage",
                      data={"chat_id": os.environ["TG_CHAT_ID"], "text": msg}, timeout=30)
    except Exception:
        pass


def load():
    uni = pd.read_csv(f"{DATA}/universe.csv", dtype=str)
    d = {x: {} for x in ("open", "low", "close", "volume")}
    for k in uni["code"]:
        f = f"{DATA}/ohlcv/{k}.csv"
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df = df[(df["open"] > 0) & (df["volume"] > 0)]
        if "low" not in df:
            df["low"] = np.nan
        df["low"] = df["low"].fillna(df[["open", "close"]].min(axis=1))
        for x in d:
            d[x][k] = df[x]
    return [pd.DataFrame(d[x]) for x in ("open", "low", "close", "volume")]


def run(o, lo, c, ret, score, N, H, cc, stop, kind):
    held, entry, out, rets = [], {}, set(), []
    for i in range(len(o) - 2):
        cost = 0.0
        if i % H == 0:
            new = []
            win = ret.iloc[max(0, i - 39):i + 1]
            for k in score.iloc[i].dropna().sort_values(ascending=False).index:
                if cc < 1 and new and (win[new].corrwith(win[k]) > cc).any():
                    continue
                new.append(k)
                if len(new) == N:
                    break
            live = [k for k in held if k not in out]
            cost = (len(set(new) - set(live)) + len(set(live) - set(new))) / 2 / N * COST
            for k in new:
                if k not in live:
                    entry[k] = o.iloc[i + 1][k]
            held, out = new, set()
        j = i + 1
        rs = []
        for k in held:
            if k in out:
                rs.append(0.0)
                continue
            op, low, nxt = o.iloc[j][k], lo.iloc[j][k], o.iloc[j + 1][k]
            if np.isnan(op) or np.isnan(nxt):
                rs.append(0.0)
                continue
            ref = entry.get(k, op) if kind == "매입가" else c.iloc[j - 1][k]
            sp = ref * (1 - stop) if stop else -1
            if stop and op <= sp:
                out.add(k)
                rs.append(-SELL)
            elif stop and low <= sp:
                out.add(k)
                rs.append(sp / op - 1 - SELL)
            else:
                rs.append(nxt / op - 1)
        rets.append((np.mean(rs) if rs else 0.0) - cost)
    eq = (1 + pd.Series(rets)).cumprod()
    roll = (eq / eq.shift(WINDOW) - 1).dropna()
    res = {"total": eq.iloc[-1] - 1}
    for x in CUTS:
        res[f"p{round(x * 100)}"] = (roll > x).mean()
    return res


def main():
    o, lo, c, v = load()
    ret = c.pct_change()
    liq = ((c * v).rank(axis=1, ascending=False) <= LIQ) & (c >= 1000)
    mom = (c / c.shift(20) - 1).where(liq & (c > c.rolling(20).mean()))
    combos = [(2, 1.0, 0, "없음"), (3, 0.5, 0, "없음")]
    for s in (0.05, 0.07, 0.10, 0.15):
        combos.append((2, 1.0, s, "매입가"))
    for s in (0.05, 0.08, 0.12):
        combos.append((2, 1.0, s, "전일종가"))
    msg = [f"손절 백테스트 ({WINDOW}일 기준, 모멘텀 3일 보유)"]
    for N, cc, s, kind in combos:
        d = run(o, lo, c, ret, mom, N, 3, cc, s, kind)
        lab = f"{N}종목 " + ("손절없음" if not s else f"{kind} -{round(s * 100)}% 손절")
        msg.append(f"{lab}: +20% {d['p20'] * 100:.0f}% / +25% {d['p25'] * 100:.0f}% / +30% {d['p30'] * 100:.0f}% | 누적 {d['total'] * 100:.0f}%")
    text = "\n".join(msg)
    print(text)
    notify(text)


if __name__ == "__main__":
    main()
