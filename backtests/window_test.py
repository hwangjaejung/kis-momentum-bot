"""남은 기간 동안 목표 수익률을 넘을 확률 비교 (대회 중 전략 전환 판단용)

사용법:  python backtests/window_test.py 5 0.15 0.18 0.20
         → 5거래일 동안 +15%, +18%, +20%를 넘은 구간의 비율을 전략별로 비교
세 기준값 중 가운데 값(위 예시의 +18%)을 핵심 기준으로 본다.
비교 대상: 20일·10일 모멘텀 × 1·2·3종목 × 1·2·3·5일 보유 (24개 조합)
"""
import os
import sys
import pandas as pd
import requests

DATA = os.path.join(os.environ.get("MOTU_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
COST = 2 * 0.000140527 + 0.002 + 2 * 0.001   # 왕복 수수료 + 세금 + 미끄러짐
LIQ = 100
WINDOW = int(sys.argv[1]) if len(sys.argv) > 1 else 5
CUTS = tuple(float(x) for x in sys.argv[2:5]) if len(sys.argv) > 4 else (0.15, 0.18, 0.20)
CUR = (20, 2, 3)   # 비교 기준이 되는 현재 설정: 모멘텀 기간, 종목 수, 보유일


def notify(msg):
    try:
        requests.post(f"https://api.telegram.org/bot{os.environ['TG_TOKEN']}/sendMessage",
                      data={"chat_id": os.environ["TG_CHAT_ID"], "text": msg}, timeout=30)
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
    return pd.DataFrame(o), pd.DataFrame(c), pd.DataFrame(v)


def run(oo, score, N, H):
    """H일마다 상위 N종목으로 교체. 신호는 종가, 진입은 다음 날 시가(시가→시가 수익률)"""
    held, rets = [], []
    for i in range(len(oo) - 2):
        cost = 0.0
        if i % H == 0:
            new = list(score.iloc[i].dropna().sort_values(ascending=False).index[:N])
            cost = len(set(new) ^ set(held)) / 2 / N * COST
            held = new
        r = oo.iloc[i + 1][held].fillna(0).mean() if held else 0.0
        rets.append(r - cost)
    eq = (1 + pd.Series(rets)).cumprod()
    roll = (eq / eq.shift(WINDOW) - 1).dropna()
    out = {"total": eq.iloc[-1] - 1}
    for j, x in enumerate(CUTS):
        out[f"p{j}"] = (roll > x).mean()
    return out


def main():
    o, c, v = load()
    oo = o.shift(-1) / o - 1
    liq = ((c * v).rank(axis=1, ascending=False) <= LIQ) & (c >= 1000) & (c > c.rolling(20).mean())
    rows = []
    for L in (20, 10):
        mom = (c / c.shift(L) - 1).where(liq)
        for N in (1, 2, 3):
            for H in (1, 2, 3, 5):
                d = run(oo, mom, N, H)
                d.update({"L": L, "N": N, "H": H})
                rows.append(d)
    r = pd.DataFrame(rows)
    r.to_csv(f"{DATA}/window{WINDOW}_result.csv", index=False)

    lab = [f"+{x * 100:g}%" for x in CUTS]

    def name(t):
        return f"{int(t.L)}일모멘텀 {int(t.N)}종목 {int(t.H)}일보유"

    def line(t):
        return " / ".join(f"{lab[j]} {getattr(t, f'p{j}') * 100:.0f}%" for j in range(len(CUTS)))

    cur = r[(r.L == CUR[0]) & (r.N == CUR[1]) & (r.H == CUR[2])].iloc[0]
    msg = [f"{WINDOW}일 백테스트 완료 ({len(r)}개 조합)",
           f"[현재] {name(cur)}: {line(cur)} | 누적 {cur.total * 100:.0f}%",
           f"\n■ {WINDOW}일 {lab[1]} 넘을 확률 TOP5"]
    for t in r.sort_values(["p1", "total"], ascending=False).head(5).itertuples():
        msg.append(f"{t.p1 * 100:.0f}% | {name(t)} ({line(t)}, 누적 {t.total * 100:.0f}%)")
    for j in (0, 2):
        msg.append(f"\n■ {WINDOW}일 {lab[j]} TOP3")
        for t in r.sort_values([f"p{j}", "total"], ascending=False).head(3).itertuples():
            msg.append(f"{getattr(t, f'p{j}') * 100:.0f}% | {name(t)}")
    text = "\n".join(msg)
    print(text)
    notify(text)


if __name__ == "__main__":
    main()
