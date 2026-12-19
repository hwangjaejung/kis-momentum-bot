"""대회 뒤 점검: 전략을 바꾼 판단이 확률 추정 오차보다 컸는지 확인한다.

대회가 끝난 뒤 추가한 스크립트다(대회 중에는 쓰지 않았다).
window_test.py와 같은 방식으로 "남은 기간 동안 목표 수익률을 넘은 구간의 비율"을
두 전략에 대해 재고, 두 비율의 차이에 붙는 표준오차를 블록 부트스트랩으로 구한다.
겹치는 구간은 서로 독립이 아니어서, 구간 수만 보고 오차를 구하면 너무 작게 나온다.

사용법:
  TO=2026-11-11 python analysis/error_check.py 7 0.25 20,3,3 20,2,3
    → 11월 11일 장 마감까지의 데이터로, 7거래일 동안 +25%를 넘은 구간의 비율을
      지금 전략(20일 모멘텀, 3종목, 3일 보유)과 대안(20일 모멘텀, 2종목, 3일 보유)으로 비교한다.
  전략은 "모멘텀 기간,종목 수,보유일" 순서로 쓴다.

환경변수:
  TO    이 날짜까지의 데이터만 쓴다(그날의 판단을 다시 잴 때). 없으면 전체 데이터.
  REPS  부트스트랩 반복 횟수(기본 2000).
데이터가 2년보다 길면 '최근 1년'과 '전체'를 함께 보여 준다.
"""
import os
import sys
import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_env():
    """bot.py처럼 저장소 폴더의 .env를 읽는다(텔레그램 알림용). 이미 있는 값은 덮지 않는다."""
    p = os.path.join(ROOT, ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
HOME = os.environ.get("MOTU_HOME", ROOT)
DATA = os.path.join(HOME, "data")
COST = 2 * 0.000140527 + 0.002 + 2 * 0.001   # window_test.py와 같은 왕복 비용 가정
LIQ = 100
REPS = int(os.environ.get("REPS", 2000))
TO = os.environ.get("TO")


def notify(msg):
    try:
        requests.post(f"https://api.telegram.org/bot{os.environ['TG_TOKEN']}/sendMessage",
                      data={"chat_id": os.environ["TG_CHAT_ID"], "text": msg}, timeout=30)
    except Exception:
        pass


def load():
    """window_test.py와 같은 방식으로 읽는다. TO가 있으면 그날 장 마감까지만 남긴다."""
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
    o, c, v = pd.DataFrame(o), pd.DataFrame(c), pd.DataFrame(v)
    if TO:
        end = pd.Timestamp(TO)
        o, c, v = o[o.index <= end], c[c.index <= end], v[v.index <= end]
    return o, c, v


def daily_returns(oo, score, N, H):
    """window_test.py의 run()과 같은 매매. H일마다 상위 N종목, 종가로 신호, 다음 날 시가에 진입.
    i번째 값은 (i+1)일 시가에 사서 (i+2)일 시가까지의 수익률이며, 진입일 날짜를 붙인다."""
    held, rets = [], []
    for i in range(len(oo) - 2):
        cost = 0.0
        if i % H == 0:
            new = list(score.iloc[i].dropna().sort_values(ascending=False).index[:N])
            cost = len(set(new) ^ set(held)) / 2 / N * COST
            held = new
        r = oo.iloc[i + 1][held].fillna(0).mean() if held else 0.0
        rets.append(r - cost)
    return pd.Series(rets, index=oo.index[1:len(rets) + 1], dtype=float)


def hit_rate(r, W, X):
    """W일 구간(시작일을 하루씩 옮긴 겹치는 구간) 중 수익률이 X를 넘은 비율"""
    eq = np.cumprod(1 + r, axis=-1)
    roll = eq[..., W:] / eq[..., :-W] - 1
    return (roll > X).mean(axis=-1)


def boot_se(rc, ra, W, X, seed=0):
    """두 전략의 하루 수익률을 같은 날끼리 묶어 블록 단위로 다시 뽑는다(이동 블록 부트스트랩).
    블록 길이는 구간 길이의 2배(최소 10일)로 둬서 구간 안의 연속성을 살린다."""
    T = len(rc)
    b = min(max(2 * W, 10), T)
    nb = -(-T // b)
    rng = np.random.default_rng(seed)
    out = []
    for s in range(0, REPS, 200):
        k = min(200, REPS - s)
        st = rng.integers(0, T - b + 1, size=(k, nb))
        idx = (st[:, :, None] + np.arange(b)).reshape(k, -1)[:, :T]
        out.append(hit_rate(ra[idx], W, X) - hit_rate(rc[idx], W, X))
    return float(np.concatenate(out).std(ddof=1))


def spec(s):
    L, N, H = (int(x) for x in s.split(","))
    return L, N, H


def name(s):
    return f"{s[0]}일 모멘텀 {s[1]}종목 {s[2]}일 보유"


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        raise SystemExit(1)
    W, X = int(sys.argv[1]), float(sys.argv[2])
    cur, alt = spec(sys.argv[3]), spec(sys.argv[4])

    o, c, v = load()
    oo = o.shift(-1) / o - 1
    liq = ((c * v).rank(axis=1, ascending=False) <= LIQ) & (c >= 1000) & (c > c.rolling(20).mean())
    ser = {}
    for s in (cur, alt):
        if s not in ser:
            mom = (c / c.shift(s[0]) - 1).where(liq)
            ser[s] = daily_returns(oo, mom, s[1], s[2])
    rc_all, ra_all = ser[cur], ser[alt]

    periods = [("전체", rc_all.index[0])]
    if (rc_all.index[-1] - rc_all.index[0]).days > 730:
        periods.insert(0, ("최근 1년", rc_all.index[-1] - pd.Timedelta(days=365)))

    lines = [f"{W}거래일 동안 +{X * 100:g}%를 넘은 구간의 비율 (데이터: {c.index[-1]:%Y-%m-%d} 장 마감까지)"]
    for label, start in periods:
        m = rc_all.index >= start
        rc, ra = rc_all[m].to_numpy(), ra_all[m].to_numpy()
        if len(rc) <= W + 1:
            lines.append(f"\n[{label}] 데이터가 너무 짧습니다")
            continue
        pc, pa = float(hit_rate(rc, W, X)), float(hit_rate(ra, W, X))
        se = boot_se(rc, ra, W, X)
        d = pa - pc
        if se > 0:
            ratio = abs(d) / se
            verdict = ("차이가 오차의 2배를 넘는다" if ratio >= 2
                       else "오차 범위 안이다(이 데이터로는 우열을 가리기 어렵다)")
            tail = f"차이÷오차 {ratio:.1f}배: {verdict}"
        else:
            tail = "오차를 잴 수 없다(두 전략 모두 해당 구간이 거의 없음)"
        lines += [f"\n[{label}] {rc_all.index[m][0]:%Y-%m-%d}부터, 거래일 {len(rc):,}일, {W}일 구간 {len(rc) - W:,}개",
                  f"  지금 전략 {name(cur)}: {pc * 100:.1f}%",
                  f"  대안 {name(alt)}: {pa * 100:.1f}%",
                  f"  차이 {d * 100:+.1f}%p, 표준오차 {se * 100:.1f}%p",
                  f"  {tail}"]
    text = "\n".join(lines)
    print(text)
    notify("오차 점검\n" + text)


if __name__ == "__main__":
    main()
