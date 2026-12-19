import os, time
import pandas as pd
import requests
from datetime import datetime


def load_env():
    """bot.py처럼 이 폴더의 .env를 읽는다(KRX 로그인, 텔레그램 설정). 이미 있는 값은 덮지 않는다."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
BASE_DATE = "20260921"  # 대회 종목 기준일
START = os.environ.get("START", "20251001")  # 10년치는 START=20161001 처럼 지정
END = datetime.now().strftime("%Y%m%d")
OUT = os.path.join(os.environ.get("MOTU_HOME", os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(f"{OUT}/ohlcv", exist_ok=True)


def notify(msg):
    try:
        requests.post(
            f"https://api.telegram.org/bot{os.environ['TG_TOKEN']}/sendMessage",
            data={"chat_id": os.environ["TG_CHAT_ID"], "text": msg},
            timeout=5,
        )
    except Exception:
        pass


def get_universe():
    from pykrx import stock
    rows = []
    for idx_code, idx_name in [("1028", "KOSPI200"), ("2203", "KOSDAQ150")]:
        tickers = stock.get_index_portfolio_deposit_file(idx_code, BASE_DATE)
        if tickers is None or len(tickers) == 0:
            raise RuntimeError(f"{idx_name} 구성종목 조회 실패")
        print(f"{idx_name}: {len(tickers)}종목")
        for t in tickers:
            rows.append({"code": t, "name": stock.get_market_ticker_name(t), "index": idx_name})
    return pd.DataFrame(rows)


def get_ohlcv(code):
    try:
        from pykrx import stock
        df = stock.get_market_ohlcv(START, END, code)
        if df is not None and len(df) > 0:
            df = df.rename(columns={"시가": "open", "고가": "high", "저가": "low",
                                    "종가": "close", "거래량": "volume"})
            return df[["open", "high", "low", "close", "volume"]]
    except Exception:
        pass
    # 예비: FinanceDataReader
    import FinanceDataReader as fdr
    df = fdr.DataReader(code, START[:4] + "-" + START[4:6] + "-" + START[6:])
    df = df.rename(columns=str.lower)
    return df[["open", "high", "low", "close", "volume"]]


def main():
    uni = get_universe()

    # 우선주 제외 (보통주 코드는 끝자리 0)
    uni = uni[uni["code"].str[-1] == "0"]
    uni = uni[~uni["name"].str.contains(r"우$|우B$|우C$", regex=True)]

    ok, fail, cheap = [], [], []
    for i, row in enumerate(uni.itertuples(), 1):
        code = row.code
        for attempt in range(3):
            try:
                df = get_ohlcv(code)
                break
            except Exception as e:
                df = None
                time.sleep(2)
        if df is None or len(df) == 0:
            fail.append(code)
            continue
        if df["close"].iloc[-1] < 1000:  # 1,000원 미만 제외
            cheap.append(code)
            continue
        df.index.name = "date"
        df.to_csv(f"{OUT}/ohlcv/{code}.csv")
        ok.append(code)
        if i % 50 == 0:
            print(f"{i}/{len(uni)} 진행")
        time.sleep(0.3)

    uni = uni[uni["code"].isin(ok)]
    uni.to_csv(f"{OUT}/universe.csv", index=False)

    msg = (f"데이터 수집 완료\n"
           f"저장: {len(ok)}종목\n"
           f"1,000원 미만 제외: {len(cheap)}\n"
           f"실패: {len(fail)} {fail[:10]}")
    print(msg)
    notify(msg)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("오류:", e)
        notify(f"데이터 수집 오류: {e}")
