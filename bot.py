"""한투모투배틀 AI리그 자동매매 봇 (20일 모멘텀 순환매)

사용법:  python bot.py plan   # 16:10 장 마감 후: 데이터 갱신 → 교체 계획
         python bot.py sell   # 08:40 동시호가: 교체 대상 시장가 매도
         python bot.py buy    # 09:03 장 시작 후: 신규 종목 매수
         python bot.py check  # 09:20 체결·잔고 보고
         python bot.py status # 지금 상태 확인 (언제든)
설정은 이 폴더의 .env 에서 읽습니다. MODE=test 이면 실제 주문 없이 가상 계좌로 돌아갑니다.
"""
import os, sys, json, time, math
from datetime import datetime, timedelta
import pandas as pd
import requests

HOME = os.environ.get("MOTU_HOME", os.path.dirname(os.path.abspath(__file__)))
DATA = f"{HOME}/data"


def load_env():
    p = f"{HOME}/.env"
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
MODE = os.environ.get("MODE", "test")
N = int(os.environ.get("N", 3))            # 보유 종목 수
H = int(os.environ.get("H", 3))            # 보유 기간(거래일)
L, LIQ, LIMIT_UP = 20, 100, 0.27
HOLIDAYS = {"2026-10-09"}                  # 대회 기간 평일 휴장일
SEED = 100_000_000
URL = "https://openapivts.koreainvestment.com:29443"   # 모의투자
TAG = "[테스트] " if MODE == "test" else ""


# ---------------- 공통 ----------------
def notify(msg):
    print(msg)
    try:
        requests.post(f"https://api.telegram.org/bot{os.environ['TG_TOKEN']}/sendMessage",
                      data={"chat_id": os.environ["TG_CHAT_ID"], "text": TAG + msg}, timeout=30)
    except Exception:
        pass


def jload(name, default):
    p = f"{HOME}/{name}"
    return json.load(open(p)) if os.path.exists(p) else default


def jsave(name, obj):
    json.dump(obj, open(f"{HOME}/{name}", "w"), ensure_ascii=False, indent=1)


def today():
    return datetime.now().strftime("%Y-%m-%d")


def is_trading_day(d=None):
    d = d or datetime.now()
    return d.weekday() < 5 and d.strftime("%Y-%m-%d") not in HOLIDAYS


def tick(p):
    for lim, t in ((2000, 1), (5000, 5), (20000, 10), (50000, 50), (200000, 100), (500000, 500)):
        if p < lim:
            return t
    return 1000


def up_to_tick(p):
    t = tick(p)
    return int(math.ceil(p / t) * t)


# ---------------- 데이터 ----------------
def load_panel():
    uni = pd.read_csv(f"{DATA}/universe.csv", dtype=str)
    c, v = {}, {}
    for code in uni["code"]:
        f = f"{DATA}/ohlcv/{code}.csv"
        if os.path.exists(f):
            df = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
            df = df[~df.index.duplicated(keep="last")]
            c[code], v[code] = df["close"], df["volume"]
    return uni, pd.DataFrame(c), pd.DataFrame(v)


def update_data():
    """마지막 저장일 다음 날부터 오늘까지 일봉을 추가. 오늘 데이터가 생겼으면 True"""
    if os.environ.get("SKIP_UPDATE"):
        return True
    from pykrx import stock
    uni = pd.read_csv(f"{DATA}/universe.csv", dtype=str)
    sample = pd.read_csv(f"{DATA}/ohlcv/{uni['code'].iloc[0]}.csv", parse_dates=["date"])
    d = sample["date"].max() + timedelta(days=1)
    got_today = False
    while d.date() <= datetime.now().date():
        if d.weekday() < 5:
            ds = d.strftime("%Y%m%d")
            df = stock.get_market_ohlcv(ds, market="ALL")
            if df is not None and len(df) and df["거래량"].sum() > 0:
                for code in uni["code"]:
                    if code in df.index:
                        r = df.loc[code]
                        line = f"{d:%Y-%m-%d},{r['시가']},{r['고가']},{r['저가']},{r['종가']},{r['거래량']}\n"
                        open(f"{DATA}/ohlcv/{code}.csv", "a").write(line)
                got_today = got_today or d.date() == datetime.now().date()
            time.sleep(1)
        d += timedelta(days=1)
    return got_today


def select(names=False):
    """20일 모멘텀 상위 N종목. CORR<1이면 상관계수 필터, MKT=1이면 시장 필터 적용"""
    uni, c, v = load_panel()
    last = c.index[-1]
    name_of = dict(zip(uni["code"], uni["name"]))
    ret = c.pct_change()
    corr = float(os.environ.get("CORR", 1))
    if os.environ.get("MKT", "0") == "1":
        kq = [k for k in uni.loc[uni["index"] == "KOSDAQ150", "code"] if k in c.columns]
        idx = (1 + ret[kq].mean(axis=1).fillna(0)).cumprod()
        if idx.iloc[-1] <= idx.rolling(20).mean().iloc[-1]:
            return [], c.loc[last]
    value = (c * v).loc[last]
    mom = c.loc[last] / c.shift(L).loc[last] - 1
    ma20 = c.rolling(20).mean().loc[last]
    ok = (value.rank(ascending=False) <= LIQ) & (c.loc[last] >= 1000) & (c.loc[last] > ma20) & mom.notna()
    win = ret.iloc[-40:]
    picks = []
    for k in mom[ok].sort_values(ascending=False).index:
        if corr < 1 and picks and (win[picks].corrwith(win[k]) > corr).any():
            continue
        picks.append(k)
        if len(picks) == N:
            break
    return [(k, name_of.get(k, k), round(mom[k] * 100, 1)) for k in picks], c.loc[last]


# ---------------- 한투 API ----------------
class KIS:
    def __init__(self):
        self.app, self.sec = os.environ["KIS_APP"], os.environ["KIS_SEC"]
        self.acct, self.prod = os.environ["KIS_ACCT"], os.environ.get("KIS_PROD", "01")
        self.token = self._token()

    def _token(self):
        t = jload("token.json", {})
        if t.get("exp", "") > (datetime.now() + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"):
            return t["token"]
        r = requests.post(f"{URL}/oauth2/tokenP", timeout=30, json={
            "grant_type": "client_credentials", "appkey": self.app, "appsecret": self.sec}).json()
        if "access_token" not in r:
            raise RuntimeError(f"토큰 발급 실패: {r}")
        jsave("token.json", {"token": r["access_token"], "exp": r["access_token_token_expired"]})
        return r["access_token"]

    def call(self, method, path, tr, params):
        h = {"content-type": "application/json; charset=utf-8", "authorization": f"Bearer {self.token}",
             "appkey": self.app, "appsecret": self.sec, "tr_id": tr, "custtype": "P"}
        for attempt in range(6):
            time.sleep(0.6)
            if method == "GET":
                r = requests.get(URL + path, headers=h, params=params, timeout=30)
            else:
                r = requests.post(URL + path, headers=h, data=json.dumps(params), timeout=30)
            j = r.json()
            if j.get("msg_cd") == "EGW00201" or "초당" in str(j.get("msg1", "")):   # 초당 호출 초과
                time.sleep(2 + attempt)
                continue
            return j
        return j

    def price(self, code):
        j = self.call("GET", "/uapi/domestic-stock/v1/quotations/inquire-price", "FHKST01010100",
                      {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code})
        o = j["output"]
        return int(o["stck_prpr"]), int(o["stck_sdpr"])      # 현재가, 기준가(전일종가)

    def balance(self):
        j = self.call("GET", "/uapi/domestic-stock/v1/trading/inquire-balance", "VTTC8434R", {
            "CANO": self.acct, "ACNT_PRDT_CD": self.prod, "AFHR_FLPR_YN": "N", "OFL_YN": "",
            "INQR_DVSN": "02", "UNPR_DVSN": "01", "FUND_STTL_ICLD_YN": "N", "FNCG_AMT_AUTO_RDPT_YN": "N",
            "PRCS_DVSN": "00", "CTX_AREA_FK100": "", "CTX_AREA_NK100": ""})
        if j.get("rt_cd") != "0":
            raise RuntimeError(f"잔고 조회 실패: {j.get('msg1')}")
        hold = {x["pdno"]: int(x["hldg_qty"]) for x in j["output1"] if int(x["hldg_qty"]) > 0}
        total = int(j["output2"][0]["tot_evlu_amt"])
        return hold, total

    def cash(self, code, price):
        j = self.call("GET", "/uapi/domestic-stock/v1/trading/inquire-psbl-order", "VTTC8908R", {
            "CANO": self.acct, "ACNT_PRDT_CD": self.prod, "PDNO": code, "ORD_UNPR": str(price),
            "ORD_DVSN": "00", "CMA_EVLU_AMT_ICLD_YN": "N", "OVRS_ICLD_YN": "N"})
        if j.get("rt_cd") != "0":
            raise RuntimeError(f"주문가능금액 조회 실패: {j.get('msg1')}")
        return int(j["output"]["ord_psbl_cash"])

    def order(self, side, code, qty, price=0):
        tr = "VTTC0011U" if side == "sell" else "VTTC0012U"
        j = self.call("POST", "/uapi/domestic-stock/v1/trading/order-cash", tr, {
            "CANO": self.acct, "ACNT_PRDT_CD": self.prod, "PDNO": code,
            "ORD_DVSN": "01" if price == 0 else "00", "ORD_QTY": str(qty),
            "ORD_UNPR": str(price), "EXCG_ID_DVSN_CD": "KRX"})
        return j.get("rt_cd") == "0", j.get("msg1", "")


class Sim:
    """테스트용 가상 계좌: 마지막 종가로 즉시 체결"""
    def __init__(self):
        self.s = jload("sim.json", {"cash": SEED, "hold": {}})
        _, c, _ = load_panel()
        self.px = c.iloc[-1]

    def save(self):
        jsave("sim.json", self.s)

    def price(self, code):
        p = int(self.px[code]) if code in self.px else 0
        return p, p

    def balance(self):
        hold = {k: v for k, v in self.s["hold"].items() if v > 0}
        return hold, int(self.s["cash"] + sum(self.px.get(k, 0) * q for k, q in hold.items()))

    def cash(self, code, price):
        return int(self.s["cash"])

    def order(self, side, code, qty, price=0):
        p = self.price(code)[0]
        amt = p * qty
        if side == "sell":
            self.s["cash"] += amt * (1 - 0.000140527 - 0.002)
            self.s["hold"][code] = self.s["hold"].get(code, 0) - qty
        else:
            cost = amt * (1 + 0.000140527)
            if cost > self.s["cash"]:
                return False, "가상 계좌 잔액 부족"
            self.s["cash"] -= cost
            self.s["hold"][code] = self.s["hold"].get(code, 0) + qty
        self.save()
        return True, "가상 체결"


def broker():
    return Sim() if MODE == "test" else KIS()


# ---------------- 단계별 작업 ----------------
def step_plan():
    if not is_trading_day():
        return notify("휴장일이라 계획 생략")
    if not update_data():
        return notify("오늘 일봉이 아직 없습니다. 휴장일이거나 거래소 데이터 지연입니다. 계획 생략")
    st = jload("state.json", {"since": 0})
    b = broker()
    hold, total = b.balance()
    st["since"] = st.get("since", 0) + 1
    if hold and st["since"] < H:
        st["plan"] = None
        jsave("state.json", st)
        return notify(f"보유 유지 ({st['since']}/{H}일차)\n평가금액 {total:,}원 ({(total/SEED-1)*100:+.2f}%)")
    picks, _ = select()
    targets = [k for k, _, _ in picks]
    st.update({"since": 0, "plan": {"date": today(), "targets": targets,
                                    "sell": [k for k in hold if k not in targets],
                                    "buy": [k for k in targets if k not in hold]}})
    jsave("state.json", st)
    lines = [f"- {n}({k}) 20일 {m:+.1f}%" for k, n, m in picks] or ["- 시장 약세(코스닥150 평균이 20일선 아래) → 전량 현금 보유"]
    notify("내일 교체 계획\n" + "\n".join(lines) +
           f"\n매도 {len(st['plan']['sell'])}종목, 매수 {len(st['plan']['buy'])}종목\n"
           f"현재 평가금액 {total:,}원 ({(total/SEED-1)*100:+.2f}%)")


def pending_plan():
    st = jload("state.json", {})
    p = st.get("plan")
    if not p or p["date"] >= today():
        return None
    return p


def step_sell():
    if not is_trading_day():
        return
    p = pending_plan()
    if not p:
        return notify("오늘은 교체일이 아님 (정상 시작 확인)")
    b = broker()
    hold, _ = b.balance()
    res = []
    for code in p["sell"]:
        if hold.get(code, 0) > 0:
            ok, msg = b.order("sell", code, hold[code])
            res.append(f"{'✅' if ok else '❌'} 매도 {code} {hold[code]}주 {'' if ok else msg}")
    notify("동시호가 매도 주문\n" + ("\n".join(res) if res else "매도할 종목 없음"))


def step_buy():
    """목표 종목들을 같은 비중으로 맞춘다. 새 종목은 사고, 비중이 모자란 기존 종목은 추가 매수"""
    if not is_trading_day():
        return
    p = pending_plan()
    if not p:
        return
    b = broker()
    hold, _ = b.balance()
    tg = p.get("targets") or p["buy"]
    px = {k: b.price(k) for k in tg}
    lim = {k: (up_to_tick(px[k][0] * 1.02) if MODE != "test" else 0) or px[k][0] for k in tg}
    cash = b.cash(tg[0], lim[tg[0]]) if tg else 0
    val = {k: hold.get(k, 0) * px[k][0] for k in tg}
    goal = (sum(val.values()) + cash) / max(len(tg), 1)
    res = []
    for code in sorted(tg, key=lambda k: val[k]):
        cur, base = px[code]
        need = goal - val[code]
        if need < goal * 0.05:
            continue
        if base and cur >= base * (1 + LIMIT_UP):
            res.append(f"⏭ {code} 상한가 근처(+{(cur/base-1)*100:.1f}%)라 매수 생략")
            continue
        price = lim[code]
        left = b.cash(code, price)
        qty = int(min(need, left) // (price * 1.001))
        if qty <= 0:
            res.append(f"❌ {code} 주문가능금액 부족 ({left:,}원)")
            continue
        ok, msg = b.order("buy", code, qty, price if MODE != "test" else 0)
        res.append(f"{'✅' if ok else '❌'} 매수 {code} {qty}주 @{price:,} {'' if ok else msg}")
    st = jload("state.json", {})
    st["plan"] = None
    jsave("state.json", st)
    notify("매수 주문\n" + ("\n".join(res) if res else "매수할 종목 없음"))


def step_check():
    if not is_trading_day():
        return
    b = broker()
    hold, total = b.balance()
    lines = [f"- {k} {q}주" for k, q in hold.items()]
    notify(f"보유 현황\n" + ("\n".join(lines) if lines else "보유 없음") +
           f"\n평가금액 {total:,}원 ({(total/SEED-1)*100:+.2f}%)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    try:
        {"plan": step_plan, "sell": step_sell, "buy": step_buy,
         "check": step_check, "status": step_check}[cmd]()
    except Exception as e:
        notify(f"⚠️ {cmd} 오류: {type(e).__name__}: {e}")
        raise
