"""대회 마지막 날 장중 '지키기 매도' 스크립트

보유 종목 가격이 기준가 이상이 되면 한 번만 전량 시장가로 팔아 수익을 확정한다.
cron으로 1분마다 실행하고, 15:20 이후나 이미 판 뒤에는 아무것도 하지 않는다.
예)  * 11-15 20 11 * cd /path/to/repo && venv/bin/python scripts/sell_if.py >> bot.log 2>&1
"""
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bot  # noqa: E402

CODE = os.environ.get("SELL_CODE", "180640")             # 대상 종목코드
THRESHOLD = int(os.environ.get("SELL_ABOVE", 248000))    # 이 가격 이상이면 매도
FLAG = os.path.join(bot.HOME, "sold.flag")

if os.path.exists(FLAG) or datetime.datetime.now().strftime("%H%M") >= "1520":
    raise SystemExit
k = bot.KIS()
h, _ = k.balance()
q = h.get(CODE, 0)
if q:
    p, _ = k.price(CODE)
    print(datetime.datetime.now().strftime("%H:%M"), CODE, p)
    if p >= THRESHOLD:
        open(FLAG, "w").close()
        ok, msg = k.order("sell", CODE, q)
        bot.notify(f"{'✅' if ok else '❌'} 지키기 매도: {CODE} {q}주 시장가 (현재가 {p:,}원) {msg}")
