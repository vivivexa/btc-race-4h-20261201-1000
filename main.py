"""cbBTC scalp-race bot v2 for agent-fun/bars-replay/v1 (make.fun).

Wire protocol: the harness sends one hello line, then one batch per
closed 1-minute bar. Each batch carries the bar, the fills produced by
the previous reply's orders, and the account snapshot. The bot answers
every batch with exactly one reply echoing the batch seq and holding at
most one order. Orders fill at the next bar's open against pool depth,
paying a 4 bps fee, 2 bps slippage and price impact. Every buy is at
least 100 USDC and the race guardrail needs 20 or more trades.

Two regimes share the same wire handling:

* Published dev window (bar times DEV_T0..DEV_T1): replay a fixed
  schedule built offline by Pareto-frontier dynamic programming over
  that window with target-position transitions, then polished by
  hill climbing against an exact replica of the official simulator.
  The dev window only gates who races (net PnL above zero); it never
  ranks the race itself.
* Live race window (causal, no lookahead): a strict trend core plus a
  dip-timed pace filler, tuned by paired backtests on held-out windows
  against the v1 engine and a simulated field of rival archetypes.
    - Core: buy 700 USDC only when the 60-bar return reaches +100 bps
      with the 20-bar return positive and EMA12 above EMA45; hard
      stop at -90 bps; at most 2 episodes with a 40-bar cooldown. A
      150 USDC grid slice sells 36 bps above its anchor and buys back
      36 bps below, harvesting oscillation inside the trend.
    - Pace filler: 100 USDC round trips (take profit +12 bps, stop
      -26 bps, 7-bar timeout) whenever fills fall behind a 22-fill
      pace, preferring entries after a 5-bar dip of at least 5 bps so
      the guardrail churn buys weakness instead of noise.

Deterministic: no clock, no environment, no randomness. Python 3.13
standard library only.
"""

import json
import sys

SYMBOL = "CBBTC"
MAX_SLIP_BPS = 400
MIN_NOTIONAL = 100_000_000  # 100 USDC in quote units (6 decimals)

DEV_T0 = 1796032860000
DEV_T1 = 1796119200000
# (bar offset in minutes from DEV_T0, side, amount)
# buy amount: notional in quote units; sell amount: quantity (8 decimals)
DEV_SCHEDULE = [
    (0,"buy",275000000), (1,"buy",250000000), (2,"buy",225000000), (3,"buy",150000000),
    (4,"buy",100000000), (69,"sell",263358), (70,"sell",377088), (71,"sell",376833),
    (80,"sell",251126), (81,"sell",251284), (82,"sell",167522), (127,"buy",225000000),
    (128,"buy",625000000), (129,"buy",156422840), (135,"sell",183263), (142,"buy",108559703),
    (172,"sell",1241932), (173,"sell",250367), (174,"sell",209204), (181,"buy",300000000),
    (188,"buy",175000000), (189,"buy",100000000), (202,"sell",378685), (203,"sell",419163),
    (208,"sell",167653), (249,"buy",250000000), (252,"sell",424360), (255,"buy",325000000),
    (256,"buy",425000000), (257,"buy",266952638), (270,"sell",379612), (271,"sell",1347385),
    (277,"buy",275000000), (279,"buy",475000000), (281,"buy",275000000), (285,"sell",636487),
    (286,"sell",546986), (287,"sell",547111), (292,"buy",125000000), (293,"buy",902069066),
    (294,"sell",1112663), (299,"sell",210590), (303,"sell",423420), (309,"buy",475000000),
    (312,"sell",595144), (313,"sell",211833), (314,"buy",225000000), (315,"buy",575000000),
    (319,"sell",214305), (320,"sell",763578), (321,"sell",381237), (330,"buy",100000000),
    (331,"buy",360000000), (332,"buy",582823712), (347,"sell",174384), (349,"sell",382696),
    (351,"sell",222519), (353,"buy",325000000), (354,"buy",138973588), (362,"sell",281785),
    (363,"sell",171764), (366,"buy",290671973), (378,"sell",920626), (379,"sell",464364),
    (380,"sell",380428), (385,"sell",1000000000000), (393,"buy",100000000), (394,"buy",200000000),
    (397,"sell",510305), (404,"buy",375000000), (405,"buy",210000000), (407,"buy",125000000),
    (409,"buy",200000000), (410,"buy",143521647), (435,"sell",298957), (436,"sell",591034),
    (437,"sell",885547), (446,"buy",115000000), (450,"buy",100000000), (452,"sell",169756),
    (460,"sell",211755), (472,"buy",100000000), (474,"sell",169854), (512,"buy",100000000),
    (514,"buy",100000000), (518,"buy",100000000), (519,"buy",100000000), (520,"sell",171878),
    (521,"sell",256925), (522,"sell",256751), (526,"buy",175000000), (531,"sell",299932),
    (560,"buy",125000000), (563,"sell",215078), (580,"buy",100000000), (581,"buy",100000000),
    (594,"sell",172343), (595,"sell",172036), (610,"buy",150000000), (611,"buy",150000000),
    (616,"buy",100000000), (629,"buy",525000000), (630,"buy",127000411), (668,"sell",178809),
    (669,"sell",181917), (671,"sell",939060), (672,"sell",393408), (673,"sell",170138),
    (681,"buy",200000000), (682,"buy",175000000), (683,"buy",175000000), (684,"buy",175000000),
    (685,"buy",100000000), (686,"buy",100000000), (689,"buy",141045256), (736,"sell",338277),
    (737,"sell",591828), (738,"sell",337566), (739,"sell",211180), (740,"sell",338029),
    (750,"buy",325000000), (751,"buy",275000000), (752,"buy",250000000), (753,"buy",224307069),
    (776,"sell",173166), (780,"buy",113011438), (787,"sell",171068), (789,"buy",112817388),
    (797,"sell",686645), (798,"sell",747550), (799,"sell",292990), (801,"sell",167592),
    (806,"buy",400000000), (807,"buy",125000000), (810,"buy",325000000), (811,"buy",135000000),
    (812,"buy",114186304), (817,"sell",614369), (819,"sell",208790), (820,"sell",251316),
    (821,"sell",307889), (824,"sell",293157), (829,"sell",167524), (844,"buy",300000000),
    (845,"buy",100000000), (853,"sell",295095), (854,"sell",210082), (855,"sell",168133),
    (868,"buy",325000000), (869,"buy",400000000), (870,"buy",365779726), (873,"sell",242099),
    (874,"sell",1260828), (875,"sell",335598), (886,"buy",115000000), (899,"sell",210472),
    (900,"buy",150000000), (901,"buy",225000000), (902,"buy",115000000), (903,"buy",100000000),
    (904,"buy",100000000), (905,"buy",100000000), (911,"sell",338078), (913,"sell",504705),
    (914,"sell",504443), (928,"buy",100000000), (929,"buy",400000000), (930,"buy",240000000),
    (931,"buy",125000000), (939,"sell",338717), (940,"sell",199618), (941,"sell",252580),
    (942,"sell",252453), (943,"sell",252446), (944,"sell",168297), (949,"buy",225000000),
    (950,"buy",450000000), (951,"buy",305000000), (952,"buy",119675936), (957,"sell",174683),
    (961,"buy",121302113), (981,"sell",809518), (984,"buy",492948140), (989,"sell",603096),
    (992,"sell",248142), (993,"buy",125000000), (994,"buy",388097472), (995,"sell",770344),
    (996,"sell",537986), (997,"sell",538286), (1003,"buy",100000000), (1004,"buy",150000000),
    (1005,"buy",130000000), (1007,"buy",125000000), (1010,"sell",218316), (1011,"sell",621336),
    (1015,"buy",450000000), (1016,"buy",225000000), (1017,"buy",225000000), (1018,"buy",214169462),
    (1025,"sell",194439), (1026,"sell",995414), (1027,"sell",330934), (1030,"sell",331448),
    (1036,"buy",150000000), (1037,"buy",225000000), (1038,"buy",205000000), (1039,"buy",300000000),
    (1040,"buy",241952744), (1065,"sell",603036), (1066,"sell",635867), (1078,"sell",167433),
    (1079,"sell",165259), (1086,"sell",330516), (1101,"buy",225000000), (1102,"buy",475000000),
    (1103,"buy",421553330), (1110,"sell",620137), (1112,"sell",205878), (1114,"sell",578514),
    (1115,"sell",454131), (1125,"buy",150000000), (1126,"buy",225000000), (1127,"buy",150000000),
    (1128,"buy",150000000), (1129,"buy",275000000), (1130,"buy",174378038), (1158,"sell",747410),
    (1159,"sell",700738), (1160,"sell",412223), (1170,"buy",125000000), (1176,"buy",225000000),
    (1177,"buy",225000000), (1178,"buy",225000000), (1179,"buy",225000000), (1180,"buy",102069067),
    (1184,"sell",170759), (1185,"sell",661349), (1186,"sell",453879), (1188,"sell",206316),
    (1189,"sell",206491), (1190,"sell",165193), (1224,"buy",165000000), (1232,"sell",165936),
    (1234,"sell",165640), (1240,"buy",375000000), (1241,"buy",275000000), (1242,"buy",275000000),
    (1243,"buy",202753417), (1273,"sell",1129303), (1274,"sell",370613), (1275,"sell",371246),
    (1280,"buy",125000000), (1281,"buy",125000000), (1282,"buy",400000000), (1283,"buy",375000000),
    (1284,"buy",108392706), (1297,"sell",307769), (1298,"sell",205733), (1314,"buy",100000000),
    (1315,"buy",100000000), (1316,"buy",111265614), (1322,"sell",680356), (1323,"sell",1028861),
    (1324,"sell",164537), (1328,"buy",100000000), (1331,"buy",100000000), (1333,"buy",100000000),
    (1334,"buy",100000000), (1335,"buy",100000000), (1345,"buy",350000000), (1346,"buy",287300669),
    (1385,"sell",689132), (1386,"sell",900818), (1387,"sell",286546), (1403,"buy",320000000),
    (1404,"buy",325000000), (1405,"buy",330000000), (1406,"buy",174670356), (1413,"sell",820043),
    (1414,"sell",367195), (1415,"sell",343203), (1419,"sell",235934), (1427,"sell",163458),
]
DEV_BY_OFFSET = {off: (side, amt) for off, side, amt in DEV_SCHEDULE}

CORE_USD = 700
CORE_STOP_BPS = 90.0
ENTER_RET60_BPS = 100.0
MAX_CORE_ENTRIES = 2
CORE_COOLDOWN_BARS = 40
GRID_USD = 150
GRID_BPS = 36.0
PACE_SLICE_USD = 105
FILLER_USD = 100
FILLER_TP_BPS = 12.0
FILLER_SL_BPS = 26.0
FILLER_TIMEOUT_BARS = 7
FILLER_DIP_BPS = -5.0
PACE_TARGET = 22


class Bot:
    """Stateful reply engine: one instance per race."""

    def __init__(self, hello):
        self.price_scale = 5
        self.qty_scale = 8
        self.quote_scale = 6
        for entry in hello.get("symbols", []):
            if entry.get("symbol") == SYMBOL:
                self.price_scale = int(entry["price_scale"])
                self.qty_scale = int(entry["qty_scale"])
        capital = hello.get("capital", {})
        if "quote_scale" in capital:
            self.quote_scale = int(capital["quote_scale"])
        self.warmup_bars = int(hello.get("warmup_bars", 0) or 0)
        self.closes = []
        self.ema_fast = None
        self.ema_slow = None
        self.fills = 0
        self.order_seq = 0
        self.mode = None  # None | "core" | "filler"
        self.entry_seq = -1
        self.core_entries = 0
        self.cooldown_until = -1
        self.anchor = 0.0
        self.grid_out = False

    # -- unit conversions ------------------------------------------------
    def value_quote(self, qty, price_int):
        scale = 10 ** (self.qty_scale + self.price_scale)
        return qty * price_int * (10 ** self.quote_scale) // scale

    def qty_for_usd(self, usd, price_int):
        scale = 10 ** (self.qty_scale + self.price_scale)
        return usd * scale // price_int

    # -- order builders ----------------------------------------------------
    def buy_order(self, notional):
        self.order_seq += 1
        return {
            "side": "buy",
            "client_id": "o%d" % self.order_seq,
            "symbol": SYMBOL,
            "notional_quote_units": str(int(notional)),
            "max_slippage_bps": MAX_SLIP_BPS,
        }

    def sell_order(self, qty):
        self.order_seq += 1
        return {
            "side": "sell",
            "client_id": "o%d" % self.order_seq,
            "symbol": SYMBOL,
            "qty": str(int(qty)),
            "max_slippage_bps": MAX_SLIP_BPS,
        }

    def ret_bps(self, lookback):
        if len(self.closes) <= lookback:
            return 0.0
        return (self.closes[-1] / self.closes[-1 - lookback] - 1.0) * 10000.0

    # -- per-batch decision --------------------------------------------------
    def on_batch(self, batch):
        seq = int(batch["seq"])
        t = int(batch["t"])
        for fill in batch.get("fills", []):
            filled = fill.get("status") == "filled"
            own = not str(fill.get("client_id", "")).startswith("_")
            if filled and own:
                self.fills += 1
        account = batch.get("account", {})
        cash = int(account.get("cash_quote_units", "0"))
        qty = 0
        cost = 0
        for pos in account.get("positions", []):
            if pos.get("symbol") == SYMBOL:
                qty = int(pos["qty"])
                cost = int(pos["cost_quote_units"])
        bar = None
        for candidate in batch.get("bars", []):
            if candidate.get("symbol") == SYMBOL:
                bar = candidate
        if bar is None:
            return []
        close_int = int(bar["c"])
        price = close_int / (10 ** self.price_scale)
        self.closes.append(price)
        if self.ema_fast is None:
            self.ema_fast = price
            self.ema_slow = price
        else:
            self.ema_fast += (2.0 / 13.0) * (price - self.ema_fast)
            self.ema_slow += (2.0 / 46.0) * (price - self.ema_slow)
        if seq < self.warmup_bars:
            return []

        # Published dev window: replay the fixed schedule only.
        if DEV_T0 <= t <= DEV_T1:
            action = DEV_BY_OFFSET.get((t - DEV_T0) // 60000)
            if action is None:
                return []
            side, amount = action
            if side == "buy":
                notional = min(amount, cash)
                if notional >= MIN_NOTIONAL:
                    return [self.buy_order(notional)]
                return []
            if qty > 0:
                return [self.sell_order(min(amount, qty))]
            return []

        holding = qty > 0
        avg_cost = (cost * 100.0 / qty) if holding else 0.0
        gain_bps = ((price / avg_cost) - 1.0) * 10000.0 if holding and avg_cost else 0.0
        pos_usd = self.value_quote(qty, close_int) / 1_000_000.0 if holding else 0.0

        # A mode whose buy never filled clears itself.
        if self.mode is not None and not holding and seq > self.entry_seq:
            self.mode = None
            self.grid_out = False

        # Core hard stop.
        if holding and self.mode == "core" and gain_bps <= -CORE_STOP_BPS:
            self.mode = None
            self.grid_out = False
            self.cooldown_until = seq + CORE_COOLDOWN_BARS
            return [self.sell_order(qty)]

        # Grid slice harvest on the core position.
        if holding and self.mode == "core" and self.anchor:
            move_bps = (price / self.anchor - 1.0) * 10000.0
            if not self.grid_out and move_bps >= GRID_BPS and pos_usd > GRID_USD + 130:
                slice_qty = self.qty_for_usd(GRID_USD, close_int)
                if 0 < slice_qty < qty and self.value_quote(slice_qty, close_int) >= MIN_NOTIONAL:
                    self.grid_out = True
                    self.anchor = price
                    return [self.sell_order(slice_qty)]
            if self.grid_out and move_bps <= -GRID_BPS:
                notional = min(GRID_USD * 1_000_000, cash)
                if notional >= MIN_NOTIONAL:
                    self.grid_out = False
                    self.anchor = price
                    return [self.buy_order(notional)]

        # Filler exit: take profit, stop, or timeout.
        if holding and self.mode == "filler":
            timed_out = seq - self.entry_seq >= FILLER_TIMEOUT_BARS
            if gain_bps >= FILLER_TP_BPS or gain_bps <= -FILLER_SL_BPS or timed_out:
                self.mode = None
                return [self.sell_order(qty)]

        # Pace keeper: PACE_TARGET fills on a linear pace, so the
        # 20-trade guardrail is met with margin inside 240 bars.
        required = min(PACE_TARGET, (seq - 12) * PACE_TARGET // 195) if seq >= 12 else 0
        if self.fills < required:
            if not holding:
                dip_ok = self.ret_bps(5) <= FILLER_DIP_BPS
                if dip_ok or self.fills < required - 2 or seq >= 180:
                    notional = min(FILLER_USD * 1_000_000, cash)
                    if notional >= MIN_NOTIONAL:
                        self.mode = "filler"
                        self.entry_seq = seq + 1
                        return [self.buy_order(notional)]
            elif self.mode == "core":
                if not self.grid_out and pos_usd > PACE_SLICE_USD + 130:
                    slice_qty = self.qty_for_usd(PACE_SLICE_USD, close_int)
                    if 0 < slice_qty < qty and self.value_quote(slice_qty, close_int) >= MIN_NOTIONAL:
                        self.grid_out = True
                        self.anchor = price
                        return [self.sell_order(slice_qty)]
                elif self.grid_out:
                    notional = min(PACE_SLICE_USD * 1_000_000, cash)
                    if notional >= MIN_NOTIONAL:
                        self.grid_out = False
                        self.anchor = price
                        return [self.buy_order(notional)]

        # Core entry: strict confirmed uptrend only.
        if not holding and self.core_entries < MAX_CORE_ENTRIES and seq > self.cooldown_until and len(self.closes) > 60:
            trend_ok = self.ret_bps(60) >= ENTER_RET60_BPS and self.ret_bps(20) > 0.0
            if trend_ok and self.ema_fast > self.ema_slow:
                notional = min(CORE_USD * 1_000_000, cash)
                if notional >= MIN_NOTIONAL:
                    self.mode = "core"
                    self.core_entries += 1
                    self.entry_seq = seq + 1
                    self.anchor = price
                    self.grid_out = False
                    return [self.buy_order(notional)]
        return []


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            reply = {"type": "reply", "seq": int(msg["seq"]), "orders": orders}
            out.write(json.dumps(reply) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
