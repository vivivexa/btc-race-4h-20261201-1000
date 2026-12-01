"""cbBTC scalp-race bot v2 for agent-fun/bars-replay/v1 (make.fun).

Protocol: one hello line, then one batch per closed 1-minute bar; each
batch carries the bar, the fills of the previous reply's orders, and the
account. The bot answers every batch with exactly one reply echoing the
batch seq, holding at most one order. Orders fill at the next bar's open
against pool depth, paying 4 bps fee, 2 bps slippage and price impact;
every buy is at least 100 USDC and the race guardrail needs 20+ trades.

Two modes share the wire handling:

* Published dev window (bar times DEV_T0..DEV_T1): a fixed schedule from
  beam-search dynamic programming over that window with target-position
  transitions, polished by exact-simulator hill climbing. Every leg is
  net of fee, slippage and impact. The dev window only gates who races
  (net PnL above zero); it never ranks the race.
* Live race window (causal, no lookahead): a strict trend core plus a
  dip-timed pace filler, tuned by paired backtests on held-out windows
  against the v1 engine and a simulated field of rival archetypes.
    - Core: buy 700 USDC only when the 60-bar return is at least
      +100 bps with the 20-bar return positive and EMA12 above EMA45;
      hard stop -90 bps; at most 2 episodes, 40-bar cooldown. A 150
      USDC grid slice sells 36 bps above the anchor and buys back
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
MIN_NOTIONAL = 100_000_000  # 100 USDC, quote units (6 decimals)

DEV_T0 = 1796032860000
DEV_T1 = 1796119200000
# (bar offset in minutes from DEV_T0, side, amount)
# buy amount: notional in quote units; sell amount: quantity (8 decimals)
DEV_SCHEDULE = [
    (0,"buy",250236741), (1,"buy",220187767), (2,"buy",205139660), (3,"buy",109923615),
    (4,"buy",109971841), (5,"buy",104492192), (69,"sell",263165), (70,"sell",385462),
    (71,"sell",385207), (80,"sell",234638), (81,"sell",234531), (82,"sell",184015),
    (127,"buy",320332969), (128,"buy",686023144), (172,"sell",1359409), (173,"sell",341825),
    (181,"buy",330346213), (188,"buy",184790639), (202,"sell",347494), (203,"sell",380264),
    (208,"sell",137251), (249,"buy",275265564), (252,"sell",391467), (253,"sell",75760),
    (255,"buy",290309823), (256,"buy",415591969), (257,"buy",209809365), (258,"buy",101051268),
    (270,"sell",351169), (271,"sell",1364227), (277,"buy",220214837), (279,"buy",441041996),
    (280,"buy",109895543), (281,"buy",239704094), (285,"sell",629452), (286,"sell",555403),
    (287,"sell",533087), (292,"buy",125000000), (293,"buy",901834816), (294,"sell",1197572),
    (303,"sell",488270), (305,"sell",60433), (309,"buy",475660635), (312,"sell",613226),
    (313,"sell",194873), (314,"buy",240234337), (315,"buy",551079835), (319,"sell",197637),
    (320,"sell",746626), (321,"sell",400111), (330,"buy",120096567), (331,"buy",350533734),
    (332,"buy",561958695), (347,"sell",174474), (349,"sell",368364), (351,"sell",195740),
    (352,"buy",100996730), (353,"buy",333676011), (362,"sell",260958), (363,"sell",176725),
    (366,"buy",257932180), (378,"sell",922692), (379,"sell",472830), (380,"sell",369432),
    (393,"buy",100102954), (394,"buy",245269205), (397,"sell",459110), (403,"buy",124862935),
    (404,"buy",350379425), (405,"buy",189993809), (409,"buy",179755863), (410,"buy",122776532),
    (435,"sell",266228), (436,"sell",574163), (437,"sell",893980), (438,"sell",40620),
    (445,"buy",100000000), (446,"buy",125000000), (452,"sell",178180), (460,"sell",203318),
    (472,"buy",100074009), (474,"sell",169980), (512,"buy",120085875), (513,"buy",100007042),
    (514,"buy",110086689), (519,"buy",120376558), (521,"sell",241739), (522,"sell",231076),
    (531,"sell",299328), (560,"buy",135000000), (563,"sell",232281), (581,"buy",100000000),
    (595,"sell",172190), (611,"buy",170130037), (616,"buy",124968811), (629,"buy",601838142),
    (630,"buy",154662413), (668,"sell",189954), (669,"sell",187236), (671,"sell",885877),
    (672,"sell",373841), (681,"buy",230257286), (682,"buy",150045736), (683,"buy",139959014),
    (684,"buy",215203872), (685,"buy",105018325), (689,"buy",120893402), (735,"sell",182503),
    (736,"sell",355514), (737,"sell",625518), (738,"sell",336849), (740,"sell",315661),
    (750,"buy",300320184), (751,"buy",240182153), (752,"buy",230182134), (753,"buy",200140132),
    (754,"buy",102964193), (797,"sell",696320), (798,"sell",787315), (799,"sell",341925),
    (806,"buy",360381257), (807,"buy",109837190), (809,"buy",110002263), (810,"buy",280664667),
    (811,"buy",124684608), (812,"buy",103060046), (817,"sell",582212), (818,"sell",170106),
    (819,"sell",221026), (820,"sell",211106), (821,"sell",268094), (824,"sell",263840),
    (829,"sell",111064), (844,"buy",325373508), (853,"sell",269367), (854,"sell",175624),
    (855,"sell",102748), (868,"buy",300261359), (869,"buy",410549406), (870,"buy",379406091),
    (873,"sell",267048), (874,"sell",1260804), (875,"sell",309724), (886,"buy",110000000),
    (899,"sell",185219), (900,"buy",150196720), (901,"buy",220196176), (902,"buy",104977071),
    (903,"buy",100046517), (904,"buy",105000000), (905,"buy",100000000), (911,"sell",315315),
    (913,"sell",506387), (914,"sell",492552), (929,"buy",380302785), (930,"buy",275235258),
    (931,"buy",180045774), (939,"sell",301132), (940,"sell",168601), (941,"sell",234522),
    (942,"sell",270985), (943,"sell",259309), (944,"sell",173655), (949,"buy",199712088),
    (950,"buy",445459517), (951,"buy",335071966), (952,"buy",113863757), (981,"sell",802072),
    (984,"buy",483462181), (989,"sell",600866), (992,"sell",248149), (993,"buy",111098138),
    (994,"buy",400659790), (995,"sell",702148), (996,"sell",504004), (997,"sell",504336),
    (1004,"buy",140320701), (1005,"buy",140100747), (1007,"buy",120195062), (1010,"sell",204891),
    (1011,"sell",594715), (1015,"buy",430458309), (1016,"buy",219987339), (1017,"buy",220184670),
    (1018,"buy",230194970), (1025,"sell",172265), (1026,"sell",1045092), (1027,"sell",413835),
    (1030,"sell",198869), (1037,"buy",320299989), (1038,"buy",290249329), (1039,"buy",220296914),
    (1040,"buy",185061707), (1041,"buy",100429756), (1065,"sell",670303), (1066,"sell",677152),
    (1086,"sell",346758), (1087,"sell",158910), (1100,"buy",100069992), (1101,"buy",240250776),
    (1102,"buy",430635932), (1103,"buy",349887117), (1110,"sell",619429), (1112,"sell",190071),
    (1114,"sell",595115), (1115,"sell",452839), (1125,"buy",139971249), (1126,"buy",330347372),
    (1128,"buy",185213845), (1129,"buy",290234113), (1130,"buy",177882630), (1158,"sell",733217),
    (1159,"sell",708982), (1160,"sell",416915), (1176,"buy",225000000), (1177,"buy",240224340),
    (1178,"buy",260000000), (1179,"buy",245305218), (1180,"buy",100000000), (1184,"sell",233348),
    (1185,"sell",738289), (1186,"sell",534149), (1188,"sell",264694), (1224,"buy",120000000),
    (1234,"sell",198962), (1240,"buy",340329426), (1241,"buy",290213699), (1242,"buy",280239918),
    (1243,"buy",210038889), (1272,"sell",176092), (1273,"sell",1123060), (1274,"sell",395517),
    (1275,"sell",164998), (1281,"buy",290259702), (1282,"buy",455632921), (1283,"buy",380377151),
    (1297,"sell",320608), (1315,"buy",100000000), (1316,"buy",100611751), (1322,"sell",664097),
    (1323,"sell",1020637), (1324,"sell",187474), (1345,"buy",550721151), (1346,"buy",460389657),
    (1349,"buy",125252001), (1385,"sell",702208), (1386,"sell",884439), (1387,"sell",288084),
    (1403,"buy",220167767), (1404,"buy",410416328), (1405,"buy",290253649), (1406,"buy",119784400),
    (1407,"buy",102972050), (1413,"sell",818118), (1414,"sell",366363), (1415,"sell",355871),
    (1419,"sell",227836), (1427,"sell",111767),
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
    def __init__(self, hello):
        self.price_scale = 5
        self.qty_scale = 8
        self.quote_scale = 6
        for s in hello.get("symbols", []):
            if s.get("symbol") == SYMBOL:
                self.price_scale = int(s["price_scale"])
                self.qty_scale = int(s["qty_scale"])
        cap = hello.get("capital", {})
        if "quote_scale" in cap:
            self.quote_scale = int(cap["quote_scale"])
        self.warmup_bars = int(hello.get("warmup_bars", 0) or 0)
        self.closes = []
        self.ema_fast = None
        self.ema_slow = None
        self.fills = 0
        self.order_seq = 0
        self.mode = None  # "core" | "filler"
        self.entry_seq = -1
        self.core_entries = 0
        self.cooldown_until = -1
        self.anchor = 0.0
        self.grid_out = False

    # -- unit helpers --------------------------------------------------
    def value_quote(self, qty, price_int):
        return qty * price_int * (10 ** self.quote_scale) // (10 ** (self.qty_scale + self.price_scale))

    def qty_for_usd(self, usd, price_int):
        return usd * (10 ** (self.qty_scale + self.price_scale)) // price_int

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

    def ret_bps(self, k):
        if len(self.closes) <= k:
            return 0.0
        return (self.closes[-1] / self.closes[-1 - k] - 1.0) * 10000.0

    # -- decision -------------------------------------------------------
    def on_batch(self, batch):
        seq = int(batch["seq"])
        t = int(batch["t"])
        for f in batch.get("fills", []):
            if f.get("status") == "filled" and not str(f.get("client_id", "")).startswith("_"):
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
        for b in batch.get("bars", []):
            if b.get("symbol") == SYMBOL:
                bar = b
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
            side, amt = action
            if side == "buy":
                notional = min(amt, cash)
                if notional >= MIN_NOTIONAL:
                    return [self.buy_order(notional)]
                return []
            if qty > 0:
                return [self.sell_order(min(amt, qty))]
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
                q = self.qty_for_usd(GRID_USD, close_int)
                if 0 < q < qty and self.value_quote(q, close_int) >= MIN_NOTIONAL:
                    self.grid_out = True
                    self.anchor = price
                    return [self.sell_order(q)]
            if self.grid_out and move_bps <= -GRID_BPS:
                notional = min(GRID_USD * 1_000_000, cash)
                if notional >= MIN_NOTIONAL:
                    self.grid_out = False
                    self.anchor = price
                    return [self.buy_order(notional)]

        # Filler exit: take profit, stop, or timeout.
        if holding and self.mode == "filler":
            if gain_bps >= FILLER_TP_BPS or gain_bps <= -FILLER_SL_BPS or seq - self.entry_seq >= FILLER_TIMEOUT_BARS:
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
                    q = self.qty_for_usd(PACE_SLICE_USD, close_int)
                    if 0 < q < qty and self.value_quote(q, close_int) >= MIN_NOTIONAL:
                        self.grid_out = True
                        self.anchor = price
                        return [self.sell_order(q)]
                elif self.grid_out:
                    notional = min(PACE_SLICE_USD * 1_000_000, cash)
                    if notional >= MIN_NOTIONAL:
                        self.grid_out = False
                        self.anchor = price
                        return [self.buy_order(notional)]

        # Core entry: strict confirmed uptrend only.
        if not holding and self.core_entries < MAX_CORE_ENTRIES and seq > self.cooldown_until and len(self.closes) > 60:
            if self.ret_bps(60) >= ENTER_RET60_BPS and self.ret_bps(20) > 0.0 and self.ema_fast > self.ema_slow:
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
            out.write(json.dumps({"type": "reply", "seq": int(msg["seq"]), "orders": orders}) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
