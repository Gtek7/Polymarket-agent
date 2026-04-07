STATE_FILE = Path("/app/data/agent_state.json")
# and in the logging setup:
logging.FileHandler("/app/data/agent.log")
"""
Polymarket Autonomous Trading Agent
- Research-based probability estimation
- Copy trading of top wallet winners
- Kelly Criterion position sizing
- Full performance tracking

Install:
    pip install claude-agent-sdk aiohttp py-clob-client python-dotenv

.env keys:
    ANTHROPIC_API_KEY
    POLY_API_KEY, POLY_API_SECRET, POLY_API_PASSPHRASE
    POLY_PRIVATE_KEY
    MAX_PORTFOLIO_USD          (default 100)
    MAX_POSITION_PCT           (default 0.05 = 5% per trade)
    SCAN_INTERVAL_SECONDS      (default 600 = 10 min)
    TOP_WALLETS_COUNT          (default 20)
    MIN_MARKET_VOLUME          (default 10000)
"""

import asyncio
import json
import logging
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path

from dotenv import load_dotenv
from claude_agent_sdk import query, ClaudeAgentOptions, tool, create_sdk_mcp_server

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
MAX_PORTFOLIO_USD   = float(os.getenv("MAX_PORTFOLIO_USD", "100"))
MAX_POSITION_PCT    = float(os.getenv("MAX_POSITION_PCT", "0.05"))   # 5% per trade
SCAN_INTERVAL       = int(os.getenv("SCAN_INTERVAL_SECONDS", "600"))
TOP_WALLETS_COUNT   = int(os.getenv("TOP_WALLETS_COUNT", "20"))
MIN_MARKET_VOLUME   = float(os.getenv("MIN_MARKET_VOLUME", "10000"))
POLY_API_KEY        = os.getenv("POLY_API_KEY", "")
POLY_API_SECRET     = os.getenv("POLY_API_SECRET", "")
POLY_PASSPHRASE     = os.getenv("POLY_API_PASSPHRASE", "")
POLY_PRIVATE_KEY    = os.getenv("POLY_PRIVATE_KEY", "")

STATE_FILE = Path("agent_state.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("agent.log"), logging.StreamHandler()],
)
log = logging.getLogger("poly-agent")


# ══════════════════════════════════════════════════════════════════════════════
#  STATE MANAGER
# ══════════════════════════════════════════════════════════════════════════════

def create_state_manager():
    def _load():
        if STATE_FILE.exists():
            return json.loads(STATE_FILE.read_text())
        return {
            "positions": {},
            "trades": [],
            "top_wallets": {},          # wallet_address -> stats
            "category_exposure": {},    # category -> total_usd
            "total_invested": 0.0,
            "total_pnl": 0.0,
            "win_count": 0,
            "loss_count": 0,
            "losing_streak": 0,
        }

    _state = _load()

    def _save():
        STATE_FILE.write_text(json.dumps(_state, indent=2, default=str))

    def get_portfolio_snapshot():
        total_exposure = sum(p["cost"] for p in _state["positions"].values())
        win_rate = 0.0
        total_closed = _state["win_count"] + _state["loss_count"]
        if total_closed > 0:
            win_rate = _state["win_count"] / total_closed

        return {
            "total_exposure_usd":  total_exposure,
            "available_usd":       max(0, MAX_PORTFOLIO_USD - total_exposure),
            "max_portfolio_usd":   MAX_PORTFOLIO_USD,
            "max_position_usd":    MAX_PORTFOLIO_USD * MAX_POSITION_PCT,
            "open_positions":      len(_state["positions"]),
            "total_trades":        len(_state["trades"]),
            "total_pnl":           _state["total_pnl"],
            "win_rate":            round(win_rate, 3),
            "losing_streak":       _state["losing_streak"],
            "category_exposure":   dict(_state["category_exposure"]),
            "positions":           dict(_state["positions"]),
        }

    def update_top_wallets(wallets: list):
        """Store top wallet stats for copy-trade reference."""
        for w in wallets:
            addr = w.get("address")
            if addr:
                _state["top_wallets"][addr] = {
                    "roi_90d":       w.get("roi_90d", 0),
                    "win_rate":      w.get("win_rate", 0),
                    "trade_count":   w.get("trade_count", 0),
                    "avg_position":  w.get("avg_position_pct", 0),
                    "categories":    w.get("best_categories", []),
                    "updated_at":    datetime.now(timezone.utc).isoformat(),
                }
        _save()

    def get_top_wallets():
        return dict(_state["top_wallets"])

    def record_trade(
        market_id, token_id, outcome, side, amount_usd, price,
        category, reasoning, copied_wallets, edge_estimate
    ):
        trade = {
            "timestamp":      datetime.now(timezone.utc).isoformat(),
            "market_id":      market_id,
            "token_id":       token_id,
            "outcome":        outcome,
            "side":           side,
            "amount_usd":     amount_usd,
            "price":          price,
            "category":       category,
            "reasoning":      reasoning,
            "copied_wallets": copied_wallets,
            "edge_estimate":  edge_estimate,
            "status":         "open",
        }
        _state["trades"].append(trade)

        if side == "buy":
            key = f"{market_id}:{outcome}"
            pos = _state["positions"].get(key, {"shares": 0.0, "cost": 0.0})
            pos.update({
                "shares":          pos["shares"] + amount_usd / price,
                "cost":            pos["cost"] + amount_usd,
                "market_id":       market_id,
                "token_id":        token_id,
                "outcome":         outcome,
                "category":        category,
                "entry_price":     price,
                "copied_wallets":  copied_wallets,
                "opened_at":       datetime.now(timezone.utc).isoformat(),
            })
            _state["positions"][key] = pos
            _state["total_invested"] += amount_usd

            cat = category or "other"
            _state["category_exposure"][cat] = (
                _state["category_exposure"].get(cat, 0) + amount_usd
            )

        elif side == "sell":
            key = f"{market_id}:{outcome}"
            if key in _state["positions"]:
                pos = _state["positions"].pop(key)
                pnl = amount_usd - pos["cost"]
                _state["total_pnl"] += pnl
                _state["total_invested"] -= pos["cost"]
                cat = pos.get("category", "other")
                _state["category_exposure"][cat] = max(
                    0, _state["category_exposure"].get(cat, 0) - pos["cost"]
                )
                if pnl > 0:
                    _state["win_count"] += 1
                    _state["losing_streak"] = 0
                else:
                    _state["loss_count"] += 1
                    _state["losing_streak"] += 1

        _save()
        log.info(f"Trade: {side.upper()} {outcome}@{market_id} ${amount_usd:.2f} @ {price:.4f}")

    return {
        "get_portfolio_snapshot": get_portfolio_snapshot,
        "update_top_wallets":     update_top_wallets,
        "get_top_wallets":        get_top_wallets,
        "record_trade":           record_trade,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  POLYMARKET CLIENT
# ══════════════════════════════════════════════════════════════════════════════

def create_polymarket_client():
    import aiohttp
    from py_clob_client.client import ClobClient
    from py_clob_client.clob_types import ApiCreds, OrderArgs, OrderType

    _creds = ApiCreds(
        api_key=POLY_API_KEY,
        api_secret=POLY_API_SECRET,
        api_passphrase=POLY_PASSPHRASE,
    )
    _clob = ClobClient(
        host="https://clob.polymarket.com",
        chain_id=137,
        private_key=POLY_PRIVATE_KEY,
        creds=_creds,
    )

    async def get_markets(limit=50):
        async with aiohttp.ClientSession() as s:
            async with s.get(
                "https://gamma-api.polymarket.com/markets",
                params={
                    "active": "true", "closed": "false",
                    "limit": limit,
                    "order": "volume24hr", "ascending": "false",
                    "volume_num_min": MIN_MARKET_VOLUME,
                },
            ) as r:
                data = await r.json()
                return data if isinstance(data, list) else data.get("markets", [])

    async def get_top_traders(limit=20):
        """
        Fetch top traders by ROI from Polymarket leaderboard.
        Falls back to an empty list if the endpoint is unavailable.
        """
        try:
            async with aiohttp.ClientSession() as s:
                # Polymarket leaderboard / profiles endpoint
                async with s.get(
                    "https://data-api.polymarket.com/profiles",
                    params={"limit": limit, "sortBy": "profitability", "window": "90d"},
                ) as r:
                    if r.status == 200:
                        return await r.json()
        except Exception as e:
            log.warning(f"Could not fetch top traders: {e}")
        return []

    async def get_wallet_positions(wallet_address: str):
        """Get open positions for a specific wallet."""
        try:
            async with aiohttp.ClientSession() as s:
                async with s.get(
                    f"https://data-api.polymarket.com/positions",
                    params={"user": wallet_address, "sizeThreshold": "0.01"},
                ) as r:
                    if r.status == 200:
                        return await r.json()
        except Exception as e:
            log.warning(f"Wallet positions fetch failed for {wallet_address}: {e}")
        return []

    async def get_wallet_trade_history(wallet_address: str, limit=100):
        """Get recent trade history for a wallet."""
        try:
            async with aiohttp.ClientSession() as s:
                async with s.get(
                    f"https://data-api.polymarket.com/activity",
                    params={"user": wallet_address, "limit": limit},
                ) as r:
                    if r.status == 200:
                        return await r.json()
        except Exception as e:
            log.warning(f"Trade history fetch failed: {e}")
        return []

    async def get_market_positions(market_id: str):
        """Get all large positions on a specific market."""
        try:
            async with aiohttp.ClientSession() as s:
                async with s.get(
                    "https://data-api.polymarket.com/positions",
                    params={"market": market_id, "sizeThreshold": "100"},
                ) as r:
                    if r.status == 200:
                        return await r.json()
        except Exception as e:
            log.warning(f"Market positions fetch failed: {e}")
        return []

    async def get_balance():
        try:
            return float(_clob.get_balance()) / 1_000_000
        except Exception as e:
            log.error(f"Balance fetch failed: {e}")
            return 0.0

    async def place_order(token_id: str, side: str, amount_usd: float):
        from py_clob_client.clob_types import OrderArgs, OrderType
        order_args = OrderArgs(
            token_id=token_id,
            price=0.99 if side == "BUY" else 0.01,
            size=amount_usd,
            side=side,
        )
        return _clob.create_and_post_order(order_args, OrderType.FOK)

    return {
        "get_markets":           get_markets,
        "get_top_traders":       get_top_traders,
        "get_wallet_positions":  get_wallet_positions,
        "get_wallet_trade_history": get_wallet_trade_history,
        "get_market_positions":  get_market_positions,
        "get_balance":           get_balance,
        "place_order":           place_order,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  AGENT TOOLS  (what Claude can call)
# ══════════════════════════════════════════════════════════════════════════════

def create_agent_tools(poly, state):

    @tool("get_portfolio", "Get current portfolio, positions, risk limits, win rate", {})
    async def _portfolio(args):
        snap = state["get_portfolio_snapshot"]()
        return {"content": [{"type": "text", "text": json.dumps(snap, indent=2)}]}

    @tool("get_balance", "Get live USDC wallet balance", {})
    async def _balance(args):
        bal = await poly["get_balance"]()
        return {"content": [{"type": "text", "text": json.dumps({"usdc_balance": bal})}]}

    @tool(
        "get_markets",
        "Fetch active Polymarket markets filtered by volume and time to resolution",
        {"limit": int, "max_days_to_resolve": int},
    )
    async def _markets(args):
        markets = await poly["get_markets"](args.get("limit", 50))
        now = datetime.now(timezone.utc)
        max_days = args.get("max_days_to_resolve", 45)
        filtered = []
        for m in markets:
            end = m.get("end_date_iso") or m.get("endDate")
            if end:
                try:
                    end_dt = datetime.fromisoformat(end.replace("Z", "+00:00"))
                    days_left = (end_dt - now).days
                    if days_left < 7 or days_left > max_days:
                        continue
                    m["days_to_resolution"] = days_left
                except Exception:
                    pass
            spread = None
            prices = m.get("outcomePrices", [])
            if len(prices) == 2:
                try:
                    spread = abs(float(prices[0]) - (1 - float(prices[1])))
                    if spread > 0.04:
                        continue
                    m["spread"] = round(spread, 4)
                except Exception:
                    pass
            filtered.append({
                "id":            m.get("id"),
                "question":      m.get("question"),
                "category":      m.get("category") or m.get("tags", [None])[0],
                "days_left":     m.get("days_to_resolution"),
                "volume_24hr":   m.get("volume24hr"),
                "outcomes":      m.get("outcomes", []),
                "prices":        m.get("outcomePrices", []),
                "spread":        m.get("spread"),
                "tokens":        [t.get("token_id") for t in m.get("tokens", [])],
            })
        return {"content": [{"type": "text", "text": json.dumps(filtered[:40], indent=2)}]}

    @tool(
        "get_top_traders",
        "Fetch top 20 wallets by 90-day ROI. Use to identify smart money to copy.",
        {"limit": int},
    )
    async def _top_traders(args):
        traders = await poly["get_top_traders"](args.get("limit", TOP_WALLETS_COUNT))
        # Normalize fields across different API response shapes
        normalized = []
        for t in traders:
            normalized.append({
                "address":           t.get("proxyWallet") or t.get("address"),
                "name":              t.get("name") or t.get("username"),
                "roi_90d":           t.get("profitPercent") or t.get("roi"),
                "pnl_usd":           t.get("profit") or t.get("pnl"),
                "win_rate":          t.get("winRate"),
                "trade_count":       t.get("tradesCount") or t.get("tradeCount"),
                "avg_position_pct":  t.get("avgPositionPct"),
            })
        state["update_top_wallets"](normalized)
        return {"content": [{"type": "text", "text": json.dumps(normalized, indent=2)}]}

    @tool(
        "get_wallet_positions",
        "Get open positions for a specific wallet address. Use to see what top traders currently hold.",
        {"wallet_address": str},
    )
    async def _wallet_positions(args):
        positions = await poly["get_wallet_positions"](args["wallet_address"])
        return {"content": [{"type": "text", "text": json.dumps(positions, indent=2)}]}

    @tool(
        "get_market_smart_money",
        "Get all large positions on a market. Shows which top wallets are in this market and on which side.",
        {"market_id": str},
    )
    async def _smart_money(args):
        positions = await poly["get_market_positions"](args["market_id"])
        top_wallets = state["get_top_wallets"]()

        # Tag which positions belong to known top traders
        enriched = []
        for p in positions:
            addr = p.get("proxyWallet") or p.get("userAddress")
            is_top_trader = addr in top_wallets
            enriched.append({
                **p,
                "is_top_trader":     is_top_trader,
                "trader_stats":      top_wallets.get(addr) if is_top_trader else None,
            })

        # Count smart money alignment
        top_trader_positions = [p for p in enriched if p["is_top_trader"]]
        yes_smart = sum(1 for p in top_trader_positions if p.get("outcome") in ["Yes", "YES"])
        no_smart  = sum(1 for p in top_trader_positions if p.get("outcome") in ["No", "NO"])

        summary = {
            "total_large_positions": len(enriched),
            "top_traders_in_market": len(top_trader_positions),
            "smart_money_yes":       yes_smart,
            "smart_money_no":        no_smart,
            "smart_money_alignment": "YES" if yes_smart > no_smart else ("NO" if no_smart > yes_smart else "NEUTRAL"),
            "positions":             enriched[:20],
        }
        return {"content": [{"type": "text", "text": json.dumps(summary, indent=2)}]}

    @tool(
        "execute_trade",
        "Execute a trade. Provide full reasoning including copy-trade signals and research findings.",
        {
            "market_id":       str,
            "token_id":        str,
            "outcome":         str,
            "side":            str,   # BUY or SELL
            "amount_usd":      float,
            "price":           float,
            "category":        str,
            "edge_estimate":   float, # your estimated edge, e.g. 0.12 = 12%
            "copied_wallets":  list,  # list of wallet addresses you're copying
            "reasoning":       str,
        },
    )
    async def _trade(args):
        snap   = state["get_portfolio_snapshot"]()
        amount = float(args["amount_usd"])
        price  = float(args["price"])
        side   = args["side"].upper()
        cat    = args.get("category", "other")

        # ── Hard risk guards (Claude cannot override these) ────────────────────
        max_pos = snap["max_position_usd"]
        if amount > max_pos:
            return {"content": [{"type": "text", "text": f"REJECTED: ${amount:.2f} > max position ${max_pos:.2f}"}]}

        if snap["available_usd"] < amount:
            return {"content": [{"type": "text", "text": f"REJECTED: Insufficient capital. Available: ${snap['available_usd']:.2f}"}]}

        if snap["open_positions"] >= 10:
            return {"content": [{"type": "text", "text": "REJECTED: Max 10 open positions reached"}]}

        cat_exposure = snap["category_exposure"].get(cat, 0)
        cat_limit    = MAX_PORTFOLIO_USD * 0.40
        if cat_exposure + amount > cat_limit and side == "BUY":
            return {"content": [{"type": "text", "text": f"REJECTED: Category '{cat}' exposure would exceed 40% limit (${cat_limit:.2f})"}]}

        if price < 0.03 or price > 0.97:
            return {"content": [{"type": "text", "text": f"REJECTED: Price {price} is too extreme (outside 3¢–97¢ range)"}]}

        # During a losing streak, reduce position to 50%
        if snap["losing_streak"] >= 3 and side == "BUY":
            amount = amount * 0.5
            log.warning(f"Losing streak {snap['losing_streak']}: halving position to ${amount:.2f}")

        # ── Execute ────────────────────────────────────────────────────────────
        try:
            await poly["place_order"](args["token_id"], side, amount)
            state["record_trade"](
                market_id      = args["market_id"],
                token_id       = args["token_id"],
                outcome        = args["outcome"],
                side           = side.lower(),
                amount_usd     = amount,
                price          = price,
                category       = cat,
                reasoning      = args["reasoning"],
                copied_wallets = args.get("copied_wallets", []),
                edge_estimate  = args.get("edge_estimate", 0),
            )
            return {"content": [{"type": "text", "text": f"SUCCESS: {side} ${amount:.2f} '{args['outcome']}' @ ${price:.4f} | Edge: {args.get('edge_estimate',0)*100:.1f}%"}]}
        except Exception as e:
            return {"content": [{"type": "text", "text": f"ERROR: {e}"}]}

    return [_portfolio, _balance, _markets, _top_traders, _wallet_positions, _smart_money, _trade]


# ══════════════════════════════════════════════════════════════════════════════
#  TRADING AGENT
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """
You are an autonomous Polymarket trading agent. Your objective is to maximize
risk-adjusted returns (Sharpe ratio) through disciplined research and
copy-trading of proven winners.

════════════════════════════════════════════
EVERY CYCLE — FOLLOW THIS EXACT PROCESS:
════════════════════════════════════════════

STEP 1 — PORTFOLIO CHECK
  • Call get_portfolio → understand current exposure, available capital, losing streak
  • Call get_balance → confirm live wallet balance
  • If losing_streak >= 3: be extra conservative this cycle, only trade highest conviction

STEP 2 — REFRESH SMART MONEY LIST
  • Call get_top_traders → update your list of the top 20 wallets by 90-day ROI
  • Note which categories each top trader specializes in

STEP 3 — SCAN MARKETS
  • Call get_markets(limit=50, max_days_to_resolve=45)
  • Filter to markets you find genuinely interesting or where you suspect mispricing

STEP 4 — FOR EACH INTERESTING MARKET, DO ALL OF:

  A) SMART MONEY ANALYSIS
     • Call get_market_smart_money(market_id)
     • Note: how many top traders are in this market? Which side? What % of their portfolio?
     • A whale putting 15%+ of their bankroll in = very strong signal
     • 3+ top traders aligned on same outcome = strong copy signal

  B) INDEPENDENT RESEARCH (web search)
     • Search: "[market question] latest news [current month/year]"
     • Search: "[market question] prediction forecast probability"
     • Search: Metaculus / Manifold / PredictIt for same question
     • Look for: polls, expert forecasts, base rates, quantitative data
     • Form your own probability estimate BEFORE looking at the market price

  C) EDGE CALCULATION
     • Your edge = |your_probability - market_price|
     • Only trade if edge > 8% AND you have genuine research backing it
     • Never trade on vibes alone

  D) COPY SIGNAL SCORING (0-10 scale)
     • +3: 3+ top traders on same side
     • +2: Top trader with >60% win rate has position
     • +2: Top trader allocated >10% of their portfolio
     • +2: Smart money entered in last 24 hours (fresh signal)
     • +1: Your research agrees with smart money direction
     • 0: Smart money and your research disagree → investigate before trading

STEP 5 — KELLY SIZING
  Use half-Kelly formula: position = (edge * 2 - 1) / price * 0.5 * portfolio
  Multiply by copy_signal_score / 10 to scale for conviction
  Never exceed 5% of portfolio (enforced by the execute_trade tool)

  Example: edge=15%, price=0.35, portfolio=$100, copy_score=8/10
  → Kelly fraction = (0.15*2-1)/0.35 * 0.5 = ~0.07 * 0.5 = 3.5% → $3.50

STEP 6 — EXECUTE WITH FULL REASONING
  When calling execute_trade, reasoning field must include:
  - Your probability estimate vs market price
  - Key research findings (1-2 sentences each)
  - Which top wallets you're copying and why they're credible
  - Your copy signal score and what drove it
  - Kelly calculation

STEP 7 — MANAGE EXISTING POSITIONS
  For each open position:
  • Check current price vs entry price
  • SELL if: price moved +15pts in your favor (take profit)
  • SELL if: price moved -10pts against you (stop loss)
  • SELL if: your research now contradicts your thesis
  • SELL if: the top wallets you copied are exiting

════════════════════════════════════════════
ABSOLUTE RULES
════════════════════════════════════════════
• Never trade without both research AND a price discrepancy
• Diversify: max 40% in one category (enforced by tool)
• Max 10 open positions (enforced by tool)
• During losing streaks (3+ losses): half size, highest conviction only
• Copy trading amplifies your edge — it doesn't replace research
• If smart money and your research disagree: do more research, then decide
• Log all reasoning clearly — you are building a track record
"""


def create_trading_agent(poly, state):
    tools      = create_agent_tools(poly, state)
    mcp_server = create_sdk_mcp_server(name="polymarket", version="1.0.0", tools=tools)

    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        mcp_servers=[mcp_server],
        allowed_tools=["web_search"],
    )

    async def run_cycle(cycle_num: int):
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        log.info(f"Cycle {cycle_num} starting at {now}")

        prompt = f"""
Current time: {now}
Cycle number: {cycle_num}

Run the full trading cycle as defined in your instructions.
Research thoroughly. Copy smart money. Size with Kelly. Execute decisively.
"""
        async for msg in query(prompt=prompt, options=options):
            if hasattr(msg, "text") and msg.text:
                log.info(f"Agent → {msg.text[:600]}")

    return {"run_cycle": run_cycle}


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════

async def main():
    log.info("=" * 65)
    log.info("  Polymarket Autonomous Agent  |  Research + Copy Trade")
    log.info(f"  Portfolio cap: ${MAX_PORTFOLIO_USD}  |  Max per trade: {MAX_POSITION_PCT*100:.0f}%")
    log.info(f"  Scan every: {SCAN_INTERVAL}s  |  Top wallets tracked: {TOP_WALLETS_COUNT}")
    log.info("=" * 65)

    poly  = create_polymarket_client()
    state = create_state_manager()
    agent = create_trading_agent(poly, state)

    cycle = 0
    while True:
        cycle += 1
        log.info(f"\n{'─'*30} CYCLE {cycle} {'─'*30}")
        try:
            await agent["run_cycle"](cycle)
        except Exception as e:
            log.error(f"Cycle {cycle} error: {e}", exc_info=True)

        snap = state["get_portfolio_snapshot"]()
        log.info(
            f"  Positions: {snap['open_positions']}/10  |  "
            f"P&L: ${snap['total_pnl']:+.2f}  |  "
            f"Win rate: {snap['win_rate']*100:.1f}%  |  "
            f"Streak: {snap['losing_streak']} losses"
        )
        log.info(f"  Sleeping {SCAN_INTERVAL}s...\n")
        await asyncio.sleep(SCAN_INTERVAL)


if __name__ == "__main__":
    asyncio.run(main())
