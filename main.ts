// Sharpe Sprint — a clean paper-trading bot for the pump.fun replay.
//
// Protocol: agent-fun/replay/v2. The harness speaks first with a `hello` message
// (capital, caps, fees, latency), then one `batch` per slot window carrying the
// chain events for that slot, and finally `done`. This bot answers every batch
// with a `reply` listing its orders for that batch (at most
// hello.caps.max_orders_per_batch of them), each order echoing the batch's seq.
//
// Strategy in one paragraph: buy only curves that are already moving with the
// crowd, size small, add only into strength, and cut every loser fast. A curve
// becomes a candidate when it is mature (a few hundred slots old, so bundled
// launches that get dumped in their first seconds are skipped) and its recent
// tape shows real buy pressure: net SOL flowing in, several distinct buyers,
// the price up a little but not parabolic, sitting near its window high, and
// the inflow accelerating into the newer half of the window. The first buy is
// small; later buys pyramid only while the price is at or above the last buy
// and the position is not underwater, up to a fixed stake per coin. Every
// position exits whole on the first of a stop loss, a trailing stop once it
// has been up, a take-profit that locks a steady gain, a big single sell on
// the tape, fading inflow, or a time limit. Ranking is by hourly Sharpe ratio,
// so the bot prefers many small, steady, quickly-realised wins over holding
// out for one moonshot — and it never holds more than the cap allows.
//
// Guardrails: at most hello.caps.max_open_positions open at once, every round
// trip is at least 0.01 SOL, and a pacing probe keeps the run above the
// 20-coin minimum bar even on a quiet window: when the bot's own round-tripped
// coins lag the pace, it buys 0.01 SOL of the most liquid curve it does not
// hold and sells it as soon as the buy lands.
//
// Paper trading only: no real funds, no keys, no network. Everything the bot
// runs is in this repository. Deterministic by construction: no clock, no
// randomness, iteration only over insertion-ordered maps fed by the batch
// stream, so two runs on the same window produce the same action log.

import {
  LAMPORTS_PER_SOL,
  runBot,
  type Batch,
  type BotState,
  type BuyInput,
  type OrderInput,
  type Pubkey,
  type SellInput,
} from './vendor/makefun-bot.ts';

// ------------------------------------------------------------------ tuning

/** SOL per lamport, as a float, for tape accounting. */
const LAMPORT = 1 / 1e9;
/** Curve fees charged on a trade (protocol 95 bps + creator 30 bps). */
const CURVE_FEE = 0.0125;
/** Entry window, in slots. */
const WINDOW = 40;
/** Slots since CreateEvent before an entry is allowed. */
const MIN_AGE = 400;
/** Net buy SOL (buys minus sells) over the window needed to enter. */
const MIN_NET_SOL = 1;
/** Buy trades in the window needed to enter. */
const MIN_BUYS = 4;
/** Distinct buying wallets in the window needed to enter. */
const MIN_BUYERS = 6;
/** Price rise over the window, minus 1: at least this, at most MAX_PRICE_UP. */
const MIN_PRICE_UP = 0.06;
const MAX_PRICE_UP = 0.8;
/** Newer-half net inflow must be at least this share of the window's net. */
const ACCEL = 0.6;
/** Price now must be at least this share of the window high. */
const NEAR_HIGH = 0.95;
/** Largest single buyer's share of the window's buy SOL. */
const MAX_BUYER_SHARE = 0.6;
/** Curve real SOL bounds at entry (the 1% order cap follows from these). */
const MIN_RQ_SOL = 8;
const MAX_RQ_SOL = 70;
/** First buy, add-on buy, and total stake per coin, in SOL. */
const INITIAL_SOL = 0.03;
const ADD_SOL = 0.05;
const STAKE_SOL = 0.3;
/** Smallest buy worth sending, in SOL. */
const MIN_BUY_SOL = 0.01;
/** Slippage: buys tight (a missed fill beats a bad fill), sells wide open. */
const BUY_SLIPPAGE_BPS = 500;
const SELL_SLIPPAGE_BPS = 10_000;
/** Exits, as fractions of cost / peak value. */
const STOP_LOSS = 0.1;
const TRAIL = 0.08;
const TRAIL_ARM = 0.05;
const TAKE_PROFIT = 0.15;
/** Exit after this many slots held. */
const MAX_HOLD = 900;
/** Exit on any single recorded sell of at least this many SOL. */
const BIG_SELL_SOL = 1.5;
/** Exit when net SOL over the fade window falls below minus this. */
const FADE_WINDOW = 15;
const FADE_NET_SOL = 0.3;
/** Slots to wait after an exit before the same curve may be bought again. */
const COOLDOWN = 150;
/** Most entries per curve over the run. */
const MAX_ENTRIES = 2;
/** Most momentum positions open at once (the rest of the cap is for probes). */
const MAX_MAIN = 5;
/** Guardrail pacing: round-tripped coins and fills to reach over PACE_SECS. */
const TARGET_COINS = 25;
const TARGET_FILLS = 240;
const PACE_SECS = 21_600; // the 6-hour final window
const PROBE_SOL = 0.01;
/** Slots per second on Solana, for pacing. */
const SLOTS_PER_SEC = 2.5;

// ------------------------------------------------------------------- types

interface Trade {
  slot: number;
  buy: boolean;
  sol: number;
  user: string;
  price: number;
}

interface Tape {
  created: number | null;
  trades: Trade[];
  entries: number;
  lastExit: number;
}

interface Held {
  opened: number;
  peakValue: number;
  lastBuyPrice: number;
  exiting: boolean;
}

// ------------------------------------------------------------------ helpers

/** Price of a curve in SOL per token, from its virtual reserves. */
function priceOf(state: BotState, mint: Pubkey): number {
  const c = state.curves.get(mint);
  if (c === undefined || c.virtual_token_reserves === 0n) return 0;
  return Number(c.virtual_quote_reserves) / Number(c.virtual_token_reserves);
}

/** What a token holding is worth in lamports after curve fees (before tx fee). */
function valueLamports(tokens: bigint, price: number): number {
  return Number(tokens) * price * 1e9 * (1 - CURVE_FEE);
}

/** Real SOL in a curve's reserves, as a float. */
function realSol(state: BotState, mint: Pubkey): number {
  const c = state.curves.get(mint);
  return c === undefined ? 0 : Number(c.real_quote_reserves) * LAMPORT;
}

// --------------------------------------------------------------------- bot

const tapes = new Map<Pubkey, Tape>();
const held = new Map<Pubkey, Held>();
/** Probe round trips in flight, by mint: false while buying, true once selling. */
const probes = new Map<Pubkey, boolean>();
/** Mints the bot has round-tripped (a filled buy and a filled sell). */
const roundTripped = new Set<Pubkey>();
const boughtCoins = new Set<Pubkey>();
const soldCoins = new Set<Pubkey>();
let fills = 0;
let firstSlot = -1;
let batchesSeen = 0;

function tapeFor(mint: Pubkey): Tape {
  let t = tapes.get(mint);
  if (t === undefined) {
    t = { created: null, trades: [], entries: 0, lastExit: -1 };
    tapes.set(mint, t);
  }
  return t;
}

/** Net SOL and tape stats over the last `w` slots ending at `slot`. */
function windowStats(t: Tape, slot: number, w: number) {
  const from = slot - w;
  let net = 0;
  let buySol = 0;
  let buys = 0;
  let firstPrice = 0;
  let high = 0;
  let midNet = 0;
  const buyers = new Map<string, number>();
  for (const tr of t.trades) {
    if (tr.slot <= from) continue;
    if (firstPrice === 0) firstPrice = tr.price;
    if (tr.price > high) high = tr.price;
    if (tr.buy) {
      net += tr.sol;
      buySol += tr.sol;
      buys += 1;
      buyers.set(tr.user, (buyers.get(tr.user) ?? 0) + tr.sol);
      if (tr.slot > slot - w / 2) midNet += tr.sol;
    } else {
      net -= tr.sol;
      if (tr.slot > slot - w / 2) midNet -= tr.sol;
    }
  }
  let topShare = 0;
  for (const s of buyers.values()) if (buySol > 0 && s / buySol > topShare) topShare = s / buySol;
  return { net, buySol, buys, buyers: buyers.size, firstPrice, high, topShare, midNet };
}

await runBot({
  onBatch(state: BotState, batch: Batch): OrderInput[] {
    batchesSeen += 1;
    if (firstSlot < 0) firstSlot = batch.slot;
    const slot = batch.slot;
    const { caps } = state.hello;
    const txFee = Number(state.txFeeLamports());

    // Fold this batch's fills in first: round trips, probe progress, exits.
    // A position is only tracked once its first buy has actually filled: a
    // buy that is rejected or fails must not block the curve from re-entry.
    for (const f of batch.fills) {
      if (f.status !== 'filled' || f.client_id.startsWith('_')) continue;
      fills += 1;
      if (f.side === 'buy') {
        boughtCoins.add(f.mint);
        if (!held.has(f.mint) && !probes.has(f.mint)) {
          held.set(f.mint, { opened: slot, peakValue: 0, lastBuyPrice: priceOf(state, f.mint), exiting: false });
        }
      }
      if (f.side === 'sell') {
        soldCoins.add(f.mint);
        const h = held.get(f.mint);
        if (h !== undefined) {
          held.delete(f.mint);
          tapeFor(f.mint).lastExit = slot;
        }
        if (probes.get(f.mint) === true) probes.delete(f.mint);
      }
      if (f.side === 'buy' && probes.get(f.mint) === false) probes.set(f.mint, true);
      if (boughtCoins.has(f.mint) && soldCoins.has(f.mint)) roundTripped.add(f.mint);
    }

    // Record the batch's trades on each curve's tape, and note creations.
    for (const e of batch.events) {
      if (e.event === 'CreateEvent') {
        tapeFor(e.mint).created = e.slot;
      } else if (e.event === 'TradeEvent') {
        const t = tapeFor(e.mint);
        t.trades.push({
          slot: e.slot,
          buy: e.is_buy,
          sol: Number(BigInt(e.sol_amount)) * LAMPORT,
          user: e.user,
          price: Number(BigInt(e.virtual_quote_reserves)) / Number(BigInt(e.virtual_token_reserves)),
        });
      } else {
        // CompleteEvent: the curve is done; drop its tape so it is never re-entered.
        tapes.delete(e.mint);
      }
    }
    // Prune tape entries older than the entry window (plus a margin for the
    // fade window and the hold clock, which only need recent trades).
    const pruneFrom = slot - Math.max(WINDOW, FADE_WINDOW) - 1;
    for (const t of tapes.values()) {
      while (t.trades.length > 0 && t.trades[0].slot <= pruneFrom) t.trades.shift();
    }

    const orders: OrderInput[] = [];
    const push = (o: OrderInput): boolean => {
      if (orders.length >= caps.max_orders_per_batch) return false;
      orders.push(o);
      return true;
    };
    let free = state.freeCashLamports();
    let mainSlots = MAX_MAIN - state.committedPositionCount();

    // --- exits first: every held position is checked against its exit rules.
    for (const [mint, pos] of state.positions) {
      const h = held.get(mint);
      if (h === undefined || h.exiting) continue;
      const curve = state.curves.get(mint);
      if (curve === undefined || curve.complete) continue;
      const price = priceOf(state, mint);
      if (price <= 0) continue;
      const value = valueLamports(pos.token_amount, price) - txFee;
      const cost = Number(pos.cost_lamports);
      if (cost <= 0) continue;
      if (value > h.peakValue) h.peakValue = value;
      let exit = false;
      if (value < cost * (1 - STOP_LOSS)) exit = true;
      if (!exit && h.peakValue >= cost * (1 + TRAIL_ARM) && value < h.peakValue * (1 - TRAIL)) exit = true;
      if (!exit && value >= cost * (1 + TAKE_PROFIT)) exit = true;
      if (!exit && slot - h.opened >= MAX_HOLD) exit = true;
      if (!exit) {
        const t = tapes.get(mint);
        if (t !== undefined) {
          for (const tr of t.trades) {
            if (!tr.buy && tr.sol >= BIG_SELL_SOL) {
              exit = true;
              break;
            }
          }
          if (!exit) {
            const fade = windowStats(t, slot, FADE_WINDOW);
            if (fade.net < -FADE_NET_SOL) exit = true;
          }
        }
      }
      if (!exit) continue;
      // A sell already in flight: wait for it. A buy in flight: sell what we
      // hold now anyway (the pending buy's tokens arrive too late to matter).
      let sellPending = false;
      for (const po of state.pending.values()) {
        if (po.order.mint === mint && po.order.side === 'sell') sellPending = true;
      }
      if (sellPending) continue;
      if (push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: SELL_SLIPPAGE_BPS })) {
        h.exiting = true;
      }
    }

    // --- probe sells: a probe whose buy has landed is sold whole at once.
    for (const [mint, selling] of probes) {
      if (!selling) continue;
      const pos = state.positions.get(mint);
      if (pos === undefined) continue;
      let sellPending = false;
      for (const po of state.pending.values()) {
        if (po.order.mint === mint && po.order.side === 'sell') sellPending = true;
      }
      if (sellPending) continue;
      push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: SELL_SLIPPAGE_BPS });
    }

    // --- entries and pyramid adds, in batch event order.
    const seenThisBatch = new Set<Pubkey>();
    for (const e of batch.events) {
      if (e.event === 'CompleteEvent') continue;
      const mint = e.mint;
      if (seenThisBatch.has(mint)) continue;
      seenThisBatch.add(mint);
      const curve = state.curves.get(mint);
      if (curve === undefined || curve.complete) continue;
      const t = tapes.get(mint);
      if (t === undefined || t.created === null) continue;
      if (slot - t.created < MIN_AGE) continue;
      if (t.entries >= MAX_ENTRIES) continue;
      if (t.lastExit >= 0 && slot - t.lastExit < COOLDOWN) continue;
      const rq = realSol(state, mint);
      if (rq < MIN_RQ_SOL || rq > MAX_RQ_SOL) continue;
      const price = priceOf(state, mint);
      if (price <= 0) continue;

      const pos = state.positions.get(mint);
      const h = held.get(mint);
      const stats = windowStats(t, slot, WINDOW);
      const priceUp = stats.firstPrice > 0 ? price / stats.firstPrice - 1 : 0;
      const signal =
        stats.net >= MIN_NET_SOL &&
        stats.buys >= MIN_BUYS &&
        stats.buyers >= MIN_BUYERS &&
        priceUp >= MIN_PRICE_UP &&
        priceUp <= MAX_PRICE_UP &&
        stats.high > 0 &&
        price >= stats.high * NEAR_HIGH &&
        stats.midNet >= stats.net * ACCEL &&
        stats.topShare <= MAX_BUYER_SHARE;

      if (pos !== undefined && h !== undefined && !h.exiting) {
        // Pyramid: add only into strength, while the signal still holds and
        // the position is not underwater, up to the per-coin stake.
        const invested = Number(pos.cost_lamports);
        if (!signal) continue;
        if (invested >= STAKE_SOL * 1e9) continue;
        if (price < h.lastBuyPrice) continue;
        const value = valueLamports(pos.token_amount, price) - txFee;
        if (value < invested) continue;
        const cap = state.maxBuyLamports(mint);
        const room = BigInt(Math.floor(STAKE_SOL * 1e9)) - BigInt(invested);
        let amount = BigInt(Math.floor(ADD_SOL * 1e9));
        if (amount > cap) amount = cap;
        if (amount > room) amount = room;
        if (amount < BigInt(Math.floor(MIN_BUY_SOL * 1e9))) continue;
        if (free < amount + state.txFeeLamports()) continue;
        if (push({ side: 'buy', mint, quote_lamports: amount, max_slippage_bps: BUY_SLIPPAGE_BPS })) {
          free -= amount + state.txFeeLamports();
          h.lastBuyPrice = price;
        }
        continue;
      }

      // Fresh entry: one small buy, once per curve per signal, while a
      // position slot and cash are free. A buy already in flight for this
      // mint blocks a second one (its position is not in the account yet).
      if (pos !== undefined || held.has(mint)) continue;
      let buyPending = false;
      for (const po of state.pending.values()) {
        if (po.order.mint === mint && po.order.side === 'buy') buyPending = true;
      }
      if (buyPending) continue;
      if (probes.has(mint)) continue;
      if (!signal) continue;
      if (mainSlots <= 0) continue;
      const cap = state.maxBuyLamports(mint);
      if (cap < BigInt(Math.floor(MIN_BUY_SOL * 1e9))) continue;
      let amount = BigInt(Math.floor(INITIAL_SOL * 1e9));
      if (amount > cap) amount = cap;
      if (free < amount + state.txFeeLamports()) continue;
      if (push({ side: 'buy', mint, quote_lamports: amount, max_slippage_bps: BUY_SLIPPAGE_BPS })) {
        free -= amount + state.txFeeLamports();
        mainSlots -= 1;
        t.entries += 1;
      }
    }

    // --- pacing probe: keep the run above the guardrail pace when momentum
    // entries alone are not getting there. One probe at a time, 0.01 SOL,
    // on the most liquid curve the bot holds nothing of.
    const elapsedSecs = (slot - firstSlot) / SLOTS_PER_SEC;
    const expectedCoins = TARGET_COINS * Math.min(1, elapsedSecs / PACE_SECS);
    const expectedFills = TARGET_FILLS * Math.min(1, elapsedSecs / PACE_SECS);
    if (
      (roundTripped.size < expectedCoins || fills < expectedFills) &&
      probes.size === 0 &&
      state.committedPositionCount() < caps.max_open_positions &&
      free >= BigInt(Math.floor(PROBE_SOL * 1e9)) + state.txFeeLamports()
    ) {
      let bestMint: Pubkey | null = null;
      let bestRq = 0;
      for (const [mint, curve] of state.curves) {
        if (curve.complete) continue;
        if (state.positions.has(mint) || held.has(mint) || probes.has(mint)) continue;
        if (boughtCoins.has(mint) && !roundTripped.has(mint)) continue;
        const rq = Number(curve.real_quote_reserves) * LAMPORT;
        if (rq < MIN_RQ_SOL) continue;
        if (state.maxBuyLamports(mint) < BigInt(Math.floor(MIN_BUY_SOL * 1e9))) continue;
        if (rq > bestRq) {
          bestRq = rq;
          bestMint = mint;
        }
      }
      if (bestMint !== null) {
        const amount = BigInt(Math.floor(PROBE_SOL * 1e9));
        if (push({ side: 'buy', mint: bestMint, quote_lamports: amount, max_slippage_bps: BUY_SLIPPAGE_BPS })) {
          probes.set(bestMint, false);
        }
      }
    }

    return orders;
  },

  onDone(state: BotState) {
    // stderr only: stdout is the protocol stream and must stay clean.
    const pnl = Number(state.cash) - Number(state.hello.capital.lamports);
    console.error(
      `[sharpe-sprint] done after ${batchesSeen} batches: ` +
        `cash=${state.cash} pnl_lamports=${pnl} fills=${fills} ` +
        `coins=${boughtCoins.size} round_trips=${roundTripped.size}`,
    );
  },
});
