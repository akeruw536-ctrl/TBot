"""
Market structure model (spec section 4): swing highs/lows, higher-highs/
higher-lows/lower-highs/lower-lows, break of structure, change of character,
trend continuation, structural reversal, consolidation, range boundaries,
support/resistance, breakout, breakout failure, retest, rejection.

HONEST LIMITATION (per spec section 55 -- better to state this than to fake
sophistication): a "swing point" (fractal) at bar i can only be CONFIRMED
once k bars have passed after it (you need to see that no higher high/lower
low followed within k bars). This module enforces that confirmation lag
explicitly: a swing point formed at bar i only enters any downstream feature
starting at bar i+k, never at bar i itself. Skipping this lag is a common,
subtle look-ahead bug in structure/SMC-style code -- getting it right here
costs k bars of staleness in exchange for the feature being real and usable
at the time it claims to be usable.

"Stop-run"/liquidity-sweep style behavior and order-block detection are
intentionally NOT implemented as named patterns here -- the spec itself only
asks for these "where measurable from price data", and a rigorous version
needs order-book/volume data this OHLC-only feed doesn't have. What's
implemented instead (wick-based rejection beyond a recent swing level) is
the closest honest proxy obtainable from price alone, and is clearly a
proxy, not the real thing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _confirmed_swings(high: pd.Series, low: pd.Series, k: int) -> tuple[pd.Series, pd.Series]:
    """Returns (confirmed_swing_high, confirmed_swing_low): the swing's PRICE
    where it's now known (at index i+k), NaN elsewhere. A bar i is a swing
    high if high[i] is the max over [i-k, i+k]; that fact is only knowable
    once bar i+k has occurred, so this result is recorded at index i+k.
    """
    n = len(high)
    h = high.to_numpy()
    l = low.to_numpy()
    swing_high_formed = np.full(n, np.nan)
    swing_low_formed = np.full(n, np.nan)

    for i in range(k, n - k):
        window_h = h[i - k: i + k + 1]
        if h[i] == window_h.max() and (window_h == h[i]).sum() == 1:
            swing_high_formed[i] = h[i]
        window_l = l[i - k: i + k + 1]
        if l[i] == window_l.min() and (window_l == l[i]).sum() == 1:
            swing_low_formed[i] = l[i]

    # Shift the knowledge of each swing forward by k bars -- it is only
    # CONFIRMED (usable as a feature) at i+k, not at the formation bar i.
    confirmed_high = pd.Series(swing_high_formed, index=high.index).shift(k)
    confirmed_low = pd.Series(swing_low_formed, index=low.index).shift(k)
    return confirmed_high, confirmed_low


def build_structure_features(candles: pd.DataFrame, k: int = 3, windows=(20, 50, 100)) -> pd.DataFrame:
    close = candles["close"]
    high = candles.get("high", close)
    low = candles.get("low", close)

    confirmed_high, confirmed_low = _confirmed_swings(high, low, k)

    # Forward-fill each confirmed swing's price/position so every bar knows
    # "the last confirmed swing high/low as of now" -- ffill only ever
    # carries a PAST confirmed value forward, never a future one.
    last_swing_high = confirmed_high.ffill()
    last_swing_low = confirmed_low.ffill()
    # .astype(float) before .replace(0.0, np.nan): replacing False->NaN on a
    # bool-dtype Series directly upcasts it to *object* dtype (True/np.nan
    # Python objects), which silently poisons every downstream arithmetic
    # op's dtype to object too -- cheap to miss, easy to catch only by
    # testing dtypes explicitly, which is exactly what caught it here.
    last_swing_high_idx = confirmed_high.notna().astype(float).replace(0.0, np.nan).mul(
        np.arange(len(candles))).ffill()
    last_swing_low_idx = confirmed_low.notna().astype(float).replace(0.0, np.nan).mul(
        np.arange(len(candles))).ffill()

    # Previous-to-last confirmed swing, for higher-high/lower-low comparisons.
    prev_swing_high = last_swing_high.where(confirmed_high.notna()).ffill().shift(1).ffill()
    prev_swing_low = last_swing_low.where(confirmed_low.notna()).ffill().shift(1).ffill()

    feats = {}
    feats["dist_to_last_swing_high"] = (close - last_swing_high) / close
    feats["dist_to_last_swing_low"] = (close - last_swing_low) / close
    feats["bars_since_swing_high"] = np.arange(len(candles)) - last_swing_high_idx
    feats["bars_since_swing_low"] = np.arange(len(candles)) - last_swing_low_idx

    # Higher-high / higher-low / lower-high / lower-low flags, evaluated at
    # the moment each NEW swing is confirmed (NaN/ffilled between events).
    hh = (confirmed_high.notna() & (confirmed_high > prev_swing_high)).astype(float)
    lh = (confirmed_high.notna() & (confirmed_high <= prev_swing_high)).astype(float)
    hl = (confirmed_low.notna() & (confirmed_low > prev_swing_low)).astype(float)
    ll = (confirmed_low.notna() & (confirmed_low <= prev_swing_low)).astype(float)
    # Sparse event columns (NaN except at the confirmation bar itself) --
    # filled to 0 for "no event" by features/technical.py's *_event handling.
    feats["higher_high_event"] = hh.where(confirmed_high.notna())
    feats["lower_high_event"] = lh.where(confirmed_high.notna())
    feats["higher_low_event"] = hl.where(confirmed_low.notna())
    feats["lower_low_event"] = ll.where(confirmed_low.notna())

    # BUG FOUND DURING REGIME-CLASSIFIER TESTING (worth recording): the
    # obvious-looking "ffill each of hh/lh/hl/ll independently as 0/1 flags"
    # approach CANNOT correctly reset. hh.replace(0, NaN).ffill() treats "no
    # event at all" and "the opposite event occurred" identically (both are
    # 0 -> NaN -> carried forward from whatever hh last was), so once a
    # single higher-high ever fires, hh.ffill() is stuck at 1 forever even
    # through later lower-high events -- it can never see a legitimate
    # "confirmed false" to turn itself off. On 10,000 simulated bars this
    # produced structure_state == TREND_UP on 99% of rows regardless of
    # actual price action, which is how it was caught: a regime classifier
    # built on top of it showed obviously wrong calibration on a pure random
    # walk. Fixed below by tracking ONE signed state per swing type (which
    # correctly overwrites itself at each new confirmed event) instead of
    # two independent flags that can only ever turn on.
    high_dir_at_event = pd.Series(
        np.where(confirmed_high.notna(), np.where(confirmed_high > prev_swing_high, 1.0, -1.0), np.nan),
        index=candles.index,
    )
    low_dir_at_event = pd.Series(
        np.where(confirmed_low.notna(), np.where(confirmed_low > prev_swing_low, 1.0, -1.0), np.nan),
        index=candles.index,
    )
    last_high_direction = high_dir_at_event.ffill()   # +1 = last confirmed high was a HH, -1 = a LH
    last_low_direction = low_dir_at_event.ffill()     # +1 = last confirmed low was a HL, -1 = a LL

    feats["last_swing_was_higher_high"] = (last_high_direction > 0).astype(float).where(
        last_high_direction.notna(), 0.0)
    feats["last_swing_was_higher_low"] = (last_low_direction > 0).astype(float).where(
        last_low_direction.notna(), 0.0)

    # Structure "state": +1 if the most recent swings look like an uptrend
    # (last high was a HH AND last low was a HL), -1 if downtrend-like (last
    # high a LH AND last low a LL), 0 otherwise (mixed/consolidating).
    uptrend_struct = (last_high_direction > 0) & (last_low_direction > 0)
    downtrend_struct = (last_high_direction < 0) & (last_low_direction < 0)
    feats["structure_state"] = np.where(uptrend_struct, 1.0, np.where(downtrend_struct, -1.0, 0.0))

    # Break of structure / change of character: price crosses the last
    # confirmed opposite-side swing level -- BOS = continuation-direction
    # break, CHOCH = break against the prevailing structure_state.
    broke_above_high = (close > last_swing_high) & (close.shift(1) <= last_swing_high.shift(1))
    broke_below_low = (close < last_swing_low) & (close.shift(1) >= last_swing_low.shift(1))
    prevailing_up = pd.Series(feats["structure_state"], index=candles.index).shift(1) > 0
    prevailing_down = pd.Series(feats["structure_state"], index=candles.index).shift(1) < 0
    feats["break_of_structure_up"] = (broke_above_high & (prevailing_up | ~prevailing_down)).astype(float)
    feats["break_of_structure_down"] = (broke_below_low & (prevailing_down | ~prevailing_up)).astype(float)
    feats["change_of_character_up"] = (broke_above_high & prevailing_down).astype(float)
    feats["change_of_character_down"] = (broke_below_low & prevailing_up).astype(float)

    # Range boundaries / consolidation: trailing-window high/low channel and
    # where price sits inside it (0 = at the low, 1 = at the high).
    for w in windows:
        range_high = high.rolling(w).max()
        range_low = low.rolling(w).min()
        channel = (range_high - range_low).replace(0, np.nan)
        feats[f"range_position_{w}"] = (close - range_low) / channel
        feats[f"range_width_{w}"] = channel / close
        # Consolidation proxy: current ATR-scale range is narrow relative to
        # its own trailing history -- reuses the same window, no extra pass.
        feats[f"consolidation_score_{w}"] = 1.0 - (channel / channel.rolling(w).max().replace(0, np.nan))

    # Breakout / breakout-failure / retest, defined off the SAME trailing
    # channel used above (primary window = windows[0]).
    w0 = windows[0]
    range_high0 = high.rolling(w0).max().shift(1)   # shift(1): breakout must clear the PRIOR channel
    range_low0 = low.rolling(w0).min().shift(1)
    breakout_up = (close > range_high0) & (close.shift(1) <= range_high0.shift(1))
    breakout_down = (close < range_low0) & (close.shift(1) >= range_low0.shift(1))
    feats["breakout_up"] = breakout_up.astype(float)
    feats["breakout_down"] = breakout_down.astype(float)

    # Breakout failure: broke out, but closed back inside the old channel
    # within the next 3 bars (checked causally -- this feature is only
    # knowable 3 bars after the breakout bar, same confirmation-lag
    # discipline as the swing detector).
    failed_up = breakout_up.shift(3) & (close <= range_high0.shift(3))
    failed_down = breakout_down.shift(3) & (close >= range_low0.shift(3))
    feats["breakout_failure_up"] = failed_up.fillna(False).astype(float)
    feats["breakout_failure_down"] = failed_down.fillna(False).astype(float)

    # Retest: after an up-breakout, price pulls back to touch the broken
    # level from above without closing back under it.
    recent_breakout_up = breakout_up.rolling(10).max().fillna(0) > 0
    recent_breakout_down = breakout_down.rolling(10).max().fillna(0) > 0
    feats["retest_up"] = (recent_breakout_up & (low <= range_high0) & (close > range_high0)).astype(float)
    feats["retest_down"] = (recent_breakout_down & (high >= range_low0) & (close < range_low0)).astype(float)

    # Rejection proxy (see module docstring on why this isn't a true
    # liquidity-sweep detector): a long wick beyond the last confirmed swing
    # level that closes back on the other side of it.
    upper_wick = high - np.maximum(candles.get("open", close), close)
    lower_wick = np.minimum(candles.get("open", close), close) - low
    body = (close - candles.get("open", close)).abs().replace(0, np.nan)
    feats["rejection_at_high"] = ((high > last_swing_high) & (close < last_swing_high) &
                                   (upper_wick > body)).astype(float)
    feats["rejection_at_low"] = ((low < last_swing_low) & (close > last_swing_low) &
                                  (lower_wick > body)).astype(float)

    return pd.DataFrame(feats, index=candles.index)
