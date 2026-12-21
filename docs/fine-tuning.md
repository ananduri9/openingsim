# Planned: fine-tuning Maia on one player (not built yet)

## Why
Today a player's personal style only shows up in the **opening**: `HabitPolicy` uses their
real move counts for positions they've reached before (first 12 moves), then falls back
to generic Maia at their rating. Fine-tuning would teach the model the player's style
**everywhere**, including middlegame tendencies (trades queens early, attacks the king,
misses back-rank tactics). That matters most for preparing against a specific opponent.

## What it would involve
1. **Data:** every (position, move the player chose) pair from their games, about 40–50
   per game. Use one time-control family (rapid and bullet styles differ) and recent games
   first (ratings and style drift). Hold out the newest 20% of games for testing.
2. **Training:** keep training only Maia-3's final layers (the move "policy head") on
   those pairs, on the Mac's GPU, with a **KL-divergence penalty** that keeps predictions
   close to the original Maia at the player's rating. With few games, that penalty is
   what stops it from just memorizing them. Minutes per player for the 5M model.
3. **Output:** one model file per player, e.g. `data/models/<username>-rapid.pt`
   (about 21 MB, ignored by git like the rest of `data/`).
4. **Use:** a new `FineTunedMaia` class implementing the existing `MovePolicy` interface
   (`policy/finetuned.py`); `players.py` picks it instead of plain Maia when a model file
   exists. Nothing else changes: simulator, judges, compare and UI work as they are.
5. **Command:** `openingsim finetune <username> [--tc rapid]`, which trains, tests, and only
   saves the model if it beats the current approach on held-out games.

## How we'd know it works
On the held-out games, compare three predictors of the player's real moves:
Maia alone, habits + Maia (today), and fine-tuned Maia (+ habits). Measure exact-move
accuracy and log-likelihood **separately for opening and after-opening moves**: the gain
should show up mostly after the opening, where habits don't reach. Then run `backtest`
to confirm simulated scores still match real results.

## Data needs
The original spec says 500+ games minimum; more is much better. From memory of the
research on personalized Maia models, gains in exact-move accuracy were a few percentage
points with thousands of games per player; we'd measure our own.

| Player (stored now) | Rapid games | Worth fine-tuning? |
|---|---|---|
| qwerty22446688 | ~11,800 | yes, the ideal first candidate |
| mihburkov (Lichess) | ~500 | borderline |
| Hmcghee725 | ~590 rapid (~5,000 bullet) | borderline for rapid; maybe for bullet |
| ananduri123 | ~220 | probably too few for now |

## Risks / notes
- **Overfitting** with small samples: mitigated by the KL penalty and the held-out test.
- **License:** Maia-3 is AGPL-3.0; fine-tuned weights are a derivative. Fine for personal
  use; matters only if this is ever offered as a hosted service.
- **Effort:** roughly 4–8 hours including the evaluation.
