# Tried: "tactical filter" (not kept)

**Idea:** Maia gives every legal move some probability, so over thousands of simulated
moves it sometimes plays a 0.5% long shot (e.g. hanging a piece). Ignoring moves below a
threshold and re-spreading their probability should make games more realistic, at no
extra cost. Tested 2026-12-20.

**Result: no measurable effect.** 1000 games per setting, Stockfish judge, seed 1:

| White's score    | off   | < 0.5% | < 1%  | < 2%  |
|------------------|-------|--------|-------|-------|
| 1800 vs 1200     | 82.7% | 85.2%  | 83.4% | 84.3% |
| 1500 vs 1500     | 52.2% | 54.5%  | 53.3% | 54.3% |

All within the ±2–3% margin of error. Simulated moves rated < 1% by Maia: ~3%;
real players' moves: 1–2% (ananduri123, qwerty22446688). So the simulation is only a
little too "random", and filtering would also forbid moves humans really play.

**Takeaway:** long-shot blunders don't explain why an 1800 scores only ~84% vs a 1200
(the rating formula says ~97%). More likely causes to check instead: Maia's play changes
too little between ratings, or Stockfish's win/draw/loss model is too cautious for humans.

**To re-try:** a ~20-line wrapper policy (`TrimmedPolicy(base, min_prob)`) around Maia,
used as HabitPolicy's base. Note HabitPolicy must then add habit moves the base dropped.
