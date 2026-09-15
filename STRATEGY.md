# unoEngine benchmark strategy (Triad UNO v1, protocol 1.0)

Fixed deterministic heuristic over public-history beliefs. No ML, no search,
no randomness, no process memory: every decision rebuilds everything from
the current observation, so a restart is indistinguishable from a normal
turn. The returned checkpoint is always null.

## 1. Public-history reconstruction (`knowledge.py`)

Each decision replays the full `history` plus the current hand and pile
sizes:

- **Card counting.** Unknown pool = 108-card deck minus our hand minus the
  believed discard pile. Every played card is public, so the discard pile's
  identities are tracked exactly (play by play from `game_start`).
- **Recycling.** The engine keeps only the top discard when the draw pile
  empties. Any history event reporting a `discard_pile_size` below the
  tracked size therefore proves a recycle: all other discard cards re-enter
  the unknown pool and are never subtracted permanently. A reported size
  above the tracked size (impossible under the event rules) marks beliefs
  inconsistent instead of corrupting the pool.
- **Consistency guard.** The replayed top card and active colour must equal
  the observation's. On any mismatch, absence info and discard identities
  are dropped (unknown = deck minus our hand) and scoring continues on the
  safe fallback. Audited exact over 2,947 decisions across 30 engine games.
- **Normal draws vs penalties.** Only `draw` events establish absence.
  `penalty_draw` and `initial_draw_two` are acquisitions of unknown cards
  and never constrain beliefs; the two are tracked separately throughout.

A normal draw proves the seat held no legal card *before* drawing: no
active-colour card, no top value/kind match, no Wild, and no Wild Draw Four
(a WD4 would have been legal exactly when no active-colour card is held, so
holding one contradicts the draw). The constraint records the context
(active colour + top kind/value), the pre-draw hand size, and resets the
plays-after counter.

- **Acquisitions weaken absence.** Covered cards = `hand_before -
  plays_after + auto_kept`, clamped to the current hand size. Later draws
  and penalties add free (unproven) cards, so old absence fades as the hand
  turns over. A superseding draw replaces the constraint (latest info wins).
- **Keep semantics.** `keep_auto` proves the drawn card unplayable in the
  same context (+1 covered). Voluntary `keep` proves nothing about the drawn
  card (it was playable -- `AFTER_DRAW` exists only then) and leaves the
  constraint unchanged. `from_draw` plays spend the just-drawn card, not a
  covered one. Zero-card draws (`drawn: 0`, exhausted piles) establish
  absence with no acquisition.
- **Finished seats** clear their constraint; their zero hands need none.

## 2. Opponent estimates (`probabilities.py`)

Each opponent hand = covered cards + free cards. Free cards are modelled as
a uniform random sample without replacement from the unknown pool
(hypergeometric via exact `math.comb`; neutral prior conditional on the
public counts, with the absence data carrying the information).

- `P(must draw) = 1 - P(can play)`, computed exactly for the model (one
  hypergeometric term).
- **Wild Draw Four colour restriction** is enforced with no independence
  assumption: every active-colour card is itself playable, so "no match"
  already implies "no active-colour card" -- exactly the condition under
  which a WD4 is legal. The complement of "can play" is therefore simply
  "the free sample holds neither a match face nor a WD4".
- A matching-context constraint makes covered cards certainly unplayable; a
  changed active colour or top retires the constraint (all cards free).
  Retiring mildly overestimates opponents and therefore plays safe; this and
  the uniform-sample prior are the documented approximations.

## 3. Move selection (`strategy.py`)

Fixed priority, deterministic, ties by supplied legal-action order:

1. **Finish immediately** when a legal play empties our hand.
2. **Imminent opponent finish** (next unfinished seat holds exactly one
   card): Draw Two / Wild Draw Four (+20), then Skip (+15), then Reverse
   (+10). Penalties land on the next seat, skips remove them, reverses move
   them out of the next slot -- all under the event's direction/skip rules
   with finished seats skipped.
3. **Otherwise** score every legal option:
   - follow-up plays remaining in our hand (exact -- we know our cards,
     including the WD4 colour restriction), weight 1.0;
   - must-draw probability of the next two unfinished seats under the
     resulting colour/top, weight 2.0 (penalty hand-size changes are not
     modelled; the danger bonus carries penalty value);
   - Wild cost 1.5 / WD4 cost 1.0 for spending flexibility, plus a 0.1 tempo
     nudge for playing over keeping.
   `keep`, initial colour choices, and the forced `draw` are scored on the
   same scale, so a drawn Wild is kept exactly when its flexibility beats
   playing it, and the initial colour maximizes follow-ups plus blocks.

Reversed direction and finished seats use the observation's direction with
cyclic skip-ahead; `CHOOSE_INITIAL_COLOR`, `AFTER_DRAW`, and `TURN` all flow
through the same scorer, and any belief inconsistency still yields a legal
action (legality never depends on beliefs -- only on supplied legal ids).
