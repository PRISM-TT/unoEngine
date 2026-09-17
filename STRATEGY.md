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
- **Normal draws vs penalties.** Only normal `draw` events establish
  absence. `penalty_draw` and `initial_draw_two` are acquisitions of unknown
  cards and never constrain beliefs. An unresolved multiplier chain is
  reconstructed from public `play` events: Draw Two adds 2, Wild Draw Four
  adds 4, and `penalty_draw` clears the chain.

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
  hypergeometric term, two when the absence context is stale).
- **Card conservation.** Covered cards are real cards already allocated, so
  the free sample is conditioned on them: it is drawn from the pool with the
  covered cards removed, not from the full pool. In the three-card example
  (one match, one covered non-match, one free card) this corrects `must
  draw` from 2/3 to the enumerated 1/2.
- **Absences persist across context changes.** A draw on Red 7 proves no
  Red, no 7s of any colour, and no Wilds -- and all three facts survive a
  change to e.g. Blue 7. Covered cards are therefore modelled as a second
  sample from the unknown pool minus the excluded faces (old colour, old
  kind/value, all Wilds); the free sample is then drawn from the remaining
  pool once those covered cards are allocated. Only the independence of the
  two samples is approximate.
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

1. **Finish immediately** when a legal play empties our hand, or when a
   turn-preserving Skip chain guarantees the finish on a later turn. A
   multiplier now hands the next seat a stack-or-draw decision, so it is not
   treated as a guaranteed return of the turn.
   E.g. Red Skip + Red Reverse with two players left: Skip -> Reverse is a
   forced finish and is taken over the higher raw Reverse score.
2. **Continue an incoming multiplier** when possible. The strategy prefers a
   legal stack over `draw`: Draw Two is valid only on Draw Two, while Wild
   Draw Four is valid on either multiplier. The score credits the accumulated
   penalty and the larger contribution of a Wild Draw Four.
3. **Short-hand opponents** per attack: Draw Two / Wild Draw Four first,
   then Skip, then Reverse. The defence weight (20 / 15 / 10) is scaled by
   the victim's estimated chance of finishing in the context we leave -- a
   one-card seat's `P(can play)` (a two-card seat is scaled by `0.2`), so a
   history-proven dead card earns nothing. Draw Two / WD4 also add the value
   of the forced cards separately (+1 per card), and a Reverse earns nothing
   when the denied seat still moves next (the two-player case). Handing the
   upcoming move to a live threat costs -10 scaled the same way.
4. **Otherwise** score every legal option:
   - follow-up plays remaining in our hand, doubled with 2 cards to set up
     the finish. When the move keeps the turn (the initial colour choice or a
     Skip) the context is exactly what we act on next, so small hands get a
     bounded lookahead over our own cards; otherwise the count is halved
     because intervening players can change the top;
   - must-draw probability of the upcoming unfinished seats under the
     resulting colour/top, weight 2.0 with 1.0 / 0.5 / 0.25 distance decay
     over all three opponents. Reverse plays are scored in the flipped
     direction; Skip/Draw plays start pressure after the denied/decision
     seat. The accumulated multiplier is included in the attack bonus;
   - Wild cost 1.5 / WD4 cost 1.0 at 5+ cards, half at 4, quarter at 3 or
     fewer (placement points reward surviving over hoarding), plus a 1.1
     tempo reward for playing so a playable coloured draw is spent rather
     than kept as a future option.
   `keep`, initial colour choices, normal `draw`, and penalty-accepting
   `draw` are scored on the same scale: `keep` is discounted like an
   unpreserved follow-up, and the
   initial colour is valued by the best play it enables (the engine keeps
   the turn after `choose_color`). A drawn Wild is kept exactly when its
   flexibility beats playing it -- with an extra +1.0 keep incentive when
   the drawn Wild is our only one and our hand has 5+ cards.

Reversed direction and finished seats use the observation's direction with
cyclic skip-ahead; `CHOOSE_INITIAL_COLOR`, `AFTER_DRAW`, and `TURN` all flow
through the same scorer, and any belief inconsistency still yields a legal
action (legality never depends on beliefs -- only on supplied legal ids).
