# Synthesis of the latent-bridge-zo pilot (2026-12-25)

Status: exploratory summary of `results-2026-12-20.md` ("the note").
Nothing is preregistered. No number here is new or recomputed; section
references are to the note. Where sections disagree, the later one is
followed. The note states that nothing in it supports a claim under
the repository rule on new empirical claims. "Support" below means an
exploratory reading on one model pair and one host. Sections 2n to 2p
use three seeds; the other numbered runs (1 to 2m) use five.

Terms used below:
- sender, receiver: the frozen Qwen2.5-0.5B and 1.5B Instruct models.
- ridge map: a linear map fitted in closed form from a sender state to
  a receiver state; graft: placing a state in the receiver's pass.
- intact, deranged: the message of the same item, or of another one;
  swapped donor: a donor with the two colours exchanged.
- no message: the receiver alone. Without a message the receiver
  favours one label (A in the name and concept games, B in the
  two-object bridge games), so 0.25 is a floor set by label rotation
  or balance.
- held-out: the tested item (name, colour pair, context, template,
  noun pair, concept or category) is not in the fit. A context is a
  noun-pair-by-template combination.
- order: the noun order of the sender sentence; it is the receiver's
  on forward rows and exchanged on reversed rows. Query: which
  object's colour is asked.
- presence: share of rows answered with one of the two colours of the
  sentence; binding: among those, share with the queried object's.
- `End` source: one sender vector, taken at the `End` token and mapped
  to both colour slots. Second colour token: the same, from that
  token.
- (two-object bridge only) matched fit: both orders in the fit, one
  order per context, 12 contexts, the size of a one-order fit; half
  fit: the 6 contexts of one order inside a matched fit.
- bag: the description lower-cased, without punctuation or stop-list
  words, order kept.
- game mode: penalty chosen on the receiver's log probability of the
  correct label (on accuracy in section 2o; imposed in section 2p).

## 1. What the pilot asked

The framing (`framing-2026-12-18.md`, section 1) asked whether a
low-rank linear map between two frozen models can be learned from a
scalar task signal by zeroth-order perturbation, and how far it lands
from the same map trained by backpropagation. It states that this
compares two optimisers on one adapter and does not test the emergence
of a private code between agents. It planned a first feasibility stage
(stage 0) before any optimiser (section 6).

The note reports closed-form maps and grafts. It reports no
zeroth-order arm and no gradient-trained arm: the framed comparison is
not answered. The ridge maps are fitted on receiver states, not
learned from a task signal; the receiver's score enters only the
choice of the penalty. Stage 0 and four other early modules were run,
but the note reports them without numbers because their cells are not
in the repository. Qualitatively, final-token grafts and
relative-anchor codes did not transmit the target, and a
vocabulary-space bridge sat at the floor, apart from a spelling leak
since removed and one cell that was not confirmed (section 3).

## 2. What was run

| Sec. | Module | Question, in a few words | Run name |
|---|---|---|---|
| 1 | two-object self-graft | which positions carry the answer | `twoobj_full2` |
| 2 | ridge name bridge | does a name absent from the fit pass | `ridge_bridge_full` |
| 2b | per-row strata | what the name result depends on | `ridge_rows_full` |
| 2c | two-object controls | is `End` read or needed | `twoobj_controls_full` |
| 2d | ridge, two selections | effect of penalty selection | `ridge_full2` |
| 2e | two bindings | two colours through the bridge | `compose_bridge_full` |
| 2f | described concept | word not in the description | `concept_described_full6` |
| 2g | category of exemplar | unseen exemplar, seen category | `concept_category_full6` |
| 2h | ridge, wider grid | were grid edges limiting | `ridge_full3` |
| 2i | both noun orders | colours by object in both orders | `compose_bridge_full2` |
| 2j | categories held out | unseen category | `concept_category_full7` |
| 2k | lexical folds | concept with no shared stem | `concept_described_full7` |
| 2l | lexicon identity map | map fitted on outside words | `concept_category_full8` |
| 2m | word maps, paraphrase | words, bag, other description | `concept_described_full8` |
| 2n | order or context out | what the `End` read-out needs | `compose_bridge_full3` |
| 2o | accuracy selection | selection rule and fit size | `compose_bridge_full4` |
| 2p | fixed penalty | swapped donors, penalty imposed | `compose_bridge_swap5_*` |
| 3 | earlier modules | earlier grafts, anchors, vocabulary | `cells-early-modules.json` |

## 3. What the results support

S1. In the receiver's self-graft, the colour answer is carried by the
colour-token positions. Grafting both gives intact 0.992 to 0.998 and
deranged 0.0005 to 0.0034 (replace, block 0). Grafting the receiver's
own `End` state at the `End` position stays at 0.240 to 0.260 (floor
0.25). This is not the `End` source of S3 to S5, where a sender vector
is mapped into the colour slots. From block 16 on, later layers no
longer need to read the colour positions, with a partial copy from
block 8. One model, two queries, five seeds that share states
(sections 1, 2c).

S2. A ridge map carries information that picks out a name absent from
the fit, and the receiver uses it (name token, sender block 11,
receiver block 0). With the penalty chosen on reconstruction: 0.514 to
0.741 per seed, deranged 0.229 to 0.241. Chosen on receiver log
probability, a different procedure with the receiver in the loop:
0.643 to 0.886; on rows whose label is not A, intact 0.699, deranged
0.047, no message 0.023. These figures are at full rank. With the
output projected to rank 8, most of the effect is lost (0.288 to 0.358
under reconstruction selection; 166 to 205 of 572 under log
probability selection); only one reduced rank was tried, with a
penalty tuned at full rank. The note's most economical reading is an
alignment of name features between two models of one family sharing a
tokenizer, not evidence of a richer latent code. The size depends
strongly on template and correct label (sections 2, 2b, 2d, 2h).

S3. With both noun orders and every context in the fit, and the
penalty chosen on receiver log probability, the receiver given the
mapped `End` vector answers the colour of the queried object on
held-out ordered colour pairs: 467 to 480 of 480 per seed, order and
query (sender blocks 11 and 21, receiver block 0, three seeds). On the
six pairs whose swap is also out of the fit, it answers the swapped
donor's colour in 92 to 96 of 96 rows per order and query. This holds
in fitted contexts only. Each colour was fitted with each object in
each context and order, so an additive code still covers a held-out
pair, and a code by noun is not separated from one by position
combined with order and context. The penalty sits at the lowest grid
value in 16 of 30 fits. Held-out pairs were not measured again under
accuracy selection (sections 2i, 2n, 2o).

S4. Fitted on one order, the map mostly follows order of mention
(held-out colour pairs, log probability selection, three seeds). On
the other order the receiver answers the other object's colour in 430
to 480 of 480 rows at block 11, and in 294 to 428 at block 21, with
distractors. Object and position coincide in such a fit, so its score
on its own order is not evidence of object binding. On held-out
contexts, under accuracy selection, a two-order `End` fit of 12
contexts gives 103 to 132 of 240 on each order, both queries pooled.
That is below a one-order fit of 12 contexts on its own order (215 to
234), above it on the other order (9 to 41), and below a fit on the
same 6 contexts of the scored order alone (137 to 216): on the scored
order, adding the same contexts in the other order lowers the count,
while it raises the count on the added order; the totals show no
consistent direction (section 2o).

S5. When a context, a template or a noun pair is out of the fit, the
penalty rule changes the picture (three seeds). Selected on log
probability, the two-order `End` maps are close to a constant message.
Selected on accuracy, on held-out templates and noun pairs they give
804 to 885 of 1,920, both orders pooled (488 to 527 before); per
order, 0.150 to 0.248 above no message. Noun pairs are readable on
forward rows only. Most of the rise comes with presence (0.50 to 0.56
before, 0.78 to 0.93 now), and the mean log probability of the correct
label falls further below no message. Binding per order, nominal floor
0.5, is 0.48 to 0.50 on noun pairs (forward rows), 0.50 to 0.59 on
templates, and 0.51 to 0.63 on held-out noun-pair-by-template
combinations, where it depends on the selected penalty. At the
selected penalties (0.1 at block 21, 1 at block 11), the swapped-donor
contrast is positive at both queries on templates at block 21 and not
at block 11. With the penalty imposed (section 2p), it is positive at
each sender order and query at both blocks at 0.1 (12 of 12 entries
each). At 1 it is not, at either block: 6 of 12 at block 11, which
favours the colour mentioned second, and 9 of 12 at block 21, positive
at query 0 and near zero at query 1. At equal relative penalty the
difference between the blocks thus does not appear in that form. Block
and absolute penalty are not separated: the absolute penalty is 17 to
21 times larger at block 21 at the same grid value, and the two cells
closest in absolute penalty (block 11 at 1, block 21 at 0.1, a factor
of 1.7 to 2.1) are the two that differ. At 0.1 the contrast, both
queries pooled, is still higher at block 21. Binding at both queries
is not read on noun pairs. The contrast is a count without a standard
error or test, and the three seeds score the same maps (sections 2n,
2o, 2p). On held-out noun-pair-by-template combinations, block 11
gives a positive contrast at both queries at selected penalty 0.1 (two
seeds) and a preference for the colour mentioned second at penalty 1
(one seed); at block 21 the contrast is -1 to +44 at 0.1 and -8 to +18
at 1.

S5b. The second colour token, also a single sender vector, keeps more
binding than `End` on held-out noun-pair-by-template combinations: 352
to 363 of 480 with binding 0.72 to 0.79, against 223 to 260 and 0.51
to 0.63 for `End` (two-order fits, accuracy selection, three seeds).
On held-out templates it gives 1,035 to 1,181 of 1,920 with binding
0.57 to 0.73, unevenly: 326 to 374 of 480 correct when the queried
object is mentioned second, 147 to 278 when it is mentioned first. On
held-out noun pairs it answers the colour mentioned second, with
binding 0.49 to 0.51. Its matched fits mostly do the same; they also
select a higher penalty, so size and penalty are not separated
(section 2o).

S6. Exemplars of categories absent from the fit are placed in the
right category by the receiver through an identity map fitted on 2,048
vocabulary pieces outside the item lists (word fragments and
non-English words included): 0.919 to 0.947 across six cells (pooled over five fold
partitions), against 0.967 for the word as text. A map onto the fitted
categories gives 0.326 to 0.358 (940 to 1,031 of 2,880), against 716
for no message. An identity map of the same class, fitted on the 96
training exemplars onto their own words, gives 0.517 to 0.549, with fewer targets and rows. The lexicon holds
near words of the test categories; one lexicon draw; no token-table
baseline. The map is fitted to pass word identity; the receiver does
the categorising (sections 2j, 2l).

S7. For a described word absent from the fit, the gain is weak and
survives the clean fit, which drops every item sharing a content stem
or a five-letter prefix with the test descriptions: intact 224, 213,
223, 229 of 656 in four cells (site by target), sender block 21 only,
against 160 with no message and 295 for the last content word given to
the receiver as text. About half of the excess comes from occupations.
The gain sits where the sender itself solves the game; per seed, the
interval over no message excludes zero in three or four seeds of five.
A fit of the same size without that exclusion does not differ
detectably, but a loss of up to about half the gain is not excluded.
The description reduced to a bag gives 204 and 212 against 224 and 213
(last description token, block 0 and embedding; sections 2f, 2k, 2m).

S8. With the tested concept itself in the fit, but only in its other
description, the 580 of 656 rows that share no stem with the fit give
0.388 and 0.391 (block 0, embedding), +0.142 and +0.148 over no
message (differences are means over concepts). This meets the
wording of the first criterion of the module's outcome guide (gains
persisting at zero overlap and across paraphrases). It is below the
last content word given as text on the same rows (0.445; no interval
computed), so transmission of salient words is not excluded. One site, one sender block, far below
the fitted description (section 2m).

## 4. What the results do not support

- That zeroth-order was compared with backpropagation: neither arm is
  reported (framing sections 1 and 7; no such arm appears in the
  note).
- That `End` is "written but not read", or that `End` is not needed in
  general: still not established (sections 1, 2c, 4).
- A capacity bound, from the one-colour graft or from the rank-8
  result (sections 1, 2, 2d).
- That the embedding target is worse than block 0: the gap came from
  penalty selection on reconstruction error (sections 2, 2d).
- That the final token (last token of the sender's chat prompt, name
  game) at sender block 11 carries nothing. On rows whose label is not
  A, a small excess over no message remains (+0.016 and +0.028) at the
  grid edge, while the mean log probability stays below no message in
  four of five seeds; the site is still open (sections 2d, 2h, 5).
- That the sender states hold, or lack, an object-indexed code: only
  ridge maps were tried, with no sender-side intervention (sections
  2e, 2n, 2o).
- That the small excess over deranged on held-out templates or noun
  pairs under log probability selection is binding: it reflects which
  colours are present (section 2n).
- That a near-zero shuffle contrast means an unused message: the
  message can be constant (section 2n).
- That the gap between matched and one-order `End` fits is only a
  matter of fewer rows of the scored order. Along one path between the
  two fits, at selected penalties that differ, the step from 12 to 6
  contexts of the scored order is 42 and 37 per cent of the mean
  difference; this is a description, not a decomposition into causes
  (section 2o).
- That fit size alone explains why the matched second colour token
  fits answer the colour mentioned second: size and penalty are not
  separated (section 2o).
- That a category feature passes. The lexicon map passes word
  identity and the receiver categorises; transmission of anything
  computed beyond the input token's identity is open (sections 2g,
  2l).
- That the concept passes rather than salient words through their
  meaning. The main map on the last word alone recovers 0.32 to 0.61
  of the gain; keyword baselines are not bounds (sections 2f, 2k).
- That single-word states lack the information: the word-to-concept
  maps stay near no message, and the run does not separate that from
  a map that cannot learn it from 76 to 133 concepts (section 2m).
- That the bag contrast measures syntax, or that the paraphrase excess
  over the clean fit comes from the concept being fitted (section 2m).

## 5. Open questions the note leaves (from its section 5)

- Penalty and grid: the final-token site at sender block 11; a grid
  below 1e-05 on held-out pairs and in one half fit.
- Composition: a lower-rank or non-linear map in the context regimes;
  a sender-side intervention; held-out pairs with matched fits; more
  than two matched assignments; a test-penalty curve for the second
  colour token; swapped donors at equal absolute penalty, blocks 11
  and 21, and at other penalties than 0.1 and 1; inner folds of
  `seen_pairs*` stratified by noun pair; a per-template breakdown of
  the template result at both blocks; an 18-context fit.
- Described concept: a shuffled-order bag; lexically separated inner
  folds; a paraphrase fit matched in descriptions per concept; a
  second site and sender block.
- Category: a category map with more targets; exemplar
  identification; a token-to-embedding table; a lexicon without near
  words; fits of equal row count.
- Coverage: two-object follow-ups of section 2c; blocks 2 and 4 in
  game mode; a second model pair and host.

## 6. Limits that hold for everything above

- One model pair, sharing a tokenizer, on one host; ridge maps only.
  Apart from the receiver's own grafts, the maps write mostly into the
  embedding or block 0, so little is known about deeper receiver
  blocks.
- Seeds share source states and are not replications. Where fits pick
  the same penalty, seeds can score the same maps.
- Exploratory: no preregistered threshold. The game grids of 2f and 2h
  were set after a grid edge had been seen, the best cell of 2f was
  picked after the fact, the accuracy criterion of 2o was adopted
  after the outer-row curve of 2n had shown more correct answers at
  low penalties, on the same items, and the matched fits of 2o were
  introduced to answer a point left open by 2n. The two penalties of
  2p were imposed after the results of 2o had been read.
- Standard errors and intervals cluster by names, pairs or concepts,
  and are not replication uncertainties. No correction over cells.
- Some quantities are copied from run summaries without recount (in
  2n: selection criteria and unselected-penalty diagnostic; in 2o:
  bootstrap intervals, penalty selections, test-penalty curve; in 2p:
  bootstrap intervals, penalty selections).
- Review: code written by Codex and reviewed by Claude Opus (in 2i, 2j
  and 2k the last fixes were reviewed after the run; the queue scripts
  of 2l and 2m were not independently reviewed); note drafted with LLM
  assistance (2o by a Claude Sonnet agent) and checked by Claude Opus
  critic passes (three for 2o, the corrections of the third applied
  and not re-read); this synthesis drafted by Claude Sonnet and
  checked by two Claude Opus passes, the corrections of the second
  applied and not re-read. Section 2p and its lines here were drafted
  by a Claude Sonnet agent and reviewed by a Claude Opus critic pass
  that recounted the per-row files with its own script; its
  corrections were applied and not re-read. The note records no
  complete human reading.
  A blind review by another model family (Gemini, no code execution)
  was done; its findings were checked against the code and the cells,
  and not all were confirmed; a second one (Codex) is planned.

## 7. Decisions for the PI

P1. Composition: which item of part 5, if any, comes next? Swapped
donors at equal relative penalty on held-out templates were run
(section 2p). Options of the present code cover a grid below 1e-05,
held-out pairs with matched fits, and held-out pairs under accuracy
selection (not in the note's list). A lower-rank or non-linear map, a
sender-side intervention, more matched assignments, an 18-context fit
and a curve for the second colour token need new code. Or none.

P2. Concept and category: which item of part 5, if any? Options of the
present code cover a second site and sender block, and a lexicon fit
of equal row count. The others need new code or new items. Or none.

P3. Coverage: a second model pair and host; two-object follow-ups
(attention masking needs new code); receiver blocks 2 and 4 in game
mode; the final-token site at sender block 11; or keep the present
scope.

P4. Status: stay exploratory or become a preregistered study (framing
D5)? Is the framed zeroth-order against backpropagation comparison
(framing stages 1 and 2) still wanted, or set aside? Those stages are
not ready to run: loss, parameterisation and rank, and backend are
still open (framing D2 to D4), and rank 8 lost most of the effect in
the name game. Framing D1 (cross-family pair), D6 (cross-reading two
lab notes) and D7 (quantum track) are also still open.

P5. Before anything relies on this: a complete human reading of the
note, the planned second outside review (Codex), both, or none for
now?
