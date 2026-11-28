# Neuron study: tiny sessions

One question per session. One entry per session: the question, the objects (picked by a rule written first), the result, and the debrief. The next session starts from the last debrief.

Level for now (Shonu, 2026-11-27): real neurons only. The tree concept is held FIXED as the frame (not edited, always used).

**Names, definitions and the current object: `../DEFINITIONS.md` (locked).** The object is one parent and its children. Entries 1-4 below use retired letter labels: X = neuron 184, Z = calculated 184, P90 = trained 184, Y = random-start match of 184.

| File | Holds |
|---|---|
| `read3.py` | The reading tool: crops by band on both poles, intersection images, votes (the read), the readers of the write, and judge sheets |
| `cellpos.py` | Where in the 7 x 7 grid a neuron fires |
| `score_judge.py` | Scores the blind judges against the key |
| `coords.py`, `coords_checks*.py` | Session 3: do student channels match A's (firing) |
| `drift.py`, `drift_checks.py`, `bn_recal.py` | Session 4: how far each A-start filter moves from its own A filter (weights), with nulls |
| `out/<session>/` | Sheets and numbers (git-ignored). `_key/` is never shown to readers or judges |

How a session runs:

1. Name the objects, and the rule that picked each one.
2. Run `read3.py`: the same tool on every neuron.
3. Blind readers, all opus Explore agents. One reads the positive poles. One reads the negative poles and never sees the positive side. One reads the writes. They see labels only.
4. Read one essay passage in full.
5. Compare the neurons as verbs, with numbers next to the words.
6. Propose ONE line for the read or the write. Talk about it before any build.
7. Debrief.

## Objects (shared by sessions 1-2)

| Name | Object | Picked by |
|---|---|---|
| X | A (ResNet-18), `layer4.0` inner ch 184 | The kept member of the largest merged block-6 group at 50% (page v2 cut). This pick rule ignored 184's children. Corrected 2026-11-27: 184 is studied as a parent (see `../DEFINITIONS.md`) |
| Y | W50R_s0 (trained from random at 50%), `layer4.0` ch 139 | The highest firing correlation with X on 8,000 Broden photos (r .32; .31 on ImageNet) |
| R86, R219 | W50R_s0 `layer4.0` ch 86 and ch 219 | Y's two nearest rivals by the same correlation (.25, .21) |
| Z | Our page-v2 50% build: the `layer4.0` node that holds ch 184 (group [184, 300], index 93). Its read = ch 184's own read | Run on the BUILT network's own stream |

## Session 1 (2026-11-27): what do X, Y and Z do?

Tool: `scratchpad/vr_verbs.py` (now `read3.py`). Windows used mirror padding at the photo edges, which was a tool limit. 10,000 val photos.

| | X parent | Y trained | Z ours |
|---|---|---|---|
| Fires on | 20% of cells | 24% | 97% |
| Deepest negative | -2.18 | -3.26 | -0.43 |
| Positive verb | thin fine elements crowded into a centred patch, often radiating | small soft blob-type marks scattered over a region, no long straight lines | fine regular lines over the whole window, no centre |
| Keeps out | one compact rounded form seen front-on, split by a midline | hard closed rings, and rows of rounded units | barely a gate |

Reading: Y keeps X's distinction, widened (essay 225, 239, 251). Z has X's exact read, but the coarse layers before it changed what its inputs mean. Its gate is gone (essay 233).

Proposal (talked about, not built): the coarse read = the parent's distinction widened, with votes on the jobs of the coarse upstream nodes. The gate should close about as often as the parent's.

Debrief: Shonu approved this way of working. Open items: mirror padding, the write read only from mean images, whether Y is the right match, and no blind judge yet. These became session 2.

## Session 2 (2026-11-27): is the X / Y reading right, and what do the writes do?

Tool: `read3.py s2` (grey padding, crop sheets for the readers, rivals, judge sheets) + `cellpos.py`. 10,000 read photos (every 5th val photo). Judge photos: a different 10,000 (offset 1).

### 1. Padding fixed: Z's shift is real, and larger than a border effect

| | X | Y | Z |
|---|---|---|---|
| Mean pre-activation, middle cell | -0.32 | -0.36 | +0.22 |
| Fire rate, middle cells | .12-.15 | .19-.21 | .95-.97 |
| Fire rate, outer ring | .22-.55 | .23-.58 | 1.00 |
| Share of top-250 max cells on the outer ring (no position effect = .49) | .52 | .37 | .95 |

Z's whole map is moved up by about +0.5, and the ring moves up even more. X and Y have only the usual top-row lift.

### 2. The match: X's job is spread over three trained neurons

| Blind reader's answer | Closest to X | How it differs from X |
|---|---|---|
| Positive side | Y | Both mark fine, dense texture packed into a compact soft patch. Y is wider toward soft fluff and scattered speckles. Y drops X's hard regular repeats (spokes, chainmail, fins). Those fit R86 (regular periodic straight structure) and R219 (small regular units on a rounded surface) |
| Negative side | R219 | Both keep out a compact rounded form in the centre with dark eye-like spots. R219 needs dark dots on a pale smooth mass and goes deeper (-3.72 against -2.18). X's glossy radial discs go with Y's gate instead (hard concentric rims) |

| Neuron | Positive verb | Keeps out | Fires on | Negative range |
|---|---|---|---|---|
| X | fine, dense, repeated small-scale texture in a compact round patch, against smooth surface | one compact, rounded, symmetric form filling the window (a pair of dark spots facing the camera, or a glossy radial disc) | 20% | -2.18 to -1.21 |
| Y | soft, fine-grained, dense texture filling a soft-edged patch, against smooth surface | a hard circular rim, ring inside ring, and rows of small round or boxy units | 24% | -3.26 to -1.87 |
| R86 | regular periodic straight structure (bars, lattice, rows of characters) | thin dark pointed lines splayed out of a core | 32% | -2.87 to -1.77 |
| R219 | small regular repeated units wrapped over a rounded surface | small dark round spots inside a compact pale smooth mass | 25% | -3.72 to -2.10 |

Unexplained strong crops (reader gaps), out of 32 per sheet: positive X 1, Y 4, R86 2, R219 3. Negative X 5, Y 5, R86 8, R219 12.

Reading: the trained 50% network does not hold X in one neuron. It splits on a different line: soft against hard (Y = soft texture, with hard rings in its gate). X splits fine elements (soft or hard) against a front-on rounded form. Essay 99: "Our smallest model only has a rough version, with cars and dogs together but not by pose": a small model can group along a different, rougher line.

### 3. The writes, read from crops

| | Readers turned ON | Readers turned OFF | Write as one verb |
|---|---|---|---|
| X (+2.2 to +2.5 / -1.3 to -1.6) | smooth curved bare surface crossed by colour bands; hard straight-edged surface at the frame edge; pale rounded lit blob on a textured surround | bold two-tone patches; flat fan-shaped sheet of fine radiating veins; whole upright figure at small scale (reader gap: one crop) | toward close surfaces that fill the window, away from fine detail and whole small figures |
| Y (+1.0 to +1.5 / -1.0 to -1.5) | convex tapered profile (reader gap: one crop); bright flat panel with small high-contrast marks; front-on close surface of fine soft texture | tall upright forms with vertical folds, in rows; reader gap (no shared pattern found); one compact upright body with a rounded top | toward close surfaces that fill the window, away from whole upright forms at mid scale |

Reading: X and Y push the flow the same way on scale and layout (close, frame-filling surface against a whole figure seen from further away). They differ on texture. X's write is stronger. The session-1 write reading from mean images ("centre spot vs window-filling layouts") did not hold up once crops were read.

### 4. Blind judge (checklist step 10), noun-free verbs only, held photos

Share of the judge's 24 picks that are real targets (chance .50). Two judges, A and B.

| Sheet | Real words (A, B) | Control words (A, B) | Margin |
|---|---|---|---|
| X positive | .83, .79 | .67, .71 | +.12 |
| X negative | .79, .75 | .71, .71 | +.06 |
| Y positive | .71, .75 | .62, .58 | +.13 |
| Y negative | .79, .75 | .46, .54 | +.27 |

The real words beat the control words on all four sheets, for both judges. But the controls score high (.46-.71), so the test is weak. The control words were other texture words that partly fit (for example, "fluffy strands" fits the fur around front-on faces). The X negative verb (+.06) is not separated from its control. Fix next time: unrelated control words, and distractors from neurons with a similar texture.

### Debrief (2026-11-27)

| Item | State |
|---|---|
| Mirror seams | Fixed |
| Writes read with crops | Done. X and Y agree on scale and layout |
| Is Y the right match? | Only for the positive side. X's gate matches R219. X's hard repeats match R86 and R219 |
| Blind judge | Real beats control everywhere, but the controls are too close to the real words. X negative not separated |
| Z | Its whole map moved up by about +0.5. Upstream of the read, not in it |

Questions for session 3 (Shonu picks):
1. Does the trained network re-cut X's distinction (soft against hard), and does X's soft half map one to one onto Y? Read X's positive crops split by Y's firing.
2. Where does Z's +0.5 shift come from? Read its votes on the calculated stream against X's votes on A's stream, voter by voter.
3. Make the judge test fair (unrelated controls, harder distractors), then re-judge X negative.

## Session 3 (2026-11-27): are a student's channels just a reordering of A's?

Why: X's read and Y's read can't be compared weight by weight. Y's network picked its own channels. If that is only a reordering, one translation table fixes it. If not, the change is part of what distillation does.

Tools: `coords.py` (all layers, 2 sets of 5 val photos), `coords_checks.py` (before the ReLU, 3 x 3 neighbourhood), `coords_checks2.py` (4 against 9 training photos, width-matched reverse, start point, stitch). Numbers: `out/s3/coords*.json`. Reading only. No class labels. Tool checks pass: A against A gives 1.0, a shuffled A is recovered exactly, planted 2-channel merges give k90 = 2.

### Grade corrections to session 2 (from re-reading the saved sheets)

| Session-2 claim | Grade now |
|---|---|
| Z's map moved up by +0.5 | Strong (size). Cause not measured |
| X and Y writes agree on scale | Weak (one reader pass, no judge) |
| X's positive side is closest to Y | Medium (only 3 candidates were offered) |
| X's gate matches R219 | Weak. A non-blind look: X's negative = smooth short-coat dog faces + glossy round metal. Its metal half looks like Y's negative (hard round machine parts). R219's negative dogs are pale and fluffy |
| X is split over three trained neurons | Not tested. See below: a weak best match is normal for any channel of a random-start student |

### Result

Medians over all live channels, held-out photo, 10 photos (train on 9) unless marked.

| Layer | Student | Best r with one A channel | Fit from all A channels | Note |
|---|---|---|---|---|
| stem | W100R / W50R (random start) | .84 / .83 | .88 / .90 | Close. About 3 A filters per student filter |
| l1 | W100R / W50R | .41 / .40 | .58 / .56 | Not a reordering. No channel above .8 |
| l2 | W100R / W50R | .35 / .36 | .40 / .43 | |
| l3 | W100R / W50R | .32 / .32 | .22 / .25 | Data-limited: 4 to 9 training photos doubles the fit (.11 to .22). A lower bound |
| stem / l1 / l2 / l3 | W95P (started from A's channels) | 1.00 / .99 / .98 / .96 | 1.00 / .99 / .96 / .90 | Stays in A's coordinates |
| stem / l1 / l2 / l3 | W50P_s0 (started from A's top 50%) | .98 / .77 / .67 / .63 | .99 / .74 / .58 / .36 | Mostly A's coordinates. Drift grows with depth |
| same | W50P_s0_ph4 (best 50% net, KL .58) | .98 / .70 / .66 / .60 | .98 / .73 / .60 / .41 | Same picture |

| Check | Result |
|---|---|
| Size, width matched (A from the student, l1 / l2 / l3) | W50R .36 / .24 / .12 = a random half of W100R .36 / .26 / .13. No size effect beyond channel count |
| Before the ReLU, 3 x 3 neighbourhood (l1, A to W100R) | .54 becomes .63 (pre) and .65 (3 x 3). Still far from 1 |
| Same recipe, different size (W100R to W50R, l1 / l2 / l3, pre-ReLU) | .68 / .56 / .40. Closer than A to either |
| Stitch: A's l1, mapped, into the student's layer2 | W100R and W50R: l2 R2 .64, relative error .46-.50 (null about 1). W50P: .79, .34 |

Reading:
1. Not a reordering. From layer 1 on, a student started from random has no channel that copies an A channel, and a linear map from all of A explains about half of l1. This holds at full size too.
2. The difference comes from the START, not from the size. W100R and W50R are equally far from A. Students started from A's own channels stay close: W95P is essentially A. W50P drifts with depth (best r .63 at l3).
3. The best half-size networks (W50P) live mostly in A's coordinates. So keeping A's coordinates is compatible with a good 50% network.
4. For sessions 1-2: Y (W50R) is a random-start channel. Its .31 match with X is what any random-start channel gets. It is not evidence that X in particular was re-cut.

Leads only (not tested): Y139's best A channels on 5 photos (in-sample greedy, 245 cells) were 19, 446, 88, then 184 (= X). The top-k90 table in `coords.json` lists channels that do not fit. Do not read it.

Tool limits: linear maps only. l3 and deeper are data-limited at 5 photos (196 and 49 cells per photo). The stitch was cell-level at l1 only. W5R s0 against s1 was no seed control (both networks are very weak, top-1 .12).

### Debrief

Questions for session 4 (Shonu picks):
1. Use W50P (mostly in A's coordinates) as the trained 50% reference for the read. Its channels start as known A channels, so X's read and its trained read compare weight by weight. Is X kept in W50P?
2. In W50P, read what the drift is. Is a drifted channel a merge of a few related A channels, or something new?
3. Random-start students: does any nonlinear map close the gap, or do they hold different content?

## Session 4 (2026-11-27): does an A-start (P) student get better by leaving A's coordinates?

Why (Shonu): is a student's own set of coordinates only another way to hold the same concepts, or are A's coordinates the better way? Does the choice change the optimum? Note: the A-start baseline he asked for already exists. The P runs start as A cut to its kept channels.

Tools: `drift.py` (weights only), `drift_checks.py` (planted null, BN, photo-set and X checks, weights only), `bn_recal.py` (BN only, 2,000 train-split photos for BN, 2,000 held for KL), `null5.py` (per-conv chance level: 2,000 random directions of the same input size, weights only). KL per checkpoint uses the trainer's 2,000 held photos. Numbers: `out/s4/*.json`. No class labels.

| Measure | Meaning |
|---|---|
| own cos | cosine of a student filter with its own source filter in A (one filter in A per student filter) |
| own best | share of student filters whose closest A filter is still their own source |
| planted | own best for a planted filter: the source plus a RANDOM drift of the same size (same own cos) |
| drift cos | cosine of the drift of the same filter in two runs (the source direction removed first) |

Tool checks pass. The cut gives 1.00 everywhere. A random-init student gives own cos about 0 (95th percentile of |cos| .05-.23 at 50%). The final W50P_s0 checkpoint gives held KL .934 (saved best .929).

### Result 1: at 50%, each filter keeps about half its direction. At 5%, little is left

Median own cos (stem / l1 stream / l2 stream / l3 stream / l4 stream / fc):

| Run | own cos | Test KL |
|---|---|---|
| W95P_s0 | 1.00 / .99 / .99 / .98 / .96 / .99 | .098 |
| W50P_s0 | .98 / .72 / .60 / .57 / .53 / .73 | .932 |
| W50P_s0_ph4 (best 50%) | .93 / .54 / .48 / .46 / .48 / .66 | .581 |
| W5P_s0 | .73 / .44 / .27 / .23 / .17 / .36 | 3.739 |
| random init (null) | about 0 | |

own best against the planted null (l1 / l2 / l3 / l4 stream):

| Run | Real | Planted (random drift) | Reading |
|---|---|---|---|
| W50P_s0 | .98 / .91 / .96 / .99 | 1.00 / .94 / .98 / 1.00 | Same as a random drift. own best adds nothing beyond own cos |
| W50P_s0_ph4 | .86 / .71 / .88 / .95 | 1.00 / .88 / .94 / .99 | Below the null. Its drift points toward OTHER A filters more than chance |
| W5P_s0 | .33 / .06 / .15 / .03 | .67 / .17 / .31 / .28 | Far below the null. The drift points toward other A filters |

So: at 50%, a P student keeps each A channel as its base (own cos about .5, far above chance). The best 50% run also moves its filters toward other A filters. At 5%, the filters are few (3 / 6 / 13 / 26 per conv) and small (3-234 inputs). Per conv, 128 of 240 filters (.53) keep own cos above the 95th percentile of chance (chance alone gives .05). At 50%: 2,391 of 2,400. So at 5% about half the filters keep a trace of their A filter. own best is far below the planted null, so the drift points toward other A filters. The P start then ends worse than R (3.74 against 3.57).

### Result 2: the drift is repeatable, even with other photos

Median drift cos of the same filter (null: filter o against filter o+1, about .01 everywhere):

| Pair | stem | l1 | l2 | l3 | l4 |
|---|---|---|---|---|---|
| W50P_s0 against W50P_s1 (other batch order) | .96 | .89-.92 | .86-.88 | .77-.79 | .69-.75 |
| W50P_s0 against W50P_s0_ph (+142,907 photos) | .94 | .84-.86 | .80-.83 | .66-.69 | .51-.54 |

The same filters drift more in both seeds (r .90-.99). The drift is set by the start and the goal, not by noise or by the exact photos. It is less shared in the deepest layer.

### Result 3: the first repair happens inside A's coordinates. P leads before any drift

| Step | 0 (cut) | 100 | 300 | 1,000 | 3,000 | 10,000 | 32,812 |
|---|---|---|---|---|---|---|---|
| W50P_s0 held KL | 8.41 | 4.84 | 3.33 | 2.33 | 1.84 | 1.46 | .93 |
| W50P_s0 own cos, l3 stream | 1.00 | 1.00 | 1.00 | .95 | .76 | .60 | .57 |
| W50R_s0 held KL (nearest logged step) | 6.80 | | | 4.57 (1,093) | 3.34 (3,279) | 2.41 (9,837) | 1.65 |

What moved in steps 1-300 (own cos 1.00): BN running mean and variance (relative change .46-.54). BN weights and biases moved less than .02, and filter norms did not change. Re-measuring only the BN statistics of the plain cut (no training) takes held KL from 8.41 to 6.23. So about 40% of the first repair (8.41 to 3.33) is BN re-measuring the cut network's inputs. The rest may come from weight changes too small to show in own cos. Tool limit: the BN test used centre crops, and training used mixup on random crops.

At step 1,000 (own cos .89 or more everywhere), P is at 2.33 and R is at 4.57. So the A start leads before it leaves A's coordinates. After step 1,000, KL falls further while the filters drift, and filter norms double. Time and drift move together, so this does not show that drift causes the later gain.

### Result 4: extra photos lowered KL at the same weight drift. The firing view disagrees in part

| Run | What changed | l1 / l3 stream own cos (weights) | Best firing r with A, l1 / l2 / l3 (session 3, 10 photos) | Test KL |
|---|---|---|---|---|
| W50P_s0 | baseline, 1x | .72 / .57 | .77 / .67 / .63 | .932 |
| W50P_s0_ph | + 142,907 photos, 1x | .72 / .58 | not measured | .701 |
| W50P_s0_mix | mixup every batch | .70 / .57 | not measured | .900 |
| W50P_s0_x2 | 2x length | .64 / .51 | not measured | .855 |
| W50W_s0_ph | x2, then + photos | .60 / .49 | not measured | .643 |
| W50P_s0_ph4 | + photos, 4x length, mixup | .54 / .46 | .70 / .66 / .60 | .581 |
| W50G_s0 | two-step cut | .76 / .62 | not measured | .916 |

The largest single gain (more photos: .932 to .701) came at the same weight drift. Weight drift grows with the number of steps. By firing, ph4 is barely further from A than W50P_s0 (l2 .66 against .67), although its weights drifted much more. So part of the extra weight drift may not change what the channels fire on. The session-3 firing read used 10 photos only.

### X (A `layer4.0` inner ch 184, sessions 1-2)

| Run | Kept? | own cos | Drift cos with W50P_s0 |
|---|---|---|---|
| W50P_s0 | yes (student ch 90) | .53 | |
| W50P_s1 | yes | .53 | .74 |
| W50P_s0_ph | yes | .62 | .54 |
| W50P_s0_ph4 | yes | .55 | .40 |
| W5P_s0 | no | | |

X is kept in every 50% P run, at its own index. It drifts as much as a typical l4 inner filter (median .49). So in W50P, "X's trained version" is student ch 90, compared weight by weight (session 3, question 1).

### Prior art (one agent; it read the relevant sections of each paper, not every page)

The Bansal 2021 row is partly from the abstract. One Kornblith 2019 number was read from a garbled table and is approximate.

| Question | Known | Open |
|---|---|---|
| Do random starts share coordinates? | No. Same-size random starts share subspaces, not channels (Li 2015). A linear layer joins them with small loss (Bansal 2021). Permutation alone joins them only when wide (Git Re-Basin 2022) | Not tested for a narrow student against its teacher |
| Is the A start a better optimum? | Full ImageNet, labels, long training: a random start matches or beats the pruned start (Liu 2019, structured pruning). Small budget with distillation: the pruned start is far ahead (Minitron 2024: KL .38 against 2.34) | No study varies the photo budget at a fixed width, P against R, under distillation |
| Does drift from the teacher help? | Not measured in any paper read. Liu 2019 only guesses that inherited weights can trap a net | Results 1-4 above are a first measurement |

So "a random-start student uses other coordinates" is a known result. It is not new by itself. The open and possibly new part is what the A start is worth at a fixed small width and a fixed photo budget, and what the drift is made of.

### Reading (graded)

| Claim | Grade |
|---|---|
| At 50%, a P student keeps A's channels as its base and changes each one by about half (own cos about .5, chance about 0) | Strong (weights). Tool limit: upstream drift changes what a filter's inputs mean, and weights cannot separate that |
| The drift is repeatable, across seeds and across photo sets | Strong (2 pairs). Less shared at l4 |
| The best 50% run moves its filters toward other A filters (own best below the planted null) | Medium. The next question is which A filters |
| The A start leads before any drift (step 1,000: 2.33 against 4.57) | Strong. But P also gets A's knowledge, so this does not separate A's coordinates from A's knowledge |
| About 40% of the first repair is BN re-measuring the cut | Medium (centre crops, not the training crops) |
| More photos lowered KL without more weight drift | Medium (one pair) |
| Better 50% nets drift more | Weak. It goes with the number of steps, and the firing view shows less difference |
| A's coordinates are the optimum, or are not | Not answered. Needs the held run (roadmap) |
| At 5%, about half the P filters keep a trace of A (128 / 240 above chance), the drift points toward other A filters, and the net ends worse than R | Medium. Few filters per conv. The KL order is narrow and not settled |

### Debrief

Answer to Shonu's question so far:
1. At 50%, the A start keeps A's coordinates. Each channel stays based on its A channel and changes by about half. The change is largely shared across seeds and photo sets (.51-.96), less so in l4.
2. The A start is far better than random with our photo budget (.93 against 1.61). It is better before any drift. But the A start brings A's knowledge as well as its coordinates. Our data cannot yet split the two.
3. The best 50% network moves its channels toward other A channels. This may be a kept channel taking on deleted A channels' jobs.

Questions for session 5 (Shonu picks):
1. What is the drift made of? Fit each filter's drift from the deleted A filters of the same layer, and separately from the kept ones, against a random-filter null. Read-only. It links to the tree track (kept parents take on cut children).
2. Same content in other coordinates? Stitch A's layers into W50R and W50P with a linear layer (Bansal's test), at more layers than session 3.
3. SCALE-UP REQUEST (needs a yes, and disk first: 12 GB free, rule is 15 GB): W50P held near its A start (does holding A's coordinates cost KL?), and W50R on the ph4 recipe (does more data close the R gap?).

## Tool (2026-11-27, night): coordinates parked, compare on the shared concept scale

Shonu parked the coordinate analysis (sessions 3-4). Go back to it only if a result is blocked because channels mean different things in different networks. Comparisons now use vecread, run the same way on every network. Details, tests and floors: `vecread/README.md`, section "Other networks".

| Network | vecread tag | Holds |
|---|---|---|
| A | `A` | X = ch 184 |
| page-v2 50% build | `v2` | Z = node 93, group [184, 300] |
| W50P_s0_ph4 | `W50P` | P90 = X's trained copy (ch 90) |
| W50R_s0 | `W50R` | Y139 |

Pair score = Spearman of the two concept profiles (`vecread.compare_nets`), layer4.0 inner neurons. For one pair, quote the RANK of the partner among all neurons of its network (`vecread.best_matches`), because the Spearman floors are wide (95th about .4-.6).

Is the scale valid? (`vecread/checks_nets.py`)
- On working networks, yes. A channel finds its own trained copy in W50P (read: median rank 1 of 256, top-1 .68). Head row c finds head row c in W50R, a random-start network (median rank 1 of 1,000, top-1 .55).
- On v2, no. v2 at 50% is at chance (KL to A 7.85, top-1 agreement .002). Its unmerged nodes have A's exact weights, yet rank about at chance against A. Even the same concept points another way in v2's stream (median cosine with A's direction: s3 .33, s4b1 .06). So Z cannot be compared on this scale until a build works.

| Pair | Write: Spearman, rank | Read: Spearman, rank |
|---|---|---|
| X - P90 (same channel, trained) | .62, 1 / 256 | .84, 1 / 256 |
| X - Y139 | -.29, 223 / 256 | .64, 3 / 256 |
| X - Z (v2: not valid, see above) | -.04, 100 / 256 | .56, 3 / 256 |

First look (numbers only, not a reading):
- X's trained copy P90 is X's best match in W50P on both sides.
- Lead only: Y139's READ is among X's 3 best matches in W50R (3 of 256). Its WRITE points the other way (223 of 256). Session 3 found their firing match ordinary (.31). One pair.

Cards: `vecread/results/neuron_study_cards.md`. Nouns there are Broden concept names, a comparison scale. Neuron jobs still come from the checklist.

## Tool (2026-11-27, midday): vecread on the trained 95%, 50% and 5% networks

Done. Details and all numbers: `vecread/README.md`, section "Other networks".

| Network | vecread tag | X's partner |
|---|---|---|
| A | `A` | X = ch 184 |
| W95P_s0 (95%, KL .0978) | `W95` | ch 174 (X's trained copy) |
| W50P_s0_ph4 (50%, KL .5814) | `W50P` | ch 90 (X's trained copy) |
| W50R_s0 (50%, random start) | `W50R` | ch 139 = Y139 |
| W5R_s0_x4 (5%, KL 3.5039) | `W5` | best matches: read ch 12, write ch 9 |

Our calculated builds keep A's stream channels, so their nodes are read with A's dictionary. The v2 dictionary was removed.

Compare any two neurons: `vecread/compare.py` (`match`, `top`, `card`).

Known answers: own trained copy at median rank 1 of 486 (W95, top-1 1.0) and 1-2 of 256 (W50P). Head rows: median rank 1 of 1,000 in W95, W50P and W50R; 18 of 1,000 in W5 (W5 agrees with A on 12.5% of photos; chance rank 500).

| Pair | Write rank | Read rank |
|---|---|---|
| X - W95 ch 174 | 1 / 486 | 1 / 486 |
| X - W50P ch 90 | 1 / 256 | 1 / 256 |
| X - Y139 | 223 / 256 | 3 / 256 |

## Talk chats and correction (2026-11-27, afternoon and evening)

Nothing big ran. Plain names from here on (see the definitions file).

| Item | What happened | State now |
|---|---|---|
| Write-shaped read | Idea: a coarse read widens toward the cut neurons whose write it can carry (the math of one training step). I summed it over all 511 neurons of the layer | The whole-layer form is withdrawn: it leaves the tree out. Allowed only over the parent's own children |
| Raw write cosine, neuron 184 against the other 511 in its layer | median .01, 95th percentile .10 (random .08), highest 395 (.21), lowest 77 (-.14), sibling 300 .04 | A whole-layer number. Not a tree reading |
| Rename | I renamed 184 "sibling, not parent", then reversed | Withdrawn. Names are locked in the definitions file, with a hook guard |
| Object | 184 was picked as a merged sibling. Its children were never read | Corrected. The object is 184 as a parent, with its 7 children in `layer4.1` (`s5/children.py`) |

The object in the tree (from saved files, `s5/roles.py` and `s5/children.py`):

| | Full network | Trained 50% network | Calculated 50% network |
|---|---|---|---|
| neuron 184 | parent of 17, 116, 143, 226, 237, 463, 500 | kept (channel 90) | merged with sibling 300 |
| its 7 children | all present | 17, 116, 143, 500 cut; 226, 237, 463 kept | all 7 merged into ONE `layer4.1` neuron |
| neuron 5 (184's parent) | parent of 73, 87, 184, 300, 301, 394 | kept; 73, 87, 394 cut | kept unchanged |

Finding: the calculated 50% network merges siblings with each other. It never folds children into their parent. The essay (223-251) folds children into the parent: "something closer to a general car neuron".

Open question for the next research chat (Shonu picks): does trained 184's read move toward its cut children's reads, against random cut neurons of `layer4.1`? Not checked yet: vecread has a read space only for `layer4.0` kernels (`s3k`). The 7 children above use the tree code's rule (reads 184's write MOST). The standing rule R1 uses a scored list of all readers. Shonu decides which rule the definitions file keeps.

## Session 6 (2026-11-27, late night): where did trained 184's read shift come from? Read the children

Question (Shonu): neuron 184 and trained 184 read the same core (read profile match .83, rank 1 of 256; a kept neuron's median match with its trained copy is .72). About 30% of the profile shifted. Where did the shift come from? We need vecread on the children.

The shift, on the 73 pattern anchors (texture, color, material) among the 360 concepts shared by both dictionaries. Score in neuron 184, then in trained 184 (`s6/pattern_shift.py`, `out/s6/pattern_shift.json`):

| Part of the shift | Anchors (neuron 184 -> trained 184) | Examples (not a reading) |
|---|---|---|
| gains | woven +2.0 -> +4.6, crosshatched +1.3 -> +3.5, cobwebbed +0.9 -> +3.0, braided +1.1 -> +2.5 | railing, cage |
| less turned away | studded -2.1 -> -0.3, cracked -1.4 -> -0.0 | swivel chair, chair, bicycle |
| losses | green-c +3.0 -> +1.1, porous +2.4 -> +0.6, pitted +1.6 -> -0.2, chequered +0.1 -> -1.7, blotchy -0.7 -> -2.5, yellow-c +0.5 -> -1.0 | forest, wild field, grass |
| core, neuron 184 | Up: knitted +4.6, brick +4.4, wallpaper +4.2, green-c +3.0, fibrous +2.6. Down: metal -3.6, leather -3.2, gauzy -3.0, crystalline -2.6, smeared -2.2 | skyscraper scene, palm / sink, conference room |
| core, trained 184 | Up: woven +4.6, knitted +4.4, brick +3.9, crosshatched +3.5, cobwebbed +3.0. Down: crystalline -3.8, metal -3.4, smeared -3.1, stained -2.9, gauzy -2.9 | skyscraper scene, cradle / sink, water tank |

Tool build: vecread space `s4k` (`layer4.1` read kernels on ReLU(`s4b0`), 3 x 3, stride 1). Unit check: patch x kernel = the real conv1 x bn1 output, max difference 2e-6 (build, project and gather paths).

Prediction (written before any child was read). Object (picked by): neuron 184 and its 7 children by the tree rule `tr["parent"]` (`s5/children.py`). Cut: 17, 116, 143, 500. Kept: 226, 237, 463.

| # | Prediction | What breaks it |
|---|---|---|
| P1 | The shift (trained 184's read profile minus 184's) correlates with the cut children's read profiles more than with random cut `layer4.1` neurons | Each cut child, and the mean of the 4 cut children, fall inside the null's 95th percentile |
| P2 | The cut children carry what trained 184 gained (woven lattice, thin-bar objects). What it lost (natural fields) sits with the kept children, or with no child | The cut children score high on natural fields, or low on lattice and thin bars |

### Tool result: `s4k` works

| Check (bars as `s3k`, written first) | Full network | Trained 50% network |
|---|---|---|
| K1 / K2 / K4 / K6 / K7 | all pass (K2 whitened .85, K6 .98, K4 .96) | all pass |
| Known answer: a kept `layer4.1` neuron finds its trained copy (`vecread/checks_s4k.py`) | median rank 1 of 256, top-1 .84, top-5 .92 (same code on `s3k`: rank 1, top-1 .68) | |

Disk after both builds: 15.72 GB free (0.52 GB + 0.22 GB).

### Result (`s6/children_read.py`, `out/s6/children_read.json`, 359 concepts shared by `s3k` and `s4k`)

Correction (2026-11-27, same night, after Shonu: "Again, we use noun lists"). The first version of this entry described each child with object names that I paraphrased from vecread. That is withdrawn. Every description below is the tool's pattern line (texture, color and material anchors, `vr.pattern_line`), copied as printed. Object names stay only in Examples columns. P1 and P2 were written before the run, so they stay as written. The P1 numbers did not change. P2 and C4 are redone on pattern anchors only. This redo is post hoc: I chose its anchor set after the first result was known. Two findings changed. The first version (object names) put the loss with cut 17, 143 and 500 and kept 237, and the gain with kept 463 and 226. On pattern anchors the loss sits with cut 17 and 116 and kept 237, and no child carries the gain. Broden materials that name things (the list in `vr.PATTERN_EXCLUDE`) count as examples, not pattern words. No row in this entry is a word reading of a child. A verb needs crops and a blind reader. `tools/noun_guard.py` checks this file.

Each child's read on the vecread scale (`s6/pattern_cards.py`, `out/s6/pattern_cards.json`). This is not a checklist reading. The crops are a later session.

| Child | Source | Read (vecread pattern) | Examples (not a reading) |
|---|---|---|---|
| 17 (cut) | vecread pattern | Up: white-c +4.0, paper +3.3, porous +2.7, plastic-opaque +2.7, fabric +2.7. Down: red-c -3.0, orange-c -2.7, brown-c -2.5, wood -2.1, spiralled -1.8 | towel, pillow, bedclothes, snow / balcony, head, trade name, hair |
| 116 (cut) | vecread pattern | Up: fibrous +3.0, flecked +2.9, stained +2.8, potholed +2.8, porous +2.5. Down: chequered -3.0, spiralled -2.6, black-c -2.6, frilly -2.3, purple-c -2.0 | swimming pool, jacuzzi, skin, bathtub / wheel, head, bottle, motorbike |
| 143 (cut) | vecread pattern | Up: plastic-clear +3.0, concrete +2.6, blue-c +2.4, scaly +2.3, smeared +2.2. Down: grooved -4.1, lined -3.4, banded -3.2, crosshatched -2.9, pleated -2.5 | ice rink, snow, amusement park, river / mirror, silver screen, blind, door |
| 500 (cut) | vecread pattern | Up: gauzy +4.1, veined +3.5, crystalline +3.4, black-c +2.7, flecked +2.3. Down: zigzagged -3.7, chequered -3.1, meshed -2.8, pink-c -2.8, waffled -2.7 | door frame, stern, airplane, tent / ice rink, plaza |
| 226 (kept) | vecread pattern | Up: metal +5.1, flecked +3.7, leather +3.4, granite +3.2, black-c +3.0. Down: frilly -4.4, cracked -2.3, glass -2.0, yellow-c -1.9, pink-c -1.9 | ashcan, microwave / dome, umbrella, plaza, chandelier |
| 237 (kept) | vecread pattern | Up: wood +5.2, tile +5.1, marbled +3.4, stained +3.3, carpet +3.0. Down: spiralled -2.9, perforated -2.6, glass -2.5, studded -2.3, plastic-opaque -2.2 | floor, court, sea, water / signboard, canopy, awning, body |
| 463 (kept) | vecread pattern | Up: laminate +3.1, tile +2.9, granite +2.5, ceramic +2.5, potholed +2.4. Down: glass -3.8, wallpaper -2.3, studded -2.2, zigzagged -2.2, chequered -2.0 | bathtub, toilet, water tank, bench / clouds, bulletin board, signboard, trade name |

Prediction check:

| # | Result | Verdict |
|---|---|---|
| P1 | Child read against the shift. Null = 256 cut `layer4.1` neurons: 5th -.41, median -.15, 95th .17. Cut children: 17 -.32, 116 -.34, 143 -.30, 500 -.04 (ranks 73-222). Mean of the 4 cut: -.36, above only 12% of random 4-sets. Kept: 226 -.06, 237 -.40, 463 **+.24 (rank 5 of 256)** | **Broken.** The shift does not point toward the cut children. If anything it points away from them. The one child it points toward is kept child 463. That is 1 of 7 tries at rank 5: about 13% by chance, so only a lead |
| P2 | POST HOC: the anchor set (the 6 largest pattern gains and losses) was chosen after the first result was known. Pattern anchors only (`s6/pattern_shift.py`). Each child's mean score on the shift's 6 largest losses and 6 largest gains, as a percentile among all 512 `layer4.1` reads. Losses (green, porous, pitted, chequered, blotchy, yellow): cut 17 80th, cut 116 79th, cut 143 34th, cut 500 37th, kept 237 96th, kept 226 35th, kept 463 25th. Gains (woven, crosshatched, cobwebbed, braided, studded, cracked): cut 500 69th, kept 226 62nd, kept 463 54th, cut 17 49th, cut 116 27th, cut 143 27th, kept 237 9th | **Broken.** No child carries the gain (the highest is cut 500 at the 69th percentile). The loss sits with cut 17 and 116, and with kept 237 |

Second finding: which children read 184's write (vecread profile of the child's read against 184's write card, all 512 `layer4.1` neurons, median -.16, 95th .16):

| Child | 17 | 116 | 143 | 226 | 237 | 463 | 500 |
|---|---|---|---|---|---|---|---|
| Spearman, rank of 512 | -.03, 133 | -.01, 113 | -.30, 368 | **.28, 8** | -.16, 260 | **.26, 10** | -.03, 141 |
| In the trained 50% network | cut | cut | cut | kept | kept | kept | cut |

The two children that read 184's message most clearly (226, 463) are both kept. The cut children are only loosely tied to it on the concept scale. The tree rule still names them as children, because the rule uses the weights.

### Controls (advisor review, `s6/controls.py`, `out/s6/controls.json`)

| Control | Result | What it changes |
|---|---|---|
| C1: is the shift 184's own? Shift of all 256 kept `layer4.0` neurons, same code | 184's shift against the mean shift: Spearman .51. Against other single shifts: median .24 | About half of 184's shift is shared by the whole layer (stream and dictionary change). Only the rest is 184's own |
| C1: P1 rerun on 184's own part (mean shift removed). Null of 256 cut neurons: 5th -.37, median -.11, 95th .19 | Cut: 17 -.31 (226), 116 -.25 (203), 143 -.27 (214), 500 -.05 (103). Mean of 4 cut: 8th percentile. Kept 463: **.30, rank 2 of 256**. Mean of 3 kept: 91st percentile | P1 still not confirmed. The 463 lead gets stronger |
| C2: can the cross-space scale see a tree link? Each `layer4.1` child's read against its `layer4.0` parent's write, 272 links, ranked among 512 | median rank 158 (chance 256). 23% in the top 10% (chance 10%) | The scale sees tree links, but weakly. Read single ranks with care |
| C3: kept children against their trained copies (`read41`) | 237: .85, rank 1. 463: .84, rank 1. 226: .55, rank 3 | The kept children barely changed in training |
| C4: P2 as percentiles among all 512 `layer4.1` reads (base rate removed) | Now on pattern anchors only: the P2 row above. The first version used object names and is withdrawn | P2 not confirmed. The loss sits with 2 cut children AND 1 kept child. No child carries the gain |

Child clarity (`tr["clarity"]`): 17 1.01, 116 1.23, 143 1.09, 226 1.19, 237 1.02, 463 1.18, 500 1.38.

### Reading (graded, after the controls)

| Claim | Grade |
|---|---|
| Neuron 184 and trained 184 are one neuron with a shift. About half of the shift is shared by the whole layer | Strong (read .83; C1 .51) |
| Trained 184's own shift does not point toward its cut children. They look like random cut neurons (mean of 4 at the 8th-12th percentile) | Medium: one parent, weak cross-space scale (C2) |
| Trained 184's own shift points toward kept child 463 (rank 2 of 256 after C1). 463's pattern line: Up laminate +3.1, tile +2.9, granite +2.5, ceramic +2.5. Down glass -3.8 | Lead: one child, one parent |
| What trained 184 dropped (green, porous, pitted) sits with cut children 17 and 116 (80th, 79th percentile) and with kept child 237 (96th). What it gained (woven, crosshatched, cobwebbed) sits with no child | Medium, by percentiles (P2, pattern anchors) |
| The kept children read 184's write most (226 rank 8, 463 rank 10 of 512) and barely changed in training (C3) | Medium: one parent, weak scale |
| Puzzle: 184's write pattern line (raw cosine) is Up: plastic-opaque +0.168, metal +0.145, ceramic +0.124. Down: wrinkled -0.145, matted -0.141. Its read turns metal away (-3.6). So its write pushes toward a surface its own read turns away. Its two closest children read hard surfaces too (226 Up metal +5.1, 463 Up laminate +3.1, ceramic +2.5) | Open. It needs crops |

### Debrief

For this parent, "the parent takes on the cut children's read" is not confirmed. Trained 184 keeps its core. About half of its shift is layer-wide. Its own part leans toward one KEPT child (463). It drops the green, porous and pitted side, which two cut children (17, 116) and one kept child (237) read. No child reads its gain (woven, crosshatched, cobwebbed). Open readings: (a) the cut children's job is dropped at 50%, or (b) another trained neuron took it, not 184.

Questions for session 7 (Shonu picks):
1. Where did the cut children's job go? Search all trained `layer4.0` and `layer4.1` reads for the best match to each cut child (`s4k` and `s3k`, ranks).
2. The same test on the other parents with cut children (neurons 0, 484, 446, 420), to see if 184 is typical.
3. Checklist crops for the children, and for the puzzle above.

## Session 7 (2026-11-27, night): checklist readings of the 7 children of neuron 184

Question (Shonu): read the 7 children the way we read neurons: verbs, not noun lists.

Tool: `s7/children_crops.py` (the `read3.py` tool moved one layer down: `layer4.1` inner pre-activation, 7 x 7 grid, max and min cells, 4-cell windows with grey outside the photo, voters = stream channels after `layer4.0`). 10,000 read photos (every 5th val photo). Judge sheets on 10,000 held photos (offset 1) are made (`out/s7/J_*.png`) but NOT judged yet. One blind reader per pole (14 readers, sonnet), labels C1-C7 only, key in `out/s7/_key/read.json`. The readers could not write files (their sessions saw plan mode). I saved their returned text in `out/s7/readings/`. The Verb lines are as returned. In a few Misfits lines I cut object names the readers had added.

Object (picked by): the 7 children of neuron 184 by the tree rule `tr["parent"]` (`s5/children.py`).

| Child | Trained 50% network | Fires on (blind reader verb) | Keeps out (blind reader verb) | Fit, top / strong |
|---|---|---|---|---|
| 17 | cut | a pale, smooth, soft-edged rounded bulk in the middle, nearly free of inner lines, against dense fine texture and thin dark outlines | one compact rounded centred form that fills the window, smooth or finely dotted curved surface | 12, 9 / 13, 12 |
| 116 | cut | a large smooth warm-toned rounded shape standing tall in the centre, few contour lines, no fine repeated texture | a small round centre with fine dense lines circling it or fanning out from it | 13, 9 / 12, 10 |
| 143 | cut | one rounded frame-filling centred mass, smooth curved surface with small repeated marks and sharp light-dark contrast, on a calm surround | a small smooth centred shape on a plain field, with a few radiating or concentric lines | 13, 12 / 11, 9 |
| 500 | cut | a smooth flat or glossy surface crossed by a few thick sharp-edged bands or one loop, seen close | one smooth rounded centred whole form that fills the frame | 12, 11 / 13, 11 |
| 226 | kept | a compact darker rounded mass, or a dense field of small repeated light-dark units, on a paler flat surround | a dense burst of thin lines fanning out from one centre | 12, 11 / 16, 13 |
| 463 | kept | a few large smooth surfaces with curved edges or long straight edges, broad flat tone | a compact centred cluster of small repeated units meeting at a bright high-contrast core | 12, 10 / 13, 10 |
| 237 | kept | a smooth even low-contrast field meeting one or two straight edges, at the photo border (11 of 16 top crops; tool limit: grey padding) | many thin high-contrast strokes spreading from, or repeating around, one centre | 12, 11 / 11, 9 |

Neuron 184 for comparison (session 1, crops): fires on thin fine elements crowded into a centred patch, often radiating. Keeps out one compact rounded form seen front-on, split by a midline.

Firing link, all 490,000 cells (`s7/parent_on.py`, `out/s7/_key/parent_on.json`). Neuron 184 is on at 20.2% of all cells.

| Child | 17 | 116 | 143 | 226 | 237 | 463 | 500 |
|---|---|---|---|---|---|---|---|
| 184 on at the child's top 1% cells | 11.6% | 3.8% | 14.5% | 5.8% | 18.7% | 7.0% | 5.6% |
| 184 on at the child's bottom 1% cells | 20.1% | 20.5% | 10.2% | 21.1% | 20.1% | 21.0% | 21.6% |
| correlation over all cells | .01 | -.04 | .09 | .00 | .08 | -.01 | -.03 |
| weight link (child read . 184 write), rank of 512 | 7 | 1 | 18 | 2 | 32 | 43 | 13 |

Weight link by stream channel (`s7/link_parts.py`): 184's largest write is NEGATIVE, on stream channel 242 (-1.66, then 392 at -1.07). The link to 17, 143, 226, 237 and 463 runs mostly through channel 242: the child reads 242 with a negative weight, so "184 turns 242 down" counts as "child up" in the linear score. The stream passes a ReLU before the child reads it, so the push does nothing where 242 is already at zero.

### Reading

| Claim | Grade |
|---|---|
| The 7 children do 7 different jobs. They share one side: their positive poles fire on smooth, broad surfaces with few inner lines (17, 116, 463, 500, 237) or on one rounded mass (143, 226) | Strong as readings (fit 12-13 of 16 each). Not judged yet |
| 5 of 7 children keep out a pattern close to what 184 fires on: thin fine strokes radiating from, or ringing, one centre (116, 143, 226, 463, 237) | Medium: blind words, one parent |
| By firing, 184 is mostly OFF where its children fire most (4-19% against 20% overall) and at its usual rate at their gates (10-22%). Correlation over all cells is about 0 | Strong (490,000 cells) |
| The weight link (ranks 1-43) does not show up as firing, because 184's main message is "turn stream channel 242 down" and the stream ReLU clips it | Medium: weights + ReLU argument. Not yet measured: how often channel 242 is above 0 when 184 fires |
| Cut against kept: the 3 kept children all keep out the radiating-centre pattern. The 2 cut children 17 and 500 keep out one smooth rounded whole form, close to 184's own gate | Lead: 7 neurons |

### Debrief

The children do not repeat the parent's job. Where the children fire most, the parent is mostly quiet. The parent's own pattern (fine strokes crowded around a centre) shows up as what most children keep out. What 184 sends is mainly a push DOWN on one stream channel.

For the calculated 50% network: it merges all 7 children into ONE node that reads as its strongest member. These readings show 7 different positive poles, so that node keeps one of them and drops six.

Next options (Shonu picks):
1. Judge the 14 sheets (`out/s7/J_*.png`, key in `_key/key.json`), with unrelated control words.
2. Measure how often stream channel 242 is above 0 when 184 fires. This tests the ReLU argument.
3. Which child is the strongest member of the calculated `layer4.1` node, and which of these 7 jobs it keeps.
4. The same crops for trained 184 and the kept children's trained copies.

## Session 8 (2026-11-27, night): Shonu's parent theory, tested on neuron 184's write

Theory (Shonu): the parent's read stays. Its write points toward its cut children. Training adds only one thing: from the training photos, it sets how much each child counts. The shares may come from the tree.

Evidence already on record (channel 69 run, upstream fixed, `onecoarse/LOG.md` "The parent becomes the coarse neuron", "Rung 2"): training the read adds +.02 / +.05 only. The parent writing its children's paths keeps .68 / .43 with nothing fitted. Inside the children's paths, one common scale (.6) fits as well as 11 shares (.25 vs .26). About 75% of the trained write lies outside the children's paths and carries the gain (.68 -> .73).

Object (picked by): kept `layer4.0` parents of the trained 50% network that lose children, children by `tr["parent"]` (`s5/children.py`): 184 (main), then 0, 484, 446, 420 (T3). Scale: vecread write profiles, all in the `s4b1` dictionary of each network. Code: `s8/write_theory.py`.

Predictions (written before the run):

| # | Shonu's theory predicts | What breaks it |
|---|---|---|
| T1 | Trained 184's write change (layer-wide mean change removed) leans toward its 4 cut children's writes | The mean of the 4 cut children is inside the 95th percentile of random 4-sets of cut `layer4.1` neurons |
| T2 | 4 shares (one per cut child) fit the change better than one common scale | The gain of 4 shares over 1 is inside the 95th percentile of random 4-sets |
| T3 | The fitted shares follow the children's tree strength (`PAGE.md` line 6) over all cut children of the 5 parents | Spearman inside the 95% band of shares shuffled inside each parent |

Risk (said before the run): 184 is off where its children fire (session 7). T1 can pass in weights and still not carry their job.

### Tool checks (before reading T1-T3)

| Run | Scale | Known answer: 184's write finds trained 184 | Known answer: kept `layer4.1` writes find their trained copies | Planted test | Verdict |
|---|---|---|---|---|---|
| 1 | everything in `s4b1` (plan) | rank 184 of 256 (.08) | not run | not run | FAILED. Not read. Output removed |
| 2, 3 | everything in `s4b0` (3: layer mean removed, same numbers) | rank 1 (.62) | median rank 8, rank 1 for 20% | 116 at equal size: rank 2 | the children's scale is too weak. Not read |
| **4** | each write in its own space: `layer4.0` in `s4b0`, `layer4.1` in `s4b1`, on the 349 concepts shared by both spaces of both networks | rank 1 (.61) | **median rank 1, rank 1 for 54%** | 116 at equal size: rank 1. 20 random cut neurons: median rank 12.5 at half size (rank 1 for 20%), rank 1 for all 20 at equal and 2x size | **pass. Read below** (`out/s8/write_theory_s4b0_split.json`) |

Run 4 is vecread's normal form: each vector in its own network's dictionary for its own stream point. Power: T1 sees a cut-child lean as large as the rest of the change every time. It often misses one half that size.

Stream channel 242 (184's largest write, -1.66) is KEPT in the trained network's stream. Channel 392 (its second largest, -1.07) is cut.

### Result (run 4)

184's write change is its own: Spearman with the layer's mean change .14 (reads: .51).

| # | Result | Verdict |
|---|---|---|
| T1 | Cut children against the change (null: 256 cut `layer4.1` neurons, 5th / 50th / 95th -.41 / .01 / .41): 17 .10 (rank 91), 116 -.03 (rank 152), 143 -.19 (rank 192), 500 .00 (rank 137). Mean of the 4: 45th percentile of random 4-sets | **Broken** |
| T2, T3 | Only meaningful if T1 holds. For the record: 4 shares R2 .07 (26th percentile of random 4-sets). Shares against tree strength over 27 cut children of 5 parents: Spearman .06 (63rd percentile) | no support |
| T1, other parents (mean of cut children, percentile) | 0: 88th. 420: 63rd. 184: 45th. 446: 30th. 484: 5th | none of 5 above the 95th percentile |

### Reading (graded)

| Claim | Grade |
|---|---|
| In the whole trained 50% network, trained 184's write change does not lean toward any of its cut children. A lean as large as the rest of the change would show (planted test) | Medium-strong: one parent, the tool passed both known answers and the planted test |
| The same holds for the other 4 parents with cut children (none above the 95th percentile) | Medium: 5 parents |
| The parent's main write channel (242) survives the cut, so 184 can still reach its kept children the old way | Fact |
| With the channel 69 run (only the parent trained, children deleted): a parent writing its children's paths is a good calculation (.68, nothing fitted), and training's gain there is not a share per child | Medium: two tests, two setups |

### Debrief

Shonu's theory, part by part. (1) The parent's read stays: supported in both setups. (2) The parent's write points at the cut children: it works as a calculation when the parent is the only place left (channel 69 run). When the whole network trains at 50%, the parents' writes do not move toward their cut children (5 of 5 parents). (3) Training only sets each child's share: not supported in either test.

Open readings for (2): (a) at 50%, training drops most of the cut children's job (session 6 found the same on the read side); (b) another neuron carries it, not the parent.

Next options (Shonu picks):
1. Where did each cut child's write go? Its best match among all trained `layer4.0` and `layer4.1` writes (same run-4 scale), against random cut neurons.
2. Is the job dropped? How much final-output change the 4 cut children carry in the full network, against what the trained network still does on those photos.
3. Parent 0 (the highest, 88th percentile): read its cut children the same way.
