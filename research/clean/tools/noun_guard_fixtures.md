Fixtures for noun_guard.py (2026-11-27). Real text from past sessions. `noun_guard.py test` runs them.
Each item starts with a "#" name line. Items are split by lines that hold only "---". The hooks skip this file.

## must fail

# s6 child 17 (5f7c0333, SESSIONS.md session 6)
| Child | Fires on (pattern) | Turns away | Examples (z) |
|---|---|---|---|
| 17 (cut) | soft, pale, plain surfaces | coloured detailed things, heads, facades | towel 5.2, white 4.0, pillow 3.6, snow 3.2. Down: balcony -3.7, head -3.1, red -3.0 |
---
# s6 child 116
| Child | Fires on (pattern) | Turns away | Examples (z) |
|---|---|---|---|
| 116 (cut) | mottled, speckled, porous surfaces | objects with clear parts (wheels, heads) | pool 4.1, skin 3.2, flecked 2.9, stained 2.8. Down: wheel -3.9, motorbike -2.9, bicycle -2.6 |
---
# s6 child 143
| Child | Fires on (pattern) | Turns away | Examples (z) |
|---|---|---|---|
| 143 (cut) | wide open flat expanses | flat-faced indoor panels with straight lines | ice rink 4.0, snow 3.5, river 3.4, sand 3.1. Down: grooved -4.1, mirror -4.0, door -3.5, blind -3.7 |
---
# s6 child 500
| Child | Fires on (pattern) | Turns away | Examples (z) |
|---|---|---|---|
| 500 (cut) | thin frames and taut sheets | dense small regular grids | door frame 4.2, gauzy 4.1, tent 3.8, airplane 3.8, escalator 3.3. Down: zigzagged -3.7, chequered -3.0, meshed -2.8 |
---
# s6 child 226
| Child | Fires on (pattern) | Turns away | Examples (z) |
|---|---|---|---|
| 226 (kept) | hard, dark, speckled surfaces | open airy interiors, frilly things | metal 5.1, flecked 3.7, leather 3.4, granite 3.2. Down: frilly -4.4, dome -3.6, umbrella -3.3 |
---
# s6 child 237
| Child | Fires on (pattern) | Turns away | Examples (z) |
|---|---|---|---|
| 237 (kept) | flat floor-like surfaces | tall vertical structures | wood 5.2, tile 5.1, floor 3.8, court 3.5. Down: signboard -3.7, column -3.4, skyscraper -3.1 |
---
# s6 child 463
| Child | Fires on (pattern) | Turns away | Examples (z) |
|---|---|---|---|
| 463 (kept) | smooth solid fixtures at close range | glass, screens, towers, streets | bathtub 5.4, toilet 5.0, water tank 4.9, bench 4.6, stairs 4.2. Down: glass -3.8, signboard -3.1 |
---
# s6 P2 row
| # | Result | Verdict |
|---|---|---|
| P2 | What trained 184 lost (creek, fields, forest, coast, pasture) scores positive in cut children 17, 143, 500 (for example creek 1.9 / 2.3 / 1.5) and in kept 237. What it gained (bench, seat, chair, swivel chair) scores positive in kept 463 (4.6 / 3.0 / 2.1 / 1.9) and kept 226. Lattices (woven, cage, railing, cradle) are negative in most children | **Broken.** The cut children carry what trained 184 LOST, not what it gained |
---
# s6 reading row on 463
| Claim | Grade |
|---|---|
| Trained 184's own shift points toward kept child 463 (rank 2 of 256 after C1). 463 reads smooth solid fixtures, benches and seats | Lead: one child, one parent |
---
# 5f7c0333 19:11 neuron 184 row
| Version | Read, in pattern words | Gate side (what it turns away) | Source |
|---|---|---|---|
| neuron 184 | Many small repeated elements packed together. Some are soft (leaves, knit) and some are hard (brick, windows) | Large smooth single things seen whole: tables, cars, sinks, plain rooms | Session 1 crops, plus the vecread card |
---
# 5f7c0333 19:14 "My guess" line
**My guess:** the cut children (17, 116, 143, 500) read for thin-bar and frame structure in objects, like chairs, bicycles and railings. Shift 1 would then be trained 184 taking on their job.
---
# 73d590fa 00:35 parent 184 row
| | Read: what it looks for | Write: what it adds |
|---|---|---|
| Parent 184 | knitted, brick, skyscraper, wallpaper. Against indoor rooms | water tank, plastic, toilet, lid (weak) |
---
# 73d590fa 00:35 calculated node row
| | Fires on (share of cells) | Top concepts where it fires | Firing match with the parent |
|---|---|---|---|
| v2 node (= child 143) | 12% | dog, muzzle, torso | .06 |
---
# ed9bfe10 kd218 row
| Student neuron | Student's job | Best single teacher neuron | Members 2-3 | Student broader than the single? |
|---|---|---|---|---|
| b12 kd218 | large buildings: palaces, towers, temples | churches and barns | mixed; domes and minarets | yes |
---
# ed9bfe10 prose
- All 10 do the same kind of job as their best teacher neuron: babies, buildings, food, clocks.
---
# 7dee86be parent s3:69 row
| Neuron | What its read responds to | What its write pushes |
|---|---|---|
| Parent s3:69 | faucet, fan, clock: a centre that things radiate from. Very clean (leftover .40) | the same direction (it is a stream channel) |
---
# a0ad263e tilt row
| Kept neuron → partner | Its own read | Its tilt | The partner's read |
|---|---|---|---|
| n339 → n476 (cut 64) | arcades, gravestone | car, wheel, van | van, arcades, car |
---
# 1472c4b1 terrier row
| Neuron | Pushes up |
|---|---|
| B s0 n105 | wheaten terrier, Border terrier, Norfolk terrier, giant and miniature schnauzer |
---
# e2609063 n11 row
| Row | Top photos | My reading |
|---|---|---|
| B block 0, n11 | terriers, basenji, whippet, sorrel horse, kit fox | fairly coherent: "tan or brown furry animal" |
---
# 11-21 n163 row as written (nouns in the pole columns, no Examples column)
| Neuron | Verb (job), concept level | Positive pole (all bands) | Negative pole | Feeders | Readers |
|---|---|---|---|---|---|
| A b0 n163 | ONE small dark dot on a SMOOTH plain surround | bird, cat and frog eyes, a knob on a jug, a small object on a plain field | many round items packed together, or stripes: chain mail, loafers, pretzel, badger, king snake | step 2 | step 2 |
---
# verdict word
The trained neuron is messy: no clear concept in its top crops.

## must pass

# 73d590fa 00:55 crop table Shonu approved ("EXACTLY the kind of workflow")
| | Neuron 184 | Random-start match | Calculated 184 |
|---|---|---|---|
| Fires on | 20% of cells | 24% | 97% |
| Positive side | Many thin, fine elements crowded into one patch, often spreading out from a point | Many small, soft spots and curls scattered over one patch, with no long straight lines | Fine, regular lines that fill the whole window, with no centre |
| Negative side (what it keeps out) | One compact, rounded shape seen from the front, split down the middle | Hard closed rings, and rows of repeated rounded shapes | Almost nothing. The deepest value is -0.43, against -2.18 for neuron 184 |
| Write (what it pushes the next layer toward) | Toward a single spot at the centre. Away from patterns that fill the window | Toward a bright, high-contrast patch at the centre or top. Away from dim fields | Toward curved strokes. Away from straight strokes |

Examples, for reference only: neuron 184 fires on flower heads, spokes and spines, and keeps out faces seen from the front. The match fires on spots, speckles and curly coats, and keeps out wheels, dials and rows of text.
---
# 11-21 n163 row in the new format (nouns moved to an Examples column)
| Neuron | Verb (job), concept level | Negative pole | Examples (positive / negative) | Feeders | Readers |
|---|---|---|---|---|---|
| A b0 n163 | ONE small dark dot on a SMOOTH plain surround | many round items packed together, or stripes | bird, cat and frog eyes, a knob on a jug / chain mail, loafers, pretzel, badger, king snake | step 2 | step 2 |
---
# step-1 vecread card for child 17, copied as printed (neurons/s6/pattern_cards.py)
| Child | Source | Read (vecread pattern) | Examples (not a reading) |
|---|---|---|---|
| 17 (cut) | vecread pattern | Up: white-c +4.0, paper +3.3, porous +2.7, plastic-opaque +2.7, fabric +2.7. Down: red-c -3.0, orange-c -2.7, brown-c -2.5, wood -2.1, spiralled -1.8 | towel, pillow, bedclothes, snow / balcony, head, trade name, hair |
---
# s6 P1 row (numbers only)
| # | Result | Verdict |
|---|---|---|
| P1 | Child read against the shift. Null = 256 cut `layer4.1` neurons: 5th -.41, median -.15, 95th .17. Cut children: 17 -.32, 116 -.34, 143 -.30, 500 -.04 (ranks 73-222). Mean of the 4 cut: -.36, above only 12% of random 4-sets. Kept: 226 -.06, 237 -.40, 463 **+.24 (rank 5 of 256)** | **Broken.** The shift does not point toward the cut children. If anything it points away from them. The one child it points toward is kept child 463. That is 1 of 7 tries at rank 5: about 13% by chance, so only a lead |
---
# s6 controls table
| Control | Result | What it changes |
|---|---|---|
| C1: is the shift 184's own? Shift of all 256 kept `layer4.0` neurons, same code | 184's shift against the mean shift: Spearman .51. Against other single shifts: median .24 | About half of 184's shift is shared by the whole layer (stream and dictionary change). Only the rest is 184's own |
| C2: can the cross-space scale see a tree link? Each `layer4.1` child's read against its `layer4.0` parent's write, 272 links, ranked among 512 | median rank 158 (chance 256). 23% in the top 10% (chance 10%) | The scale sees tree links, but weakly. Read single ranks with care |
---
# s6 second-finding table
| Child | 17 | 116 | 143 | 226 | 237 | 463 | 500 |
|---|---|---|---|---|---|---|---|
| Spearman, rank of 512 | -.03, 133 | -.01, 113 | -.30, 368 | **.28, 8** | -.16, 260 | **.26, 10** | -.03, 141 |
| In the trained 50% network | cut | cut | cut | kept | kept | kept | cut |
---
# essay quote in prose
Essay line 239 says the smallest model "ends at cars, trains, and carts in one neuron, with boats, planes on its negative side".
---
# verdict word with the tool gap named
The read looks spread over many crops. Tool gap: the crops are too small to show the layout, so this is not a reading.
