# Definitions and names (LOCKED)

This is the only place research names and definitions live. Other files point here.
A change needs Shonu's explicit yes. The guard (`tools/def_guard.py`) blocks edits to this file until Shonu runs `! touch research/clean/.def-ok`, and it deletes that file after one edit.

To ask for a change, write this block in chat and wait:

```
DEFINITION CHANGE REQUEST
Term: ...   Now: ...   Proposed: ...   Why: ...
```

## Networks

| Plain name | What it is | File tag (code only) |
|---|---|---|
| the full network | ResNet-18, trained on ImageNet. It is the tree | `A` |
| the calculated 50% network | our build from the full network's weights (page v2) | `v2` |
| the trained 50% network | trained at 50%, started from the full network's kept neurons | `W50P_s0_ph4` |
| the random-start 50% network | trained at 50%, started from random | `W50R_s0` |
| the trained 95% network | trained at 95%, started from the full network | `W95P_s0` |
| the trained 5% network | trained at 5%, started from random | `W5R_s0_x4` |

## Definitions

| Term | Means |
|---|---|
| Tree | The full network, drawn as a tree. Every neuron is a point in it |
| Read | A neuron's input weights: when it fires |
| Write | A neuron's output weights: what it sends on |
| Child | A later neuron that reads a neuron's write most, in weights (rule R1, code `tr["parent"]`) |
| Parent | The neuron whose write a neuron reads most. Same link as "child", seen from below. Every neuron is a parent of its children and a child of its parent |
| Siblings | Neurons with the same parent |
| Coarse neuron | A parent in a smaller network whose children are gone. It does their job, coarsely (essay 223-251, `distill/THEORY.md` section 1). Calculated (from weights) or trained (answer key only) |
| Cut line | How high in the tree the cut sits: 95% near the leaves, 5% near the root |
| Coarse read | THEORY v1: fires on the union of the branch's strongest firings |
| Coarse write | THEORY v1: the branch's message, as the coarse readers read it |

A neuron keeps its full-network number in every network. "Trained 184" = the trained 50% network's copy of neuron 184.

## The object (neuron study)

Picked by (rule written first, 2026-11-27): a full-network `layer4.0` inner neuron whose children the trained 50% network cuts. vecread covers its read, its write and its children's reads. Source: `neurons/s5/children.py`.

| Plain name | Where | Place in the tree |
|---|---|---|
| neuron 184 | full network, `layer4.0` inner, channel 184 | THE PARENT we study |
| children of 184 | full network, `layer4.1` inner: 17, 116, 143, 226, 237, 463, 500 | its 7 children |
| neuron 5 | full network, `layer3.0` inner, channel 5 | parent of 184 |
| siblings of 184 | full network, `layer4.0` inner: 73, 87, 300, 301, 394 | same parent (neuron 5) |
| trained 184 | trained 50% network, stored as channel 90 | 184's trained coarse neuron. Children cut: 17, 116, 143, 500. Children kept: 226, 237, 463 |
| calculated 184 | calculated 50% network, block-6 node that merges 184 + 300 | 184's calculated version. Read = 184's read. Its 7 children are merged into ONE `layer4.1` node, not into 184 |
| trained-95 184 | trained 95% network, stored as channel 174 | 184 at 95% |
| random-start match of 184 | random-start 50% network, channel 139 | best firing match to 184 (r .31) |

Other parents with children cut in the trained 50% network (parent kept): neuron 0 (6 of 12), 484 (6 of 11), 446 (6 of 9), 420 (5 of 13).

## Already measured (never looked up again)

| Pair (vecread) | Read | Write |
|---|---|---|
| 184 and trained 184 | .84, best of 256 | .62, best of 256 |
| 184 and trained-95 184 | .99, best of 486 | .92, best of 486 |
| 184 and its random-start match | 3rd of 256 | 223rd of 256 |
| calculated 184 | not read: the calculated 50% network is at chance (KL 7.85) | |

Finding: the calculated 50% network merges siblings with each other (184 + 300) and children with each other (all 7 into one node). It never folds children into their parent. The essay folds children into the parent.

## Hypotheses (not definitions)

| Name | Says | Status |
|---|---|---|
| write-shaped read | a coarse read widens toward the cut neurons whose write it can carry | Tree form only: the sum runs over the parent's own children. The whole-layer form (511 neurons) is withdrawn |

## Retired labels (old files only, never in new writing)

| Old | Plain name |
|---|---|
| X | neuron 184 |
| Z | calculated 184 |
| P90 | trained 184 |
| P95 | trained-95 184 |
| Y, Y139 | random-start match of 184 |
| R86, R219 | random-start 50% network, channels 86 and 219 |
| A, v2, W50P, W50R, W95, W5 (in prose) | the network plain names above |

## Change log

| Date | Term | Old | New | Shonu's words |
|---|---|---|---|---|
| 2026-11-27 | all | (letter labels; "parent" used two ways) | v1 of this file | Shonu: "let's figure out our definitions and then whenever we want to think of another one it's an explicit change which we need to approve" |
| 2026-11-27 | object | neuron 184 as a merged sibling | neuron 184 as a parent with its children | Shonu: "we should look at one neuron which has children, so it's a parent neuron in the original full network" |
