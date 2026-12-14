# The vACT+ paper in this pipeline's simulator: what holds and what does not

14 Dec 2026, for Daniel. Every run, check and command behind this is in E36 of
[`experiments.md`](experiments.md); this is the result in one place.

## In short

Daniel asked on 11 Dec to "recreate the paper in SIM only. Then we'll try the real." That is done as
far as this pipeline has a counterpart: 30 training runs on two-block data (ten models, three runs
each) and the 13 one-block runs of E34, all scored on the same test sets.

- **The paper's main result holds.** Told the place of one of two identical blocks, vACT+ picks that
  block up in 78 % of trials and never the other (430 of 430 picks). Plain ACT, told nothing, takes
  either (24 % each). The paper: 80 and 72 %, the other block in 2.7 and 1.7 %.
- **vACT+ delivers less than the paper's** (44 % against 60 and 54 %). What it loses, it loses at the
  grasp: its jaws do not turn to the block.
- **Several of the paper's findings do not carry over.** Here vACT+ needs no two-block data to go by
  the coordinate; an instruction or a marker in the picture does not do the coordinate's job; a wrong
  place told costs far more; and the overhead camera alone is the best camera set, not the wrist
  camera alone.
- **Not tested.** The paper's two fixed block places, its moved bowl, its moved overhead camera and
  its block at a place never trained have no counterpart in this pipeline.
- **For the arm.** vACT+ needs no two-block demonstrations to choose. It needs the block's place
  right to about 1 cm, and a way to get the block's turn.

## What was done

### Task, simulator and data

- **Task.** A white 2 x 4 Duplo block is picked up and dropped in the blue bowl by the SO-100. The
  policy sees the overhead and the wrist picture (640 x 480) and the joint readings at 30 Hz, and
  looks once per 100 actions.
- **Simulator.** This pipeline's twin of the real bench, not the paper's simulator: the arm is driven
  through the real driver's limits (1.5 rad/s, 0.2 rad of lag) and the overhead picture is a photo of
  the empty bench with the arm and the blocks drawn over it (E17). The second block is a copy of the
  first, made when the scene is loaded; the scene file is unchanged.
- **One-block data** (E15, E25, E26): 49 real teleoperated episodes, their 40 sim twins, and 144 sim
  copies at new block places.
- **Two-block data** (the paper's "forced ambiguity"): each of the 184 sim episodes is replayed with
  a partner episode's block lying on the mat, and the partner with this one's. Every scene is in the
  data twice, once with each block picked, so the pictures cannot say which block is meant. 184
  episodes, 47,873 frames; 18 episodes are held out.
- **Training set of the main runs:** the 49 real one-block episodes and the two-block sim episodes
  together (55,058 training frames, 21.6 % of the draws real). Two models were also trained on the
  sim episodes alone.

### Models

Three training runs each (seeds 1 to 3); batch 8, learning rate 1e-5, 80,000 steps, chunks of 100
actions. The paper trains 100,000 steps.

| tag | model | told which block by | cameras | data |
|---|---|---|---|---|
| T17 | plain ACT (ResNet-18) | nothing | both | real + two-block sim |
| T18 | **vACT+** (ViT-B/16 + coordinate token) | the block's place | both | real + two-block sim |
| T19 | ResNet-18 + coordinate token | the block's place | both | real + two-block sim |
| T20 | ViT-B/16 | nothing | both | real + two-block sim |
| T21 | vACT+ | the block's place | wrist only | real + two-block sim |
| T22 | vACT+ | the block's place | overhead only | real + two-block sim |
| T23 | plain ACT | nothing | both | two-block sim only |
| T24 | vACT+ | the block's place | both | two-block sim only |
| T25 | ViT-B/16 + instruction | "pick the block on the left / right" | both | real + two-block sim |
| T26 | ViT-B/16 + marker | a red disc on the block in the overhead picture | both | real + two-block sim |
| T10, T14, T15, T16 | plain ACT, vACT+, ViT-B/16, ResNet-18 + coordinate | as above | both | one block (E34) |

The coordinate is the block's place (x, y) on the mat at the start of the episode, scaled to
[-1, 1], through one linear layer as an extra token. The instruction is a frozen SigLIP text
embedding through one linear layer in the same slot. For the ViT each picture is resized to
224 x 224.

### Tests and scoring

- **Two blocks:** 100 scenes, both blocks anywhere in the reset area, at least 9 cm apart. A model
  that is told runs every scene twice, once with each block meant. 8 scenes are left out for every
  model: a block lies against the resting arm there and is pushed before the policy sees anything.
  That leaves 92 scenes, 184 trials a run.
- **One block alone** at the same places.
- **The grid:** one block on a 5 x 5 grid over the mat, 20 trials a cell, 460 trials a run (two
  cells lie under the resting arm). "Demonstrated places" are the 12 cells with at least five
  training places within 40 mm.
- **Probes on vACT+:** the place told off by a random error, or snapped to a coarse grid; one block
  red; the blocks close together; three blocks.
- **Scoring, as the paper scores:** a pick is the first block to rise above 5 cm (correct, wrong or
  none); success is the meant block in the bowl; "reached" is the jaws within 6 cm of the block.
- Numbers are the mean of the training runs, ± their standard deviation, with the runs in brackets.

## Results

### 1. Which of two identical blocks is taken

![Which block is picked up, every model](figures/e36_selection.png)

| % of trials | meant block picked up | other block picked up | no block | meant block in the bowl | picks that are the meant block |
|---|---|---|---|---|---|
| plain ACT (T17) | 23.9 ± 3.8 (20, 26, 26) | 23.9 | 52.2 | 14.5 ± 4.6 | half, told nothing |
| ResNet-18 + coordinate (T19) | 63.8 ± 14.3 (47, 73, 71) | 4.5 ± 3.2 | 31.7 | 39.5 ± 13.4 | 352 of 377 |
| ViT-B/16 (T20) | 10.7 ± 2.5 (9, 9, 14) | 10.7 | 78.6 | 5.4 ± 2.8 | half, told nothing |
| **vACT+ (T18)** | **77.9 ± 6.1 (79, 71, 83)** | **0** | 22.1 | 44.4 ± 8.1 | **430 of 430** |
| vACT+, sim data only (T24) | 82.6 ± 5.7 (83, 77, 88) | 0 | 17.4 | 46.4 ± 4.6 | 456 of 456 |
| plain ACT, sim data only (T23) | 21.2 ± 1.6 (21, 20, 23) | 21.2 | 57.6 | 12.1 ± 0.8 | half, told nothing |
| vACT+ trained on one block (T14) | 80.3 ± 5.0 (83, 74, 84) | 0 | 19.7 | 47.1 ± 0.8 | 443 of 443 |
| plain ACT trained on one block (T10) | 41.0 ± 2.3 | 41.0 | 17.9 | 33.0 ± 1.6 | half, told nothing |
| the paper's vACT+, Block 1; Block 2 | 80.0 ± 5.3; 72.0 ± 5.0 | 2.7; 1.7 | 17.3; 26.3 | 60.0; 54.0 | 13 wrong picks in 600 trials |

- vACT+ goes by the coordinate completely: over its five variants (one block, two blocks, sim data
  only, wrist camera only, overhead camera only) 2,263 of 2,265 picks are the meant block. In the two
  others the arm does not go to the other block's place: one block lay against the resting jaws and
  was carried along, one was knocked to the told place.
- Plain ACT sees the same pictures whichever block is meant, so it cannot choose. Trained on
  two-block data it also gets worse at everything: with one block alone on the mat it delivers 22 %,
  where plain ACT trained on one block delivers 75 %.

### 2. Does it need two-block data, or real data?

- **Two-block data: not for vACT+.** Trained on one block and never shown two, it chooses and
  delivers the same (80 % and 47 %). The paper found the opposite (its one-block model took the wrong
  block in 24 and 38 % of trials), and that is its reason for forced ambiguity.
- **For the ResNet-18 with the coordinate it is needed**, as in the paper: trained on one block it
  ignores the coordinate (230 of 461 picks the meant block), trained on two it goes by it (352 of
  377).
- **Real episodes: no difference in the sim.** With the 49 real one-block episodes left out, vACT+
  and plain ACT do what they do with them in. The real episodes stay in for the arm: a policy reads
  real pictures only if it was trained on them (E25).

### 3. Backbone and coordinate

| meant / other block picked up, % | this sim (blocks anywhere, pooled) | the paper, Block 1 | the paper, Block 2 |
|---|---|---|---|
| ResNet-18 (plain ACT) | 23.9 / 23.9 | 52.3 / 7.3 | 13.0 / 46.7 |
| ResNet-18 + coordinate | 63.8 / 4.5 | 69.0 / 2.3 | 28.7 / 20.0 |
| ViT-B/16 | 10.7 / 10.7 | 43.7 / 19.7 | 23.0 / 40.3 |
| ViT-B/16 + coordinate = vACT+ | 77.9 / 0 | 80.0 / 2.7 | 72.0 / 1.7 |

- The coordinate is what makes the choice, with either backbone, as in the paper.
- The ViT adds less here than in the paper. The ResNet-18 with the coordinate delivers about as much
  as vACT+ (39.5 against 44.4 %) and picks up nearly as much at the demonstrated places of the grid
  (78 against 81 %); the paper has it far behind (18 against 68 % on its grid). What the ViT adds
  here: no wrong pick at all (the ResNet-18 25 in 377), less spread between runs, and more pickups
  outside the demonstrated places (39 against 26 %).
- The ViT without the coordinate picks up almost nothing here (nothing lifted in 79 % of trials).
  The paper's picked a block up in about 63 %.

### 4. One block anywhere on the mat

![One block on the grid](figures/e36_grid.png)

| % of trials on the grid | picked up | reached | in the bowl | demonstrated places: picked up | outside them: picked up |
|---|---|---|---|---|---|
| vACT+, two blocks (T18) | 61.2 ± 2.7 | 94.8 ± 0.8 | 30.7 ± 5.3 | 81.4 ± 3.1 | 39.2 ± 2.3 |
| vACT+, one block (T14) | 62.0 ± 2.7 | 95.0 ± 0.9 | 29.8 ± 1.2 | 81.0 ± 2.8 | 41.2 ± 3.1 |
| vACT+, sim data only (T24) | 59.2 ± 0.8 | 93.1 ± 1.2 | 27.9 ± 1.4 | 81.8 ± 5.8 | 34.5 ± 4.8 |
| ResNet-18 + coordinate, two blocks (T19) | 52.8 ± 6.8 | 86.4 ± 5.0 | 31.9 ± 4.3 | 77.8 ± 9.0 | 25.6 ± 5.7 |
| plain ACT, one block (T10) | 57.7 ± 3.8 | 84.9 ± 3.5 | 43.5 ± 3.4 | 86.4 ± 3.7 | 26.5 ± 5.2 |
| plain ACT, two blocks (T17) | 23.8 ± 2.8 | 55.7 ± 6.7 | 12.2 ± 3.6 | 40.8 ± 6.2 | 5.3 ± 1.8 |
| the paper's vACT+ | 45.3 ± 6.8 | 74.7 ± 4.9 | not given | 67.9 (56, 68, 80) in its trained region | not given |

- vACT+ covers the grid at least as well as the paper's: 81 % picked up at the demonstrated places
  (the paper: 68 % in its trained region) and 61 % over the whole grid (45 %). It is the same model
  whichever data it had.
- The coordinate carries the reach: vACT+ gets its jaws to the block in 95 % of grid trials and in
  100 % at the demonstrated places, with any camera set.
- **Plain ACT trained on one block does as well at the demonstrated places** (86 % picked up) and
  puts more blocks in the bowl over the grid (44 against 30 %). vACT+ is ahead only outside the
  demonstrated places (35 to 41 % against 27 %). So here it is the spread of the data, not the
  coordinate, that lets a policy cover the mat. The paper's own comparison is between a vACT+ trained
  at two fixed places (8 %) and one trained at scattered places (68 %); the first has no counterpart
  here.
- A correction of mine: until 14 Dec the record set the paper's 68 % against the whole grid here. It
  is the paper's trained-region number; the table above has like against like.

### 5. Cameras

![What a wrong or coarse place costs, by camera](figures/e36_cameras.png)

| vACT+, % of trials | overhead camera only | wrist camera only | both cameras |
|---|---|---|---|
| two blocks: meant block picked up | 90.8 ± 1.1 (91, 90, 92) | 78.4 ± 11.5 (86, 84, 65) | 77.9 ± 6.1 (79, 71, 83) |
| two blocks: other block picked up | 0.2 (1 of 502 picks) | 0.2 (1 of 434 picks) | 0 |
| two blocks: meant block in the bowl | 54.3 ± 7.6 | 49.1 ± 6.5 | 44.4 ± 8.1 |
| one block alone: picked up | 91.8 ± 1.2 | 81.1 ± 8.1 | 80.3 ± 3.7 |
| grid, demonstrated places: picked up | 90.4 ± 1.5 (90, 89, 92) | 83.8 ± 7.2 (88, 88, 75) | 81.4 ± 3.1 (82, 78, 84) |
| the paper, trained region of its grid | 62.7 ± 5.0 | 82.7 ± 4.9 | 67.9 ± 9.8 |

- **The paper's order is turned round.** Here the overhead camera alone picks up most: every one of
  its runs is above every run of the other two sets, with two blocks, with one block and on the
  grid. The wrist camera alone equals both cameras. Delivery (54, 49, 44 %) the runs do not tell
  apart.
- The wrist-only model picks up as much as the paper's (84 against 83 %). It is the two sets with the
  overhead picture that do better here than in the paper.
- Where the overhead-only model gains is at the block: it closes its jaws at the block in 98 % of
  trials (both cameras 94 %, wrist only 91 %), its first closing has the block in 84 % (76 and
  77 %), and after closing on nothing it comes back in 77 % (62 and 57 %). The jaws' turn is no
  better (42° off square in all three sets).
- The paper's two explanations do not apply here: the second block confuses none of the camera
  sets, and the overhead-only model does not ride out a wrong place by seeing the block (next
  section).
- The held-out error orders the camera sets the wrong way (5.8 to 6.4° overhead only, 4.8 to 5.1°
  for the other two), so it is no guide between them.

### 6. Told in words, or by a marker in the picture

![Three blocks](figures/e36_three_blocks.png)

| % of trials, two blocks | meant block picked up | other block picked up | no block | the paper: meant block, Block 1; Block 2 |
|---|---|---|---|---|
| coordinate (vACT+) | 77.9 ± 6.1 | 0 | 22.1 | 80.0; 72.0 |
| instruction | 21.4 ± 4.4 | 5.6 ± 4.2 | 73.0 | 79.7; 62.7 |
| marker | 14.1 ± 2.7 | 11.6 ± 1.7 | 74.3 | 69.0; 71.7 |

- **The instruction is understood but does not get the block.** 79 % of its picks are the meant
  block and its jaws come within 6 cm of the meant block in 65 % of trials, of the other in 28 %.
  Then nothing is lifted in 73 % of trials. In the paper the instruction model is level with vACT+.
- **The marker is not gone by.** 78 of its 142 picks are the meant block, which chance gives as
  readily. With the disc on one block or the other it makes nearly the same first plan (the jaws
  1.6 cm apart after it; vACT+ 13.6 cm). The disc is where it should be: within 5 px of the block in
  the first picture of all 233 training episodes and in the evaluator's pictures.
- As in the paper, other words break the instruction: "on the right side" for "on the right" takes
  the right block from 19 % to 4 % picked up, and the left one is picked in its place in 19 %.
- **Three blocks** (never seen in training): vACT+ picks the meant one up in 73 % and 539 of its
  540 picks are the meant block; the instruction model 16 %, the marker model 12 %. This goes the
  paper's way but is not its test. The paper's third block stands at a place never trained; here
  blocks lie anywhere in training, so no place is new to the coordinate.

### 7. How good the place told has to be

![The paper's probes on vACT+](figures/e36_probes.png)

| vACT+ trained on two blocks | here | the paper |
|---|---|---|
| place told off by sigma 1, 2, 5, 10 cm: meant block picked up | 72, 53, 19, 9 % (78 % with no error) | 74 and 61 % still at 5 cm |
| the same by the error itself: within 1 cm, 1 to 2, 2 to 3, beyond 6 cm | 79, 71, 51, under 5 % | |
| place snapped to 1, 2, 4, 8 cm (grid, demonstrated places; 84 % as trained) | 86, 84, 76, 58 % | wrist only: 80, 77, 72, 60 % (83 % as trained) |
| one block red: picks that are the meant block | 391 of 391, 426 of 426 | every pick |
| blocks 4, 6, 8, 10 cm apart: other block picked up | 11, 5, 0.3, 0 % | none down to 4 cm |

- **A wrong place costs far more here.** vACT+ goes to the place it is told and takes what lies
  within about 3 cm of it. Told a place within 2 cm of the other block, it takes the other block
  (12 of 15 such trials). For the arm the detector has to be right to about 1 cm.
- It costs every camera set alike (demonstrated places, error of 0, 2, 4 cm: overhead only 91, 73,
  43 %; wrist only 87, 65, 34 %; both 84, 60, 39 %). The paper's overhead-only model lost nothing to
  2 cm.
- A coarse place is enough, as in the paper: nothing is lost to a 2 cm grid, a little at 4 cm, a
  third of the pickups at 8 cm.
- Colour does not move the choice, as in the paper.
- Blocks close together are told apart down to 8 cm centre to centre. At 6 and 4 cm the Duplos lie
  8 and 4 mm apart and the jaws mostly lift both.

### 8. Where vACT+ loses blocks: the grasp

| how the trials end for the meant block, % | in the bowl | never picked up | dropped on the way | missed the bowl | still held at the end |
|---|---|---|---|---|---|
| vACT+, both cameras (T18) | 44.4 | 22.1 | 19.0 | 1.8 | 12.7 |
| vACT+, sim data only (T24) | 46.4 | 17.4 | 22.5 | 2.5 | 11.2 |
| vACT+, wrist camera only (T21) | 49.1 | 21.4 | 19.0 | 2.5 | 8.0 |
| vACT+, overhead camera only (T22) | 54.3 | 9.2 | 20.8 | 2.5 | 13.0 |

- Of the blocks it picks up, vACT+ gets a half to two thirds into the bowl (one block alone: 44 to
  55 % delivered of 80 to 92 % picked up). Plain ACT trained on one block gets nearly nine in ten
  there (75 of 85 %).
- The cause is the jaws' turn. At its first closing vACT+ stands a median 42° off square to the
  block, in every camera set; a turn taken at random would be 45°, plain ACT stands 12° off and the
  demonstrations 4° (E34). The block is then lifted by a corner and lost. With the jaws under 15°
  off, vACT+ with both cameras delivers 83 % of single blocks; over 60° off, 16 %.
- The reason given in E34: resized to 224 x 224 the block is 19 x 13 px in the overhead picture and
  one ViT patch covers 54 x 41 mm of the mat. The coordinate gives the block's place; nothing gives
  its turn.
- The arm shows the same in the one-block run so far (E35): vACT+ delivered 17 of 17 with the jaws
  under 55° off square and 1 of 10 over it.

## The paper's findings one by one

| the paper's finding | the paper | here | |
|---|---|---|---|
| Told the place, vACT+ picks up that one of two identical blocks | 80 and 72 %, the other in 2.7 and 1.7 % | 78 % (sim data only: 83 %), the other never | **holds** |
| and delivers it | 60 and 54 % | 44 % (sim data only: 46 %) | lower: grasps lost |
| Without the coordinate either block is taken | ViT: the other block in 20 and 40 % | plain ACT 24 % each way; the ViT 11 % each way, nothing in 79 % | **holds**; the ViT alone picks up almost nothing here |
| The coordinate is used only if training shows two blocks | one-block vACT+: the other in 24 and 38 % | one-block vACT+: 80 %, the other never (443 of 443) | **does not hold** for vACT+; holds for the ResNet-18 |
| The ViT is needed: the ResNet-18 with the coordinate is far behind | the other block in up to 20 %; its grid 18 against 68 % | the other block in 4.5 %; demonstrated places 78 against 81 % | **partly**: more wrong picks and more spread, not far behind |
| One block anywhere: the grid | trained region 68 % picked up, 97 % reached; whole grid 45 and 75 % | demonstrated places 81 % and 100 %; whole grid 61 and 95 % | **holds**, higher here; plain ACT on one block does as well where it has data |
| The wrist camera alone is the best camera set | 83 %, both 68 %, overhead only 63 % | 84 %, both 81 %, overhead only 90 % | **order turned round** |
| The coordinate carries the reach (wrist camera only) | reached 100 % | 100 % at the demonstrated places, 94 % of the grid | **holds** |
| An instruction does as well where it was trained | 80 and 63 % picked up | 21 %, nothing in 73 % | **does not hold** |
| A marker in the overhead picture does as well where it was trained | 69 and 72 % | 14 %, the other in 12 % | **does not hold** |
| Other words break the instruction ("on the right side") | the right block 65 to 12 % | 19 to 4 %, the other 11 to 19 % | **holds** |
| Three blocks, one at a place never trained: only the coordinate extends | 45 % against 20 and 27 % | three blocks: 73 %, instruction 16 %, marker 12 % | same direction; **not the paper's test** |
| Colour does not move the choice | every pick the meant block | 391 of 391 and 426 of 426 | **holds** |
| A wrong place told is ridden out to sigma 5 cm | 74 and 61 % picked up at 5 cm | 53 % at 2 cm, 19 % at 5 cm | **does not hold** |
| The overhead-only model loses less to a wrong place (0, 2, 4 cm) | 63, 62, 50 % | 91, 73, 43 % (wrist only 87, 65, 34 %) | **does not hold** |
| A coarse place is enough (wrist only; as trained, snapped to 1, 2, 4, 8 cm) | 83, 80, 77, 72, 60 % | 87, 87, 84, 81, 57 % | **holds** |
| Blocks close together are told apart | no wrong pick down to 4 cm | 2 in 2,400 trials down to 8 cm; both lifted at 6 and 4 cm | **holds to 8 cm** |
| Two fixed places ("Tier A"), the bowl moved, the overhead camera moved | | no counterpart in this pipeline | **not tried** |

## Why some of it comes out differently

How the two setups differ (facts):

- **Where the blocks lie.** Here both blocks lie anywhere in the reset area, in training and in the
  test. The paper has two settings. Its main table, the backbone table, the one-block model, the
  instruction, the marker, three blocks, colour and the error of the place are measured with the
  blocks at two fixed places, with a small random shift. Its grid, cameras, coarse place and blocks
  close together are measured with a model trained at scattered places.
- **What the ViT sees.** Here the pictures are those of the real bench's twin; resized to 224 x 224
  the block is 19 x 13 px in the overhead picture.
- **The data.** Here 49 real episodes and 184 sim episodes replayed from them. The paper's
  demonstrations were teleoperated in its own simulator (150 at scattered places for the grid).
- **The arm in the sim** is held to the real driver's speed and lag here.
- 80,000 training steps here against 100,000; trials of 450 ticks here against 300 steps.

What follows from that without any reading:

- Apart from the cameras, the four findings that fail here (two-block data needed, the instruction,
  the marker, the tolerance to a wrong place) were all measured in the paper at two fixed places.
- The paper's own model trained at scattered places also loses to a wrong place: its wrist-only
  model falls from 83 to 50 % with an error of 4 cm (here from 87 to 34 %).
- What the paper measured at scattered places holds here (the grid, the reach, the coarse place,
  blocks close together), except its two findings about cameras.

My reading (not tested):

- With two fixed places an instruction or a marker only has to say *which of two*, and "left" says
  both which and where. With blocks anywhere it has to say *where*, and this ViT does not get a
  place from its pictures: not the block's (the ViT without the coordinate picks up almost nothing),
  so not a disc's either.
- The same would explain the tolerance to a wrong place: at two fixed places a coordinate that is
  5 cm off still says which of the two. Here the coordinate is the only source of the place, so the
  arm goes where it is told.
- And it would explain why vACT+ needs no two-block data here: with nothing else to go by, it uses
  the coordinate from the start.
- Only a counterpart to the paper's two fixed places would test this. None exists here: all
  demonstrations are at scattered places.
- For the cameras I have no reading that a test supports. What is measured: with the wrist picture
  the arm more often closes on nothing and goes on without the block.

## What was checked

- The scene with one block gives the earlier results byte for byte; two blocks and the bench look
  were looked at in pictures.
- Every final model's inputs and training record were read: cameras, coordinate, data sets, seed,
  step 80,000.
- The three runs of a model are separate runs (checked on vACT+ trained on one block: the weight
  files differ and the outcomes agree in 136 to 143 of 200 trials).
- The counts in every evaluator log match the tables.
- The marker lies on the meant block in training and in the evaluator.
- The eight faulty test scenes are the same for every model and are left out of every number;
  `paper_sim.py --keep-all` gives the numbers as scored (vACT+ then shows 0.5 % wrong picks, all in
  those scenes).
- One model had been measured from a damaged download and was measured again; every other download
  was fetched twice and compared.
- Training was interrupted twice (the Modal credits ran out; this machine ran short of memory) and
  went on from checkpoints with learning rate and loss as before.

## Limits

- Three training runs per model. Runs of one model differ by up to 26 points (the ResNet-18 with
  the coordinate: 47, 73, 71 %), so a difference smaller than the spread is not claimed above.
- All of it is the simulator. On the arm there is the one-block run of E35 so far: vACT+ 18 of 29,
  plain ACT 5 of 9.
- The paper's two fixed places, its moved bowl, its moved overhead camera and its place never
  trained are not tested.
- The grid's "demonstrated places" here and the paper's "trained region" are not drawn the same way.
- The readings above are readings.

## For the arm, and what is yours to decide

What the sim says for two blocks on the arm:

- vACT+ can be tried as it is: it chooses without two-block demonstrations.
- The detector has to give the block's place to about 1 cm.
- Expect about half the blocks delivered, the rest lost at the grasp, until vACT+ gets the block's
  turn.

For you to decide:

1. **The block back on the mat.** 15 trials of the one-block arm run (E35) are left and ready to
   start.
2. **Which cameras go to the arm.** In the sim the overhead camera alone picks up most and the wrist
   camera alone as much as both. The paper takes the wrist camera alone for the arm because an
   overhead picture carries over badly from sim to real; that is not measured here.
3. **How the ViT gets the block's turn** (a larger input, cropped pictures, the angle told with the
   place, more data), or the coordinate on the ResNet-18 instead, which here delivers about as much
   as vACT+ once it is trained on two blocks.
4. **Whether to build a counterpart to the paper's two fixed places.** It is the one experiment that
   would test why the instruction, the marker and the tolerance to a wrong place come out against
   the paper here.
5. **The two-block step on the arm:** a second block on the bench, the detector finding both, and
   whether two-block demonstrations are recorded at all.

Not tried, yours to ask for: the two-camera vACT+ with one picture blanked at test time; the marker
drawn larger or in the wrist picture.

## Where things are

- **Record:** [`experiments.md`](experiments.md), summary at the top, E36 by date (11 to 14 Dec).
- **Tables:** `tools/analysis/paper_sim.py` (`--plots outputs/two_block` draws the figures,
  `--keep-all` gives the numbers as scored). Last output: `outputs/two_block/paper_sim_1214e.log`.
- **Figures:** `docs/figures/e36_*.png`, copies of `outputs/two_block/e36_*.png` as drawn on 14 Dec
  by `tools/analysis/paper_sim_plots.py`.
- **Evaluator:** `tools/sim_policy_eval.py`. **Trainer:** `tools/training/train_act.py`.
  **Two-block data:** `tools/sim_two_block_dataset.py`.
- **Models:** `outputs/train/<run>/final` on the Windows machine (run names in E36, "models").
- **Per-trial results:** `outputs/two_block/<tag>_<set>.csv`, `.npz` and `.log`.
