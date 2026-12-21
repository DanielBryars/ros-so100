# Experiment record

Real-robot pipeline for the IJCNN 2027 resubmission (vACT+ on the SO-100). One entry per dataset,
training run or evaluation, newest at the bottom, with enough detail to reproduce. Design notes and
the reasoning behind the expert are in `expert.md`; the recording and training mechanics in
`recording.md`. Units everywhere: radians, model joint convention (zero = jig pose).

Conventions: datasets are LeRobot v3 under `~/.cache/huggingface/lerobot/danbhf/` on the desktop
(copies on the Windows machine and the Modal volume `so100-train`); checkpoints under
`outputs/train/<run>/` next to the repo that trained them; every checkpoint carries
`training_metadata.json` (dataset, cameras, units, commit, command).

## Where we are and what comes next (21 Dec 2026)

This section is rewritten as the work moves on; the entries below it are the record.

**The baseline task.** One white 2x4 Duplo block, anywhere to the right of and in front of the arm, is
picked up and dropped in the blue bowl. Policy: plain ACT (lerobot 0.4.3, ResNet-18, chunk of 100
actions, one look per chunk) on the overhead and wrist pictures and the joint readings, at 30 Hz, from
the folded rest pose. Demonstrations: 49 teleoperated real episodes (`so100_real_teleop_v0_clean`, E15).

**What makes the sim match the bench** (each measured, entry in brackets):

- Arm zeroed on the jig; overhead camera pose registered, a 17 mm sideways error in it found and
  corrected (E21); the scene's bowl stands where the real one rests, within about 1 mm (E22).
- The sim arm is driven through the real driver's limits, 1.5 rad/s and 0.2 rad of lag (E17).
- The overhead picture is a photo of the empty bench with the sim's arm and block drawn over it (E17).
- Camera transport without dropped frames (`LARGE_DATA`, E15).
- Check of all of it together: the commands of the 49 real episodes, replayed in the sim, put the block
  in the bowl in 40; sim and real joint readings differ by 0.6 to 4.2 deg per joint (E25).
- Known and left out of the scene (Daniel to decide, E17 to E20): the real gripper stands lower than the
  model's with reach (14 mm more at 0.30 m than at 0.16 m), the jaws' give, the wrist camera's lens and
  the colour of its picture.

**The policies** (in the bowl / trials; sim = offline evaluator with the bench look and the driver limits):

| policy | trained on | real arm | sim, the 49 demonstrated places | sim, 49 places anywhere in the reset area | ROS sim, reset area |
|---|---|---|---|---|---|
| T7 | 45 real episodes | 7 of 8 (8 Dec), 3 of 5 (9 Dec); hands-free 10 Dec (E30): 2 of 5 studs up, 6 of 7 hollow side up (one of the 6 let go by the script, not the policy: E35) | 18 | 12 | 4 of 20 |
| T9 | 36 sim twins of them | not run | 38 | 30 | |
| T8 | 45 real + 36 sim twins | studs up 2 of 5 (E29) and 4 of 8 (E30); hollow side up 5 of 9 and 3 of 4 | 43 (40 to 44 over four runs) | 31 (24 to 35) | 45 of 70 |
| T10 | T8's data + 130 sim copies at new block places | seed 3: studs up 3 of 8 (E29) and 4 of 7 (E30), hollow side up 3 of 7 and 4 of 5; 4 of 5 as the control of E35; first run: 4 of 9 and 1 of 3 (E30) | 42 (41 to 45) | 42 (37 to 44) | 53 of 70 |

- A policy trained on real pictures alone works on the arm and not in the sim; trained on the real
  episodes and their sim twins together (T8) it works in the sim, and on real frames it plans as T7
  does or better by the measures that need no arm (E25: held-out action error 10.2 against 11.0 deg;
  the first reach on four real frames it never saw ends 5 to 41 mm from the block against 44 to 88 mm).
- Sim copies of the demonstrations at new block places (T10, E26) raise the sim result away from the
  demonstrated places, in every one of four training runs (E27), and change nothing measurable on real
  frames at the places the real demonstrations cover.
- At places the real demonstrations do not cover, sim copies help on real pictures in part (E27: with
  the real demonstrations of the strip by the bowl left out, the first reach planned from a real
  picture there ends 59 mm from the block with sim copies, 126 mm with nothing, 19 mm with the real
  demonstrations). Real demonstrations stay the way to cover a place on the arm.
- The same recipe varies from run to run by about ten blocks of 49 in the reset area (E27).
- Both policies take the arm's pose from the pictures; the joint readings hardly matter (E24, E25).
- Weak spots of the baseline: block places in the strip next to the bowl (10 of the 49 demonstrations)
  and under the resting gripper.

**On the arm the baseline delivers about half the blocks, and the reason is known** (E29, E30, 10 Dec;
hands-free, the scripted expert putting the block at each place, `tools/policy_eval_places.sh`). Four
policies at twelve places, each real trial against the same policy in the sim with the block where it
really lay:

| | real, block studs up | sim, same spots | real, block hollow side up |
|---|---|---|---|
| T7, T8, T10 first run, T10 seed 3 (E30) | 2 of 5, 4 of 8, 4 of 9, 4 of 7 | 3, 5, 8, 7 | 6 of 7, 3 of 4, 1 of 3, 4 of 5 |
| all four | 14 of 29 | 23 of 29 | 14 of 19 |

- **Every failure is a missed grasp.** All 48 trials reached the block and closed the jaws there; every
  hold ended in the bowl. The jaws close a median 36 mm from where the demonstrations close them (the
  demonstrations themselves 7 mm, the same policies in the sim 18 mm), and that distance decides it:
  within 15 mm 12 of 13 closings took the block, beyond 45 mm none of 26
  (`tools/analysis/closing_points.py`, figure `outputs/closing_points/e30_closing_points.png`).
- The arm is where it was sent (8 mm from its command); the aim is off, by the same amount for T7
  (real episodes only) as for the policies trained with sim data. On the side away from the bowl the
  misses stand 43 mm short in x. The policies also start to lift before the jaws have shut (the tip
  rises 8 mm during the closing; in the demonstrations 1 mm).
- No policy stands out on the arm; in the sim T10 seed 3 aims as well as the demonstrations (10 mm).
  The sim does not show the arm's weakness.
- **The block's face is not controlled.** The reset keeps whichever face is up and a drop into the bowl
  turns the block at random; the demonstrations show studs (47 of 49). The detector tells the face
  (`perception.block_face`; all 48 labels of E30 right by eye) and every trial records it. Hollow side
  up the block is the easier one to take (it can be pinched by a wall). **Not solved: turning the block
  studs up without a hand** (a drop into the bowl does it in 10 of 48). For Daniel: demonstrations with
  both faces, or studs up only and a hand, or a flip routine.

- **Looking more often does not mend the aim and cannot be used as it is** (E31, 10 Dec): with a look
  every 25 actions the same policies at the same places delivered 3 of 36 (21 of 36 at one look per
  100). The demonstrations rest for their first second and pause over the block; a plan made in a
  pause begins with the pause, and a policy that looks again before the pause is over starts it afresh:
  the arm never left its rest pose in 19 trials and hung over the block in 12. One look per 100 actions
  carries the arm through both pauses. The sim does not show this (its arm creeps at rest, the real one
  lies still).
- Against the day of the demonstrations: the arm sits where it did in the overhead picture (within
  4 px); the rest pose differs in wrist roll (83 deg against 85 to 98), which makes no difference in
  the sim.

- **Averaging the plans does not help either** (E32, 10 to 11 Dec): ACT's temporal ensembling, a look
  at every tick with the old plans still counting, carries the pauses and delivered 17 of 36 (21 of 36
  at one look per 100). The arm first comes down as far from the block as before (a median 29 mm from
  where the demonstrations come down, against 32 mm; the demonstrations themselves 8 mm) and takes it
  as often (16 against 14 of 36). After a miss the averaged plans go through their motions 3 to 6 cm
  above the block with the jaws half shut, so the later tries that delivered 7 blocks in E30 deliver 1.
  In the sim averaging does bring the two T10 policies nearer (10 mm against 17 mm). **The baseline
  keeps one look per 100 actions; what is open on the arm is the aim, not the way of planning.**

- **The bench is as it was on the day of the demonstrations** (E33, 11 Dec): six demonstrations' own
  commands sent to the arm again, the block put where it lay in each. The jaw tip is within half a
  millimetre of where it was at the same tick on 8 Dec, the arm's outline in the overhead picture
  within 1.5 px, the wrist camera's picture within 5 px and 7 % in brightness. Replayed blind, 5 of the
  6 took the block and delivered it, with the block 4 to 15 mm off its place. So the policies' aim on
  the arm (about 30 mm off where a replay is 10 mm off) is the policies' reading of the real pictures,
  not the arm or the cameras.

Nothing further is planned on the one-block baseline: it stands at about half the blocks on the arm
with one look per 100 actions, every failure a missed grasp, the cause narrowed to the policy's aim from
real pictures. Open for Daniel there: how the block's face is handled, and whether more real
demonstrations are wanted before the two-block experiment.

**The paper's model on the baseline's data** (E34 in the sim, E35 on the arm, 11 Dec; T10's data and
recipe, three training runs per model; figures `outputs/sim_t12/e34_model_grid.png` and
`outputs/sim_t12/e34v/e35_real_run.png`):

| in the bowl of 49, mean of the runs | demonstrated places | reset area | strip by the bowl | jaws' turn off square at the first closing | goes by the coordinate |
|---|---|---|---|---|---|
| plain ACT (T10): ResNet-18 | 44 | 42 | 31 | 12 deg | |
| T16: ResNet-18 + coordinate token | 43 | 41 | 31 | 11 deg | no (0 mm of 40) |
| T15: ViT-B/16 | 19 | 8 | 7 | 38 deg | |
| T14 = vACT+: ViT-B/16 + coordinate token | 26 | 24 | 27 | 43 deg | yes (34 to 42 mm of 40) |

- **vACT+ as the paper has it delivers about half of what plain ACT does here.** The ViT backbone does
  not read the block from the pictures (640 x 480 squeezed to 224 x 224: the block is 19 x 13 px, one
  patch covers 54 x 41 mm of the mat). The coordinate gives vACT+ the block's place, and it follows it
  fully; the block's turn it does not get from anywhere (a turn at random is 45 deg, the
  demonstrations 4), so a jaw comes down on the block and the block is lifted by a corner and lost.
- The ResNet-18 with the coordinate is plain ACT again and ignores the coordinate: with one block its
  pictures already give the place.
- **On the arm vACT+ delivered 13 of 18** at six places (the three runs 6, 4, 3 of 6; one of the 13
  let go by the script at the last tick), plain ACT in the same session 4 of 5 (E35). The mechanism
  is the sim's: it goes to the told place fast (first closing after 4 s, plain ACT 7 s) and its jaws
  do not turn to the block (29 deg off square, plain ACT 13). Under 55 deg off square 13 of 13
  delivered, over 55 deg none of 4. The sim at the same spots: 10 of 18, the same rate within what 18
  trials tell, but not the same trials (9 of 18 agree; the jaws' heading 35 deg apart).
- **vACT+ goes to the told place whether a block lies there or not.** After delivering it starts the
  task again and shuts its jaws at the empty place (on the arm in the 12 trials that had time for it;
  in the sim in 69 of 70 delivered trials, plain ACT in 1 of 166). A two-block trial has to stop at
  the delivery.
- **The arm run stands at places 1 to 10 and one trial at place 11** (E35; three sessions, each ended
  by the block out of reach: carried home and dropped on 11 Dec, flung by plain ACT on 12 Dec, lost by
  the reset in the night to 13 Dec after vACT+ had pushed it to the edge of reach). Placed trials so
  far: plain ACT 5 of 9; vACT+ 18 of 29 (run 1: 6 of 6 from the damaged file and 2 of 3 from the
  intact one; run 2: 6 of 10; run 3: 4 of 10). Under 55 deg off square at the first closing vACT+
  delivered 17 of 17, over 55 deg 1 of 10. The sim at the same spots gives vACT+'s rate (14 of 27
  against 17 of 27) and not the trials (12 of 27 agree) or the places: at place 10 the sim delivers
  11 of 12 and the arm none, at place 9 the arm 3 of 3 and the sim 3 of 12.
- 15 trials are left (place 11 from vACT+ run 3 on, place 12, run 1 intact at places 1 to 7, plain ACT
  at place 6); the block has to be put back by hand first. No rim round the mat (Daniel, 12 Dec). The
  evaluation lets go of a block held the long way, marks a trial that ends with the block in the jaws
  (`held_end`) and stops when the block lies out of the arm's reach.
- The sim's result does not hang on the scene's friction (41 to 45 of 49 over a factor of eight).
- **Open:** how the ViT gets the block's turn (larger input, cropped pictures, the angle told with the
  place, more data; Daniel's to choose), or whether the coordinate goes on the ResNet-18 instead:
  trained on one block it ignores the coordinate, trained on two blocks it goes by it in 93 % of its
  picks (E36, 13 Dec).

**The paper's experiment in the sim** (E36, 11 to 14 Dec; asked by Daniel: two blocks in the sim, then
"recreate the paper in SIM only. Then we'll try the real"). Built and checked: a second, identical
block in the sim (the scene file unchanged), an evaluator that scores which block is taken as the paper
does, and two-block demonstrations made from the 184 one-block sim episodes, every scene twice with
either block picked. Which block is meant is given only by its place. 100 two-block scenes, of which 92
count (below); three training runs per model, four for plain ACT on one block.

**What of the paper holds in this sim and what does not** (14 Dec: all 30 two-block runs and the 13
one-block runs are scored; the numbers behind each line are in the table and the points below it).
Written up on its own, with the figures, in [`vact-paper-in-sim.md`](vact-paper-in-sim.md).

- **The choice holds, more cleanly than in the paper.** Told the place, vACT+ takes that block and not
  the other, whatever data and cameras it had: 2,263 of its 2,265 picks over five variants.
- **What limits vACT+ here is the grasp.** It delivers 44 to 54 % of the blocks; its jaws do not turn
  to the block (42 deg off square in every camera set). Plain ACT trained on one block delivers 75 %
  of single blocks.
- **What does not carry over**: the instruction and the marker as equals of the coordinate, the
  tolerance to a wrong place, the need for two-block data, and the order of the cameras. My reading
  for the first three: the paper's blocks lay at two fixed places, where each of them only had to say
  which of two. Not tested: this pipeline has no counterpart to two fixed places.

| the paper's finding | the paper | here | |
|---|---|---|---|
| Told the place, vACT+ picks up that one of two identical blocks | 80 and 72 %, the other in 2.7 and 1.7 % | 78 % (sim data only: 83 %), the other never (430 of 430 and 456 of 456 picks) | **holds** |
| and delivers it | 60 and 54 % | 44 % (sim data only: 46 %) | lower: grasps lost |
| Without the coordinate either block is taken | ViT: the other block in 20 and 40 % | plain ACT 24 % each way; the ViT 11 % each way, nothing in 79 % | **holds**; the ViT alone picks up almost nothing here |
| The coordinate is used only if training shows two blocks | vACT+ trained on one block: the other in 24 and 38 % | vACT+ trained on one block: 80 %, the other never (443 of 443) | **does not hold** for vACT+; holds for the ResNet-18 (50 % of its picks the meant block trained on one, 93 % on two) |
| The ViT is needed: the ResNet-18 with the coordinate is far behind | the other block in up to 20 %; its grid 18 against 68 % | the other block in 4.5 %; demonstrated places 78 against 81 %, whole grid 53 against 61 %; its runs 47, 73, 71 % | **partly**: more wrong picks and more spread, not far behind |
| One block anywhere: the grid | trained region 68 % picked up, 97 % reached; whole grid 45 and 75 % | demonstrated places 81 % and 100 %; whole grid 61 and 95 % | **holds**, higher here; plain ACT trained on one block: 86 and 98 %, 58 and 85 % |
| The wrist camera alone is the best camera set | 83 %, both 68 %, overhead only 63 % | 84 %, both 81 %, overhead only 90 % | **order turned round**: wrist only as in the paper, the two sets with the overhead picture better here |
| The coordinate carries the reach (wrist camera only) | reached 100 % | 100 % at the demonstrated places, 94 % of the grid | **holds** |
| An instruction does as well where it was trained | 80 and 63 % picked up | 21 %, nothing in 73 % | **does not hold** |
| A marker in the overhead picture does as well where it was trained | 69 and 72 % | 14 %, the other in 12 % | **does not hold** |
| Other words break the instruction ("on the right side") | the right block 65 to 12 % | 19 to 4 %, the other 11 to 19 % | **holds** |
| Three blocks, one at a place never trained: only the coordinate extends | 45 % against 20 and 27 % | three blocks: 73 % (539 of 540 picks the meant block), instruction 16 %, marker 12 % | same direction; **not the paper's test**: no place is new here |
| Colour does not move the choice | every pick the meant block | 391 of 391 and 426 of 426 | **holds** |
| A wrong place told is ridden out to sigma 5 cm | 74 and 61 % picked up at 5 cm | 53 % at 2 cm, 19 % at 5 cm | **does not hold**: the place has to be right to about 1 cm |
| The overhead-only model loses less to a wrong place (0, 2, 4 cm) | 63, 62, 50 % | 91, 73, 43 % (wrist only 87, 65, 34 %) | **does not hold**: every camera set loses alike |
| A coarse place is enough (wrist only; as trained, snapped to 1, 2, 4, 8 cm) | 83, 80, 77, 72, 60 % | 87, 87, 84, 81, 57 % | **holds** |
| Blocks close together are told apart | no wrong pick down to 4 cm | 2 in 2,400 trials down to 8 cm; at 6 and 4 cm both are lifted in 5 and 11 % | **holds to 8 cm** |
| Two fixed places (its "Tier A"), the bowl moved, the overhead camera moved | | no counterpart in this pipeline | **not tried** |

| % of trials, either block meant | meant block picked up | other block picked up | no block | meant block in the bowl |
|---|---|---|---|---|
| **trained on two blocks** (the paper's experiment): plain ACT (T17) | 23.9 +- 3.8 | 23.9 (told nothing: equal by construction) | 52.2 | 14.5 +- 4.6 |
| ResNet-18 + coordinate (T19) | 63.8 +- 14.3 | 4.5 +- 3.2 (352 of 377 picks the meant block) | 31.7 | 39.5 +- 13.4 |
| ViT-B/16 (T20) | 10.7 +- 2.5 | 10.7 | 78.6 | 5.4 +- 2.8 |
| vACT+ (T18) | 77.9 +- 6.1 | 0 (430 of 430 picks the meant block) | 22.1 | 44.4 +- 8.1 |
| ViT-B/16 + instruction in place of the coordinate (T25) | 21.4 +- 4.4 | 5.6 +- 4.2 (118 of 149 picks the meant block) | 73.0 | 9.4 +- 2.7 |
| ViT-B/16 + marker in the overhead picture in place of the coordinate (T26) | 14.1 +- 2.7 | 11.6 +- 1.7 (78 of 142 picks the meant block) | 74.3 | 6.9 +- 1.4 |
| vACT+ with the wrist camera only (T21) | 78.4 +- 11.5 | 0.2 +- 0.3 (433 of 434 picks the meant block) | 21.4 | 49.1 +- 6.5 |
| vACT+ with the overhead camera only (T22) | 90.8 +- 1.1 | 0.2 +- 0.3 (501 of 502 picks the meant block) | 9.1 | 54.3 +- 7.6 |
| plain ACT on the two-block sim demonstrations alone, no real episodes (T23) | 21.2 +- 1.6 | 21.2 (told nothing) | 57.6 | 12.1 +- 0.8 |
| vACT+ on the two-block sim demonstrations alone, no real episodes (T24) | 82.6 +- 5.7 | 0 (456 of 456 picks the meant block) | 17.4 | 46.4 +- 4.6 |
| the paper's vACT+ (its Table 1), Block 1; Block 2 | 80.0; 72.0 | 2.7; 1.7 | 17.3; 26.3 | 60.0; 54.0 |
| the paper's instruction model, Block 1; Block 2 | 79.7; 62.7 | 5.7; 0.0 | 14.6; 37.3 | not given |
| the paper's marker model (with three blocks, at its two trained places), Block 1; Block 2 | 69.0; 71.7 | 10.7; 4.3 | 20.3; 24.0 | 39.0; 54.0 |
| **trained on one block** (E34's checkpoints): plain ACT (T10) | 41.0 | 41.0 | 17.9 | 33.0 |
| T16: ResNet-18 + coordinate | 41.7 | 41.8 | 16.5 | 28.3 |
| T15: ViT-B/16 | 21.6 | 21.6 | 56.9 | 12.5 |
| T14 = vACT+ | 80.3 +- 5.0 | 0 (443 of 443) | 19.7 | 47.1 +- 0.8 |

- **The paper's main result holds here: vACT+ takes the block it is told and never the other; plain
  ACT takes either.** vACT+'s choice is as in the paper (78 % against 80 and 72 %); it delivers less
  (44 % against 60 and 54 %) because it loses grasps, as with one block: the jaws do not turn to the
  block.
- **vACT+ did not need two-block data for it**: trained on one block it chooses and delivers the same
  (80 % and 47 %), without ever having seen two blocks. This differs from the paper, whose one-block
  model ignored the coordinate. Here the ViT cannot read the block from its pictures (E34), so the
  coordinate is all it has.
- **Two-block data made plain ACT worse at everything in the sim**: with one block alone it delivers
  22 % where the runs trained on one block deliver 75 %. Its pictures show two blocks and nothing says
  which the demonstration goes for. Its 14.5 % with two blocks is that general loss, not only wrong
  choices.
- **The real one-block episodes neither spoil nor help it in the sim** (14 Dec): trained on the
  two-block sim demonstrations alone, the 49 real episodes left out, plain ACT (T23) does the same or
  a little worse (21 % picked up, 12 % delivered, with one block alone 15 %; with the real episodes
  in: 24, 14.5 and 22 %) and vACT+ (T24) the same (83 % picked up, never the other block, 46 %
  delivered; with the real episodes in: 78 %, never, 44 %). The runs tell the two data sets apart in
  one measure each: plain ACT's pickups on the grid (18 against 24 %) and vACT+'s pickups with one
  block alone (88 against 80 %). The real episodes stay in the training set for the arm's sake (E25).
- **Trained on two blocks, the ResNet-18 goes by the coordinate too** (13 Dec): 93 % of its picks are
  the meant block, it delivers about as much as vACT+ (39.5 against 44.4 %) and picks up nearly as much
  on the grid (53 against 61 %; in the bowl 32 and 31 %). The paper has the ResNet-18 with the
  coordinate far behind (about 18 % against 68 % picked up on its grid): not so here. What the ViT
  adds here: no wrong pick at all (the ResNet-18 25 in 377), less spread between runs (79, 71, 83 %
  against 47, 73, 71 %), more blocks picked up outside the demonstrated places (39 against 26 %), and
  it goes by the coordinate without two-block data.
- **The ViT without the coordinate, trained on two blocks, picks up almost nothing**: the meant block
  in the bowl in 5.4 %, with one block alone 2.8 %; on the grid its jaws come within 6 cm of the block
  in 30 % of trials (vACT+ 95 %). The paper's picked a block up in 63 % of trials; its blocks lay at
  two fixed places.
- **An instruction in place of the coordinate falls far behind here** (13 Dec afternoon; the paper's
  language baseline, "pick the block on the left / right", three runs): the meant block is picked up
  in 21 % of trials and delivered in 9 %. The paper's instruction model was level with its vACT+ (80
  and 63 % picked up). The instruction is used: 79 % of its picks are the meant block, and its jaws
  come within 6 cm of the meant block in 65 % of trials, of the other in 28 % (the ViT told nothing:
  44 % each). It then does not get the block: nothing is lifted in 73 % of trials (the ViT told
  nothing: 79 %). My reading: the instruction says which block, not where it lies, and this ViT does
  not get the place from its pictures; the paper's blocks lay at two fixed places, where "left" says
  both. Two things come out as in the paper: "on the right side" for "on the right" is taken as left
  (4 % correct, 19 % wrong), and "in the middle" with three blocks, never trained, is chance (22 of
  its 61 picks the meant block).
- **A marker in the overhead picture in place of the coordinate is not gone by here** (13 Dec
  evening; the paper's marker baseline, a red disc drawn on the meant block, three runs): the meant
  block is picked up in 14 % of trials and the other in 12 %; 78 of its 142 picks are the meant
  block, which chance gives as readily. With the disc on the one block or on the other it makes
  nearly the same first plan (the jaws 1.6 cm apart after it; vACT+ 13.6 cm, the instruction model
  13.2 cm) and goes to the same block in 79 % of scenes, mostly the left one (117 of its 142 picks),
  as the ViT told nothing does. The paper's marker model was level with its vACT+ where it was
  trained (69 and 72 % picked up). The disc is where it should be: within 5 px of the block's middle
  in the first picture of all 233 training episodes, and on the meant block in the evaluator's
  pictures (`tools/training/check_marker.py`). My reading: a disc has to be read as a place in the
  picture, and that is what this ViT does not do with the block itself; at the paper's two fixed
  places it only had to say which of two.
- One block on a 5 x 5 grid: vACT+ picks up 59 to 62 % and comes within 6 cm in 93 to 95 % whichever
  data it had, at the demonstrated places 81 to 82 % and 100 %. The paper: 45 and 75 % on its whole
  grid, 68 and 97 % in its trained region (corrected 14 Dec: this summary had set the paper's
  trained region against the whole grid here). Plain ACT: 58 and 85 % trained on one block (86 and
  98 % at the demonstrated places), 24 and 56 % trained on two. Outside the demonstrated places
  vACT+ 35 to 41 %, plain ACT 27 % and 5 %.
- **The paper's probes on vACT+ trained on two blocks** (13 Dec; figure
  `outputs/two_block/e36_probes.png`):
  - **A wrong place told costs far more here than in the paper.** vACT+ goes to the place it is told
    and takes what lies within about 3 cm of it: told within 1 cm it picks the meant block up in 79 %,
    1 to 2 cm off in 71 %, 2 to 3 cm in 51 %, beyond 6 cm in under 5 %. With an error of sigma 5 cm
    the paper's model still picked 74 and 61 %, this one 19 %. My reading: the paper's blocks lay at
    two fixed places, so its coordinate only had to say which. For the arm the detector's place has to
    be right to about 1 cm.
  - A coarse place is enough, as in the paper: snapped to a 2 cm grid nothing is lost on the grid, at
    4 cm a little, at 8 cm a third of the pickups.
  - Colour does not move the choice, as in the paper: with the meant or the other block red, every
    pick is the meant block (391 of 391, 426 of 426).
  - Two blocks close together: no loss down to 8 cm centre to centre (2 wrong picks in 2,400 trials).
    At 4 and 6 cm the Duplos lie 4 and 8 mm apart and the jaws mostly lift both (11 and 5 % of
    trials).
  - Three blocks: 73 % correct, 539 of 540 picks the meant block. It is not the paper's test of a
    place never seen, since blocks lie anywhere in this training set.
- **A fault in the test scenes** (found 13 Dec): in 8 of the 100 scenes a block is put against the
  resting arm and is pushed, once thrown, before the policy sees anything. The same 8 for every model.
  They are left out of every number above (`paper_sim.py`; `--keep-all` gives the numbers as scored:
  vACT+ then shows 0.5 % wrong picks, all of them the thrown block). The grid has no such trial.
- **All 30 two-block runs are trained and scored (14 Dec 10:31); nothing is running.** Trained on
  this machine from 12 Dec 14:13 to 14 Dec 10:07, two runs at a time, after the Modal credits ran
  out with the runs part-way. One stop: on 13 Dec from 17:32 to 20:35 the machine ran short of
  memory while Daniel worked on it and the session's memory guard ended both training lanes and
  the scoring loop. Started again on Daniel's word, every run from its last checkpoint (2,000 steps
  of one run lost, learning rate and loss as before the stop). On 14 Dec Daniel used the machine
  again: with 14.7 GB of memory free at 08:53 the scoring was narrowed from six evaluators at a
  time to two, and nothing was stopped.
- **The paper's camera ablation comes out the other way round here: vACT+ with the overhead camera
  only picks up most** (14 Dec; three runs per camera set). Meant block picked up: overhead only
  91 % (91, 90, 92), wrist only 78 % (86, 84, 65), both cameras 78 % (79, 71, 83); every
  overhead-only run is above every run of the other two, also on the grid (90 % at the demonstrated
  places against 84 and 81 %) and with one block alone (92 against 81 and 80 %). The other block is
  taken once in about 500 picks by either one-camera model. Delivered: 54, 49 and 44 %, which the
  runs do not tell apart. The paper has the wrist camera alone ahead (83 %), then both (68 %), then
  the overhead camera alone (63 %).
  - Where the overhead-only model gains (one block alone, the jaws' first closing): it closes at the
    block in 98 % of trials (both cameras 94 %, wrist only 91 %), its first closing has the block in
    84 % (76, 77 %), and after a closing on nothing it comes back to the block in 77 % (62, 57 %).
    It closes 0.6 to 0.8 s later. **The jaws' turn is no better:** a median 42 deg off square in all
    three camera sets (a turn taken at random: 45).
  - Leaving out the overhead picture costs nothing (wrist only against both cameras), leaving out
    the wrist picture gains pickups. The held-out error says the opposite: 5.8 to 6.4 deg overhead
    only, 4.8 to 5.1 deg for the other two.
  - A wrong place told costs every camera set alike (demonstrated places, as trained and told off
    by sigma 2 and 4 cm: overhead only 91, 73, 43 %; wrist only 87, 65, 34 %; both 84, 60, 39 %;
    figure `outputs/two_block/e36_cameras.png`). The paper's overhead-only model lost nothing to
    2 cm (63, 62, 50 %): seeing the block from above does not make up for a wrong place here.
- Two faults of mine on 12 Dec (E36, night to 13 Dec): the scoring queue stood still for nine hours
  behind one hung evaluator (every job has a time limit now), and the text logs of two plain ACT runs
  were overwritten by editing a script that was running (models and curves intact).
- **One model above had been measured from a damaged file (found 12 Dec, E36) and is measured again.**
  `modal volume get` now and then leaves a stretch of zeros in a file it brings here, without an
  error. It did so in the weights of vACT+ seed 1 (T14, fetched 11 Dec 10:52): 47 % of one layer's
  weights in the ViT were zero. With the intact file that run delivers 21 of 49 in the reset area (19
  with the damaged one) and 37 of 98 with two blocks (34), never the wrong block; the tables above
  carry the intact numbers and no conclusion changes. Only E35's run 1 on the arm (6 of 6) still
  stands on the damaged file. The other 31 finished runs on the volume are byte for byte what a second
  download gives.

**Two blocks on the real arm** (E37, 16 and 17 Dec; one white, one orange; the place told is the
detector's). vACT+ (T14 run 1), trained on one white block at a time, went to the block it was told in
12 of 12 trials and never moved the other by more than 1 mm; it put the told block in the bowl in 10 of 12.
The two it lost it closed on 57 and 87 deg off square. Plain ACT (T10 run 3), told nothing: 4 trials on
17 Dec, white in the bowl in 3, both blocks pushed about in 1, orange never delivered. With an orange second block
that is no fair test of its choice: in the sim the colour pulls it to the white one.
In the sim the ResNet-18 with the coordinate, trained on two blocks (T19), goes by the place told and also
turns its jaws to the block (15 deg off square; vACT+ 43). **On the arm (21 Dec) it put the told block in
the bowl in 2 of 12, vACT+ 10 of 12 at the same layouts** (p = 0.003): its jaws came down a median 40 mm
from the block (vACT+ 17), no squarer (31 deg against 24), and twice nearer the other block.

**Why vACT+ closes off square** (E38, offline). Not the picture size: a linear read-out gets the block's turn
from the ViT's 224 x 224 patches to 1.7 deg (ImageNet weights) and 5 deg (vACT+'s), the ResNet-18's to 2. In
the sim vACT+'s jaws do not follow the block (circular correlation 0.12, the ResNet models 0.71). The turn is
still in vACT+'s transformer-encoder tokens at the block (5 deg) and mostly gone from its decoder and its plan
(26, 27 deg); the ResNet models carry it into the plan (3 deg). The ViT's own output has the turn in most of its
tokens; vACT+'s transformer encoder leaves it in the block's own token only, plain ACT's spreads it to every token,
and in both the decoder spreads its attention evenly (61 % on the wrist picture) and does not seek the block. How
to bring it through is Daniel's to choose.

**Next.** The sim side of the paper is done as far as this pipeline has a counterpart. What follows
is the arm, and each step waits for Daniel.

1. The 15 arm trials left of E35, when the block is back on the mat
   (`~/claude-scratch/places_chain_e35b2.sh` on the desktop, ready).
2. The real arm with two blocks: 12 vACT+ and 4 plain ACT trials done (E37). Left of that plan: trials
   12, 13 (vACT+) and 18 to 21 (plain ACT); the orange block has to be put back by hand first.
   ResNet-18 + coordinate (T19): all 12 done (21 Dec), 2 of 12. A fair
   comparison of the choice needs two blocks of one colour, and the runner then has to tell them
   apart by place. What the sim said for it:
   - vACT+ needs no two-block demonstrations to choose, and the real one-block episodes in its
     training set cost it nothing;
   - the place told has to be right to about 1 cm (the detector's part);
     in the sim's overhead picture the detector finds 398 of 400 blocks (200 scenes of two blocks,
     reset area), a median 1.1 mm off, 95 % under 1.8 mm, the worst 8.3 mm;
   - it needs a clear mat, and it does not choose: it returns the white blob nearest the block's
     size. On the bench as it lay on 15 Dec (tools and boards on the mat) it took a white tool
     handle, 92 x 27 mm, and dropped the Duplo, which had run together with a magazine's white
     edge. Which of two blocks is meant has to come from outside it. To watch it step by step, sim
     or real camera: `tools/analysis/bench/coord_view.py`;
   - with both cameras it delivers 44 to 46 % of the blocks: about a fifth of the trials never
     pick the block up, a fifth drop it on the way, an eighth still hold it at the end;
   - which cameras is Daniel's to choose: the overhead camera alone picks up most in the sim, the
     wrist camera alone as much as both. The paper takes the wrist camera alone for the arm,
     because an overhead picture carries over badly from sim to real.
3. Still open from E34 and E35: how the ViT gets the block's turn (it is what vACT+ loses blocks
   to, in every camera set), or the coordinate on the ResNet-18 instead.
4. For Daniel: the paper's "Tier A" (training at two fixed places), the moved bowl, the moved
   overhead camera and a block at a place never trained have no counterpart here as the pipeline
   stands (E36). Only a Tier A counterpart would test my reading of why the instruction, the
   marker and the tolerance to a wrong place come out against the paper here.
5. A new set of test scenes should reject places against the resting arm when it is drawn (all 30
   models are scored on the present set now).
6. Not tried, for Daniel: the two-camera vACT+ with one picture blanked at test time; the marker
   drawn otherwise or on another model; the instruction model told "pick the block" with one
   block.
7. If more is trained on this machine: `bash outputs/two_block/local_train.sh 1 4` per lane and
   `bash outputs/two_block/score_loop.sh <evaluators> <hours>` beside it (E36, 13 Dec 20:35). A
   two-camera ViT run goes at 4.3 to 5.1 steps a second per lane and 8.9 alone, a one-camera ViT
   run at 7.0 to 7.7, a ResNet-18 run at 5 to 7 (the H100: 11 for the ViT). TF32 for matrix
   products (about a third faster; lerobot's own trainer uses it, ours does not) is off: for
   Daniel to decide.

## Hardware and software, as of 3 Dec 2026

- Follower SO-100 (Feetech STS3250, bus IDs 1-6), leader SO-100; both re-zeroed on the v3 jig 24 Nov.
  Follower servo registers (read by the driver at start): P=16 D=32 I=0, acceleration 0, max
  acceleration 254, max torque 1000 (gripper 500), torque limit 400 (ours). Driver caps joints at
  0.5 rad/s (`max_velocity`), `max_lag` 0.2 rad.
- Cameras: overhead RealSense colour 640x480 at 26 Hz (`/overhead_cam/image_raw`, auto white
  balance: it drifted yellow on 3 Dec), wrist camera 640x480 (`/wrist_cam/image_raw`). Overhead
  extrinsics registered 30 Nov; wrist hand-eye calibrated.
- Scene: black table, blue bowl ~18 cm (fixed down since 3 Dec ~14:55, at about (0.26, -0.20)
  base frame), white 2x4 Duplo 64x32x19.2 mm.
- Software: ROS 2 (lyrical) on the Linux desktop (`danb@192.168.1.73`, RTX 3080 Ti), venv
  `~/venvs/so100` (Python 3.14, lerobot 0.4.3 from `~/git/lerobot`, torch 2.15, mujoco 3.17);
  Windows machine (RTX 5090) venv `.venv-train` (Python 3.13, torch 2.7.1 cu128, lerobot 0.4.3,
  PyAV); Modal app `tools/training/modal_train.py`. Repo `github.com/DanielBryars/ros-so100`, commits noted below.

## E1. Sim expert validation (2-3 Dec 2026)

Scripted expert (`so100_expert`) against the MuJoCo backend with the block's true pose as ground
truth. Iterated unattended; the fixes it produced are listed in `expert.md`.

| run | episodes | result | notes |
|---|---|---|---|
| loop, place mode | 6 | 6/6 | after the gripper-interpolation and place fixes |
| `danbhf/so100_sim_expert_v0` (recorded) | 10 | 10/10 | 40 s episodes incl. the look detour; superseded |
| `danbhf/so100_sim_expert_v1` (recorded) | 5 | 5/5 | ~22 s episodes, look before recording, speeds 0.8/0.6 |
| 3 Dec loops after load guard / release step | 8, 3, 4, 3, 3 | all 100 % | yaw 55 and 62 on demand after the release-step fix |
| side-lying block (`block_side:=true`) | 3, 3 | 2/3, 3/3 | one place-mode hook; sim jaws grasp a 32 mm block at table level, the real ones do not |

## E2. Real expert, development runs (3 Dec 2026, 08:00-14:00)

Unrecorded. Block placed by hand, then by the robot (`robot_reset`) from ~12:30.

| time | run | result | what it showed |
|---|---|---|---|
| 08:18 | first two-height look | 1/1 | 12 cm look corrected 28 mm, 6 cm look 22 mm; grasp 0.142 rad |
| 09:20-10:00 | touch tests, 7 poses | - | table at model z 0.000-0.003; chain deflects 1-2 cm per 10 % torque; stick-slip 10-15 mm at descent start; contact = shoulder+elbow load pushing against gravity, elbow share the discriminator |
| 10:30-11:40 | cycles with reset | 2/3, 1/2, 0/3 | serial drop-out mid-move (move now verified); white balance drift (S bound 95); block left on its side by a put-down |
| 12:30 | loop10 | 10/10 + 9/9 resets | bowl crept 10 cm over the run (then fixed down) |
| 13:00-14:00 | fallen-block runs | 0/5 | side-lying block: yaw 90° off from the overhead, and jaws close under a 32 mm block |

Tally of all 95 real development episodes with an outcome: 78 succeeded (82 %); about 10 of the
17 failures were side-lying blocks before the 17 mm grasp-height fix, the rest closed on air with
a 2-4 cm estimate error.

## E3. Real expert datasets (3 Dec 2026, 15:00-17:00)

All recorded with `~/claude-scratch/real_collect.sh <repo> <N>` on the desktop: recorder
(`tools/record.sh real "Pick up the Duplo block and place it in the bowl" <repo> -p keys:=false`)
plus `tools/expert.sh real -p record:=true -p robot_reset:=true -p variation:=0.5 -p
bowl_floor_z:=0.02`. Episodes are home -> grasp -> carry -> drop into the bowl -> home; the wrist
looks and the reset happen outside the recording. `episode_scenes.json` holds the block's base-frame
position per episode (the vACT+ coordinate). 30 fps, two cameras 640x480, state/action radians.

| dataset | episodes recorded / attempted | frames | per episode | commit | notes |
|---|---|---|---|---|---|
| `danbhf/so100_real_expert_v0` | 10 / 10 | 9080 | 27-33 s, ~30 dropped, 100-200 late frames | 8c13c2b era | bowl fixed down during the run |
| `danbhf/so100_real_expert_v1` | 19 / 20 | 16931 | " | " | 10 in-bowl reset grasps closed on air before a retry got the block |
| `danbhf/so100_real_expert_v2` | 19 / 20 | 17278 | " | " | one false verify (block on the bowl's highlight) |
| `danbhf/so100_real_expert_v3` | 14 / 20 | 12924 | " | " | reset released from 26 mm, block fell on its side, 5 side-lying grasps failed |

Total 62 episodes, 56213 frames. Dropped frames come from the overhead camera's 26 Hz against the
recorder's 30 Hz clock; late frames from the wrist camera's latency. Recording at 25 fps would
remove both; not changed.

## E4. Training runs

Trainer `tools/training/train_act.py`: vanilla ACT (ResNet-18 backbone, chunk 100, n_action_steps
100), AdamW lr 1e-5, weight decay 1e-4, cosine to 1e-7, grad clip 10, batch 8, seed 0, LeRobot
mean/std normalisation in the policy processors, cameras overhead + wrist, state 6-D radians.

| run | data | steps | machine | time | best loss | checkpoint | check |
|---|---|---|---|---|---|---|---|
| T1 smoke | `_v0` (10 eps) | 20k | 3080 Ti, 6.7 it/s | 50 min | 0.0625 | `outputs/train/so100_real_expert_v0_20261203_151105/final` (desktop) | 0.20 rad on a home frame; dry run on live cameras sensible |
| T2 | `_v0`+`_v1`+`_v2`+`_v3` (62 eps), MultiLeRobotDataset, stats aggregated | 80k | 3080 Ti, 6.8 it/s | 3.3 h | 0.0284 | `outputs/train/so100_real_expert_v0_plus3_20261203_171318/final` (desktop) | 0.02-0.07 rad on recorded frames; dry run sensible |
| throughput | `_v0` | 300 | 5090 (Windows, PyAV), 4-12 workers | - | - | `outputs/train/local5090_smoke*` | 10-11 it/s, decode-bound |
| throughput | `_v0` | 300 | Modal A10G, 4 workers | - | - | volume `so100-train:/outputs/modal_smoke` | 5.2 it/s; download path verified |

LeRobot's `aggregate_datasets` produced a merged set whose video files did not match its metadata
(frame index beyond the file), so multi-dataset training uses `MultiLeRobotDataset` instead and the
merged copy was deleted.

## E5. First closed-loop run of a learned policy on the real arm (3 Dec 2026, ~21:00)

Policy node `so100_lerobot/policy_node.py` (`tools/policy.sh real <ckpt>`): checkpoint T2, 30 Hz,
whole-chunk execution (n_action_steps 100), ramp-in 30 ticks, per-tick step limit 0.05 rad,
`max_steps` 1200 (40 s), driver cap 0.5 rad/s and torque limit 400 underneath. Block upright at
(0.266, 0.065) yaw 14°, bowl at (0.263, -0.199), arm at home. Scored by the overhead detector
before and after (block gone from the table, block blob inside the bowl).

**Result: success, first attempt.** Reach by tick 180, gripper closed on the block (0.142 rad,
the same reading the expert gets) by tick 270, carry to the bowl by tick 540, release, home by
tick 810, then it held home for the remaining 13 s. After: no block on the table, a 1910 px block
blob in the bowl (overhead detector), confirmed by eye on the saved frame. Inference 1 ms per tick
from the chunk queue. Logs: `~/claude-scratch/policy_live1.log`, frames `policy_before.png`,
`policy_after1.png` on the desktop. Commit d5c2801 for the node, checkpoint T2.

## E6. Scored evaluation of T2, first batch (3 Dec 2026, 21:20)

`tools/policy_eval.sh <T2> 5` (expert reset -> policy 40 s -> overhead score). Output
`~/claude-scratch/policy_eval_T2_a` on the desktop (CSV, before/after frames, logs).

| trial | block before (x, y, yaw) | result |
|---|---|---|
| 1 | (0.307, 0.074, 54°) | success |
| 2 | (0.291, 0.003, 81°) | success |
| 3 | (0.284, 0.121, -30°) | success |
| 4 | reset failed, block stayed in the bowl | invalid |
| 5 | reset failed, block stayed in the bowl | invalid |

**3 of 3 valid trials.** Trials 4 and 5 were first logged as successes by the scorer because the
block was already in the bowl; the scorer now requires a block on the table before the trial and a
gain of at least 300 px in the bowl's block blob (the bowl's own highlight reads ~1300 px). The
in-bowl reset grasp failed twice in five at this bowl position (0.263, -0.200); see the next entry.

## E7. Faster arm (3 Dec 2026, from 22:30)

Change: follower driver `max_velocity` 0.5 -> 1.5 rad/s (launch arg; `max_lag` 0.2 and torque
limit 400 unchanged), expert real `speed` 0.4 -> 1.0 and `carry_speed` 0.4 -> 0.8 rad/s, in-bowl
pick with the gripper straight down (`bowl_pick_pitch_deg` 0). Daniel also screwed the arm's base
down at about 22:45 (it had been shifting under load; the overhead registration of 30 Nov was
made with the base where it then stood, so a small offset is possible from here on). Protocol:
two touch tests at the new cap, then three episodes with robot resets, timed. Results below.

### E7 incident: a leftover simulator skewed the real arm (4 Dec 2026, 05:48-06:05)

`~/claude-scratch/sim_expert.sh` reused and deliberately left its simulator running between runs.
The sim publishes `/overhead_cam/camera_info` and `/wrist_cam/camera_info` (same names as the real
cameras) with idealised intrinsics (centre 320, 240, no distortion), and the expert took K and D
from those topics, overwriting them with whichever message came last. During run `fast2` the wrist
look "corrected" the in-bowl block by 28 mm on every attempt, the corrected straight-down hover was
3 mm out of reach, and the reset retried every 20 s for 14 minutes until Daniel asked what was
going on. Results of `fast2` are discarded. Unknown whether earlier real runs overlapped a running
sim; the policy evaluation (E5, E6) does not use camera_info (the policy reads images only).

Fixes (commits on 4 Dec): the real expert takes intrinsics from the calibration files
(`use_camera_info` default false; values identical to the real camera_info); a second, disagreeing
camera_info publisher is logged as an error and ignored; the real expert refuses to start while
`/sim/*` topics or the `so100_sim` node are on the graph (tested: it refuses); every sim script
stops its simulator on exit (`trap stop_all EXIT`); `~/claude-scratch/stop_sim.sh` and
`stop_eval.sh` stop everything by the right process names. Reset: straight-down pick falls back to
the normal pitch when out of reach, and robot resets stop after three failures in a row.

### E7 results (4 Dec 2026, 06:20, correct intrinsics, base screwed down)

Driver cap 1.5 rad/s, expert speed 1.0 / carry 0.8, `~/claude-scratch/real_timed.sh fast3 4`:

| episode | block (x, y, yaw) | result | hover to verified drop |
|---|---|---|---|
| 0 | (0.256, 0.118, 0°) | success | 13.8 s |
| 1 | (0.299, 0.038, -60°) | success | 13.0 s |
| 2 | (0.268, 0.094, 86°) | success | 13.5 s |
| 3 | (0.212, 0.139, 27°) | success | 14.1 s |

4/4 episodes, 4/4 robot resets on the first grasp (one fell back to the 10° pitch at the bowl's
far side). Touch tests at the new cap: both fired cleanly, zero free-descent push. For comparison,
recorded episodes at 0.5 rad/s were 27-33 s home to home.

### E7 second step (4 Dec 2026, 06:45): driver cap 2.5 rad/s, expert speed 1.6 / carry 1.2

`~/claude-scratch/speed_step.sh 2.5 1.6` (driver restart, touch tests: both fired cleanly at the
table, largest free-descent push 0.01), then `real_timed.sh fast4 4 -p speed:=1.6 -p carry_speed:=1.2`:

| episode | block (x, y, yaw) | result | hover to verified drop |
|---|---|---|---|
| 0 | (0.244, 0.176, -30°) | success | 10.9 s |
| 1 | (0.204, 0.213, -10°) | success | 11.3 s |
| 2 | (0.248, 0.090, 9°) | success | 11.0 s |
| 3 | (0.279, 0.015, -30°) | success | 10.0 s |

4/4 episodes, 4/4 resets on the first grasp. Going from 1.0 to 1.6 rad/s saved only ~3 s per
episode: the fixed waits now dominate (settle 0.2 s and up to 1 s arrival wait per move, the
4 mm/tick contact descent, gripper close-until-still, holds before closing, the verify image), so
further speed should come from trimming those rather than raising the cap. The driver is left
running at 2.5 rad/s; `dual_arm.launch.py` still defaults to 0.5 and `expert.sh real` to 1.0/0.8.
The trained policy T2 was trained on 0.5 rad/s demonstrations, so it still moves at that pace;
a fast policy needs fast demonstrations.

## E8. Training throughput (4 Dec 2026)

The limit is CPU video decoding in the dataloader, not the GPU (the 5090 idles at ~1 % while
training at 10 it/s). Samples per second, ACT on the 62-episode set:

| machine | batch | workers | it/s | samples/s |
|---|---|---|---|---|
| desktop 3080 Ti | 8 | 4 | 6.8 | 54 |
| Windows 5090 (PyAV) | 8 | 4-12 | 10-11 | ~85 |
| Modal A10G, 8 cores | 8 | 4 | 5.2 | 42 |
| Modal H100, 32 cores (`SO100_MODAL_GPU=H100 SO100_MODAL_CPU=32 SO100_MODAL_MEM=65536`, `--batch-size 64 --workers 30`) | 64 | 30 | 3.2 | 205 |

At 205 samples/s the 640k samples of run T2 take ~52 min instead of 3.3 h. A batch-64 run is not
the same optimisation as batch 8 (fewer, larger steps; learning rate likely needs raising), so the
first such checkpoint must be validated closed loop against T2 before it is trusted.

### E8b. Pre-decoded frames (4 Dec 2026)

`tools/training/frame_cache.py build <repos> --cache <dir>` decodes every frame once into raw uint8
memory-mapped arrays (1.84 MB per frame for the two cameras: 17 GB for `_v0`, ~103 GB for all four
real sets); `train_act.py --frame_cache <dir>` reads them, ships uint8 to the GPU and converts
there. Building `_v0` took 211 s on the Windows machine (43 frames/s, a one-off). On the 5090 with
`_v0`:

| input | batch | amp | it/s | samples/s | GPU |
|---|---|---|---|---|---|
| video (PyAV) | 8 | no | 10-11 | ~85 | ~1 % (decode-bound) |
| frame cache | 8 | no | 13 | 104 | |
| frame cache | 64 | no | 2.3 | 147 | 97 %, 31 GB (GPU-bound) |
| frame cache | 64 | `--amp` (bfloat16) | 3.7 | 237 | |

With the cache the GPU is the limit, so a faster card and mixed precision now pay. First attempt
converted to float in the workers and was slower than video (7 MB per sample between processes).
Neither batch 64 nor `--amp` has been validated closed loop yet.

## E9. Sim expert dataset v2 (4 Dec 2026)

`~/claude-scratch/sim_collect.sh danbhf/so100_sim_expert_v2 50` on the desktop (headless sim,
block_pos_range 0.06, random yaw, expert speeds 0.8/0.6, variation 0.5, place mode, sim reset
service). **50 of 50 episodes recorded, 36142 frames** (~24 s each).

## E10. Fast training path: Modal H100, frame cache, batch 64, mixed precision (4-6 Dec 2026)

Trainer changes first (4 Dec): TensorBoard event files in `<run>/tb`, and a held-out loss (every
10th episode of each dataset kept out of training; 512 held-out frames scored every `--val_freq`
steps in eval mode, latent at the prior mean; reported in the loss's units and in degrees per
joint). See `docs/recording.md`, "Watching a run".

**T3a, local 5090, killed.** `danbhf/so100_sim_expert_v2` from the frame cache (63 GB on F:, built
in 830 s), batch 64, `--amp`, **lr 5e-5**, 15k steps planned, 3.5 it/s (224 samples/s). Stopped at
step 2400 when the machine ran critically low on memory (63 GB RAM, 63 GB memory-mapped cache read
at random by 8 workers; cause not confirmed). No checkpoint. Training loss rose from 0.64 (step
1000) to 0.79 (step 2400); held-out error 22.8 deg at 1000, 18.6 deg at 2000. Curves kept as
`outputs/train/sim_v2_b64_amp_lr5e-5_local_killed` on the Windows machine. Afterwards the cache
reader was changed from a memory map to plain file reads (identical frames, checked).

**T3, Modal H100, completed (6 Dec).** Same data, batch 64, `--amp`, **lr 1e-5**, 15k steps
(960k samples, ~29 epochs of the 32553 training frames; episodes 9, 19, 29, 39, 49 held out).

    SO100_MODAL_GPU=H100 SO100_MODAL_CPU=32 SO100_MODAL_MEM=65536 modal run --detach tools/training/modal_train.py \
      --dataset danbhf/so100_sim_expert_v2 --steps 15000 --batch-size 64 --lr 1e-5 --workers 28 \
      --run sim_v2_b64_amp_T3 --cache --extra "--amp --val_freq 1000"

`--cache` decodes the videos to the container's local disk first: 272 s for 36142 frames. Training
then ran at 6.1-6.4 it/s (**~400 samples/s**, against 205 decode-bound on the same card in E8 and
224 on the 5090), 40 min for the run. A first launch failed in 13 s: the rebuilt image had a
loadable torchcodec, which lerobot prefers and which failed on these videos ("Could not push packet
to decoder: Invalid data"); the image now uninstalls it and decodes with PyAV.

| step | train loss | kl | held-out l1 | held-out error (deg, mean) |
|---|---|---|---|---|
| 1000 | | | 0.186 | 5.63 |
| 5000 | 0.142 | 0.0050 | 0.123 | 3.89 |
| 10000 | 0.096 | 0.0030 | 0.108 | 3.46 |
| 15000 | 0.090 | 0.0030 | 0.104 | 3.31 |

Final per joint (deg): pan 4.8, lift 3.65, elbow 4.22, wrist flex 2.22, roll 2.77, gripper 2.21.
Both curves were still falling slowly at the end and the KL had not collapsed (0.003 against
0.0001 for T2), so this run is less converged than T2 (loss 0.028 after 640k samples at batch 8).
Checkpoint: `outputs/train/sim_v2_b64_amp_T3/final` (Windows and desktop; also on the Modal
volume). It loads on the desktop after `act_io` learned to drop config fields the desktop's
lerobot lacks (`use_peft`, written by the PyPI build on Modal).

**Closed-loop sim evaluation: not yet run.** `tools/policy_eval_sim.py` (home, `/sim/reset`,
policy for 900 ticks, score against `/sim/target_truth`) is written but untested: after the
desktop's reboot on 6 Dec nobody is logged in at its screen, and the sim renders through that
session's display (EGL off-screen rendering does not initialise on this machine).

### E10b. T4: the four real datasets on the fast path (6 Dec 2026)

Same command as T3 with `--dataset` the four `so100_real_expert_v0..v3` sets, `--steps 20000`,
**`--lr 2e-5`**, run `real_v0123_b64_amp_T4` (1.28M samples; episode 9 of each set held out, 3906
frames; 52307 training frames). Decoding to the container's disk took 497 s for 56213 frames,
training 53 min at 6.1-6.3 it/s (~400 samples/s).

| step | train loss | kl | held-out l1 | held-out error (deg, mean) |
|---|---|---|---|---|
| 1000 | | | 0.200 | 5.18 |
| 5000 | 0.080 | 0.0030 | 0.172 | 4.44 |
| 10000 | 0.078 | 0.0043 | 0.155 | 4.02 |
| 15000 | 0.087 | 0.0058 | 0.150 | 3.90 |
| 20000 | 0.091 | 0.0065 | 0.150 | 3.88 |

Final per joint (deg): pan 1.32, lift 4.4, elbow 5.43, wrist flex 2.63, roll 5.6, gripper 3.92.
Two things to note. The training loss stopped falling after ~5000 steps and then **rose** (best
0.0746) while the learning rate decayed, with the KL term rising with it (0.003 to 0.0065); cause
not investigated (mixed precision and the larger batch are the two changes from T2). And the final
training loss, 0.091, is three times T2's 0.028 (batch 8, no amp, lr 1e-5, 640k samples, all
episodes). Held-out error still improved slightly to the end. T2 has no held-out figure to compare.
Checkpoint: `outputs/train/real_v0123_b64_amp_T4/final` (Windows, desktop, Modal volume).

**Real-arm evaluation: not yet run.** After the desktop's reboot the camera devices belong to the
login screen's user (danb is not in the `video` group), so the camera nodes cannot open them until
someone logs in at the desktop.

## E11. Closed-loop checks of T3 (sim) and T4 (real), and a regression of T2 (6 Dec 2026)

Setup after the desktop's reboot: driver restarted at `max_velocity:=2.5`; cameras restarted with
`~/claude-scratch/start_cameras.sh` (the RealSense's by-id name pointed at the depth node after the
reboot, so the colour node, `/dev/video4`, is now picked by USB interface number). The base was
screwed down on 4 Dec, after all four real datasets and E5/E6. Bowl at (0.263, -0.200) by the
overhead detector, as on 3 Dec.

**Real arm, `tools/policy_eval.sh <ckpt> 5` (expert reset, 1200 ticks, overhead scoring).** The
reset found no block in the bowl each time, so the block stayed where the last trial (or Daniel)
left it.

| checkpoint | trials | result | block positions (x, y) |
|---|---|---|---|
| T4 `real_v0123_b64_amp_T4/final` (fast path) | 5 valid | **0 of 5** | (0.15, 0.227) (0.11, 0.182) (0.215, 0.129) (0.19, 0.16) (0.225, 0.166) |
| T2 `so100_real_expert_v0_plus3_20261203_171318/final` (3 of 3 on 3 Dec) | 2 valid, 2 invalid, stopped during the 5th at Daniel's request | **0 of 2** | (0.221, 0.201) (0.194, 0.11) |

Daniel, watching: "even if it picks it up, it doesn't take it to the bowl". In three of T4's
trials and one of T2's the block was gone from the table afterwards but not in the bowl. **T2
failing too means today's failure is not explained by the fast training alone**: something differs
from 3 Dec. Not yet separated: the follower speed cap (2.5 rad/s now; 0.5 when the data was
recorded and when T2 scored), the base having been screwed down, the cameras restarted on a
different device node after a reboot (exposure/white balance), and block positions (3 Dec successes
were at x 0.28-0.31, y 0.00-0.12).

**Sim, T3 `sim_v2_b64_amp_T3/final`, `~/claude-scratch/sim_eval.sh <ckpt> 10`** (real cameras
stopped; `tools/policy_eval_sim.py`: home, `/sim/reset` with block_pos_range 0.06, 900 ticks,
success = block centre inside the bowl walls and z < 0.04 m): **4 of 10**. Two more ended at the
bowl but on its rim or too high (y -0.285/-0.288, z 0.041/0.065), one was carried and left in the
air (z 0.141), three were left on the table (one never touched, which was trial 1; trial 1 of an
earlier 3-trial try, 1 of 3, was untouched too). The scripted expert scored 50 of 50 on this task
when it recorded the data.

### E11b. The speed cap explains T2's regression; T4 still fails (6 Dec 2026, evening)

Driver restarted at `max_velocity:=0.5` (the cap all real data was recorded at), nothing else
changed, same `policy_eval.sh`:

| checkpoint | cap | result | notes |
|---|---|---|---|
| T2 (batch 8, 80k steps) | 2.5 rad/s | 0 of 2 valid | E11 |
| T2 | 0.5 rad/s | **2 of 2 valid** (1 invalid: reset closed on air, block stayed in the bowl) | blocks at (0.185, 0.126, -55 deg), (0.22, 0.138, -34 deg) |
| T4 (Modal, batch 64, amp, 20k steps) | 2.5 rad/s | 0 of 5 | E11 |
| T4 | 0.5 rad/s | **0 of 4 valid** (1 invalid) | blocks at (0.279, 0.137), (0.239, 0.128), (0.188, 0.169), (0.121, 0.201) |

So a policy trained on 0.5 rad/s demonstrations does not survive a 2.5 rad/s driver cap (small
samples: 0/2 against 2/2 here, 3/3 on 3 Dec at 0.5): running faster needs demonstrations recorded
fast. And T4 is worse than T2 under the same conditions. From T4's trial-3 log the gripper reads
-0.153 rad from tick 600 on (shut on nothing; T2 holding a block reads 0.14) and the arm stays
near the block for the remaining 20 s without going to the bowl: it misses the grasp and does not
recover. The block is hidden under the arm in the "after" frame, which is why the table reads
empty. Which of T4's differences from T2 matters (batch 64, mixed precision, lr 2e-5, fewer
gradient steps, 4 episodes held out) is not separated.

## E12. T5: the batch-8 recipe from the frame cache on Modal (6 Dec 2026, night)

Question: does the fast data path alone (pre-decoded frames, H100) reproduce T2? Same recipe as T2
(batch 8, lr 1e-5, 80k steps, no mixed precision) except that episode 9 of each set is held out
(58 of 62 episodes trained on) and frames come from the cache.

    SO100_MODAL_GPU=H100 SO100_MODAL_CPU=32 SO100_MODAL_MEM=65536 modal run --detach tools/training/modal_train.py \
      --dataset <the four so100_real_expert sets> --steps 80000 --batch-size 8 --lr 1e-5 --workers 16 \
      --run real_v0123_b8_T5 --cache --extra "--val_freq 4000"

Decode 546 s, then 16.4-17.9 it/s (~140 samples/s): about 80 min of training against 3.3 h on the
3080 Ti. At batch 8 the H100 runs fewer samples per second than at batch 64 with amp (~400).

| step | train loss | kl | held-out l1 | held-out error (deg, mean) |
|---|---|---|---|---|
| 8000 | 0.157 | 0.0071 | 0.184 | 4.96 |
| 20000 | 0.066 | 0.0011 | 0.158 | 4.16 |
| 40000 | 0.040 | 0.0002 | 0.141 | 3.66 |
| 60000 | 0.031 | 0.0001 | 0.137 | 3.57 |
| 80000 | 0.028 | 0.0001 | 0.138 | 3.59 |

**Training loss reproduces T2** (0.0280 against 0.0284, and the same values at 20k/40k/60k). The
held-out error flattens from ~30k steps at 3.6 deg while the training loss keeps falling, and it is
only a little better than T4's 3.88 deg although T4's training loss was three times higher.
Checkpoint `outputs/train/real_v0123_b8_T5/final` (Windows, desktop, Modal volume).

**Real arm at 0.5 rad/s, `policy_eval.sh`: inconclusive.**

- First 5 trials: **0 of 5**, but all at one spot, (0.121, 0.215) yaw 82 deg, where T4's last trial
  had left the block. That is outside the area the data covers (reset_area x 0.17-0.30,
  y -0.05-0.20), the block never moved, and no other checkpoint was tried there. The scripted
  expert then picked it from that spot at the first attempt.
- After the expert had put the block in the bowl, 6 more trials: trial 1, block at (0.28, -0.01)
  yaw -53 deg, **success**. The next reset closed on air and left the block on the table against
  the bowl's rim, inside the 13 cm zone the block detector ignores around the bowl, so trials 2-6
  were invalid (no block seen anywhere).

So 1 of 1 valid in-area trials: not enough to say T5 matches T2 on the arm.

## E13. Sim scene brought closer to the real bench; sim datasets v3 and v4 (7 Dec 2026)

Why: T3 (sim) and the real policies were trained on different tasks. In `so100_sim_expert_v2` the
block started at y 0.16-0.28 m (real: about 0.0-0.2), the bowl was a white square tray at
(0.217, -0.225) on a pure black floor, and the block was white. Review images of the data:
`outputs/data_review/` on the Windows machine (contact sheets, videos, `coverage.png`,
`sim_vs_real.png`).

Scene changes (`scenes/so100_with_wrist_cam.xml`, commits 09f5c3f and fb664d6):

- Round blue bowl of 20 flat wall segments, floor 84 mm across, rim 160 mm, 50 mm tall (sizes
  estimated from the overhead image, not measured), at (0.263, -0.175): the position at which the
  rendered overhead image matches the real one. The real overhead detector reads (0.263, -0.200)
  for the real bowl.
- Block material cream (still renders near white under the scene's lights); block resets uniformly
  inside the real expert's reset area, x 0.17-0.30, y -0.05-0.20 (`block_area` on the sim node and
  launch file; the old `block_pos_range` applies when it is all zero).
- Floor `mat` (dark grey, matte) as the launch default; a wooden bench edge and grey floor behind
  the arm, looks only.
- Sim expert: bowl from `bowl_xy` (0.263, -0.175), radius 0.08; drops from 0.10 m with the gripper
  vertical (`bowl_pitch_deg:=0`, no `place_z`). Dropping at the real 30 deg pitch left the block on
  the jaw (0 of 5); lowering it into the round bowl wedged it on the sloped wall (3 of 6).
- Friction of the block, its studs and both finger pads 100 -> 2 (torsional 10 -> 0.05, rolling
  0.1 -> 0.001). With 100 the block wedged in the open jaws and rode home.

Transport: since the desktop's reboot on 6 Dec the default Fast DDS transports deliver the sim's
640x480 images at 2-7 Hz with gaps of seconds (the sim loop runs at 88 Hz and publishes every
third frame; `~/claude-scratch/img_rate.py`). `FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA` restores
~29 Hz with no gap over 50 ms; it is now exported by the sim scripts in `~/claude-scratch`.
`SHM` and `UDPv4` alone were as bad as the default. Cause not found. Not checked: what the
recorder and policy node receive from the real cameras.

| dataset | attempts | saved | frames | dropped | note |
|---|---|---|---|---|---|
| first try of `so100_sim_expert_v3` | 4 | (discarded) | | 33-57 % | default transport |
| `danbhf/so100_sim_expert_v3` | 100 | 78 | 41210 | 5.3 % | friction 100: all 22 failures left the block in the gripper (213-220 mm from the bowl at home), mostly at block yaw 0-53 deg. Superseded. |
| `danbhf/so100_sim_expert_v4` | 100 | **100** | 53282 | 5.4 % | friction 2. Episodes ~17.6 s. |

A Modal run on v3 (`sim_v3_b8_T6`) was stopped at step 12500 of 80000 when v3 was superseded.
T6 proper: `sim_v4_b8_T6`, the T5 recipe (batch 8, lr 1e-5, 80k steps, frame cache, every 10th
episode held out) on v4.

Mistake to remember: on the desktop a `git stash` with nothing to stash followed by `git stash
pop` applied an old stash ("pre-pull copies 30 Nov") and left conflict markers in six files,
including both arm calibration JSONs. `git reset --hard HEAD` restored them (the tree had been
clean), the stray untracked `so101_description` directory was removed, the stash was kept. The
driver was not restarted in between.

## E14. T6: ACT on the corrected sim dataset, scored in the sim (7 Dec 2026)

Run `sim_v4_b8_T6` on Modal (H100, frame cache): `danbhf/so100_sim_expert_v4`, 90 episodes
trained, 10 held out, batch 8, lr 1e-5, 80,000 steps, no mixed precision, ~21 it/s.

| step | 4k | 20k | 40k | 56k | 80k |
|---|---|---|---|---|---|
| held-out L1 | 0.1665 | 0.1006 | 0.0885 | 0.0787 | 0.0785 |

Final training loss 0.0376 (KL 0.0001). Held-out error at the end 2.28 deg mean per joint
(pan 1.75, lift 2.84, elbow 3.02, wrist flex 1.64, wrist roll 3.33, gripper 1.07); flat from
about step 56k.

Closed loop in the sim (`~/claude-scratch/sim_eval.sh outputs/train/sim_v4_b8_T6/final 20 T6`,
900 ticks per trial, scored against `/sim/target_truth`, block uniform over the reset area):
**16 of 20**. All four failures are missed grasps that pushed the block 4-8 cm (start positions
(0.231, 0.192), (0.188, 0.181), (0.291, 0.022), (0.267, 0.090)); no trial picked the block up and
then failed to deliver it. Two of the four are at the far-left edge of the area (y > 0.18).
CSV: `~/claude-scratch/sim_eval_T6.csv` on the desktop.

For comparison T3 (sim v2, old scene, batch 64 amp, 15k steps) scored 4 of 10 (E11).

## E15. Hands-free teleoperated recording; real dataset `so100_real_teleop_v0` (8 Dec 2026)

Tooling: `tools/record_auto.sh` (recorder with a 1 s pre-roll + `auto_episode_node`), see
docs/recording.md. Daniel on the real leader, resetting the block by hand, no keyboard: the node
arms when the leader is at rest, the overhead image has been still for 1 s and a block is on the
table; an episode starts when the leader moves and ends 0.7 s after it is back at rest; saved if
the overhead detector finds the block in the bowl. Spoken cues (Piper voice en_GB-alba, rendered
once by `tools/render_cues.py`): "go", "recording", "saved N of M, reset the block", ...

What went wrong on the way (all in the arming logic, all on the real arm only):
- The follower's first twitch changed the overhead image past the stillness threshold before the
  command had left the rest tolerance, so the node disarmed and whole demonstrations went by
  unrecorded. Now: while armed, a move of 15 mrad starts the episode, and only a large image
  change (2 % of pixels) with the leader still unmoved 1 s later disarms.
- An episode ended the instant it started because the leader was still inside the rest
  tolerance. Now it must leave rest before it can end.
- The leader settles up to 0.3 rad differently between rests: `rest_tol` 0.15 -> 0.45.
- A `/recorder/finish` call left waiting by a previous run of the script closed the next recorder.

Transport, real cameras: with the default Fast DDS transports a subscriber got the two camera
topics at 18-23 Hz with stamp gaps up to 434 ms (cameras publishing at 30 Hz), and the five
shakedown episodes lost 3-14 % of frames with about a third late. With
`FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA` on every node (cameras, drivers, relay, recorder): no gap
over 34 ms, and the run below has 0 dropped and 0 late frames in all 50 episodes. A LARGE_DATA
node does not see default-transport nodes, so everything must be started with it (the scripts in
`~/claude-scratch` now export it). The real expert datasets v0-v3 were recorded before the
6 Dec reboot; whether they have the same fault has not been checked.

| dataset | episodes | frames | note |
|---|---|---|---|
| `danbhf/so100_real_teleop_shakedown` | 5 | 1238 | tooling test, default transport, 7-33 frames dropped per episode. Not for training. |
| `danbhf/so100_real_teleop_v0` | 50 | 13448 | 50 of 50 saved, none discarded, 0 dropped, 0 late. Follower cap 1.5 rad/s. Episodes 7.7-10.4 s. Block spread over the area right of and in front of the arm, varied heading. Start/end pose: the leader's folded rest pose (about [0, -1.6, 1.58, 1.2, 1.6, -0.17]), not the expert's home. |
| `danbhf/so100_real_teleop_v0_clean` | 49 | 12989 | v0 without episode 39 (lerobot `delete_episodes`; videos re-encoded once more). |

Episode 39 of v0 (the 40th): the leader's wrist roll crossed its wrap-around, the command jumped
by 2 pi and the follower's wrist oscillated; 459 frames against ~260 for the others. It would also
have been a held-out episode (every 10th). The wrap itself is not fixed.

T7: `real_teleop_v0_b8_T7` on Modal, the T5/T6 recipe (batch 8, lr 1e-5, 80k steps, frame cache,
every 10th episode held out) on `so100_real_teleop_v0_clean`.

T7 result (8 Dec 2026, H100, ~16 it/s, 85 min): 45 episodes trained (11,905 frames), episodes 9,
19, 29, 39 held out.

| step | 10k | 20k | 40k | 60k | 80k |
|---|---|---|---|---|---|
| train loss | 0.1492 | 0.0858 | 0.0526 | 0.0401 | 0.0370 |
| held-out error (deg, mean) | 11.3 (12k) | 11.3 | 10.9 (44k) | 10.9 | 11.0 |

Held-out per joint at 80k: [7.8, 9.1, 8.9, 9.7, 22.8, 7.5] deg (l1 0.3125). The training loss ends
where T6 did (0.0376) but the held-out error is flat at ~11 deg from the first check at 4k steps
(11.4), against 3.6 deg for T5 (real expert) and 2.3 deg for T6 (sim expert). Not investigated
further than this: the demonstrations differ from each other in a way the scripted expert's do
not. Wrist roll is the clearest case: in 30 of 49 episodes it stays above 1.2 rad, in the rest it
swings down to between 1.1 and -0.2 rad, and two of the four held-out episodes (9, 19) are of the
second kind (minimum -0.12 and 0.01). Open-loop error on four human episodes therefore says little
about whether the policy works; that needs the arm. Not yet run closed loop.

Checkpoint: `outputs/train/real_teleop_v0_b8_T7/final` (Windows and desktop), Hub
`danbhf/so100_act_T7_real_teleop_v0_b8_T7` (private). A real-arm run has to start from the folded
rest pose, with the driver cap at 1.5 rad/s as recorded and `FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA`
exported for the policy node (`tools/policy.sh` does not set it).

**T7 on the real arm (8 Dec 2026): 7 of 8.** `tools/policy_eval_teleop.sh` (new): start from the
leader's rest pose (teleop relay on between trials, off while the policy drives), 450 ticks (15 s),
driver cap 1.5 rad/s, every node on `LARGE_DATA`, overhead scoring as in `policy_eval.sh`.

| reset | trial | block (x, y, yaw deg) | result |
|---|---|---|---|
| by hand (Daniel) | 1 | 0.272, 0.136, 25 | success |
| by hand | 2 | 0.238, 0.185, 22 | success |
| expert | 1 | 0.286, 0.046, -35 | success |
| expert | 2 | 0.318, -0.015, -62 | fail: block left on the table, moved ~7 mm |
| expert | 3 | 0.311, -0.012, -56 (same block, not reset) | success |
| expert | 4 | 0.315, 0.024, 5 (put on the table by hand) | success |
| expert | 5 | 0.205, 0.175, 23 | success |
| expert | 6 | 0.264, 0.148, 59 | success |

The run was set for 10 expert-reset trials and stopped after 6: the expert's reset failed twice
(after trial 3 "block lost during the lift", after trial 6 three grasps closed on air with the block
lying on its side in the bowl) and the second time nobody was at the bench. An earlier first start
is not counted: a bug in the script passed the block coordinates to the policy node, which did not
start. The failed position is inside the demonstrations (block starts in v0_clean, from the first
frames: episodes 19, 26, 23 at (0.289, -0.013), (0.326, -0.007), (0.319, -0.051); whole set
x 0.10-0.37, y -0.16-0.26, script `~/claude-scratch/blockpos.py`), and the retry from the same spot
succeeded. No trial with the block at y < -0.02 (5 demonstrations have y < -0.05). CSVs:
`~/claude-scratch/teleop_eval_T7_20261208_180944`, `teleop_eval_T7auto_*` on the desktop.

So 45 teleoperated episodes with the batch-8 recipe give a policy that works on the real arm at
the recorded speed, with the held-out error at 11 deg (for comparison on expert data, E11/E12: T2
2 of 2 valid and T5 1 of 1 valid in-area at 0.5 rad/s, T4 0 of 4). Eight trials, block always at y > -0.02: not
yet a success rate.

**T7 in the sim: 0 of 10.** `~/claude-scratch/sim_eval_rest.sh` (`sim_eval.sh` with 450 ticks and
`policy_eval_sim.py --home 0,-1.6,1.58,1.2,1.6,-0.17`, new option), real cameras stopped for it.
The policy ran every trial and the arm moved out over the table (e.g. step 300 state
[-0.21, -0.56, 0.23, 1.45, 1.38, -0.17]) but never touched the block (moved 0.000 m in all ten).
Three more trials with overhead frames saved every 1.5 s (0 of 3, `~/claude-scratch/strip_T7`):
the arm unfolds and goes to the block's side of the table, in the first of them to within a few
centimetres of the block, and stays above it with the gripper closed; it never opens the gripper
or goes down. So the reach partly transfers from real images to the sim's rendering and the grasp
does not. CSV
`~/claude-scratch/sim_eval_T7.csv`.

**Why T7 fails in the sim: first evidence (8 Dec 2026).** Policy log, step 1, same rest-pose state:
on the real arm the first predicted action is the rest pose (e.g. [-0.02, -1.70, 1.66, 1.26, 1.56,
-0.17]); in the sim it is a mid-reach pose with the gripper open (e.g. [-0.28, -0.39, 0.28, 1.40,
0.86, 0.63]). At step 300 the sim arm is half unfolded (shoulder lift -0.6 to -1.0, elbow 0.2 to
0.8; a real grasp has lift +0.1 to +0.5, elbow -0.4 to -0.7) with the gripper closed, so the earlier
"stays above the block" is true only in plan view; whether the gripper opened in between was not
logged.

Offline camera swap (`~/claude-scratch/swap.py`, sim frames from `simgrab.sh`): the first action
T7 predicts at the rest pose for 4 real episode starts (33, 25, 46, 26) paired with 4 sim resets,
state fixed to the real one. Mean over the 4 pairs, joints 2, 3, 6 (shoulder lift, elbow, gripper;
rest = -1.6, 1.58, -0.17):

| overhead | wrist | lift | elbow | gripper | max abs(action - state), per pair |
|---|---|---|---|---|---|
| real | real | -1.66 | 1.59 | -0.16 | 0.05-0.07 |
| sim | real | -1.35 | 1.23 | -0.02 | 0.21-0.50 |
| real | sim | -0.76 | 0.63 | 0.28 | 0.67-1.11 |
| sim | sim | -0.44 | 0.27 | 0.47 | 1.15-1.45 |

Using the sim's state instead of the real one changes nothing (same numbers to 0.01). So the state
is not the cause, the wrist image accounts for most of the error and the overhead image for the
rest. At the rest pose the real wrist camera is nearly black (mean RGB 0.03, 0.05, 0.005: the
folded gripper is close to the cloth and shades it) and the sim's is bright (0.18, 0.20, 0.13: flat
lit floor, both jaws clearly visible). Pair saved as `outputs/T7_real_vs_sim_rest_pose.png` on
Windows (not in git). Not tested yet: later phases of the episode, and whether geometry/dynamics
would also fail (replaying a real episode's actions in the sim).

Hub (8 Dec 2026): all eleven datasets above and in E13 (`danbhf/so100_real_expert_v0..v3`,
`so100_real_teleop_v0`, `so100_real_teleop_v0_clean`, `so100_sim_expert_v0..v4`) and the final
checkpoints of T1-T6 (`danbhf/so100_act_T<n>_<run>`, without the optimizer state) are on the
Hugging Face Hub as private repos, pushed by `~/claude-scratch/push_hf.py` on the desktop. Not
pushed: the smoke-test and shakedown datasets.

## E16. Why a policy trained on the real arm fails in the sim (8 Dec 2026, evening)

T7 works on the real arm (7 of 8, E15) and never touches the block in the sim (0 of 13). Daniel:
"if the policy trained on the real works in the real but doesn't work in the sim then we've got some
fundamentals wrong". Everything below runs offline on the Windows machine with MuJoCo 4.1.0 from PyPI
(`uv pip install mujoco scipy` into `.venv-train`), no ROS, on `so100_real_teleop_v0_clean` (49
episodes) and `real_teleop_v0_b8_T7/final`. New tools: `tools/sim_replay.py`, `sim_gap.py`,
`sim_look.py`, `sim_look_fit.py`, `sim_plate.py`, `sim_policy_eval.py`; one-off scripts in
`tools/analysis/`. Nothing in the scene, the sim node or the drivers was changed.

**What the policy was trained on.** `action` is `/follower/joint_command`, the demanded pose (the
leader's joints through the teleop relay, before the driver's speed cap); `observation.state` is
`/follower/joint_states`, the follower's measured joints.

**1. Dynamics and geometry: replaying the real commands in the sim (`sim_replay.py`).** Arm set to the
episode's first measured state, block where the overhead detector sees it in the first frame, the
recorded actions applied at 30 Hz, scored like `policy_eval_sim.py`.

| replay | block in the bowl | lifted above 3 cm | mean abs(sim - real state), deg, 6 joints |
|---|---|---|---|
| scene as it is (commands applied directly) | 26 of 49 | 37 | 1.9, 3.6, 3.2, 1.7, 1.3, 5.1 |
| with the real driver's setpoint limits (`--max-velocity 1.5 --max-lag 0.2`) | 30 of 49 | 37 | 1.5, 2.8, 2.5, 1.7, 1.1, 4.7 |

- The real follower trails the demand by up to 0.37 rad in fast moves (episode 2, shoulder lift,
  frame 60) because the driver moves its setpoint at 1.5 rad/s and keeps it within 0.2 rad of the
  measured joint; the sim's actuators (kp 17.8, no speed limit) follow the demand within a few
  hundredths of a rad. In episode 2 the gripper closes 5-8 frames earlier in the sim than on the bench.
- Gripper height (`tools/analysis/gripper_geometry.py`): with the sim arm at the *measured* real joint
  angles at the frame the real gripper closed on the block, the lowest corner of the sim's jaw pads is
  11.9 mm above the mat on average (sd 4.7), rising with reach: 2.8 mm at 0.10 m, 16.3 mm at 0.35 m
  (linear fit over the 49 grasps, r = 0.59). The block is 19.2 mm tall, so at the far grasps the sim
  jaws would hold only its top few millimetres: the real arm is lower there than the model says, by
  roughly 13 mm over 0.25 m of reach (the expert's `sag_per_m` 0.10 is the same effect). Of the 12
  replays that never lift the block, 8 are at a reach of 0.27 m or more; in those 12 the pad centre
  is 40.6 mm up at the grasp frame, against 30.0 mm in the successes (uncapped replay).
- Gripper opening: the real gripper reads 0.135 rad (sd 0.007) while holding the 32 mm block; the
  sim's pad faces are 21.8 mm apart at that angle and the sim holds the block at about 0.31 rad. The
  sim jaws are rigid; the real ones (and the servo, at torque limit 400) give.

So replaying the operator's exact commands succeeds in about 60 % of the episodes: the sim's physics
and geometry are roughly right but not good enough to be sure a correct policy would succeed.

**2. Vision: the larger problem (`sim_gap.py`).** For 351 frames of 8 episodes (9, 19, 29, 39, 0, 5,
14, 26; every 6th frame) the sim arm is set to the recorded state and both cameras are rendered (the
block rides with the gripper between the real grasp and release); T7's first predicted action from sim
images is compared with its prediction from the real images, real state in both. Mean absolute
difference over the 6 joints; for scale, T7's prediction from real images is 3.55 deg from the recorded
action.

| sim rendering ("look", `sim_look.py`) | both cameras sim | overhead only | wrist only |
|---|---|---|---|
| scene as so100_sim renders it | 23.7 | 18.2 | 13.9 |
| headlight diffuse off (`headlight=0.15,0.0`) | 27.7 | 23.0 | 5.9 |
| + wrist tone fitted to the real frames (`sim_look_fit.py`) | 31.6 | 23.0 | 4.9 |
| + overhead tone fitted (gain, tint, gamma, vignette, lift) | 22.0 | 17.9 | 4.9 |
| + real photo of the empty bench as the overhead background (`sim_plate.py`), arm tone | 18.1 | 11.0 | 4.9 |
| same, arm material colour 0.60, 0.80, 0.38, no cast shadows, headlight ambient 0.3 | 17.4 | 11.5 | 4.7 |

- Wrist camera: the real one runs at fixed exposure 100, gain 2 (`cameras.launch.py`, locked on
  18 Nov) and its image is nearly black apart from the block (mean RGB 15, 23, 7); MuJoCo's headlight
  sits on whichever camera is rendering and lights the mat and jaws in front of it (mean 58, 63, 48).
  Switching the headlight's diffuse part off removes most of the wrist gap.
- Overhead camera: tone alone does nothing (17.9 against 18.2). Compositing real and sim pixels by
  region (`tools/analysis/overhead_region_ablation.py`, 266 frames): real image with the sim's bowl
  1.9, with the sim's block 2.8, with the sim's arm 6.3, with the sim's background 8.8; sim image with
  the real background 7.2, with the real arm 9.4. The bowl and block renders are fine; the plain mat
  (no cloth, cables, bench clutter or lamp fall-off) and the arm's appearance are what move the policy.

**3. Closed loop (`sim_policy_eval.py`, offline; mirrors `policy_node.py`; driver limits 1.5 rad/s and
0.2 rad; rest-pose start, 450 ticks; 20 random block poses in the expert's reset area, seed 0).**
Check of the tool: T6 `sim_v4_b8_T6` from the expert's home, 900 ticks, no driver limits: 14 of 20
(16 of 20 in the ROS sim, E14).

| look | in the bowl | lifted | touched |
|---|---|---|---|
| scene as it is | 0 of 20 | 0 | 0 |
| headlight diffuse off + wrist tone | 0 of 20 | 1 | 1 |
| + overhead bench photo, arm colour, no shadows | 1 of 20 | 14 | 17 |

Same settings, block at the 49 places where the demonstrations had it (`--starts`, detector on each
episode's first frame):

| look | in the bowl | lifted | touched |
|---|---|---|---|
| overhead bench photo, arm colour, no shadows, headlight 0.3/0, wrist tone fitted | 12 of 49 | 42 | 45 |
| same without the wrist tone (wrist image as rendered, headlight diffuse off) | 20 of 49 | 27 | 35 |

The fitted wrist tone (gain 1.08, vignette 0.95, lift -0.09: very dark towards the edges) helps the
grasp (42 lifted against 27) and hurts what follows (12 in the bowl against 20); not looked into
further, one guess is that it hides the bowl from the wrist camera during the carry. From
demonstrated block positions the policy does much better than from random ones in the expert's reset
area (1 of 20 above, same look as the first row).

With the images closer to the bench the policy finds, grasps and lifts the block in 14 of 20 trials;
it then loses it or does not let go (trial 1: block knocked onto its side and left on the mat, arm
goes to the bowl without it; trial 2: block held crooked over the bowl, gripper never opens). Those
are the gripper-height and gripper-opening differences of section 1, plus the look that is left.

**Not done:** no change to the scene or sim node (to be decided with Daniel); the droop and the
gripper give are inferred from the recorded data, not measured on the arm; the offline tools are not
wired into the ROS sim. Outputs (ignored by git): `outputs/replay/`, `outputs/gap/` on Windows,
including the bench photo `outputs/gap/plate_overhead.png`.

## E17. Sim brought to the bench: rendering, driver limits; droop and jaws measured (8 Dec 2026, night)

Daniel's decisions on E16: change the sim's rendering and add the driver's limits now; measure the arm's
droop and the gripper's give, automatically if possible. T7 = `real_teleop_v0_b8_T7/final` throughout.

**Sim node (`so100_sim`), new defaults.** `sim.launch.py look:=bench max_velocity:=1.5 max_lag:=0.2`.

- `max_velocity`, `max_lag`: `/joint_command` now reaches the actuators through the real driver's
  setpoint limits (`joint_state_publisher.drive`): every 17 physics steps (34 ms) the setpoint moves
  towards the command by at most 1.5 rad/s and is kept within 0.2 rad of the measured joint.
  `max_velocity:=0 max_lag:=0` sends the command straight through, as before.
- `look`: `so100_sim/look.py` (the class the offline tools already used, moved into the package;
  `tools/sim_look.py` imports it). `look:=scene` is the scene file as before. `look:=bench` is
  the scene with MuJoCo's headlight reduced to its ambient part (0.3, no diffuse: the real cameras
  carry no lamp), no cast shadows, and the printed parts in the colour the overhead camera sees them
  (0.60, 0.80, 0.38); `look:=bench_dark` also darkens the wrist camera (below). The overhead camera shows the photo of the empty bench `scenes/looks/bench_overhead.png`
  (`tools/sim_plate.py`, median of `so100_real_teleop_v0_clean` frames with arm and block masked out),
  with the sim's arm and block drawn over it from a segmentation render. The photo holds the bowl where
  it stood, so the sim's bowl must stay at (0.263, -0.175). Cost: 20 ms per frame pair offline; the
  node keeps 89 loops/s and 29.9 Hz images on the desktop.
- Sim datasets `so100_sim_expert_v2`-`v4` and policies T1-T6 are from `look:=scene` without limits.

Checks in the ROS sim on the desktop (`~/claude-scratch/sim_eval*.sh`, `sim_expert.sh`):

| what | settings | result |
|---|---|---|
| scripted expert, 10 episodes | new defaults | 10 of 10 |
| scripted expert, 10 episodes | `look:=bench_dark` | 10 of 10 |
| T7, 20 trials, rest-pose start, 450 ticks, block anywhere in the expert's reset area | new defaults | 4 of 20 in the bowl, one more held over the bowl and not let go; block moved in 11 (old sim, E15: 0 of 13, never touched) |
| T7, 20 trials, the same | `look:=bench_dark` | 1 of 20; block moved in 15, carried more than 10 cm in 10 |
| T6 (sim-trained, E14), 10 trials | `look:=scene max_velocity:=0 max_lag:=0` | 10 of 10 (E14: 16 of 20) |
| T6, 10 trials | `look:=scene`, limits on | 6 of 10 |

The `bench_dark` row agrees with the offline evaluator's 1 of 20, 14 lifted, 17 touched for the same
kind of start and a darkened wrist camera (E16). The limits alone cost the sim-trained T6 four trials
in ten (it was trained on commands that the actuators followed at once).

**Droop: table-touch tests on the real arm** (`tools/expert.sh real -p "touch_test:=[x, y]" -p
descent_step:=0.002`, 12 points, x 0.18-0.34, y 0, 0.12, 0.20, two repeated; block first put in the
bowl by one scripted pick; logs in `outputs/touch_20261208/` on Windows; `tools/analysis/touch_droop.py`).
The jaw tip is lowered in 2 mm steps until the load guard stops it. The touch is taken as the sample at
which the elbow load starts to fall (it is level in free descent; the shoulder load is not: it falls
steadily as the arm reaches down, and the first two estimators tried, a break in measured against
commanded height and a fall in the summed load, put several of the touches 15-45 mm too high). At that
sample forward kinematics on the measured joints puts the tip above the table by:

| reach (m) | 0.18 | 0.22 | 0.22 | 0.22 | 0.25 | 0.26 | 0.27 | 0.29 | 0.30 | 0.30 | 0.32 | 0.33 | 0.34 | 0.36 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model tip height at the real touch (mm) | 1 | 9 | 5 | 6 | 10 | 10 | 15 | 16 | 12 | 14 | 21 | 19 | 25 | 20 |

Straight line: -19.5 mm + 11.8 mm per 0.1 m of reach, zero at 0.165 m, 1.8 mm at 0.18 m, 20.7 mm at
0.34 m, residual sd 2.3 mm. The real arm stands lower than its joint readings say, by about 2 cm at
full reach (the expert's `sag_per_m` 0.10 from 0.19 m, set by hand on 3 Dec, is 15 mm there). Not
separated: how much is play and flex in the chain and how much a height error of the base or mat (the
line crossing zero at 0.165 m rather than at 0 fits a few millimetres of that). Also seen: in free
descent beyond 0.27 m the measured tip runs 7-9.5 mm below the commanded one (the servos' position
error under gravity, which the encoders do see). Hover pose at x 0.14 is unreachable (2 tries).

*Shape and direction (9 Dec, same 14 touches; `tools/analysis/touch_droop_fit.py`, figure
`outputs/touch_20261208/droop_3d.png`).* The pose at each touch is rebuilt by the expert's IK and MuJoCo
gives the gravity torque on each joint and the tip's movement per radian of it (Jz).

| fitted to the 14 height differences | parameters | residual sd (mm) | leave-one-out rms (mm) |
|---|---|---|---|
| straight line in reach | 2 | 2.3 | 2.8 |
| curve through zero, 172 mm x reach^2 | 1 | 2.7 | 3.0 |
| fixed tilt about the base axis (line through zero) | 1 | 4.2 | 4.6 |
| forward distance x only | 2 | 4.4 | 5.2 |
| reach plus a sideways term (+1.2 mm per 0.1 m of y) | 3 | 2.2 | 3.0 |
| compliance at shoulder lift, 0.103 rad per N m of gravity torque | 1 | 2.2 | 2.5 |
| compliance at shoulder lift and elbow (0.099, 0.013 rad per N m) | 2 | 2.2 | 2.6 |
| compliance as a base tilt proportional to the arm's moment | 1 | 2.5 | 2.8 |
| fixed angle errors, shoulder lift -8.0 deg and elbow +6.1 deg | 2 | 2.0 | 2.4 |
| fixed height error -11.8 mm and shoulder lift -6.8 deg | 2 | 2.2 | 2.5 |

- The 14 points do not separate a straight line from a curve, nor compliance from a fixed error: every
  shape except the line through zero and x alone fits within the 2.3 mm scatter. A fixed error would have
  to be 7-8 deg at the shoulder lift on an arm zeroed in the jig; compliance needs 0.10 rad per N m there
  (4.5 deg unseen by the encoder at 0.34 m, where the model's gravity torque on that joint is 0.76 N m).
- Direction: the touches cover y = 0, +0.12, +0.20 only (0 to 48 deg to the side away from the bowl). At
  the same reach the mean residuals are -0.8, +0.7, +1.2 mm: no difference outside the scatter. The 49
  teleop grasps (model jaw height at the frame the real gripper closed, a noisier quantity; 7 of 49 at
  y < 0) do show a sideways term: +3.1 mm per 0.1 m of y (se 0.4) at the same reach, the model jaw
  standing lower on the bowl side. Not measured by touch on the bowl side.
- After the touch, before the load guard stops the descent, the joint readings carry the model tip down
  by a further 4-9 mm in 11 of the 14 touches (1, 2 and 17 in the others) while the real tip rests on the
  mat: the chain between the encoders and the tip does give by millimetres under a light push. The force
  is not known, so this does not say how much of the 2 cm it accounts for.
- Not done: any test that changes the load without changing the geometry (added weight, pressing on a
  scale), touches on the bowl side, touches at a second gripper pitch.
- E18 (9 Dec) repeats the touches with a cleaner protocol on both sides and at four pitches. The heights
  in the table above stand to within 3-5 mm (E18: 3 mm at 0.18 m, 17 at 0.30, 20 at 0.34); the teleop
  grasps' sideways term does not (E18: 0.6 mm per 0.1 m of y); and E18 does separate a load-dependent
  part from a fixed one, which these 14 points could not.

**Jaws.**
- Grasp reading: the scripted pick reads 0.132 rad on the block (teleoperation: 0.135, E16).
- Closed on nothing: the driver stops the gripper at -0.153 rad, its lower limit, with no load: the
  jaws are not pressed together there (`tools/analysis/bench/grip_closed.py`).
- Unloaded opening (`bench/jaw_view.py`, `tools/analysis/jaw_opening.py`): gripper held flat under
  the overhead camera at [0, -0.2, 1.2, -1.0, -1.6, g], six gripper angles, nothing between the jaws.
  The sim silhouette that best matches the photo's green pixels (IoU 0.81, the same 7 px image shift
  for all six) has the gripper further open than the reading by 0.07, 0.06, 0.06, 0.05, 0.04 rad at
  readings 0.0, 0.13, 0.30, 0.50, 0.70 (0.11 at -0.15, where the jaws nearly touch and the outline says
  little): the real jaws stand about 0.06 rad, 3 mm at the pads, wider than the model's.
- Give: at the reading 0.134 the model's pads are 21.7 mm apart, 24.9 mm with the 0.06 rad; the block
  is 31.8 mm, so the real jaws and their mounting give about 7 mm under the grasp. The model's are rigid:
  it holds the block at 0.31 rad.

**Do these explain the replay failures?** `tools/sim_replay.py` with `--max-velocity 1.5 --max-lag 0.2`,
the 49 recorded command sequences, and the measurements emulated in the tool only (`--droop slope,from`:
the model's shoulder lift is offset so that the tip is lower by slope x (reach - from), joint readings
reported without the offset; `--jaw-offset`: the model's gripper is that much further open than the
reading). Nothing in the scene file was changed.

| emulation | block in the bowl | lifted above 3 cm |
|---|---|---|
| none (E16) | 30 of 49 | 37 |
| jaw offset 0.06 | 29 | 36 |
| droop 0.118 from 0.165 (the touch tests) | 39 | 46 |
| droop 0.118 from 0.165, jaw offset 0.06 | 42 | 47 |
| the same with droop 0.06 / 0.09 / 0.15 / 0.18 | 35 / 38 / 43 / 44 | 39 / 41 / 47 / 48 |
| droop 0.10 from 0.19 (the expert's), jaw offset 0.06 | 35 | 43 |

The droop is most of the physical difference: with it the sim carries out the operator's own commands
in 42 of 49 episodes. The replay does not fix the value (more droop keeps helping up to 0.18).

**T7 closed loop and the wrist camera (`tools/sim_policy_eval.py`, offline, block at the 49
demonstrated places, rest-pose start, 450 ticks, driver limits on, bench photo behind the overhead
camera in every row).** "Lifted": the block was above 3 cm at some moment.

| lighting; wrist camera | in the bowl | lifted | touched | wrist-only gap (deg, E16 measure) |
|---|---|---|---|---|
| headlight 0.3/0, no cast shadows; wrist as rendered (`look:=bench`; the same in E16) | 20 of 49 | 27 | 35 | 9.1 |
| + wrist tone of E16 (gain 1.08, gamma 0.71, vignette 0.95, lift -0.09) | 12 | 42 | 45 | 4.7 |
| + wrist gain 0.837, tint 0.708/1/0.591, gamma 1.697 (`look:=bench_dark`) | 2 | 43 | 45 | 4.7 |
| + wrist gain 0.51, gamma 0.64, vignette 0.5, lift -0.10 | 3 | 43 | 46 | 4.6 |
| `bench_dark`, droop 0.118 from 0.165 and jaw offset 0.06 emulated | 1 | 43 | 46 | |
| `bench_dark`, jaw offset 0.06 and 0.115 rad of give while holding (gripper reads 0.135 on the block) | 0 | 42 | 46 | |
| `bench_dark`, all three | 0 | 43 | 46 | |
| headlight 0.2/0, cast shadows on; wrist as rendered | 2 | 28 | 33 | |
| headlight 0.2/0, cast shadows on; wrist gain 1.17, tint 0.83/1/0.69, lift -0.075 | 2 | 36 | 44 | |

- The three fitted wrist responses come from `tools/sim_look_fit.py` (whole-image tone; now a global
  search on 80x60 copies with the vignette held to 0.5 or less, after the first optimiser ran to a black
  image again). All bring the wrist-only gap to 4.6-4.7 deg (real-image reference 3.55) and all make T7
  grasp more often (42-43 lifted against 27) and deliver far less often (0-12 against 20). The gap
  measure, one predicted action at pose-matched frames, does not see whatever decides the carry.
- Not the gripper reading and not the droop: emulating both leaves the deliveries at 0-1.
- Colours of known things in the wrist frames (`tools/sim_look_materials.py`: sim segmentation at
  pose-matched frames, regions eroded 15 px, median colour in the sim render and in the real frame).
  Real block: 27, 38, 1 before the grasp, 81, 96, 42 in the jaws; the sim's as rendered: 189, 186, 145
  and 168, 166, 128. The real block is dim under the descending gripper and 2.5 times brighter once
  lifted. Cast shadows give the sim the same step (headlight 0.2: 37, 36, 28 and 100, 98, 76), but
  T7 then delivers 2 of 49. Real printed parts are near black (0, 6, 0; sim 74, 98, 47), the mat too
  (1, 3, 0; sim 28, 24, 23).
- With `look:=bench` the 20 deliveries are spread over the table (10 of the 21 starts at x 0.26 or
  more, 2 of the 10 at y below 0.02); 14 blocks were never moved; of the 7 lifted and not delivered,
  6 ended back on the mat and one in the gripper.
- So `look:=bench` leaves the wrist camera as rendered (headlight diffuse off), the variant in which a
  policy trained on the real arm completes the task most often, and `bench_dark` keeps the response
  closest to the real frames' tone. **Open:** what T7 does after the lift in the dark variants (contact
  sheets show it staying over the pick place with the block tumbling) has not been looked at trial by
  trial; the wrist camera's rendering is not settled.

**Not done / open.** Droop and jaw give are measured and emulated in the offline tools only; the scene
file and the sim node do not model them (Daniel to decide how). The real jaw opening comes from
silhouettes at IoU 0.81, the real gripper also appearing some 7 px off and slightly larger than the
sim's in those photos, which was not followed up. The overhead camera's remaining gap (11.5 deg) is
the arm's appearance (E16) and is untouched. New sim data with the new defaults has not been recorded.

## E18. Table touches by single-joint sweeps: how far the model stands from the arm, where, and why (9 Dec 2026)

E17's open questions: is the 2 cm between the joint readings and the real tip compliance or a fixed
error, is it linear in reach, is it the same in every direction. The bowl and the block were taken off
the mat for this (Daniel, 06:00; five reference frames of the bowl's place in
`outputs/touch_20261209/ref/`, `tools/analysis/bench/bowl_place.py` compares a live frame with them to
0.2 px, about 0.2 mm). All data in `outputs/touch_20261209/` on Windows.

**Vertical descents first, and why they were dropped.** The expert's touch test now logs the measured
and commanded joints at every step and presses on to a fixed fall of the summed shoulder-lift and elbow
load (`touch_press`, default 0.12) instead of stopping at the contact guards, which had let some touches
run 25 samples past contact and missed two at 40 deg pitch altogether. Two batches: `b1`, 19 touches with
the bowl in place (old guards); `b2`, 47 touches with the press limit and the bowl gone (the grid below,
one pass). Three estimators of the touch on those logs (`tools/analysis/touch_points.py`), each compared
with the sweep result at the same 43 spots:

| estimator on a vertical descent | against the sweep at the same spot |
|---|---|
| elbow load starts to fall (E17's rule) | -1.7 mm (sd 0.8) at reach under 0.27 m (22 spots); beyond that 6 of 21 false, 21 to 35 mm too high |
| two straight lines fitted to the summed load | +1.8 mm on average, sd 2.9; +10 to +12 mm at (0.18, +/-0.20), +6 to +7 at (0.26, +/-0.12), +5 at 40 deg pitch |
| two straight lines fitted to the model tip height | +1.5 mm on average, sd 2.8; the same spots off by the same amounts |

The cause: in a vertical descent the shoulder lift's commanded velocity changes sign part-way down (at a
commanded tip height of about 60 mm for x 0.18 and 0.26 at y 0, 46 mm at (0.26, 0.12), 38 mm at x 0.30).
Its friction then changes sides: over the next 1.2 to 1.5 deg of travel its position lag swings by about
1.15 deg (+1.6 to +0.45 deg at x 0.26), its load shifts, and the measured tip closes on the commanded one
by about 2.5 mm, which is what a touch looks like. Near the base this is over well before the touch; at
far reach and far to the side it overlaps it.

**Protocol: single-joint sweep (`tools/analysis/bench/sweep_touch.py`, run beside `drive.py` on the
desktop).** IK puts the open gripper (0.7 rad) at 12 mm above the mat in the model at the wanted x, y and
pitch; one joint (shoulder lift, or elbow) is backed off until the tip is 45 mm higher; then only that
joint is driven forward at a constant rate (8 mm/s at the tip, 0.27 mm per 30 Hz sample, 13 to 35 deg of
travel), every other joint held, until the summed lift and elbow load has gone 0.06 past zero (backstops:
a fall of 0.22, the joint 5 deg behind, the model tip 30 mm under the mat; none was needed). The way back
up is recorded too (three times faster). Home between touches. No joint reverses during the sweep, so
before the touch the lag and both loads are level.

Per sweep (`tools/analysis/sweep_points.py`), all heights of the model by forward kinematics on the
measured joints:
- *touch*: where (measured - commanded) tip height leaves its straight line; given for the jaw tip point
  and for the lowest vertex of the gripper's meshes at that orientation (1.0 to 2.4 mm lower; used below).
  The corner is where the line through the 45 samples after meets the line through the 80 before; that
  reads 0.5 to 1 mm high, because the change is fastest at first. Shorter windows locked onto the lift
  joint's stick-slip steps at far reach (up to 2.8 mm at the tip).
- the same instant from the summed load's corner, and the *lift-off* corner on the way up.
- *no load*: while the tip is held, the model tip height is close to a straight line in the swept motor's
  load, on the way down (residual sd 1.2 mm over the 16 mm it spans; it steepens by 2 to 3 mm towards
  the pressed end) and on the way up. At zero load the two lines are 6 to 12 mm apart (mean 8.4): the
  joint's friction, the motor braking on the way down and driving on the way up (free lift-motor load at
  x 0.30: 0.045 down, 0.120 up). The height at zero load is taken on the line midway.
  *Give* = touch - no load: the part of the touch height that goes when the mat takes the load off.

**Data: `s1`, 102 sweeps, 51 spots twice, bowl removed, 06:45-07:24.** Shoulder-lift sweeps at 10 deg
pitch at x 0.18-0.34 by 0.04 and y 0, +/-0.06, +/-0.12 (not (0.34, +0.12)), y +/-0.20 for x 0.18-0.26,
and (0.14, +/-0.14): 32 spots, azimuth to 48 deg both ways. Elbow sweeps at 9 of them. Shoulder-lift
sweeps straight ahead at 0 deg (x 0.30), 25 deg (x 0.18-0.34) and 40 deg (x 0.22-0.34). All 102 stopped
on the load limit. One touch left out (second sweep at (0.34, -0.12): the two corners 7 mm apart).

**Is the touch height sound.**
- Two sweeps at the same spot: sd 0.15 mm (median difference 0.11 mm).
- Load corner against encoder corner: -0.14 mm, sd 0.22, over 101 sweeps.
- Lift-off against touch: median -0.10 mm, half within 0.7 mm (sd 1.4; the retreat is fast).
- Elbow sweep against shoulder-lift sweep aimed at the same point, 9 spots: +0.05 mm, sd 0.53.
- Retreating at the sweep's own speed instead (`slow`, 5 sweeps straight ahead): touch within 0.2 mm and
  no-load height within 0.3 mm of the fast-retreat sweeps: the friction does not depend on that speed.

**Straight ahead, 10 deg pitch (mean of two sweeps; mm).**

| x aimed (m) | 0.18 | 0.22 | 0.26 | 0.30 | 0.34 |
|---|---|---|---|---|---|
| reach at the touch (m) | 0.169 | 0.215 | 0.258 | 0.299 | 0.341 |
| model height at the touch | +1.7 | +5.9 | +10.4 | +15.7 | +18.2 |
| no load, from the way down / up | +0.4 / -5.8 | +3.3 / -4.2 | +6.5 / -1.5 | +9.9 / +1.8 | +9.9 / +1.5 |
| no load, midway | -2.8 | -0.6 | +1.9 | +5.1 | +4.7 |
| give (touch - no load) | 4.5 | 6.6 | 8.6 | 10.6 | 13.5 |
| readings still moving per commanded mm, tip held: first 25 samples / last 40 | 0.48 / 0.62 | 0.46 / 0.67 | 0.42 / 0.68 | 0.36 / 0.66 | 0.38 / 0.65 |
| model gravity torque, lift / elbow (N m) | 0.14 / 0.41 | 0.30 / 0.39 | 0.46 / 0.39 | 0.61 / 0.38 | 0.76 / 0.37 |

**Direction (13 pairs of spots at +y and -y, 10 deg pitch).** Touch height +1.33 mm higher on the +y
side (se 0.21), growing with the distance between the two spots: 5.9 mm per m, a tilt of 0.34 deg about
the forward axis between the arm's frame and the mat. All of it is in the no-load part (+1.36, se 0.19);
the give is the same on both sides (-0.02 mm, se 0.11). At equal reach the touch height is otherwise the
same at every azimuth (figure). The +3.1 mm per 0.1 m of y from the teleop grasps (E17) is not there.

**Pitch (straight ahead; mm).**

| x | touch at 0 / 10 / 25 / 40 deg | no load | give |
|---|---|---|---|
| 0.18 | - / +1.7 / -3.0 / - | - / -2.8 / -5.9 / - | - / 4.5 / 2.9 / - |
| 0.22 | - / +5.9 / +2.3 / -3.0 | - / -0.6 / -3.9 / -7.1 | - / 6.6 / 6.1 / 4.1 |
| 0.26 | - / +10.4 / +7.3 / +3.9 | - / +1.9 / -1.6 / -4.7 | - / 8.6 / 8.9 / 8.6 |
| 0.30 | +16.7 / +15.7 / +12.3 / +8.9 | +5.6 / +5.1 / +0.8 / -2.7 | 11.1 / 10.6 / 11.5 / 11.6 |
| 0.34 | - / +18.2 / +18.8 / +14.7 | - / +4.7 / +3.7 / -0.7 | - / 13.5 / 15.1 / 15.4 |

The touch height falls by 3.5 to 9 mm from 10 to 40 deg at the same place, so it is not a function of
where the tip is (not a height error of the mat or base, not a tilt, not a shoulder-lift angle error
alone: those give the same height at every pitch). The change is in the no-load part (1 to 4 mm lower at
25 deg, 5 to 8 mm lower at 40 deg); the give changes by 2.5 mm or less (3.6 mm or less if the no-load
height is taken from the way down or the way up alone, falling a little with pitch on the one and rising
a little on the other).

**Which model fits (`tools/analysis/sweep_fit.py`; residual sd / leave-one-place-out rms, mm; the noise
is 0.15).** Fixed errors enter as -Jz x angle error or a height; compliance as c x gravity torque x Jz
with c >= 0, Jz and torque from MuJoCo at the measured joints of each touch.

| fitted to | model | coefficients | resid | l-o-o |
|---|---|---|---|---|
| touch, 101 sweeps | line in reach | -16.3 mm + 102.9 mm/m | 2.38 | 2.51 |
| | plane in x, y | | 4.04 | 4.49 |
| | compliance at the lift | 0.100 rad/N m | 1.94 | 2.03 |
| | compliance lift + elbow | 0.095, 0.013 | 1.92 | 2.11 |
| | angle errors lift, elbow | +7.1, -5.1 deg | 1.20 | 1.28 |
| | height + angle errors lift, wrist | -9.4 mm, +6.5, -4.7 deg | 1.07 | 1.17 |
| | the same + side slope | -9.4 mm, 6.0 mm/m, +6.6, -4.7 deg | 0.89 | 1.01 |
| | the same + compliance at the lift | compliance fitted as 0 | 0.89 | 1.01 |
| give, 83 lift sweeps | line in reach | -6.3 mm + 59.1 mm/m | 0.65 | 0.69 |
| | line through zero | | 1.38 | 1.47 |
| | compliance at the lift | 0.078 | 2.24 | 2.57 |
| | compliance lift + elbow | 0.048, 0.073 rad/N m | 0.88 | 0.98 |
| no load, 84 lift sweeps | line in reach | -10.5 mm + 45.4 mm/m | 2.51 | 2.67 |
| | angle errors lift, elbow, wrist | +3.6, -3.6, -2.3 deg | 1.06 | 1.11 |
| | height + angle errors lift, wrist | -7.2 mm, +3.3, -5.1 deg | 0.98 | 1.04 |
| | the same + side slope | -7.3 mm, 6.4 mm/m, +3.3, -5.1 deg | 0.73 | 0.81 |

- From the touch heights alone the fixed-error models fit best and leave nothing for compliance, with
  angle errors of 5 to 7 deg. That fit is not to be believed on its own: the arm demonstrably gives.
- *(Withdrawn, see E19: a known weight on the arm raises the touch height by a quarter to a third of what
  these two compliances predict.)* The give is a straight line in reach, zero at 0.107 m, and is matched
  by compliance at two joints: 0.048 rad/N m at the shoulder lift (0.7 mm of the give at 0.18 m, 9.8 mm
  at 0.34 m) and 0.073 at the elbow (a steady 4 mm). It looks elastic: the height-against-load curves are near-straight on the way down and
  on the way up, with no step where the load changes sign. Slack of a millimetre or two at the tip could
  hide in their curvature.
- The no-load part needs fixed errors of 2 to 5 deg in the joints (or the equivalent in the model's
  geometry) and 0.34 deg of sideways tilt. Which joints is not settled: two different sets fit to 1 mm.
- The split between give and no-load rests on the midway line. Taking the way down or the way up instead
  moves 3 to 6 mm from one part to the other (straight ahead at 10 deg: give 1.4 to 8.2 mm from the way
  down, 7.5 to 16.6 mm from the way up, 0.18 to 0.34 m). Either way the give rises steadily with reach
  and the no-load part carries the change with pitch.

**Is it the base.** `bench/hover_frames.py`: the arm held clear of the mat at x 0.18, 0.22, 0.26, 0.30,
0.34 (lift gravity torque 0.14 to 0.76 N m), overhead frames averaged 8 at a time;
`tools/analysis/frame_shift.py` (correlation search to 0.05 px; it recovers shifts of 0.40, -0.70 and
-1.30, 2.15 px applied to a frame exactly). The outer part of the base's left wing, never covered by the
arm: against the frame at 0.18 m, 0.10 px at 0.22 m and 0.05 px or less at 0.26 to 0.34 m. The structure
behind the lift servo, visible from 0.26 m out: 0.00 px forward, 0.10 px sideways between 0.26 and
0.34 m. A patch of mat and the wooden edge: 0.00. One pixel is about 1.1 mm there. The base and what stands on it do not move; the
give is in the arm beyond them. (A first version of the shift measure, phase correlation on upsampled
crops, returned zero for a frame moved by 0.4 px and was discarded.)

**Figures.** `outputs/touch_20261209/s1/touch_map.png` (touch height over the mat in 3D and against
reach), `touch_parts.png` (touch, give and no-load against reach; give and no-load by pitch);
`tools/analysis/sweep_plot.py`.

**What this says about E17's question.**
- The model stands above the real tip by 2 mm at 0.17 m reach to 16 mm at 0.30 m and 18 to 19 mm at
  0.34 to 0.36 m (10 deg pitch): about 11 mm per 0.1 m of reach up to 0.30 m, flattening beyond.
- *(Withdrawn, see E19: the give is how the arm yields to a force on its tip, not how much it sags
  under its own weight; the sag is 1 to 4 mm.)* It is partly compliance, now seen directly: 4.5 mm at
  0.17 m rising in a straight line to 13.5 mm at 0.34 m is the arm giving under its own weight, at the
  shoulder lift and elbow, the same on both sides and at every pitch. It is not the mounting.
- The rest, -3 to +5 mm at 10 deg pitch, 1 to 4 mm lower at 25 deg and 5 to 8 mm lower at 40 deg, is not
  load: a fixed mismatch between the model and the arm that depends on the pose of the wrist. Its level
  is uncertain by 3 to 6 mm (joint friction); that it rises with reach and falls with pitch is not.
- E17's "0.10 rad per N m at the shoulder lift" was the whole touch height forced onto one joint; the
  give itself is half that there, plus the elbow. *(E19: the measured figure is 0.013, plus 0.019 at the
  elbow.)*

**Not done / open.**
- A known load: a weight strapped at the wrist-flex axis should add 1.5 mm of give at 0.18 m and 4.6 mm at
  0.34 m per 100 g if the two compliances are right, and nothing to the no-load height; a fixed error
  would add nothing at all. *(Done the same day, E19: it adds 0.3 to 1.6 mm per 100 g.)* Pressing the
  tip on a kitchen scale would give the force that the motor loads only stand in for.
- Which fixed errors make up the no-load part (joint zeros against model geometry against the gripper's
  shape): height alone does not separate them.
- The expert's IK seeds the pan with the wrong sign (the solution has pan = -azimuth), so its touch test
  does not converge beyond about 45 deg to the side; the sweeps use `drive.py`'s IK.
- Nothing of this is in the scene file or the sim node (Daniel to decide how, as in E17). The bowl and
  block are still off the mat.

## E19. A known weight on the arm: how much of the touch height is sag (9 Dec 2026)

E18 split the touch height into a part that goes with the load (the "give", 4.5 to 13.5 mm) and a part
that does not, and matched the give with compliance at the shoulder lift (0.048 rad/N m) and the elbow
(0.073). If that is how the arm sags, a known mass on it raises the touch height by a known amount; a
fixed error (joint zero, geometry, mat height) predicts no change. All data in
`outputs/touch_20261209/weight/`.

**Protocol.** Steel pieces of 73 g (Daniel; 3M Dual Lock) on the outer face of the wrist piece, the part
between the wrist-flex pivot and the wrist-roll joint, over its two slots, about 45 mm past the pivot,
stacked outwards: 73, 146 and 292 g. There the mass loads the shoulder lift and the elbow, the wrist-flex
servo a little (0.02 N m per 73 g) and neither the roll nor the jaw servo; in the touch pose it is 13 to
15 cm above the mat. Its place was checked in an overhead frame before every stage (`before_*.png`).
Five stages of ten shoulder-lift sweeps straight ahead at 10 deg pitch (x 0.18 to 0.34, twice each): no
weight, 73 g, 146 g, 292 g, no weight, 08:34 to 10:39, the arm parked with torque off between stages.
`tools/analysis/bench/weight_stage.sh`: E18's `sweep_touch.py` with a 65 mm run-in for x 0.22 to 0.34
(the touch comes earlier with a weight on; 45 mm for x 0.18, where the sweep's own lowest-part check
refuses more) and the load backstop at 0.40 (with a weight on, the normal stop, 0.06 past zero, needs a
fall of up to 0.30 from the free level). All 50 sweeps ended on the normal stop. Analysis:
`tools/analysis/sweep_points.py`, then `tools/analysis/sweep_weight.py` (output in `weight.txt`).

**Is the comparison sound.**
- Two sweeps of the same condition at the same x: 0.09 mm apart in the median, 0.69 at most (25 pairs).
- Closing no-weight stage against the opening one: touch +0.06, +0.25, +0.18, +0.19, -0.12 mm at the
  five x.
- Opening no-weight stage against E18's sweeps at the same spots (07:00, 45 mm run-in): touch within
  0.25 mm, no-load height within 0.25 mm. Nothing drifted in an hour and a half, and the length of the
  run-in does not matter.
- The motors carried the weight: the lift motor's free load on the way down at x 0.34 reads 0.055,
  0.066, 0.076, 0.098 at 0, 73, 146, 292 g, and over all 15 loaded spots rises by 0.055 per N m of
  torque the mass adds there by the model (residual sd 0.001); the elbow's by 0.10 per N m (sd 0.009).

**Result: model height at the touch, lowest gripper vertex, mm (mean of two sweeps; no weight: of four).**

| x aimed (m) | 0.18 | 0.22 | 0.26 | 0.30 | 0.34 |
|---|---|---|---|---|---|
| no weight | 1.98 | 5.92 | 10.30 | 15.94 | 17.90 |
| 73 g | 2.24 | 6.54 | 10.91 | 17.09 | 18.67 |
| 146 g | 2.46 | 7.00 | 12.03 | 17.84 | 19.56 |
| 292 g | 3.29 | 7.93 | 13.54 | 18.87 | 22.44 |
| change with 73 / 146 / 292 g | +0.26 / +0.48 / +1.31 | +0.62 / +1.08 / +2.01 | +0.60 / +1.72 / +3.23 | +1.15 / +1.90 / +2.93 | +0.77 / +1.66 / +4.53 |
| change per kg at 73 / 146 / 292 g | 4 / 3 / 4 | 9 / 7 / 7 | 8 / 12 / 11 | 16 / 13 / 10 | 11 / 11 / 16 |
| E18's compliances predicted for 292 g | +5.7 | +7.5 | +10.0 | +12.9 | +15.9 |
| torque added by 292 g, lift / elbow (N m) | 0.36 / 0.43 | 0.47 / 0.44 | 0.58 / 0.45 | 0.69 / 0.48 | 0.79 / 0.47 |

- The touch height does rise with the load, in proportion to it from 73 to 292 g (the last doubles the
  bare arm's own lift torque at x 0.34), by 3 to 16 mm per kg on the wrist piece.
- That is 0.17 to 0.36 of what E18's compliances predict. Fitted to the 15 changes: 0.013 rad/N m at
  the shoulder lift and 0.019 at the elbow (residual rms 0.30 mm); lift alone 0.022 (0.43); elbow alone
  0.044 (0.52). Taking the mass to sit 15 mm nearer or further along the gripper, or 10 to 20 mm further
  out, moves these to 0.013 and 0.016 to 0.019.
- If that compliance holds all the way down to no load, the bare arm sags under its own weight by 1.2,
  1.6, 2.2, 2.9, 3.7 mm at the five x, of touch heights of 2.0 to 17.9 mm. At 0.18 m that is most of the
  touch height; at 0.34 m, 14 mm of the 18 is not sag in proportion to load.
- What the test cannot show is what happens between no load and the arm's own weight: slack that the
  arm's weight has already taken up adds nothing when more weight goes on. Such slack acts as a fixed
  error for as long as gravity loads the joints the same way round, which it does wherever the arm
  reaches forward.

**What E18's give was.** The height the model moves through between the touch and the lift motor
carrying nothing: the arm yielding to a force on its tip, 1.4 to 2.7 N. That is not the sag under its own
weight, for three reasons. (1) A tip force loads the elbow by its lever arm to the tip, 0.18 to 0.44 N m,
unrelated to the elbow's gravity torque (0.4 N m at every reach), and E18's fit used the gravity torques.
(2) It bends what the weight does not load: wrist, jaw, mat. (3) The midway line adds half the friction
band (about 4 mm). With the compliances measured here a tip force of that size gives 0.6, 1.1, 1.9,
2.9, 3.9 mm at the lift and elbow, against a give of 1.4, 2.7, 3.9, 6.2, 8.0 mm read from the way down
and 4.8 to 13.3 mm midway. E18's split of the touch height into give and no-load part is withdrawn; its
touch heights, their repeatability, the difference between the sides, the change with pitch (in the
touch height itself, 3.5 to 9 mm lower at 40 deg) and the base check stand.

**What is left is a fixed mismatch, not yet identified.** E18's touch heights less the sag above, fitted
with constant errors (101 touches; residual sd): shoulder lift +6.2 deg and elbow -4.9 deg (1.25 mm);
or a height of -8.9 mm, lift +5.7 deg and wrist -4.7 deg (1.13 mm); a straight line in the distance from
the pan axis alone, 2.2 mm. Angles
of 5 to 6 deg are large for joints zeroed in the jig, and two different sets fit equally: a touch gives
height only. Ways to tell them apart, none done: where the tip stands on the mat at the touch, from the
overhead camera (each of these errors moves it horizontally by a different amount); the height of the
shoulder-lift axis above the mat by ruler (117 mm in the model); the arm back in the zeroing jig.

**Side to side, read again (E18's 63 sweeps at 32 spots; `tools/analysis/sweep_side.py`,
`outputs/touch_20261209/s1/touch_side.png`).**
- A +y spot against its mirror image at -y, 13 pairs: +0.48 to +2.74 mm, in proportion to how far apart
  the two are: 5.9 mm per m of y, 0.34 deg about the forward axis, scatter 0.21 mm about that line.
- The arm is in the same pose wherever the distance from the pan axis is the same, and the pan axis
  stands 39 mm in front of the base frame's origin. Both sides together against the straight-ahead
  touch at the same distance from the pan axis (interpolated along y = 0), 12 pairs out to 55 deg of
  pan: -0.03 to +0.86 mm, mean +0.30, no trend with the angle. Taken at the same distance from the
  origin instead, as E18's "reach" was, the sides appear 0.2 to 2.7 mm higher, rising with the angle:
  an artefact. E18's line in reach and its "flattening" are in that variable too; its model fits are
  not (they use the Jacobian and torques of each pose).
- The interpolation limits that to about half a millimetre.

## E20. Side to side on arcs about the pan axis (9 Dec 2026)

E19 read the side-to-side behaviour out of E18's grid by interpolation, good to about half a millimetre.
This is the direct measurement: touches on arcs centred on the pan axis, so that along an arc only the
pan joint differs and every other joint of the arm is in the same pose. Daniel asked for it ("I haven't
seen a side to side scan"). Data in `outputs/touch_20261209/arc/`.

**Protocol.** Three arcs, 0.16, 0.23 and 0.30 m from the pan axis (which stands at x 0.0388 m in the base
frame), thirteen spots on each from 54 deg to one side to 54 deg to the other in steps of 9 deg, the whole
list of 39 twice in shuffled order: 78 shoulder-lift sweeps at 10 deg pitch, 10:49 to 11:21, E18's
`sweep_touch.py` with a 55 mm run-in and the load backstop at 0.40 (`list.txt`). Bowl, block and a loose
cable tie off the mat (`before.png`). All 78 ended on the normal stop, and in all 78 the corner of the
tip height and the corner of the load agree within 3 mm. Analysis: `sweep_points.py`, then
`sweep_side.py --cond arc` (`side.txt`, figure `touch_side_arc.png`).

**Is it sound.**
- Along an arc the elbow and wrist flex at the touch differ by at most 0.003 rad, and the touch's distance
  from the pan axis by 1.4 mm. (The shoulder lift, the swept joint, differs by 0.013 rad: that is the
  result.)
- The two passes over a spot differ by 0.07, 0.08 and 0.20 mm in the median on the three arcs (0.22,
  0.32, 0.68 at most), and by -0.05 to -0.09 mm on average: no drift.
- Straight ahead against the morning's grid (07:00, interpolated to the same distance): 3.74, 11.87,
  18.44 mm here against 3.69, 11.49, 17.82.

**Result: model height at the touch, lowest gripper vertex, mm (mean of the two passes).**

| pan to the side (deg) | -54 | -45 | -36 | -27 | -18 | -9 | 0 | +9 | +18 | +27 | +36 | +45 | +54 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arc 0.16 m | 3.22 | 3.31 | 3.25 | 3.31 | 3.41 | 3.55 | 3.74 | 3.81 | 3.96 | 4.17 | 4.39 | 4.41 | 4.64 |
| arc 0.23 m | 11.07 | 11.01 | 10.90 | 11.35 | 11.30 | 11.59 | 11.87 | 12.00 | 12.17 | 12.27 | 12.78 | 13.00 | 13.29 |
| arc 0.30 m | 17.09 | 17.14 | 17.39 | 17.45 | 17.69 | 17.84 | 18.44 | 18.44 | 18.67 | 18.88 | 19.04 | 19.41 | 19.74 |

(Negative angles are the bowl's side of the mat, -y.)

- One term carries nearly all of it: a slope of 5.60 +/- 0.14 mm per m of y, 0.32 deg about the forward
  axis, the +y side higher (5.7, 6.1 and 5.3 on the three arcs alone; E19 had 5.9 from the grid). With
  the arc's own constant and this slope the 78 touches are fitted to 0.18 mm.
- What is left of the direction: both sides together against straight ahead, 18 pairs, -0.27 to
  +0.31 mm. There is a small trend in it, the sides rising by about 0.3 mm from 9 to 54 deg on every
  arc: as a fore-and-aft slope -2.6 +/- 0.5 mm per m (0.15 deg), or equally well as 0.66 +/- 0.12 mm per
  unit of (1 - cos pan) the same on every arc (residual 0.16 and 0.15 mm). Too small to tell apart, and
  too small to matter.
- **The rise of the touch height with reach is not the base leaning on the mat.** Between the 0.16 and
  0.30 m arcs the touch height rises by 14.4 mm, 97 mm per m. If that were the mat sloping away from the
  pan axis, the 0.30 m arc would stand 12 mm lower at 54 deg than straight ahead; it stands within
  0.3 mm. The rise turns with the pan: it is in the arm beyond the pan joint (joint zeros, link
  geometry, sag) or a constant height, which is what E19's candidate fits assume.

## E21. The overhead camera's registered pose is 17 mm out sideways: a sign error (9 Dec 2026)

Found while testing E19's candidate joint offsets against overhead frames: the model's outline, drawn
through the scene's overhead camera, sits to one side of the real arm at every height, base included.
Lift, elbow and wrist cannot move anything sideways with the pan at zero, so this is the camera, not the
arm. The corrected pose was installed the same day (below).

**The error.** `tools/calibration/register_overhead.py` (30 Nov) renders the model's silhouette with the
camera's real intrinsics and gave MuJoCo the principal point as cx - w/2, cy - h/2. MuJoCo's offset has
the opposite sign: a ball on the optical axis is drawn at column 300, row 220 for `principalpixel="20 20"`
(tested on MuJoCo 3.17 on the desktop, where the solve ran, and 4.1 here). So the solve rendered with
the optical axis at column 311.0 where the RealSense has it at 329.0 (cy is 0.2 px from the centre and
does not matter), and moved the camera sideways to make up for it. Mine, and I missed two warnings: the
twelve touches of the same day put the camera 16 mm from the silhouette result, the cross-check through
the wrist camera 16 mm as well, and I recorded both as agreement.

**Re-solved on the same eight views** (`outputs/reg_20261130/`, copied from the desktop; board plane from
the ChArUco board as before, `--square-mm 28.56 --board-thickness 0.0033`):

| | camera in the base frame (m) | silhouette mismatch |
|---|---|---|
| installed (30 Nov) | 0.2860, -0.0268, 0.7416 | 0.85 px |
| solved here with the sign as it was | 0.2866, -0.0274, 0.7416 | 0.86 px |
| solved here with the sign corrected | 0.2863, -0.0106, 0.7416 | 0.88 px |
| the twelve touches alone (30 Nov, OpenCV only) | 0.283, -0.011, 0.750 | |

The camera stands 16.2 mm further towards +y than installed and is turned by 0.21 deg; x and the
height do not change. Together that moves every reading on the mat by 17 mm (below). The two fits are
equally good, which is why the mismatch never showed it. Candidate file, not installed:
`outputs/reg_20261130/extr_corrected_20261209.yaml` (with the scratch scripts used here: `resolve.py`,
`lateral.py`, `base_shift.py`).

**Checks on data the corrected solve did not see.**
- Today's ten hover frames (E18's `tilt/`, pan at zero), sideways offset of the real arm from the model's
  outline, band by band (scratch `lateral.py`): with the scene's camera as it is, lower arm -9.6 px,
  upper arm -9.5, base -7.0 (about 8 mm towards -y); with the installed pose and the real intrinsics,
  which is what the real expert uses, -18.6, -18.5, -16.0 px (16 to 18 mm); with the corrected pose
  and the real intrinsics, +0.6, -0.1, -1.5 px. Figure: `outputs/touch_20261209/overhead_cam_outline.png`.
- The same offset is in the 30 Nov registration views themselves when drawn through the scene's camera
  (base -6.7 to -7.2 px in four views): nothing moved since; it was never right.
- The twelve touches of 30 Nov at mat level (desktop scratch `touch_px_check.py`): the jaw tip was seen
  16.5 px (sd 5.5; 20 mm) to the -y side of where the installed pose and the real intrinsics put the
  model's tip; with the corrected pose 2.0 px (2.4 mm).
- The two methods work at different depths (silhouettes about 0.54 m from the camera, touches 0.74 m),
  so their agreeing now also bounds an error in the factory principal point at several pixels.

**What it has affected.**
- The real expert. It turns an overhead pixel into a place on the mat with the real intrinsics and the
  installed pose (`perception.py`): every block and bowl position read from above on the real arm has
  been 17.2 to 17.7 mm too far towards -y, the bowl's side (under 1 mm in x). The wrist look hid it: in the
  real runs it moved the overhead estimate by y +28 mm (3 Dec 08:19, one look; the log shows cx 329.0),
  +31 (sd 5, four looks) and +42 (sd 7, four) on 4 Dec, +34 (8 Dec, one), and by x +1 to +6; in the sim,
  where pose and intrinsics are consistent, by +6 mm (sd 2, ten looks). (One real run, 3 Dec 10:28, got
  its intrinsics from a simulator left running, cx 320.0, for which the error is 6 mm: +10.5 mm, two
  looks.) 17 mm of the real figure is this error. The other 5 to 20 mm beyond the sim's 6 is not
  explained and is a question about the wrist camera's chain (hand-eye, the gripper's real attitude),
  to be measured once the overhead is right.
- The scene. Its overhead camera has the installed pose and no principal point (optical axis at the
  image centre, 9 px from the real one). The two errors partly cancel in the picture: things on the mat
  are drawn 5.5 px to the +y side of where the real camera shows them, the arm 7 to 10 px. Every sim
  overhead image so far has that offset against the real ones. E16 found the overhead picture to carry
  most of the gap between sim and real, and the sim's arm to be one of the two regions that move the
  policy, and put that down to the arm's appearance; an arm drawn 7 to 10 px to the side is a second
  candidate for it, not tested.
- E16's offline tools (`sim_gap.py`, `sim_replay.py`, `sim_look_materials.py`, `sim_plate.py`) take the
  block's place from a real frame with the real intrinsics and draw it through the scene's camera. The
  pose error cancels in that; the principal point does not: the sim block stood 9.0 px to the -y side
  of the real block, while the sim arm stood 7 to 10 px to the +y side of the real arm. In those
  pictures gripper and block were 16 to 19 px, about 2 cm, from their real places relative to each
  other. That bears on E16's question (why a policy trained on the real arm fails in the sim); run again
  on the corrected scene below: it changes little.
- The bowl in the scene stands at y -0.175, chosen so that the rendered picture matched the real one; a
  real thing at that pixel is at y -0.168. The detector's reading of the real bowl, (0.263, -0.200),
  becomes (0.262, -0.183).
- Not affected: the touch heights of E16 to E20 (forward kinematics only), the base check and bowl
  placement by image comparison, the wrist camera's hand-eye calibration (OpenCV throughout), and the
  real recordings as data.

**Done.** `register_overhead.py` now gives MuJoCo the negated offset and, before solving, renders a ball
on the optical axis and stops if it is not drawn at (cx, cy) (`check_principal_sign`; 329.05, 240.12 for
329.03, 240.18).

**Installed (9 Dec 2026; Daniel: "Yes please let's do it").**
- `config/overhead_cam_extrinsics.yaml`: translation 0.28626, -0.01061, 0.74162; rotation_xyzw 0.693012,
  0.716332, -0.057808, -0.057118 (the corrected solve above).
- The scene's overhead camera: the same pose, and the factory intrinsics in place of a bare fovy
  (`resolution`, `focalpixel="616.338 616.316"`, `principalpixel="-9.03 -0.18"` in MuJoCo's sign,
  nominal `sensorsize`). MuJoCo 3.17 and 4.1 both draw the optical axis at (329.05, 240.12) for it.
- `so100_expert.perception.scene_camera_matrix()` gives the camera matrix of a scene camera. The sim
  node's `camera_info` and the expert's `camera_model:=scene` use it; both assumed a centred optical
  axis before. The sim's overhead `camera_info` is now the real camera's.
- The scene's bowl: from (0.263, -0.175) to (0.263, -0.1675), where the filled outline of its blue in the
  render overlaps the real bowl's best in three reference frames (0.96, against 0.89 where it stood;
  `outputs/touch_20261209/bowl_fit.py`). The same position in `auto_episode_node.py`, `tools/expert.sh`,
  `policy_eval_sim.py`, `sim_gap.py`, `sim_replay.py`. The real bowl's outline is about 3 % wider than
  the scene's; the scene's size was left alone.
- New check, `tools/calibration/check_scene_camera.py`: scene pose against the extrinsics file, scene
  intrinsics against the calibration, and 27 balls at known points rendered through the scene camera
  against `Camera.project()`. Installed scene: 0.000 mm, 0.0000 deg, intrinsics equal, 0.12 px. The
  scene as it was: 16.2 mm, 0.21 deg, cx 320.0, 5.3 to 10.8 px.

**After the install.**
- Today's hover frames through the scene as it stands: lower arm +0.6 px, upper arm -0.1, base -1.5.
- A block at 40 random places in the reset area, found by the detector in the sim's overhead picture:
  -0.2 mm in x and -1.0 mm in y from where it is (sd 0.2, 0.3), with the scene's intrinsics and with the
  real ones alike. Before, the sim expert's own chain was as good (-1.1 mm); the detector with the real
  intrinsics on a sim picture read 11.4 mm out in y, which nothing in the repository did (the sim
  expert used the scene's intrinsics, the auto-episode node the sim's own block position).
- The ROS sim with the expert, three episodes on the desktop (`ROS_DOMAIN_ID=57`, so that nothing
  reached the real cameras' graph; sim stopped afterwards): 3 of 3. The sim's overhead `camera_info` is
  616.338, 616.316, 329.030, 240.180; the expert reads the bowl at (0.263, -0.168); its wrist look moved
  the overhead estimate by 6.3 to 7.2 mm, as before the install (6 +- 2).
- Picture: `outputs/touch_20261209/installed_overlay.png` (`installed_overlay.py`), the scene's arm
  and bowl outlines on real frames, before and after.

**E16's picture comparison on the corrected scene (`sim_gap.py`, same 351 frames of 8 episodes, T7;
`outputs/gap_20261209`).** Mean absolute difference between T7's prediction from sim pictures and from
the real ones, deg over the 6 joints; before is E16's own `rows.npy`, the change is paired by frame
(+- standard error over the frames, taken as independent).

| look | pictures from the sim | before | now | change |
|---|---|---|---|---|
| scene as `so100_sim` renders it | both cameras | 23.65 | 23.72 | +0.07 +- 0.17 |
| | overhead only | 18.18 | 18.32 | +0.14 +- 0.18 |
| | wrist only | 13.90 | 13.66 | -0.24 +- 0.13 |
| bench photo, arm colour 0.60/0.80/0.38, no shadows, headlight 0.3/0 | both cameras | 18.96 | 18.96 | 0.00 +- 0.18 |
| | overhead only | 11.51 | 10.87 | -0.65 +- 0.16 |
| | wrist only | 9.09 | 8.86 | -0.22 +- 0.11 |

- The arm drawn 7 to 10 px to the side and the block 9 px the other way were not what makes the sim's
  overhead picture move the policy: on the plain scene nothing changes, with the bench photo behind it
  the overhead gap falls by 0.65 of 11.5 deg (reach -0.76 +- 0.19, carry +0.15 +- 0.14, return
  -1.17 +- 0.48). E16's reading stands: it is how the arm and the background look.
- The bench photo itself (`scenes/looks/bench_overhead.png`) need not be made again: built again with
  the corrected scene's silhouettes (`sim_plate.py`, 392 frames) it differs by 0.08 of 255 on average,
  86 pixels by more than 30, all at the arm's base. Left as it is.

**T7 closed loop on the corrected scene (`sim_policy_eval.py`, the 49 demonstrated block places, as E17;
`outputs/gap_20261209/closed_loop.log`).**

| look | in the bowl | lifted | touched | before the install (E17) |
|---|---|---|---|---|
| `bench` | 16 of 49 | 24 | 34 | 20, 27, 35 |
| `bench_dark` | 3 of 49 | 43 | 47 | 2, 43, 45 |

No better and, within what 49 trials can tell, no worse. The camera's 16 mm was a real error in every
overhead reading on the bench; it is not what keeps the policy trained there from working in the sim.

**Bowl back on the mat (9 Dec, 12:09).** Put back by hand against the live outline of where it stood
(`tools/analysis/bench/bowl_guide.py`, new: the overhead picture with the reference outline, the
offset in mm and the direction; reference `bowl_ref_20261209.png`, the median of the five frames of
the morning). The camera had not moved in between: fixed things on the bench agree within 0.4 px
between the reference and a frame at noon. The guide read within 1 mm while the bowl was held; pressed
down and let go it rests 2.9 mm from where it stood (2.8, 3.0, 2.9 mm in three frames afterwards,
`outputs/touch_20261209/placed`): 2.6 mm further from the base and 1.2 mm towards the arm's centre
line at the rim. The expert's detector reads it at (0.2647, -0.1805), this morning (0.2626, -0.1815).
The scene's bowl would match it best at (0.2656, -0.1663) (overlap 0.957; 0.945 where the scene has
it, (0.263, -0.1675)). Daniel then put it down a second time, closer: E22, where the scene follows it.

**Not done.**
- Sim data recorded before today has the old picture geometry (arm 7 to 10 px, things on the mat
  5.5 px to the +y side): to be recorded again before it is trained on with real data.
- A pick on the real arm, to see the wrist look's correction fall by the 17 mm.
- The wrist camera in the scene is still a bare fovy: its real principal point is 20 px from the centre
  and its lens has barrel distortion. Not touched; the expert on the real arm uses the calibrated
  intrinsics for it in any case.

## E22. Bowl put back; T7 on the real arm and in the sim with the bowl where it now rests (9 Dec 2026, midday)

Daniel: "I tried again, it's a bit closer. If the trained policy (from my expert demos) works in the
real with the bowl where it is (Please try that) then I think we're fine. And we can change the SIM to
match for consistency."

**Where the bowl rests.** Second placement with the live guide: 1.7, 1.5, 1.5 mm from where it stood in
the morning (three frames, `outputs/touch_20261209/placed/placed2_*.png`): 1.4 mm towards the base and
0.7 mm away from the arm's centre line. The scene's bowl matches it best at (0.2618, -0.1682)
(`bowl_fit.py`, three frames within 0.2 mm; (0.2631, -0.1675) for the morning's frames). The expert's
detector reads (0.2616, -0.1811) against (0.2626, -0.1815) in the morning: its centroid of the blue
moves with where the block lies in the bowl, the filled outline does not.

**T7 on the real arm: 3 of 5.** `tools/policy_eval_teleop.sh outputs/train/real_teleop_v0_b8_T7/final 5`
as on 8 Dec (E15): hand resets by Daniel, start from the leader's rest pose, 450 ticks, driver cap
1.5 rad/s, every node on `LARGE_DATA`. Block positions are read through the corrected camera pose
(E21); E15's were read through the old one and are 17 mm further towards +y than written there.

| trial | block (x, y, yaw deg) | result |
|---|---|---|
| 1 | 0.194, 0.171, 5 | success |
| 2 | 0.244, 0.190, 18 | fail: block left on the mat, moved 11 mm |
| 3 | 0.202, 0.158, 12 | success |
| 4 | 0.272, 0.141, 8 | success |
| 5 | 0.220, 0.174, 75 | fail: block left on the mat, moved 23 mm |

- Every block that was lifted went into the bowl. In both failures the first grasp closed on nothing
  (gripper reading -0.153 in the carry, against 0.13 with the block in it), the arm carried on without
  the block and was reaching for it a second time when the 450 ticks ended (policy logs, state every
  5 s: `~/claude-scratch/teleop_eval_T7bowl_20261209_125230`, pictures and CSV also in
  `outputs/touch_20261209/t7_bowl`).
- 3 of 5 against 7 of 8 on 8 Dec, the one failure then of the same kind: five trials do not tell the
  two rates apart. Different from 8 Dec besides the bowl: the time of day (12:50 against 18:10) and the
  Dual Lock pad left on the wrist piece after E19.
- Daniel: "the arm has a little motion once it lands back in its home pose". From the logs, not seen
  by me: the policy ends at the home pose of the demonstrations, wrist roll 1.61 to 1.68 rad; the
  leader lay at 1.455 today; the script switches the teleop relay back on a second or two after the
  policy stops and the follower goes to where the leader lies, 9 to 13 deg of wrist roll (trial 1
  also 7 deg of lift and 8 deg of wrist flex). Within the 15 s the policy also wanders at home by a
  few degrees between the logged states at 10 s and 15 s (the demonstrations end 0.7 s after the
  leader is back). Which of the two he saw was not recorded.
- The first attempt to park afterwards failed (`park_follower.py` under the system python has no
  mujoco) and left the follower holding at the rest pose with torque on for a few minutes; parked and
  torque off after that.

**Scene.** Bowl from (0.263, -0.1675) to (0.262, -0.168) in `scenes/so100_with_wrist_cam.xml` and in
`auto_episode_node.py`, `tools/expert.sh`, `policy_eval_sim.py`, `sim_gap.py`, `sim_replay.py`;
`check_scene_camera.py` passes on both machines. The bowl guide's default reference is the bowl where
it stands now (`bowl_ref_20261209_noon.png`); `bowl_ref_20261209.png` is where it stood for every
recording before.

**T7 in the sim at the five places of the real trials (`sim_policy_eval.py --at`, new option; offline,
rest-pose start, 450 ticks, driver limits on).**

| trial | real | sim, `bench` | sim, `bench_dark` |
|---|---|---|---|
| 1 | in the bowl | lifted, carried, ended 10 cm up at (0.282, -0.107): not let go | lifted, left on the mat at (0.224, -0.069) |
| 2 | missed grasp | block not touched | lifted, left at (0.216, -0.043) |
| 3 | in the bowl | in the bowl | lifted, left at (0.240, -0.007) |
| 4 | in the bowl | in the bowl | lifted, left at (0.277, 0.008) |
| 5 | missed grasp | block not touched | lifted, left at (0.277, -0.016) |
| | 3 of 5 | 2 of 5 | 0 of 5 |

With the `bench` look the two places where the real arm missed are the two where the sim arm does not
reach the block at all, and two of the three real successes are sim successes. Five places, one run
each: an observation, not a rate.

**T7 in the ROS sim, block anywhere in the expert's reset area (`~/claude-scratch/sim_eval_rest.sh`, 20
trials, the sim's defaults: `bench` look, cap 1.5 rad/s; on `ROS_DOMAIN_ID=57` beside the running real
cameras, sim stopped afterwards): 4 of 20**, block moved in 8, one more carried and held 9 cm up
short of the bowl. E17, before the camera and the bowl were corrected: 4 of 20, moved in 11, one held over the
bowl. Successes at (0.283, 0.031), (0.175, 0.096), (0.216, 0.167), (0.288, 0.110); of the eleven trials
with the block at y below 0.05 one succeeded and eight left it untouched. On the real arm on 8 Dec
two of the three trials at y below 0.05 (as read now) succeeded. CSV `~/claude-scratch/sim_eval_T7bowl.csv`.

So: the bowl where it rests does not get in the policy's way on the real arm, and the sim has it in
the same place. The sim still does far worse than the bench over the whole area (4 of 20), and about
as well as the bench at the five places tried today (2 of 5 against 3 of 5).

## E23. T7 in the sim with the block at and near the demonstrated places; what the sim's first picture does to its plan (9 Dec 2026, afternoon)

**Asked (Daniel, after E22):** "the real only worked 3/5 times so I'm not massively convinced that
there's a huge issue here. Instead, try with blocks starting out near the trained positions and angles
and see if that works (in SIM)".

**How.** T7 (`real_teleop_v0_b8_T7/final`), `tools/sim_policy_eval.py` offline on Windows, `--look bench
--max-velocity 1.5 --max-lag 0.2`, rest-pose start, 450 ticks, the scene of 753480e (corrected camera,
bowl at (0.262, -0.168)). New options: `--jitter mm,deg` (move every start by up to that much),
`--heading deg` (lay every block at one heading, places kept), `--csv`, `--traj` (every trial tick by
tick). "Demonstrated places": where the overhead detector sees the block in the first frame of each of
the 49 episodes of `so100_real_teleop_v0_clean`, heading too. Everything in `outputs/sim_t7_starts/`
(`run.sh`, `run_heading.sh`, one log and CSV per run).

| block start, 49 trials each | in the bowl | lifted | touched |
|---|---|---|---|
| at the demonstrated places and headings | 18 | 25 | 35 |
| the same again (with `--traj`): identical row for row | 18 | 25 | 35 |
| each moved by up to 2 mm and 2 deg | 17 | 24 | 38 |
| each moved by up to 10 mm and 10 deg | 17 | 26 | 36 |
| anywhere in the expert's reset area, any heading (seed 0) | 12 | 22 | 26 |
| demonstrated places, every block at 0 deg (long side along x) | 19 | 30 | 40 |
| demonstrated places, every block at 45 deg | 16 | 20 | 32 |
| demonstrated places, every block at 90 deg (left to right in the overhead picture) | 6 | 7 | 16 |
| demonstrated places, every block at 135 deg | 15 | 37 | 44 |
| demonstrated places and headings, sag and jaw offset emulated (`--droop 0.118,0.165 --jaw-offset 0.06`, E17) | 23 | 31 | 42 |
| the 13 places and headings of the real-arm trials of 8 and 9 Dec (`--at`) | 6 of 13 | 8 | 9 |

For reference, the demonstrations' own recorded commands replayed in the same sim (`tools/sim_replay.py
--max-velocity 1.5 --max-lag 0.2`, repeated because E17's run was made through the camera pose that was
17 mm out): **40 of 49 in the bowl, 43 lifted** (E17: 30 and 37); with the sag and jaw offset emulated
46 and 48 (E17: 42 and 47). The camera correction of E21 is worth ten episodes to the replay.

- **Near the trained places it does not work much better.** About a third delivered at or near them
  against a quarter anywhere in the reset area; 18 against 12 of 49 is not a clear difference (Fisher's
  exact p = 0.27). (E22's 4 of 20 for the reset area was the ROS sim, 20 trials.)
- **The outcome belongs to the place.** Over the three runs at and near the demonstrated places, 11
  places are delivered every time, 6 twice, 7 once and 25 never (independent draws at 35 % would give
  about 2, 12, 22 and 13). The run is deterministic: repeated, it is the same row for row.
- **The sim can do these picks; the policy in it does not.** The recorded commands deliver 40 of 49 in
  this sim, T7 18 of the same 49 (replay only 25, both 15, T7 only 3, neither 6). Of the four episodes
  T7 was not trained on (9, 19, 29, 39) the replay delivers three, T7 none.
- **How the block lies matters, and it is the policy, not the sim's physics.** Turning every block at
  the same 49 places: 19, 16, 6, 15 delivered at 0, 45, 90, 135 deg; at 90 deg 33 blocks are never
  touched (0 against 90 deg: p = 0.005). By the heading the block was demonstrated with, three runs
  pooled: 27 of 39 within 20 deg of the x axis, 13 of 38 at 20 to 45, 11 of 43 at 45 to 70, 1 of 27 at
  70 to 90. It is the heading on the mat that counts, not the heading against the line from the pan
  axis to the block (22 of 58, 12 of 39, 8 of 22, 10 of 28 in the same bands). The replay delivers 6 of
  the 9 episodes demonstrated at 70 to 90 deg (8 of 9 with the sag emulated), T7 none (2). Real arm,
  13 trials: 4 of 5, 4 of 4, 2 of 3, 0 of 1 in the four bands: it has hardly been tried on crosswise
  blocks.
- **At the 13 places of the real trials: sim 6, real arm 10** (p = 0.23). All three real failures
  (8 Dec trial 4; 9 Dec trials 2 and 5) are sim failures; the sim also fails at 8 Dec trials 1, 2, 8
  (block untouched or pushed) and 9 Dec trial 1 (carried, held 10 cm up at the end). The 8 Dec
  positions are converted to the corrected camera pose.
- **The emulated sag helps a little:** 23 against 18 of 49 (p = 0.41), untouched blocks 14 to 7.

Figures (`tools/analysis/policy_start_map.py`): `t7_start_map.png` (four conditions and the real
trials, as the overhead camera sees the mat), `t7_heading_map.png` (the four headings),
`t7_by_heading.png`.

**Where the jaws are when the sim policy closes them** (`tools/analysis/policy_grasp_attempts.py` on the
`--traj` run; figure `t7_first_reach.png`). Measured the first time the gripper reading comes down to
0.35 (block width) after having been open, by the same rule in the demonstrations, where the model is
set to the real joint readings. Heights are of the midpoint of the model's two pads; medians, 10th to
90th percentile in brackets.

| | at | after first moving | pads' height (mm) | from the block's centre (mm) | where the command has the pads: from the block, height (mm) | arm behind its command (deg, worst joint) |
|---|---|---|---|---|---|---|
| demonstrations (49) | 4.1 s | 2.9 s | 29 (23 to 33) | 7 (3 to 14) | 9, 34 | 1.2 |
| sim, all trials with a closing (47) | 2.1 s | 2.0 s | 40 (29 to 73) | 18 (6 to 54) | 21, 48 | 1.6 |
| sim, in the bowl (18) | 2.2 s | | 34 | 10 (2 to 23) | 14, 42 | 1.5 |
| sim, lifted, not delivered (6) | 2.5 s | | 36 | 12 (8 to 20) | 13, 41 | 1.2 |
| sim, moved, not lifted (10) | 2.0 s | | 38 | 19 (10 to 52) | 24, 46 | 1.4 |
| sim, not touched (13) | 1.9 s | | 49 (42 to 60) | 40 (11 to 61) | 42, 60 | 1.8 |

Where the block is never touched the jaws close in the air 4 cm from it and 2 cm higher than in a
demonstration. The arm is where it was sent (under 2 deg behind, and the command itself has the jaws
as far from the block), so this is the plan, not the sim arm's response. It then carries nothing to the
bowl and comes back: a median of four such closings in the 15 s. The film strips
(`demo_exact_bench.png`) show the same. And the first closing comes a median 2.1 s into the trial
(before 3.0 s in 39 of 47), where no demonstration has its jaws at block width before 3.4 s.

**Why: the plan T7 makes from its first look** (`tools/analysis/first_chunk_aim.py`; figure
`t7_first_plan.png`). T7 has `n_action_steps` = chunk size = 100: it plans 100 actions (3.3 s) from one
observation and looks again only at ticks 100, 200, 300, 400. For the first frame of each of the 49
episodes that first plan was computed from the frame as recorded and from the sim (`bench`) rendered at
the same joint state with the block in the same place; the joint state given to the policy is the
same in both. No physics. Jaw positions are the model's with the arm at the commanded joints.

| pictures given to T7 | first command: jaws' height, gripper | moves off at tick | jaws told to close within the 100 actions | where the commanded jaws are then |
|---|---|---|---|---|
| (the operator's own commands) | 10 mm, -0.17 | 33 | 2 of 49 | at tick 99, still open: 13 mm from the block's centre (6 to 21), 54 mm high |
| real overhead, real wrist | 5 mm, -0.17 | 34 | 0 of 49 | at tick 99, open: 17 mm (7 to 26), 49 mm high |
| sim overhead, sim wrist (`bench`) | 112 mm, +0.59 | 4 | 45 of 49, at tick 61 | at the closing: 27 mm (6 to 49; within 15 mm in 13), 44 mm high |
| the same from the evaluator's rest pose | 112 mm, +0.60 | 4 | 45 of 49, at tick 62 | 24 mm (6 to 50), 42 mm high |
| sim overhead, sim wrist (`bench_dark`) | 107 mm, +0.77 | 3 | 48 of 49, at tick 60 | 22 mm (9 to 40), 34 mm high |
| real overhead, sim wrist (`bench`) | 69 mm, +0.13 | 3 | 38 of 49, at tick 77 | 17 mm (7 to 50), 46 mm high |
| sim overhead, real wrist | 30 mm, -0.11 | 11 | 33 of 49, at tick 83 | 19 mm (8 to 33), 41 mm high |
| real overhead, sim wrist (`bench_dark`) | 6 mm, -0.17 | 20 | 16 of 49, at tick 88 | 13 mm (5 to 19), 34 mm high |

- From a real first frame T7 does what the operator did: waits a second, reaches, and at the end of the
  plan has the jaws open over the block, 17 mm from its centre and 5 cm up. The closing (the operator's
  at tick 119, median) is planned from the second look, with the wrist camera over the block.
- From the sim's picture of the same moment the very first command already has the jaws 11 cm up and
  the gripper open, as a real plan has them 1.5 to 2 s into an episode. The arm (through the
  evaluator's one-second ramp) goes straight there, comes down and closes at tick 61, on a block it
  has seen only in the first overhead picture: a median 27 mm off. The joint state, which says "at
  rest", does not hold the policy back.
- Both cameras' pictures do it. Either one from the sim is enough to bring the closing into the first
  plan (38 and 33 of 49). The wrist picture toned to the real frames (`bench_dark`) with the real
  overhead picture leaves the first command at rest, but the plan still moves off early (tick 20) and
  closes in 16 of 49.
- The four episodes T7 was not trained on, real frames: waits (tick 27), does not close, and ends the
  first plan 69 mm from the block's centre (46 to 88), against 16 mm for the 45 it was trained on. Four
  cases: on a new real picture the first reach may be no better aimed than in the sim; what differs is
  that the policy looks again before it closes.

So the answer to "does it work near the trained places": no, a third of the time, and place is not what
holds it back. In the sim T7 runs a different episode from the one it runs on real pictures: it starts
part-way through, and its one grasp per look is aimed before the wrist camera has seen the block. That
also fits E17's `bench_dark` rows (far more blocks lifted, few delivered), which have not been looked at
again in this light.

**Not done / open.**
- Whether T7 on the real arm closes at about 4 s, after its second look, as this predicts: the real
  policy logs carry the joint state every 5 s only. Recording the policy's commands in a real run would
  show it.
- Planning more often (`n_action_steps` below 100: `policy_node` has the parameter, the offline
  evaluator does not yet) would let the wrist camera steer the closing in the sim too. Untried in the
  sim and on the arm.
- What in each rendered picture says "under way" to the policy. The tone of the wrist picture is part
  of it (the `bench_dark` rows); the overhead picture's part is not narrowed down.
- Crosswise blocks on the real arm: one trial so far (a miss).
- The closed-loop first-reach table is from the `bench` look only.

## E24. T7 in the sim looking more often than once per 100 actions; T7 takes the arm's pose from the pictures (9 Dec 2026, evening)

**Asked (Daniel):** "Go for it please", to the test proposed at the end of E23: let T7 plan more often
than once per 100 actions, in the sim first.

**How.** `tools/sim_policy_eval.py`, new options `--n-action-steps N` (actions carried out per look, set
through `act_io.load_act` as the policy node's `n_action_steps` parameter does) and `--ensemble c` (look
at every tick and average the overlapping plans: ACT's temporal ensembling, c = 0.01). Otherwise as E23:
the 49 demonstrated places and headings, `--look bench --max-velocity 1.5 --max-lag 0.2`, rest-pose
start, 450 ticks. Offline, so planning takes no time; on the desktop's RTX 3080 Ti one planning step of
T7 takes 8.9 ms (`~/claude-scratch/time_infer.py`, dummy pictures; the 154 ms in the policy node's logs
is the first call only). Runs `outputs/sim_t7_starts/looks_*.{log,csv,npz}`, `run_looks.sh`.

| actions per look | in the bowl | lifted | touched |
|---|---|---|---|
| 100 (as trained, and as run on the arm; E23) | 18 of 49 | 25 | 35 |
| 50 | 0 | 6 | 21 |
| 25 | 0 | 0 | 5 |
| 10 | 0 | 0 | 0 |
| 1, plans averaged (ensemble 0.01) | 0 | 2 | 10 |

Looking more often makes it worse, not better. What the arm does (figure `t7_looks.png`,
`tools/analysis/policy_timeline.py`): at every look the plan starts over at about the same point, jaws
some 10 cm up and open, and comes down from there; the height of the jaws is a sawtooth with the period
of the looks. Looking every 10 actions the arm goes out to that point and stays: from 2 s on the jaws
are a median 96 mm up (71 to 118 over the trials) and 63 mm from the block (40 to 112), gripper open
at 0.7, for the rest of the 15 s (closest to the block in a trial: a median 41 mm; lowest: 81 mm). With
the plans averaged it comes down once, closes at about 2.6 s and stays up with the jaws shut. With 100 actions per look it carries a whole reach, closing and carry through on
one look, which is how it delivers anything.

**Where T7 takes the arm's pose from** (`tools/analysis/first_chunk_aim.py --state-swap 60`; real frames
of the 49 episodes only, no sim): the plan from the pictures and joint state of tick 0 (at rest, jaws
9 mm up as read) and of tick 60 (mid-reach, 111 mm up), and from each tick's pictures with the other
tick's state. Medians, 10th to 90th percentile in brackets.

| given to T7 | first command: jaws' height (mm), gripper | first command against the pose in the pictures (deg, worst joint) | against the pose in the state | closes within the plan |
|---|---|---|---|---|
| pictures and state of tick 0 | 5 (1 to 10), -0.17 | 3.3 | 3.3 | 0 of 49 |
| pictures and state of tick 60 | 107 (89 to 123), +0.80 | 16.1 | 16.1 | 48 of 49 |
| pictures of tick 60, state of tick 0 | 107 (89 to 123), +0.79 | 15.4 | 73.7 | 48 of 49 |
| pictures of tick 0, state of tick 60 | 5 (2 to 11), -0.17 | 3.2 | 64.1 | 0 of 49 |

The plan follows the pictures and takes no notice of the joint state: given the state of an arm at rest
with the pictures of an arm in mid-reach, T7 plans from mid-reach, 74 deg from where the state says the
arm is. T7 knows where the arm is by sight alone.

**Reading.** In the sim T7 therefore reads the arm's pose off the rendered arm, and reads it wrongly:
from the sim's picture of the arm at rest its plan begins where a real plan is 1.5 to 2 s into an
episode (E23), and whatever the sim arm then does, the next look puts the plan back near the same
point. For a policy trained on real pictures alone to work in the sim, the rendered arm would have to be
read as the real arm is; the block, the bowl and the camera's pose are not what stands in the way (E16
had the overhead picture's remaining gap down to the arm's appearance). The other ways round it: a
policy that uses the joint state, or one that has seen the sim's pictures in training.

**Not done / open.**
- T7 on the real arm with more looks. Real pictures are read correctly, so it need not go as in the sim,
  and the first reach on the four real frames T7 was not trained on ended 69 mm from the block (E23),
  which more looks could correct. Needs Daniel at the bench; the policy node takes `-p n_action_steps:=25`.
- Which of the rendered arm's features (colour, shading, outline) the policy trips on.
- Why T7 ignores the state, and whether a T7 trained so that it needs it (pictures augmented, or sim
  and real pictures mixed) carries over: not tried.

## E25. Sim twin of the real teleoperated episodes; T8 (real and sim together) and T9 (sim alone) (9 Dec 2026, evening)

**Asked (Daniel):** "Yes go for it", to the proposal at the end of E24: stop trying to get the real-only
T7 to work in the sim and train one policy on sim and real pictures together, with the sim
demonstrations made again in the corrected scene. He is away from the bench; Modal is to be used.

**Dataset `danbhf/so100_sim_replay_teleop_v0`** (`tools/sim_replay_dataset.py`, offline, no ROS; on the
Windows machine and the Modal volume, not on the Hub). Each of the 49 episodes of
`so100_real_teleop_v0_clean` is replayed in the scene as it is since 9 Dec (bowl at (0.262, -0.168),
overhead camera as registered): block where the overhead detector sees it in the episode's first frame,
arm at the first recorded joint state, the recorded commands through the real driver's limits (1.5 rad/s,
lag 0.2 rad) as in `tools/sim_replay.py`. Stored per tick: the sim's joint readings and its two pictures
(`bench` look), and the recorded command as the action. An episode is kept only if the block ends in the
bowl.

    .venv-train/Scripts/python.exe tools/sim_replay_dataset.py danbhf/so100_real_teleop_v0_clean danbhf/so100_sim_replay_teleop_v0

| | |
|---|---|
| kept | 40 of 49 episodes, 10,457 frames (the 40 of E23's replay); left out: source episodes 10, 15, 17, 23, 27, 32, 39, 45, 48 |
| order | source order, except that source episodes 9, 19 and 29 (held out when T7 was trained) stand at positions 9, 19 and 29, which the trainer holds out; position 39 holds source 47, because source 39 does not deliver in the sim |
| check (`tools/analysis/sim_twin_check.py`) | frame counts and actions equal to the source in all 40; sim against real joint readings, mean over all frames: 0.9, 1.9, 1.7, 1.0, 0.6 deg and 4.2 deg at the gripper (worst single frame 6.7 deg at the lift, 18 deg at the gripper, which holds the block at 0.31 rad where the real jaws read 0.14) |
| pictures | contact sheets real against sim from the stored videos, `outputs/sim_replay_ds/twin_ep*.png`. Mean colour of the overhead picture 0.272, 0.256, 0.222 against the real 0.274, 0.260, 0.226; of the wrist picture 0.179, 0.184, 0.150 against the real 0.063, 0.098, 0.029: the real wrist picture is much darker and greener than the rendered one |

The same commands and the same block places in both sets, so a policy trained on both sees each
demonstration twice, once in each kind of picture.

How close the nine left out are: with the block's start moved by 3 or 6 mm along x and y and its heading
by 8 deg (75 starts each), source episodes 15, 17, 23, 27 and 32 deliver at 15 to 55 of the 75, the
nearest 3 mm or 8 deg away; 10 and 48 at 1 or 2; 39 and 45 at none. For comparison source 0 delivers at
all 75 and source 9 at 56. Not used: the set has the 40 that deliver where the detector puts the block.

**T8 and T9** (Modal H100, frame cache, the T7 recipe: batch 8, lr 1e-5, 80,000 steps, no mixed
precision, every 10th episode of each set held out, unseeded; about 21 steps/s, 64 min each).

    SO100_MODAL_GPU=H100 SO100_MODAL_CPU=32 SO100_MODAL_MEM=65536 modal run --detach tools/training/modal_train.py \
      --dataset danbhf/so100_real_teleop_v0_clean,danbhf/so100_sim_replay_teleop_v0 --steps 80000 --batch-size 8 --lr 1e-5 \
      --workers 16 --run real_sim_twin_v0_b8_T8 --cache --extra "--val_freq 4000"        (T9: the sim set alone, --run sim_twin_v0_b8_T9)

| run | trained on | held out | final training loss | held-out error, deg (4k, 20k, 40k, 80k steps) |
|---|---|---|---|---|
| T8 `real_sim_twin_v0_b8_T8` | 45 real and 36 sim episodes, 21,259 frames | real 9, 19, 29, 39; sim 9, 19, 29, 39 (source 9, 19, 29, 47) | 0.0465 | 11.7, 11.0, 10.5, 10.6 (both sets together) |
| T9 `sim_twin_v0_b8_T9` | 36 sim episodes, 9,354 frames | sim 9, 19, 29, 39 | 0.0434 | 13.3, 13.1, 12.8, 12.9 |

Checkpoints `outputs/train/<run>/final` on the Windows machine, the desktop and the Modal volume; not on
the Hub.

Open loop, one dataset at a time (`tools/analysis/heldout_error.py`: the trainer's measure, 512 frames;
it reproduces T7's 11.0 deg):

| checkpoint | real held-out episodes 9, 19, 29, 39 | sim twins of 9, 19, 29 |
|---|---|---|
| T7 (real only) | 11.0 deg | 21.7 deg |
| T9 (sim only) | 20.8 deg | 14.8 deg |
| T8 (both) | 10.2 deg | 12.7 deg |

Each single-kind policy is about twice as far off on the other kind of picture; T8 is as good as either
on its own kind. T7 on four episodes it was trained on (0 to 3): 1.65 deg on the real pictures, 14.4 deg
on their sim twins.

**Closed loop in the sim** (`tools/sim_policy_eval.py`, `bench` look, driver limits 1.5 rad/s and
0.2 rad, rest-pose start, 450 ticks, 49 trials a cell; in the bowl, with lifted and touched in brackets;
`outputs/sim_t8/`, script `run.sh`). "Near": every demonstrated start moved by up to 10 mm and 10 deg.
"Reset area": 49 places drawn in the expert's reset area, the 49 of E23.

| policy | actions per look | demonstrated places | near them | reset area |
|---|---|---|---|---|
| T7 (real only; E23) | 100 | 18 (25, 35) | 17 (26, 36) | 12 (22, 26) |
| T9 (sim only) | 100 | 38 (43, 45) | 38 (45, 45) | 30 (41, 43) |
| T8 (both) | 100 | **43** (46, 49) | 39 (44, 49) | **31** (41, 49) |
| T8 | 50 | 44 (48, 49) | | **40** (49, 49) |
| T8 | 25 | 42 (46, 49) | | 28 (42, 49) |
| T9 | 50 | 42 (45, 46) | | 34 (39, 43) |

Figures `outputs/sim_t8/t8_demo_map.png`, `t8_area_map.png`. Place by place (exact paired test on the
places where two runs differ):

- T8 against T7: 26 places gained and 1 lost at the demonstrated places (p = 4e-7), 22 and 3 in the reset
  area (p = 0.0002), 25 and 3 near the demonstrated places.
- T8 against T9: 8 gained, 3 lost at the demonstrated places (p = 0.23); 9 and 8 in the reset area. No
  difference in the sim between training on both and on the sim set alone.
- T8 with a look per 50 actions against a look per 100: 10 gained, 1 lost in the reset area (p = 0.012);
  the 20,000-step checkpoint shows the same (26 to 39 of 49, p = 0.015). With a look per 25: 4 gained,
  16 lost against a look per 50 (p = 0.012). At the demonstrated places the three are equal.
- By what the policy saw of a place in the sim (`tools/analysis/policy_twin_split.py`), a look per 100:

  | | twin episode trained on (36) | twin episode held out (4) | no twin episode (9) |
  |---|---|---|---|
  | T7 | 14 | 1 | 3 |
  | T9 | 34 | 1 | 3 |
  | T8 | 34 | 3 | 6 |

  Eight of the nine places without a twin are places T8 was shown on the real arm only.
- The 20,000-step checkpoints already score as the final ones: T8 44, 35 and 26 (demonstrated, near,
  reset area), T9 40, 40 and 30.
- How the reset-area trials of T8 end: with a look per 100, 8 blocks pushed and not lifted, 10 lifted and
  not delivered; with a look per 50 all 49 are lifted and 9 not delivered (4 dropped outside the bowl,
  4 still in the jaws at 15 s, 1 by the bowl); with a look per 25, 7 pushed and 14 lifted and not
  delivered.
- Where in the reset area: with a look per 100 T8 delivers 26 of the 35 blocks that lie within 20 mm of
  a demonstrated place and 5 of the 14 farther off; 3 of 10 in the strip nearest the bowl (y below
  0.03 m), where 10 of the 49 demonstrations are, against 28 of 39 elsewhere. A look per 50: 31 of 35,
  9 of 14, and 7 of 10 in that strip.

**A look none of them was trained on** (`--look bench_dark`: the wrist picture toned down to the real
frames; demonstrated places, a look per 100): T8 37 of 49 (47 lifted), T9 8 (41 lifted), T7 1 (43
lifted). The policy trained on both kinds of picture keeps most of its score; the two trained on one
kind lift the block and lose it.

**T8's plans on real frames, no arm** (`tools/analysis/first_chunk_aim.py`, as E23 and E24; figure
`outputs/sim_t8/t8_first_plan.png`):

| first plan from | told to move off at tick | jaws told to close within the plan | where the plan ends, open (median, 10th to 90th percentile) |
|---|---|---|---|
| the operator's own commands | 33 | 2 of 49 | 12.7 mm from the block (5.6 to 21.3), 54 mm up |
| T8, real first frame | 32 | 1 of 49 | 16.6 mm (8.0 to 20.8), 47 mm up |
| T8, the sim's picture of that frame | 35 | 0 of 49 | 15.6 mm (7.1 to 23.7), 49 mm up |
| T7, real first frame (E23) | 34 | 0 of 49 | 17.4 mm (7.2 to 25.7), 49 mm up |
| T7, the sim's picture (E23) | 4 | 45 of 49, at tick 61 | |

T8 reads the sim's picture as it reads the real one. On the four real first frames neither policy was
trained on (9, 19, 29, 39), T8's plan ends 14.1 mm from the block (6.1 to 34.4; the operator's 15.3 mm),
T7's ended 68.8 mm away (46.0 to 88.0). Four frames only. From the sim's picture of those four: 32.2 mm
(17.2 to 40.6). The state-swap test of E24 gives for T8 what it gave for T7: pictures of tick 60 with
the joint state of tick 0 put the first command at 107 mm and +0.78 (16.5 deg from the pose in the
pictures, 74.9 deg from the pose in the state), and the reverse at 2 mm and -0.17. T8 too takes the
arm's pose from the pictures alone.

**T8 in the ROS sim** (desktop, sim node and policy node on their own ROS domain 57, `policy_eval_sim.py`
from the rest pose, block reset at random in the reset area, 450 ticks; `~/claude-scratch/sim_t8_iso.sh`;
two runs a setting, 20 and 50 trials; CSVs `outputs/sim_t8/ros/`):

| actions per look | in the bowl | without the starts against the resting jaws | of those, y below 0.03 m | y from 0.03 m |
|---|---|---|---|---|
| 100 (the checkpoint's) | 11 of 20, 34 of 50: 45 of 70 | 45 of 64 (70 %) | 7 of 20 | 38 of 44 |
| 50 (`n_action_steps:=50`) | 10 of 20, 29 of 50: 39 of 70 | 38 of 61 (62 %) | 7 of 17 | 31 of 44 |

T7 scored 4 of 20 there (E22). The draws are not the offline evaluator's places: 15 of the 140 lay within
70 mm of where the jaws rest on the mat at the start, (0.147, -0.006), and 1 of those 15 was delivered
(three of the first seven began with a first command far from the rest pose). No demonstration has the
block nearer than 53 mm to the resting jaws, and the offline evaluator's 49 reset-area places hold one
within 70 mm. Leaving that patch out of both, the ROS sim agrees with the offline evaluator at 100 actions
per look (70 % against 31 of 48, 65 %) and not at 50 (62 % against 39 of 48, 81 %; Fisher p = 0.04):
in the ROS sim a look per 50 actions is no better than a look per 100 (p = 0.35).

**Old pictures** (`sim_policy_eval.py --picture-delay N`: the policy gets the pictures of N ticks ago
with the current joint state; T8, the 49 reset-area places). The offline evaluator hands the policy the
picture of the very tick it acts on; the sim node publishes pictures at 30 Hz on its own clock and the
policy node takes the latest.

| pictures | a look per 100 actions | a look per 50 |
|---|---|---|
| of this tick | 31 | 40 |
| 1 tick old | 30 | 37 |
| 2 ticks old | 35 | 36 |
| 3 ticks old | 29 | 32 |

With a look per 100 the age of the pictures makes no difference; with a look per 50 the score falls with
it (3 ticks: 2 places gained, 10 lost, p = 0.04) to where a look per 100 is. A policy that takes the
arm's pose from the pictures starts each new plan from where the arm was when the picture was taken, and
does so twice as often.

**Reading.**
- A policy that has seen the sim's pictures of the same demonstrations works in the sim: 43 of 49 at the
  demonstrated places against 18, 31 of 49 elsewhere in the reset area against 12. The sim set alone
  does as well in the sim (T9), so in the sim the gain is from the sim pictures, not from having both.
- Adding the sim twins costs nothing on real frames by the two measures that need no arm: the open-loop
  error on the held-out real episodes (10.2 against 11.0 deg) and the first plan from real first frames.
  Whether T8 works on the arm is not known.
- Having both kinds of picture makes the policy less dependent on the look: under `bench_dark` T8 keeps
  37 of its 43, T9 8 of its 38.
- In the offline evaluator a look per 50 actions is better than a look per 100 away from the
  demonstrated places (40 against 31 of 49), and a look per 25 is worse again. Seventy trials a setting
  in the ROS sim do not show the gain, and in the offline evaluator it goes when the pictures are two or
  three ticks old. On the bench the pictures are older than that, so 100 actions per look is the setting
  to take to the arm first.
- What is left in the sim is mostly distance from the demonstrations: places more than 20 mm from any
  demonstrated place, and the strip by the bowl where few demonstrations are (ROS sim, a look per 100:
  7 of 20 there against 38 of 44 beyond it).

**Not done / open.**
- T8 on the real arm, with 100 and with 50 actions per look: needs Daniel at the bench. The checkpoint is
  on the desktop; the run is as for T7 (rest pose, driver cap 1.5 rad/s).
- One training run per condition, unseeded: T8 against T9 in the sim (43 and 38) is within what a second
  run could move. Three places are held out in both sets.
- Why a look per 25 actions is worse than a look per 50. How old the pictures are when the policy node
  uses them, in the ROS sim and on the bench: not measured.
- The reset area reaches under the resting gripper; an evaluation from the rest pose should leave that
  patch out, as the demonstrations do.
- More demonstrations where T8 fails in the sim (y below 0.03 m, by the bowl): each new real episode also
  gives its sim twin.
- The nine episodes whose replay does not deliver; twins under more than one look.

## E26. Sim episodes at new block places by turning the demonstrations about the pan axis; T10 (9 Dec 2026, night)

Not asked for as such: Daniel was away from the bench and had said to carry on with what needs no
robot, Modal included. E25 left T8 failing in the sim mostly at places away from the demonstrations;
this is a way to get demonstrations at new places out of the same 49 recordings, in the sim only.

**The turn.** The arm is the same about its shoulder pan axis, which meets the mat at (0.0388, 0.000).
Turn the block's start and heading about that axis by an angle, add the same angle to the pan command
while the arm reaches, grasps and lifts, and the jaws meet the block exactly as in the demonstration,
at a new place. The added angle is blended in after the arm moves off (so the episode still starts at
rest) and out again over the first 0.7 of the carry (so it still ends over the bowl); every other
joint's command is untouched. `tools/sim_replay_dataset.py --turns K` does this and keeps a turned copy
only if its replay delivers, the block starts inside the detector's workspace and the overhead picture,
0.13 m clear of the bowl's centre and 0.07 m clear of the jaws at rest. First try, fixed angles of 5,
10, 15 and 20 deg either way on the 40 episodes that deliver: 309 of 320 turned replays deliver (7 of
the other 11 start too near the bowl).

**Dataset `danbhf/so100_sim_replay_teleop_v0_turned`** (Windows machine and Modal volume, not on the Hub):

    .venv-train/Scripts/python.exe tools/sim_replay_dataset.py danbhf/so100_real_teleop_v0_clean danbhf/so100_sim_replay_teleop_v0_turned --turns 4

| | |
|---|---|
| episodes | 144, 37,416 frames: 4 turned copies of each of 36 source episodes, angles drawn between 3 and 20 deg either way (seed 0; median 11.9 deg) |
| not turned | source 9, 19, 29 (held out in both other sets) and 47 (held out in the sim twins), and the nine whose replay does not deliver |
| block starts | x 0.102 to 0.338, y -0.134 to 0.290; map `outputs/sim_replay_ds/turned/so100_sim_replay_teleop_v0_turned_starts.png` |
| check (`sim_twin_check.py`) | frame counts equal to the source; every command but pan equal to the source's, pan within the episode's turn and equal at both ends; sim against real joint readings as in the twin set (0.9, 1.9, 1.7, 1.0, 0.6, 4.2 deg, pan net of the turn) |
| held out by the trainer | every 10th, 14 episodes: places no other episode has |

The pictures are the sim's only: there is no real episode at these places.

**T10** `real_sim_twin_turned_v0_b8_T10` (Modal H100, the T7 recipe as T8; frame cache 699 s, about 20
steps/s, 68 min): `so100_real_teleop_v0_clean`, `so100_sim_replay_teleop_v0` and
`so100_sim_replay_teleop_v0_turned` together, 55,058 frames trained (45 real, 36 twin and 130 turned
episodes; the real frames are 22 % of them, against 56 % for T8). Held out: real 9, 19, 29, 39, twin
9, 19, 29, 39 and 14 turned. Final training loss 0.0527; held-out error over the three sets together
8.7, 6.7, 6.3, 6.1 deg at 4k, 20k, 40k and 80k steps. Checkpoint `outputs/train/<run>/final` on the
Windows machine, the desktop and the Modal volume.

Closed loop in the sim (offline evaluator as E25, a look per 100 actions, 49 trials a cell; in the bowl,
lifted and touched in brackets):

| policy | demonstrated places | near them | reset area | reset area, pictures 3 ticks old | 14 held-out turned places | demonstrated places, `bench_dark` |
|---|---|---|---|---|---|---|
| T7 (real only) | 18 | 17 | 12 | | 3 | 1 |
| T8 (real + twins) | 43 (46, 49) | 39 (44, 49) | 31 (41, 49) | 29 | 12 | 37 |
| T10 (real + twins + turned) | 42 (48, 49) | 43 (47, 49) | **42** (45, 49) | 38 | 14 | 31 |

Figure `outputs/sim_t8/t10_area_map.png`. T10 against T8, place by place: reset area 15 gained, 4 lost
(p = 0.019); demonstrated places 4 and 5; near them 6 and 2; with pictures 3 ticks old 13 and 4
(p = 0.049). In the reset area T10 delivers 8 of the 10 blocks in the strip by the bowl (y below
0.03 m; T8 3) and 11 of the 14 that lie more than 20 mm from any demonstrated place (T8 5); 4 blocks
are pushed and not lifted, 3 lifted and not delivered (T8 8 and 10). A look per 50 actions changes
nothing for T10 (42 of 49). Already at 20,000 steps: reset area 41, demonstrated places 37.

**T10 in the ROS sim** (as E25, 70 trials, 100 actions per look; `outputs/sim_t8/ros/`): 53 of 70 (T8 45 of
70). Without the starts against the resting jaws 52 of 65, 80 % (T8 45 of 64, 70 %; Fisher p = 0.23 on
its own): in the strip by the bowl 14 of 22 (T8 7 of 20), beyond it 38 of 43 (T8 38 of 44).

**On real frames, no arm:**

| | T7 | T8 | T10 |
|---|---|---|---|
| open-loop error, real held-out episodes 9, 19, 29, 39 (deg) | 11.0 | 10.2 | 10.8 |
| open-loop error, real episodes 0 to 3, trained on (deg) | 1.65 | 1.75 | 2.25 |
| open-loop error, sim twins of 9, 19, 29 (deg) | 21.7 | 12.7 | 12.5 |
| open-loop error, the 14 held-out turned episodes (deg) | | 5.6 | 3.2 |
| first plan from the 49 real first frames: told to move off at tick (operator 33) | 34 | 32 | 28 |
| ... jaws told to close within the plan (operator 2 of 49) | 0 | 1 | 4 |
| ... where it ends, open: mm from the block (operator 12.7) | 17.4 | 16.6 | 18.7 |
| ... on the four held-out real frames: mm from the block (operator 13, 4, 18, 31) | 50, 88, 44, 87 | 8, 41, 20, 5 | 30, 48, 38, 42 |

**Reading.**
- Sim copies of the demonstrations at turned places make the policy better in the sim where no
  demonstration is: 31 to 42 of 49 over the reset area in the offline evaluator, 70 to 80 % in the ROS
  sim, and the gain is where T8 was weakest (the strip by the bowl, and places far from a demonstration).
  At the demonstrated places nothing changes.
- On real frames T10 is no better than T8 by the measures that need no arm, and on the four held-out
  real first frames its first reach ends farther from the block (30 to 48 mm against 5 to 41 mm; T7 44
  to 88 mm). The real frames are a smaller share of what T10 was trained on. Four frames; which of T8
  and T10 does better on the arm is a question for the bench. *(Withdrawn in E27: over four training
  runs each, the first reach on these frames ends 37 mm from the block for T8 and 27 mm for T10; the
  difference above was between two single runs.)*

**Not done / open.**
- T8 and T10 on the real arm (prepared, not run: `~/claude-scratch/policy_real_run.sh <run> <tag> [trials]`,
  the T7 procedure with the checkpoint as an argument).
- T10 with the real frames kept at T8's share of each batch: would say whether the small loss on real
  frames comes from the share. Not run. *(E27, T11: run twice, no different from T10.)*
- A turn keeps the block's distance from the pan axis: places nearer to or farther from the base than
  any demonstration are not covered, and nothing here says whether a place seen only in the sim is
  learnt for the real arm. *(E27, T12 and T13: in part, by the measures on real frames.)*
- One training run per condition, unseeded. *(E27: three more runs of T8 and of T10.)*

## E27. Repeat runs of T8 and T10; real frames at T8's share (T11); the strip by the bowl left out of the real set, with and without sim copies there (T12, T13) (10 Dec 2026)

Daniel away from the bench; nothing was run on the arm. E25 and E26 rest on one unseeded training run
per condition. Three questions, all answered with training on Modal and scoring on the Windows machine:
how much does the same recipe vary from run to run; does T10's smaller share of real frames cost it
anything on real pictures; and does a sim episode at a block place teach the policy that place for real
pictures.

**Trainer** (`tools/training/train_act.py`, commit 4e58e3c): `--hold repo=episodes` (more held-out
episodes, scored with the every-tenth ones), `--drop repo=episodes` (neither trained on nor scored),
`--dataset_weights a,b,c` (the share of the training draws taken from each dataset, drawn with
replacement; default as before, by frame count). The training metadata records the held-out and dropped
episodes and the frames and share per dataset. Checked with 12 steps locally.
`tools/analysis/heldout_error.py --per-episode` scores each episode on its own.

**Runs.** Fourteen, the T7 recipe as T8 and T10 (Modal H100, frame cache, batch 8, lr 1e-5, 80,000
steps), with `--seed 1`, `2` or `3`: runs with the same seed start from the same weights. About 20
steps/s, 70 to 80 min each with the frame cache. Checkpoints `outputs/train/<run>/final` on the Windows
machine and the Modal volume; T10 seed 3 also on the desktop.

| name | datasets | options | runs (`real_sim_twin...`) | final loss |
|---|---|---|---|---|
| T8, repeated | real, twins | | `_v0_b8_T8b` (seed 1), `_v0_b8_T8_s2`, `_v0_b8_T8_s3` | 0.045 to 0.046 |
| T10, repeated | real, twins, turned | | `_turned_v0_b8_T10b` (seed 1), `_T10_s2`, `_T10_s3` | 0.051 |
| T11 | as T10 | `--dataset_weights 0.560,0.095,0.345`: real frames 56 % of the draws as in T8 (T10: 21.6 %) | `_turned_v0_b8_T11_real56` (seed 1), `_T11_real56_s2` | 0.050 to 0.052 |
| T12 | as T10 | `--hold` the real episodes 10, 14, 17, 19, 23, 26, 27, 39, 40, 45 | `_turned_v0_b8_T12_strip_sim` (seed 1), `_s2`, `_s3` | 0.049 to 0.050 |
| T13 | as T10 | the same `--hold`, and `--drop` twins 13, 22, 33 and turned 48, 50, 51, 73, 83, 84, 96, 97, 98, 110, 117, 118, 121, 133, 137, 142 | `_turned_v0_b8_T13_strip_none` (seed 1), `_s2`, `_s3` | 0.048 to 0.050 |

**Scoring** (`outputs/sim_t11/eval.sh <tag> <run>`, collated by `analyse.py`, figures by `plot.py`; not
in git). In the sim, the offline evaluator as E25 (bench look, driver limits, a look per 100 actions): the
49 demonstrated places, near them (10 mm, 10 deg), 49 places in the reset area, and two new sets, the
**strip box** (49 places at x 0.22 to 0.36, y -0.05 to 0.03, seed 0) and the ten real strip starts. On
real frames: the held-out action error (`heldout_error.py`) and where the first plan from a real first
frame ends (`first_chunk_aim.py`). About 7 min a run.

### 1. The same recipe again

In the bowl of 49; figure `outputs/sim_t11/e27_repeats.png`.

| policy | run | demonstrated places | near them | reset area | strip box | action error, real held-out episodes (deg) | first reach on the four held-out real first frames ends (mm from the block) |
|---|---|---|---|---|---|---|---|
| T8 | unseeded (E25) | 43 | 39 | 31 | 14 | 10.2 | 19 |
| | seed 1 | 40 | 42 | 26 | 15 | 10.7 | 50 |
| | seed 2 | 43 | 39 | 35 | 11 | 10.9 | 34 |
| | seed 3 | 44 | 44 | 24 | 9 | 10.7 | 44 |
| T10 | unseeded (E26) | 42 | 43 | 42 | 32 | 10.8 | 39 |
| | seed 1 | 45 | 43 | 43 | 27 | 10.4 | 24 |
| | seed 2 | 41 | 44 | 37 | 29 | 10.3 | 23 |
| | seed 3 | 45 | 42 | 44 | 37 | 10.4 | 21 |
| T11 | seed 1 | 43 | 41 | 38 | 29 | 9.0 | 32 |
| | seed 2 | 43 | 47 | 40 | 28 | 10.6 | 25 |

- **Run to run, the same recipe gives 24 to 35 of 49 over the reset area (T8) and 37 to 44 (T10)**; at the
  demonstrated places 40 to 44 and 41 to 45. A difference of fewer than about ten blocks of 49 between
  two single runs in the reset area is within that. This covers single-run comparisons made earlier
  (E25: T8 against T9, the 20,000-step checkpoints).
- **T10 over T8 away from the demonstrations holds in every run:** reset area 41.5 against 29.0 on
  average, each T10 run above each T8 run (Mann-Whitney p = 0.029, the smallest that four against four
  can give); place by place T10 delivers in more of its runs at 30 places and in fewer at 2 (Wilcoxon
  p = 3e-6). Strip box 31.2 against 12.2 (higher at 37 places, lower at 5).
- At and near the demonstrated places the two are the same (42.5 and 43.2; 41.0 and 43.0).
- **On real frames the two are the same.** Held-out action error 10.2 to 10.9 deg for T8 and 10.3 to
  10.8 for T10. The first reach on the four held-out real frames ends 19, 50, 34, 44 mm from the block
  for the four T8 runs and 39, 24, 23, 21 mm for T10: E26 compared the two unseeded runs (19 against 39)
  and read T10 as worse; that is withdrawn.
- **T11 is no different from T10** on any measure (two runs): the share of real frames in a batch,
  between 22 and 56 %, does not matter here.

### 2. Does a sim episode at a place teach that place for real pictures?

**Design.** The strip next to the bowl (block y below 0.03 m) holds ten of the 49 real demonstrations:
episodes 10, 14, 17, 19, 23, 26, 27, 39, 40, 45 (19 and 39 are held out of every run anyway). Both
conditions train without those ten. T12 keeps the sim episodes whose block starts in the strip (3
twins and 16 turned copies in training); T13 drops those too, so it has nothing at all there. Everything
else is T10's data. The test is on the ten real strip episodes, which neither has seen. From each test
place the nearest sim episode in the strip is 0 to 69 mm away and the nearest real demonstration left
in training 36 to 250 mm (list `outputs/sim_t11/strip.json`). Figure `outputs/sim_t11/e27_strip.png`.

| | T13: nothing in the strip | T12: sim copies in the strip | T10: real demonstrations and sim copies there | T8 |
|---|---|---|---|---|
| runs | 3 | 3 | 4 | 4 |
| sim, strip box (of 49) | 6, 14, 9 | 30, 28, 33 | 32, 27, 29, 37 | 14, 15, 11, 9 |
| sim, the ten real strip starts (of 10) | 0, 2, 1 | 4, 6, 5 | 6, 8, 6, 7 | 8, 7, 7, 7 |
| sim, reset area (of 49) | 33, 37, 37 | 45, 40, 44 | 42, 43, 37, 44 | 31, 26, 35, 24 |
| sim, demonstrated places outside the strip (of 39) | 34, 37, 37 | 34, 33, 38 | 37, 37, 35, 37 | 36, 36, 36, 37 |
| **real**, first reach on the ten strip first frames ends (mm from the block, mean) | 127, 128, 124 | 46, 85, 45 | 23, 17, 17, 17 | 17, 26, 23, 26 |
| **real**, action error on the ten strip episodes (deg, mean) | 15.0, 15.6, 15.3 | 11.2, 11.6, 11.9 | 3.9 (trained on 8 of them) | 3.5 (the same) |

Per real strip episode, mean over the runs (the operator had the jaws 8, 10, 9, 4, 16, 7, 22, 31, 18,
20 mm from the block at the same tick):

| real episode | 10 | 14 | 17 | 19 | 23 | 26 | 27 | 39 | 40 | 45 |
|---|---|---|---|---|---|---|---|---|---|---|
| block (x, y) m | 0.19, -0.03 | 0.11, -0.14 | 0.37, 0.03 | 0.29, 0.00 | 0.32, -0.03 | 0.33, 0.01 | 0.36, -0.05 | 0.25, 0.03 | 0.27, 0.02 | 0.10, -0.14 |
| nearest sim episode in the strip (mm) | 69 | 0 | 41 | 4 | 15 | 0 | 45 | 16 | 0 | 6 |
| nearest real demonstration left (mm) | 113 | 244 | 39 | 51 | 80 | 36 | 96 | 37 | 38 | 250 |
| first reach, T13 (mm) | 104 | 281 | 95 | 73 | 145 | 36 | 162 | 53 | 49 | 264 |
| first reach, T12 (mm) | 61 | 74 | 75 | 22 | 104 | 24 | 82 | 23 | 25 | 98 |
| first reach, T10 (mm) | 16 | 18 | 20 | 22 | 15 | 15 | 11 | 27 | 20 | 21 |
| action error, T13 (deg) | 18.0 | 23.8 | 12.8 | 13.5 | 22.1 | 6.0 | 18.3 | 6.9 | 5.5 | 26.3 |
| action error, T12 (deg) | 14.2 | 9.0 | 12.1 | 14.7 | 21.5 | 5.6 | 14.0 | 6.4 | 4.4 | 13.7 |

- **Sim episodes at a place carry over to real pictures of that place, in part.** With them the first
  reach planned from a real picture ends 59 mm from the block instead of 126 mm: closer at all ten
  episodes (exact paired test p = 0.002) and in each of the three seeds (46 against 127, 85 against 128,
  45 against 124 mm). The action error over the whole episode falls from 15.3 to 11.6 deg, lower at nine
  of ten (p = 0.023).
- **Real demonstrations there do much better:** 19 mm and 3.9 deg for T10, which trained on eight of the
  ten. At the two that no run trained on (19 and 39) T12 ends 22 and 23 mm from the block, T10 22 and
  27 mm, T13 73 and 53 mm: where real demonstrations remain within about 50 mm, the sim copies bring an
  unseen real place to T10's level.
- By how far the real data is: for the five episodes with a real demonstration left within 52 mm the
  first reach ends 34 mm (sim copies) against 61 mm (nothing); for the five farther ones (80 to 250 mm)
  84 against 191 mm. The action error differs only for the farther ones (14.5 against 21.7 deg; 8.6
  against 8.9 for the nearer).
- One seed of the three (seed 2) hardly carries the two places by the base (episodes 14 and 45: 204 and
  213 mm, against 292 and 242 mm without sim copies) where the other two seeds end 7 to 57 mm from the
  block.
- **In the sim the copies do the whole job:** strip box 30 of 49 with them, 10 without, 31 for T10 with
  the real demonstrations as well. The real demonstrations of the strip add nothing in the sim to what
  the sim copies give.
- 59 mm is not a grasp (the jaws have to end within about 15 mm), and neither measure is a closed-loop
  trial: what T12 would do on the arm at those places is not known.

**Not done / open.**
- Nothing on the arm. The checkpoints to take there: T10 seed 3
  (`real_sim_twin_turned_v0_b8_T10_s3`, on the desktop: 45, 42, 44 and 37 in the sim, first reach on
  held-out real frames 21 mm) and T8 (`real_sim_twin_v0_b8_T8`) as the comparison.
- One region, at the edge of the demonstrated area, and the one where the sim replays of the real
  episodes most often fail (six of its ten do not deliver, E25). A region in the middle was not tried.
- 19 sim episodes in the strip. Whether more copies there close the gap to real demonstrations was not
  tried.
- The measures on real frames are open loop. The strip experiment says that sim copies move the policy's
  plan on real pictures in the right direction; it does not say the arm would pick the block up.

## E28. T10 and T8 on the real arm with nobody at the bench: five trials, then the block out of reach (10 Dec 2026, 14:15-15:00)

**Question.** Do T8 and T10 put the block in the bowl on the real arm, at the same block places, and how
does that compare with the sim at those places? And can the whole run be done with nobody at the bench,
the scripted expert putting the block back between trials (Daniel, 10 Dec: "can you reset the block
yourself, if the reset fails improve it")?

**Answer so far.** The procedure runs: five policy trials were done hands-free. The comparison is not
answered: T10 (seed 3) 1 of 3, T8 1 of 2. In its third trial T10 had the block in its jaws and lost
it; the block came to rest 0.59 m from the base, outside the overhead picture and out of the arm's
reach. The run stopped there, as it should, and waits for the block to be put back by
hand.

**Procedure** (`tools/policy_eval_places.sh <tag> "<x,y,yaw;...>" <name>=<checkpoint> ...`, commits
51052d8, 428af64, b1bcb8c and this entry's). Per block place and policy, the order of the policies
alternating from place to place: the expert puts the block at the place (`reset_to`, below); the teleop
relay takes the follower to the leader's rest pose, where the demonstrations start; the block has to lie
still on the table (two overhead looks within 5 mm); relay off; the policy runs for 450 ticks; relay on;
the overhead picture is scored as in E22 (block no longer on the table and the bowl's bright blob
larger by 300 px or more). It says "keep clear" before the first move and "hands clear" before each
policy run. Block places: twelve of the 49 places of the sim's reset-area set (E23) that the expert can
reach, at least 0.17 m from the bowl's centre and 0.07 m from the resting jaws
(`outputs/sim_t11/real_places.txt`); in the sim T8 delivers at 10 of the twelve and T10 seed 3 at all
twelve.

**The expert's part, new on 10 Dec.**

- `reset_to:=[x, y, yaw_deg]`: the reset puts the block at a given place and heading instead of a random
  one. A place out of reach at carry height (0.15 m; 16 of the 49 are) is approached lower, down to
  0.115 m.
- `reset_lead` (0.028 m): the fixed jaw's tip is sent that far short of the place along the jaw heading,
  since the block's middle lies ahead of the tip. Before it the first two put-downs landed 26 and 32 mm
  past the place along the jaws.
- First use on the arm, by itself: table to bowl in 38 s, bowl to table in 30 s.

**The trials** (block places as the overhead camera found them before the policy started).

| trial | policy | place asked for (x, y, yaw) | block lay at | from its place | real arm | sim, same policy, block where it really lay |
|---|---|---|---|---|---|---|
| test | T10 s3 | 0.249, 0.132, 16 | 0.251, 0.164, 25 | 32 mm (before `reset_lead`) | no: at tick 450 the arm was still on its way, jaws open; block untouched | in the bowl |
| 1 | T10 s3 | 0.253, 0.017, -165 | 0.281, 0.024, 30 | 28 mm | **in the bowl** | in the bowl |
| 2 | T8 | 0.253, 0.017, -165 | 0.262, 0.017, 30 | 9 mm | no: block pushed 5 cm, to (0.304, -0.012) | no: block pushed 3 cm, to (0.266, -0.011) |
| 3 | T8 | 0.172, 0.153, 149 | 0.172, 0.158, -31 | 5 mm | **in the bowl** | in the bowl |
| 4 | T10 s3 | 0.172, 0.153, 149 | 0.153, 0.167, -32 | 24 mm | no: block lost out of the jaws, gone from the picture | in the bowl |

Sim: the offline evaluator with the bench look and the driver limits, one trial per place
(`sim_policy_eval.py --at`, `outputs/sim_t11/T8_e28_at.csv`, `T10s3_e28_at.csv`). Real and sim agree in
three of the five, among them T8's one failure, which is the same failure in both: the block pushed a
few centimetres towards the bowl and not picked up. T10's two real failures are deliveries in the sim.
Five trials say nothing about T10 against T8, nor about how often the sim and the arm agree.

**The put-down misses its place by up to 3 cm, along the block's length.** With `reset_lead` the four
put-downs ended 28, 9, 5 and 24 mm from the place. Split along and across the jaw heading: along the
jaws 0 to 4 mm; across them, which is along the block's long side, 29, 9, 3 and 24 mm, to either side.
The block is 64 mm long and the jaws hold it wherever along that length the pick in the bowl happened
to close (the in-bowl estimate is the roughest the expert has); it is put down off by that much. For a paired comparison both policies should meet the block at nearly the
same place; the two trials at each place above differed by 20 and 21 mm.

**The lost block.** Trial 4, T10 with the block at (0.153, 0.167): at tick 150 the jaws were closed on
it (0.106 rad; the expert's own grasps of this block read 0.09 to 0.15, shut on nothing -0.15) with the
model's jaw tip at (0.114, 0.148, 0.024). By tick 300 the arm was back at the rest pose with the jaws
shut on nothing, the bowl empty and no block in the overhead picture. The policy's log has the pose
every five seconds only and the trial was not filmed, so how the block left the jaws was not seen. The
wrist camera, panned around the bench from 0.29 m up, found the block on the mat at (0.53, -0.32), seen
from four pan angles within 2 cm: 0.35 m past the bowl, 0.59 m from the base. The overhead picture
ends at about x = 0.44 m; the model's jaw tip reaches the table out to 0.375 m from the pan axis at the
expert's pitch and to 0.43 m at any pitch.

**What was added because of this run** (commit of this entry).

- *Table to place in one step.* `move_block:=true` with `reset_to`: an episode puts the block down at
  the place instead of in the bowl (the put-down is now one routine, shared with the reset). Picked off
  the table the block is held by its middle. In the sim (own ROS domain): three moves to
  (0.249, 0.132, 16 deg) ended at (0.261, 0.138), (0.261, 0.140) and (0.258, 0.139), 12 to 14 mm from
  the place and within 3 mm of each other, nearly all of it across the jaws; block yaw -1, 16 and 17
  deg. The reset out of the bowl, run again in the sim after the change: 7 mm from its place. **Not yet
  run on the real arm.**
- *Put-downs are checked.* `policy_eval_places.sh` looks after every put-down and repeats it, up to
  three in all, until the block lies within `TOL_MM` (10) of its place: from the table by a move, out
  of the bowl by the reset; a move that still misses is repeated aimed off by its own miss. A block
  left on the table by the trial before no longer goes by way of the bowl. Every put-down is a row of
  `placements.csv` (where it was aimed, where the block lay), so a constant offset of the move on the
  real arm can be read off and made a parameter. **Not yet run on the real arm.**
- *Every trial is filmed from overhead* (`tools/topic_video.py`, 10 frames a second,
  `<prefix>_trial.mp4`). Tried on the arm: 118 frames in 12 s.
- *A lost block is looked for* (`tools/look_around.py`): nine wrist pictures from 0.29 m up, pale
  block-sized blobs put on the table plane, places seen from several pan angles listed with their
  distance from the base. On the arm, with the block where it had come to rest:
  "seen 4 times at (0.532, -0.324), 0.59 m from the base: OUT OF REACH"; eleven other pale things were
  each seen from one angle only. The evaluation calls it when the overhead camera finds the block
  neither on the table nor in the bowl, carries on if the block then shows (it lay under the arm) and
  otherwise stops with the place in its log.

**Not done / open.**

- The comparison itself: 22 of the 24 planned trials. It needs the block put back on the mat by hand,
  anywhere in the overhead picture.
- The move, the checked put-down and the stop on a lost block have not run together on the arm.
- Nothing stops a block that leaves the jaws from ending out of the arm's reach again: the mat is larger than the reach and
  has no edge. A low rim around the reachable part of the mat would keep the block in, and would also
  be in the overhead and wrist pictures, which the policies were not trained with: Daniel's to decide.
- State at the end: follower parked, torque off; no relay, policy, expert or sim running.

## E29. T8 and T10 seed 3 on the real arm, hands-free: 22 trials at eleven places, and the sim at the same spots (10 Dec 2026, 15:30-17:05)

**Question.** E28's, with the run carried through: do T8 and T10 put the block in the bowl on the real
arm, and does the sim say the same when the block lies where it really lay?

**Answer.** Not a clean one. The reset keeps whichever face of the block is up, the policies' drops into
the bowl turn it over about half the time, and 16 of the 29 trials that count started with the block
hollow side up, which 2 of the 49 demonstrations show (found at 18:30, see "Which face is up" below).
Studs up: T8 2 of 5 on the arm (sim at the same spots 4), T10 seed 3 3 of 8 (sim 8), none of 4 on the
side away from the bowl. Both faces together: T8 7 of 14 (sim 8), T10 seed 3 6 of 15 (sim 14), none of
7 on the far side. Every failure filmed is a missed grasp, with either face up. Why the grasps miss, and
whether the far side is T10, its seed or the day, is not known. **The tables and tests below count
both faces unless they say otherwise.**

**Runs.** `tools/policy_eval_places.sh` as in E28, the twelve places of `outputs/sim_t11/real_places.txt`,
T10 seed 3 and T8 at each, 450 ticks, every trial filmed from overhead.

| run | what happened |
|---|---|
| e28, 15:34 | One trial. T10 picked the block up, carried it over the bowl, did not let go, carried it back and dropped it beside the base at about (0.04, -0.10) (film). The detector's workspace starts at x = 0.10 m: block not found, run stopped. Daniel put the block back. |
| e28b, 16:09 | Two trials, the expert correcting its put-downs (below): 13 minutes for two placements. T8 left the block under the resting gripper; the relay, switched on after the trial, shut the jaws on it and it left the overhead picture inside the gripper. Run stopped; the arm put the block down itself. |
| e28c, 16:24-17:03 | 22 trials at places 1 to 11, 1.8 minutes a trial with the placing. Stopped at place 12: T8 had left the block on its side, the expert's pick closed on air and the block ended at (0.097, 0.05), 0.11 m from the pan axis, where the expert has no hover pose (IK 31 mm out). |

**What was changed between the runs** (commit 5e76c98).

- *Arm home, gripper open, before every look and after every trial* (`tools/look_around.py --home`). At
  the rest pose the gripper hides a block lying under it, and closing on it carries it off.
- *The put-down no longer pushes the block.* After opening, the expert used to step 12 mm towards the
  moving jaw before lifting (`release_step`), which took the block along by its top: at place 1 the
  block landed 24 mm on in x and turned 16 to 23 deg, four times running. Now the fixed jaw backs off
  6 mm (`put_step`), and `reset_lead` is the half width of the block, 16 mm. In e28c the block's yaw is
  within 7 deg of the one asked for after all 19 put-downs that a trial was run from.
- *Corrected put-downs are off* (`place_tol`, `CORRECT=1` to turn on). The expert looked after a
  put-down, picked the block up again where the jaws let go and set it down shifted by the miss. In the
  sim four of four ended 1 to 6 mm from the place. On the arm, at place 1: 25 -> 12 -> 13 mm, 12 -> 23
  -> 15, 27 -> 10 -> 41, 24 -> 4; later, with the new put-down, 12 -> 32 and once the second grasp
  closed on air. A first correction usually helps, the block is not reliably where the jaws left it, and
  a placement took three to four minutes. Cause not found.
- *One put-down per trial, a second if the block lies more than 30 mm off* (`TOL_MM`). Where the block
  really lay goes into `trials.csv`, and the sim is run there.
- `kinematics.ik` also starts from seeds with the pan joint on the correct side beside the base (the
  pan joint turns against the azimuth; the usual seeds do not cross over).

**How well the block is placed** (e28c, the 20 trials run with the block within 30 mm of its place: 19
put-downs, and one failed pick that left it 25 mm off; two more trials ran with the block elsewhere,
after the expert's pick failed). 8 to 30 mm from the place, median 18. The
miss has a constant part: +10 mm in x and +11 mm in y on average, which is 15 mm away from the base
along the radius (sd 8 mm); about that mean the placements scatter by 11 mm (median). A constant 15 mm
inward would about halve the miss: not applied. The two policies met the block 3 to 37 mm apart at
the same place (median 16 mm, place 5 left out).

**The expert's own picks in e28c.** Off the table 15: five ended "closed on air" after its two retries,
two more needed a retry. Out of the bowl 10: two failed, one needed a retry. E3 had the same kind of
misses (10 in-bowl grasps closed on air in 20 episodes). Most of these were not air: see the next
paragraph.

**A block on its side is held at a gripper reading of -0.02 rad, which the expert took for air, and the
overhead detector can take it for upright** (found at 17:45, on the control run below). The gripper's
readings at every closing the expert called "on air" in e28c and the control run fall in two groups:
eight at -0.144 to -0.153 rad (shut on nothing) and fourteen at -0.010 to -0.030; real grasps across
the block's 32 mm read 0.088 to 0.139 (twelve). Direct check: with the block on its side in the bowl
(overhead close-up) and the threshold lowered (`closed_on_air:=-0.08`), the reset lifted it out at
-0.021 rad and put it down 6 mm from its place, still on its side. So at -0.02 the jaws hold the block
by its 19 mm side. The expert let go each time, shifted 12 mm and tried again. And the overhead detector
called that block upright on the table (1283 px, 32 mm across: seen at a slant its side face and studs
widen the blob), as it did at place 5 (1301 and 1325 px); it got it right at place 12 and before the
T10 trial at place 5 (533 and 760 px, 19 mm across). The blocks before all other trials of e28c measure
1430 to 1619 px and were put down from a 32 mm grasp, so they stood upright: 21 of the 22 trials count. The wrist camera's estimate of the block lay 7 to 27 mm
from the overhead one at the first look (10th to 90th percentile, median 12 mm, the day's 26 looks) and was ignored above 15 mm; the few
logs kept from 4 and 8 Dec show 30 to 60 mm, so this is not new today.

**Which face is up** (found on the control run, 18:30). After a move on which the block had been
gripped by its thin side it lay hollow side up, three tubes showing, and the detector called it
upright: the footprint is the same. Close-ups of the block in the picture before every trial of the
day, and of the first frame of every demonstration:

- demonstrations: studs up in 47 of 49, hollow side up in 2 (episodes 24 and 25);
- trials: studs up 13, hollow side up 16, on its side 1 (left out above).

| policy | studs up: real | sim, same spots | far side, real | hollow side up: real | sim, same spots | far side, real |
|---|---|---|---|---|---|---|
| T8 | 2 of 5 | 4 | 2 of 4 | 5 of 9 | 4 | 1 of 2 |
| T10 seed 3 | 3 of 8 | 8 | 0 of 4 | 3 of 7 | 6 | 0 of 3 |

Neither policy does visibly worse with the hollow side up, but those trials are not the task the
policies were trained on, and the sim trials beside them had the block studs up. In e28c's table below,
hollow side up were: T8 at places 1 and 5 to 10, T10 seed 3 at places 4 and 7 to 10; of the earlier
trials, E28's test and trials 1 to 3 (`all_trials.csv`, column `face_up`).

*A detector for the face* (`perception.block_face`, `block_face_model.py`): the block cut out along its
fitted rectangle, turned level, averaged with itself turned half round, the shading taken off, and
scored along the direction between the average studs-up and the average hollow-up block. On the 61
studs-up and 24 hollow-up blocks of the demonstrations and of today, leaving each out in turn, none
falls on the wrong side (nearest 0.11 from the middle; medians 0.37 and 0.40). Scores 0.13 to 0.66 and
-0.54 to -0.16; a block on its side that the size test misses scores -0.07 to 0.10 and is reported as
unclear.

*Turning the block over: no sure way yet.* The expert's own delivery drops the block into the bowl from
14 cm. Eight times dropped, taken out again and put on the table: studs up 4, hollow side up 2, on its
side 2; all eight drops landed in the bowl and all eight came out again (two held by the thin side). On
the first rerun that relied on it (18:09) seven drops in a row gave hollow, hollow, hollow, side, hollow,
side, studs: eight minutes for one placement, and the run was stopped. Over the 15 drops the block came
out studs up 5 times; a flat block mostly lands as it was held. So the evaluation gives a hollow-up
block one more drop and then runs the trial as it lies, with the face recorded; a block on its side is
dropped until it lies flat.

**The trials of e28c** (yes = block in the bowl; sim = the same policy in the offline evaluator, bench
look, driver limits, block at the spot and heading the overhead camera found on the arm).

| place | asked for (x, y, yaw) | T8: block lay at | T8 real / sim | T10 s3: block lay at | T10 s3 real / sim |
|---|---|---|---|---|---|
| 1 | 0.253, 0.017, -165 | 0.292, 0.017, 15 (39 mm off) | no / no | 0.256, 0.010, 17 | **yes** / yes |
| 2 | 0.172, 0.153, 149 | 0.181, 0.161, -30 | **yes** / no | 0.175, 0.181, -26 | no / yes |
| 3 | 0.249, 0.132, 16 | 0.240, 0.157, 0 | no / yes | 0.268, 0.143, 15 | no / yes |
| 4 | 0.193, 0.166, 15 | 0.193, 0.175, 17 | **yes** / yes | 0.195, 0.177, 15 | no / yes |
| 5 | 0.250, 0.046, 179 | 0.270, 0.056, -4 | **yes** / yes | 0.213, 0.222, -23 (not placed, and on its side: not counted) | (no / yes) |
| 6 | 0.260, 0.047, -131 | 0.284, 0.057, 49 | **yes** / no | 0.279, 0.048, 44 | **yes** / yes |
| 7 | 0.264, 0.081, -68 | 0.280, 0.087, -69 | **yes** / no | 0.267, 0.100, -71 | **yes** / no |
| 8 | 0.233, 0.172, 156 | 0.224, 0.195, -24 | no / yes | 0.234, 0.189, -22 | no / yes |
| 9 | 0.247, 0.035, -39 | 0.251, 0.045, -37 | no / yes | 0.263, 0.043, -36 | **yes** / yes |
| 10 | 0.286, 0.007, 44 | 0.314, 0.012, 43 | **yes** / no | 0.301, 0.006, 42 | no / yes |
| 11 | 0.181, 0.158, 103 | 0.197, 0.159, -84 | no / yes | 0.196, 0.184, -82 | no / yes |
| | | | 6 of 11 / 6 | | 4 of 10 / 9 |

The score from the overhead picture, taken with the arm at home, agrees with the last frame of each
film (bowl blob 1188 to 3405 px in the ten successes, 0 in the twelve failures). At the ten
places where both trials count: both delivered at 2, T8 alone at 3, T10 alone at 2, neither at 3.

**All trials of the day** (21 of these 22, E28's five and the three of e28 and e28b; figure
`outputs/sim_t11/e28/e29_real_vs_sim.png`, table `all_trials.csv`, script `plot_e28.py`).

| policy | real arm | sim, same spots | both | real only | sim only | neither | real, y < 0.12 m | real, y >= 0.12 m | sim, y >= 0.12 m |
|---|---|---|---|---|---|---|---|---|---|
| T8 | 7 of 14 | 8 | 3 | 4 | 5 | 2 | 4 of 8 | 3 of 6 | 5 of 6 |
| T10 seed 3 | 6 of 15 | 14 | 5 | 1 | 9 | 0 | 6 of 8 | 0 of 7 | 7 of 7 |

- **T10 seed 3, real against sim:** 9 trials the sim delivers and the arm does not, 1 the other way
  (exact McNemar p = 0.021). T8: 5 and 4.
- **T10 seed 3 by side:** 0 of 7 against 6 of 8 (Fisher p = 0.007). The split at y = 0.12 m was chosen
  after seeing the map, so the p-value flatters it; the seven failures are seven different spots in
  three runs. 23 of the 49 real demonstrations have the block on that side.
- **T10 seed 3 against T8:** over all trials 6 of 15 against 7 of 14 (p = 0.72); on the far side 0 of 7
  against 3 of 6 (p = 0.07). Not shown that the sim copies hurt on the arm; shown that they did not help.
- **The sim does not say which trial succeeds:** same outcome in 10 of 29. E23 found the outcome fixed
  by the place within the sim; it does not carry over to the arm.

**How the trials fail** (film strips of the 11 failures of e28c that count, `fails_T10s3.png`, `fails_T8.png` in
the run directory). The same in all: the arm is at the block within 6 s, moves on to the bowl at about
10 s with the block still on the table, comes back to the block, and in most goes to the bowl a second
time before tick 450. The block moved 0 to 14 mm in seven of the eleven failures, 35 to 102 mm in the
other four, and T8 left it lying on its side twice (places 8 and 11). No trial failed by not reaching the
block or by missing the bowl. From overhead it cannot be told whether the jaws shut beside the block,
above it, or on it and lost it, and the policy's log has the pose only every 5 s.

**Checked and ruled out.** Light: the bare mat in today's overhead pictures has the colour of the
demonstrations' (median R, G, B 46 to 48, 41, 36 against 48, 42, 37 in 60 frames of the real set). The
bowl stayed where it stood (within 1 mm of (0.261, -0.183) at each of the expert's 18 looks in e28c). Not checked: the wrist camera's picture against
the demonstrations', and whether the arm stands where it stood on 8 Dec at the same joint readings.

**Not done / open.**

- Place 12 (the block ended out of the expert's reach beside the base). A block beside the base stopped
  two of the three runs. Written since: the expert grips it low and draws it outward before lifting
  (`fetch_close`, commit ae3dd4b); from 0.11 to 0.12 m off the pan axis four of four in the sim, ending
  8 to 18 mm from the place. Not yet met on the arm.
- Why the grasps miss: the joint readings and commands of a trial at 30 Hz, so that where the jaws shut
  relative to the block can be laid beside the demonstrations' grasps at nearby places (same arm, same
  readings, no model needed).
- T7 (real episodes only) and another T10 seed at the same places by the same procedure, to tell T10
  from its seed and from the bench on the day. No real trial has been repeated at the same spot, except
  place 1: T10 seed 3 three of four, T8 none of three.
- The run again with the block studs up in every trial (the evaluation checks the face from 10 Dec
  evening on), with T7 and the first T10 run beside T8 and T10 seed 3.
- Control run begun at 17:28 (T7 and the first T10 training run, same places): T7 at place 1 in the bowl
  (studs up), T10 at place 1 in the bowl (hollow side up) and at place 2, on the far side, in the bowl
  (studs up); then the block landed on its side in the bowl, the reset let it go four times and the
  run was stopped.
- State at the end: follower parked, torque off; no relay, policy, expert or sim running.

## E30. Four policies at twelve places on the real arm, hands-free; where the jaws close against the demonstrations (10 Dec 2026, 18:21-20:16)

**Asked (Daniel):** "can you reset the block yourself, if the reset fails improve it?", and the open items
of E29: T7 and another T10 run beside T8 and T10 seed 3, the block's face known in every trial, and why
the grasps miss.

**Answer.** On the arm the four policies deliver about half the blocks that lie studs up (14 of 29; the
sim at the same spots 23 of 29) and none stands out. Every failure is a missed grasp and nothing else:
all 48 trials reached the block and closed the jaws there, every hold ended in the bowl, and whether a
closing takes the block follows from how far the jaws stand from where the demonstrations close them:
within 15 mm, 12 of 13; beyond 45 mm, none of 26. The policies' closings on the arm lie a median 36 mm
from that point, the demonstrations' own 7 mm, the same policies' in the sim 18 mm. The arm does what it
is told (8 mm between the commanded and the read jaws): it is the aim that is off.

**How.** `tools/policy_eval_places.sh` (commit cd1e7be) with the twelve places of
`outputs/sim_t11/real_places.txt`, each policy once at each place in rotating order: T7 (45 real
episodes), T8 (+ 36 sim twins), the first T10 run ("T10s1", + 130 turned sim copies) and T10 seed 3.
Before every trial the expert puts the block at the place, the arm goes home, the overhead picture gives
the block's place and face; a block on its side is dropped into the bowl again until it lies flat, one
lying hollow side up gets one more drop and the trial then runs as it lies. 450 ticks from the leader's
rest pose, filmed from overhead, joint readings and commands logged at 30 Hz. Nobody at the bench. Run
directory `~/claude-scratch/places_eval_e31_20261210_182055` (copy of the records, films and logs:
`outputs/sim_t11/e31/`). 48 trials in 115 min, 2.4 min a trial. Afterwards each policy in the offline sim
with the block where it lay (`sim_policy_eval.py --look bench --max-velocity 1.5 --max-lag 0.2 --at ...
--traj`; `outputs/sim_t11/e31/sim_<policy>.{csv,npz}`). Figures `outputs/sim_t11/e31/e30_real_vs_sim.png`
(`plot_e31.py`) and `outputs/closing_points/e30_closing_points.png`.

**The placements.** All 48 trials started with the block within 30 mm of the place asked (median 15 mm).
82 put-downs, 33 drops into the bowl to turn the block, 5 grasps of the expert on air (each made good by
the next try), no block lost, no stop. The drop is a poor way to turn the block: of 16 dropped hollow
side up, 3 came back studs up, 3 on their side and 10 hollow side up again. With the afternoon's 15, 10 of 48 drops
ended studs up. The face in the picture before each trial, looked at one by one (48 close-ups): studs up
29, hollow side up 19 (one of them the detector called "unclear"), none on its side.

**In the bowl** (real arm; sim = the same policy with the block at the same spot, always studs up):

| policy | real, all | sim, all | real, studs up | sim at those | real, hollow side up | real, y < 0.12 m | real, y >= 0.12 m |
|---|---|---|---|---|---|---|---|
| T7 | 8 of 12 | 6 | 2 of 5 | 3 | 6 of 7 | 4 of 6 | 4 of 6 |
| T8 | 7 of 12 | 9 | 4 of 8 | 5 | 3 of 4 | 4 of 6 | 3 of 6 |
| T10 first run | 5 of 12 | 10 | 4 of 9 | 8 | 1 of 3 | 4 of 6 | 1 of 6 |
| T10 seed 3 | 8 of 12 | 12 | 4 of 7 | 7 | 4 of 5 | 5 of 6 | 3 of 6 |
| all four | 28 of 48 | 37 | 14 of 29 | 23 | 14 of 19 | 17 of 24 | 11 of 24 |

- Studs up, real against sim trial by trial: 11 the sim delivers and the arm does not, 2 the other way
  (exact McNemar p = 0.022). Over all 48: 14 and 5 (p = 0.064).
- Between the policies on the arm nothing can be told: 2 of 5 to 4 of 7 studs up.
- Note of 11 Dec (E35): one of T7's hollow-side-up successes (place 9) was the script's doing. T7 held
  the block to the last tick and stood over the bowl; the home move opened the jaws. By the policy's
  own release T7 has 5 of 7 hollow side up and 7 of 12 in all, the four policies 13 of 19 and 27 of 48.
- Hollow side up the block was delivered more often than studs up (14 of 19 against 14 of 29, Fisher
  p = 0.13): it offers holds the studs-up block does not (below). T7's 8 of 12 are 6 of 7 hollow side
  up and 2 of 5 studs up.
- By place: all four delivered at places 1, 5 and 6; none at place 8 (0.24, 0.19) nor at place 10
  (0.30, 0.01); one of four at place 4. The sim delivers 4 of 4 at places 8 and 4, 2 of 4 at place 10.
- T10 seed 3 on the side away from the bowl: 3 of 6 here, after 0 of 7 in E29. Over both runs 3 of 13
  against 11 of 14 near the bowl.

**Where the jaws close** (`tools/analysis/closing_points.py`, `closing_points_plot.py`; CSVs in
`outputs/closing_points/`). A closing: the gripper's reading falls at least 0.15 rad from where it stood
open and comes to rest, with the fixed jaw's tip below 6 cm and within 9 cm of the block. At that tick,
from the joint readings through the arm model: where the block's middle lies as seen from the gripper,
sideways and along the opening (the room between the fixed jaw and the block's near face). The block is
taken as it lay before the arm came: the first frame of a demonstration; in a trial the overhead film, the
block as last seen a second or more before the closing (the arm hides it for the last 2 to 3 s); in the sim
the block 2 s before. The same model serves demonstrations, trials and sim, so its error against the arm
drops out between demonstrations and trials. What the jaws hold is read from the gripper half a second
later (real: across the 32 mm 0.06 to 0.2 rad, "thin" about -0.02, "rim" -0.12 to -0.13, nothing -0.144
to -0.153; sim: whether the block rises).

Checks of the measurement: the 49 demonstrations give one closing each, all on the block. Film and joint
log are lined up by their lengths (both recorders stop together); the best match of picture change and
joint speed agrees within 0.13 s in all 48 trials (lining them up on the first motion was up to 0.7 s
out and is not used). A sighting of the block counts only if a neighbouring frame has it at the same
place: single frames with the arm over the mat gave blocks 15 cm away. On the arm the count closes: 28
closings on the block, 28 trials in the bowl.

| | closings at the block | on the block | first closing on the block | from the demonstrations' middle, median (mm) | within 20 mm |
|---|---|---|---|---|---|
| demonstrations | 49 | 49 | 49 of 49 | 6.9 (furthest 17.9) | 49 |
| real, T7 | 17 | 8 | 7 of 12 | 35.5 | 5 |
| real, T8 | 18 | 7 | 5 of 12 | 31.8 | 5 |
| real, T10 first run | 22 | 5 | 2 of 12 | 43.9 | 3 |
| real, T10 seed 3 | 15 | 8 | 8 of 12 | 29.4 | 3 |
| real, all four | 72 | 28 | 22 of 48 | 36.0 | 16 |
| sim, T7 | 13 | 10 | 9 of 11 | 17.0 | 9 |
| sim, T8 | 17 | 11 | 8 of 12 | 28.9 | 4 |
| sim, T10 first run | 13 | 12 | 12 of 12 | 17.5 | 7 |
| sim, T10 seed 3 | 13 | 12 | 11 of 12 | 9.7 | 11 |
| sim, all four | 56 | 45 | 40 of 47 | 17.7 | 31 |

| distance from the demonstrations' middle | real: on the block | sim: on the block |
|---|---|---|
| under 15 mm | 12 of 13 | 20 of 20 |
| 15 to 30 mm | 10 of 16 | 17 of 20 |
| 30 to 45 mm | 6 of 17 | 8 of 14 |
| over 45 mm | 0 of 26 | 0 of 2 |

- **A trial is decided by its closings.** The first closing took the block in 22 of the 48 trials and
  all 22 ended in the bowl; of the 26 that began with a miss, 6 took it at a later closing and ended in
  the bowl, 20 never did. No block was lost between the table and the bowl.
- **The demonstrations close in one spot**: the block's middle 4.6 mm to the side of the jaws and 1.6 mm
  of room at the fixed jaw (medians; 10th to 90th percentile -2.5 to 9.8 and -5.5 to 10.0 mm), jaws
  square to the block within 8 deg, the tip 10 to 21 mm up by the model.
- **Which way the arm misses.** On the side away from the bowl the closings on nothing (28) stand a
  median 43 mm nearer the base than the block in x and 11 mm further out in y: at place 8 every one of
  ten closings by the four policies, 33 to 75 mm short in x. Near the bowl (16 misses) 15 mm beyond in x
  and 7 mm in y. How far the block lay from the nearest demonstrated place does not tell the outcome of
  the first closing (within 10 mm: 5 of 12 on the block; 10 to 20 mm: 13 of 31; 20 to 40 mm: 4 of 5).
- **The arm is where it was sent.** At the closings the jaws' middle by the command lies 8.4 mm from the
  one read (median; 90th percentile 12.7; demonstrations 4.8). The far-side misses are as short by the
  command (-34 mm in x) as by the reading (-43 mm).
- **The policies lift while the jaws close.** From the moment the reading starts to fall to the moment it
  rests, the tip rises a median 8.1 mm in the trials (over 10 mm in 30 of 72 closings; the misses 9.8 mm,
  the holds 4.2 mm) and 0.9 mm in the demonstrations (never over 3 mm in nine of ten, none over 10 mm).
  The closing takes 0.90 s against 0.70 s, and the tip's lowest point before it is 10.8 mm against
  15.5 mm by the model: the policies come down further than the operator did and are on the way up
  before the jaws have shut. 25 of the 72 closings come to rest with the tip above 27 mm, higher than
  any demonstration (26.3 mm); 16 of them on nothing.
- **A missed closing moves the block**: a median 8 mm, over 10 mm in 19 of the 42 misses after which the
  block could be seen; none left it on its side.
- **Hollow side up there is more to hold.** First closings on the block: 11 of 19 hollow side up, 11 of
  29 studs up. Two of the hollow-side-up holds read about -0.02 to -0.05 rad (the block askew in the
  jaws) and one -0.12 rad: T8 at place 1 pinched the block by one wall and carried it to the bowl
  (film `p1_T8_trial.mp4`). A studs-up block offers the 32 mm across and nothing else.
- **In the sim the same policies aim better**, T10 seed 3 as well as the demonstrations (9.7 mm), and a
  closing 15 to 45 mm out more often still takes the block (25 of 34 against 16 of 33 on the arm).

**Reading.** The gap between the arm and the sim on 10 Dec is a gap in where the jaws are put, of two to
three centimetres, with the lift starting before the jaws have shut on top of it. It is not the reach
(every trial got to the block), not the carry or the drop (no hold was lost), not the arm failing to
follow its commands, and not a difference between the four policies: T7, trained on the real episodes
alone, misses as the sim-trained ones do. A studs-up block forgives about 15 mm. What is not known: why
the aim from real pictures is that much worse than the demonstrations it was trained on at the same
places, two days later on the same bench (overhead light and bowl checked in E29; the wrist camera's
picture and the arm's zero against 8 Dec are not).

**Not done / open.**

- Whether more looks help on the arm: every policy here carried out 100 actions per look, so the jaws are
  put where a picture from about a second before the closing (tick 100, the arm 10 cm up) said, with
  nothing seen since. `EXTRA="-p n_action_steps:=25"` runs the same evaluation with a look every 25.
  In the sim at the same 48 spots (`sim50_*`, `sim25_*` in `outputs/sim_t11/e31/`) more looks do not
  improve the aim and the T10 runs bear them:

  | actions per look | T7 | T8 | T10 first run | T10 seed 3 | T10 seed 3: closings from the demonstrations' middle (mm, median) |
  |---|---|---|---|---|---|
  | 100 | 6 of 12 | 9 | 10 | 12 | 9.7 |
  | 50 | 1 | 10 | 12 | 11 | 9.0 |
  | 25 | 0 | 5 | 10 | 12 | 12.4 |

  T7 falls apart with more looks in the sim, as in E24 (it misreads the rendered arm); on real pictures
  that need not happen.
- The wrist camera's picture and the arm's pose at given readings against the demonstrations' (8 Dec).
- The same analysis on the demonstrations' sim twins and on the turned sim copies (do they close as the
  real ones do, and lift as late?).
- A sure way to turn the block studs up without a hand; or demonstrations with both faces (Daniel).
- `fetch_close` was not needed: no block ended beside the base.
- State at the end: follower parked, torque off; no relay, policy, expert or sim running.

## E31. A look every 25 actions on the real arm: the arm stays at its rest pose (10 Dec 2026, 20:36-22:08)

**Asked.** E30's first open point: every policy there carried out 100 actions per look, so the jaws were
put where a picture from a second before the closing said. Does looking every 25 actions put them
better? Run while Daniel was away from the bench, as E30.

**Answer.** No, and for a reason that has nothing to do with the aim: **3 of 36 delivered, against 21 of
36 for the same three policies at the same places in E30.** In 19 of the 36 trials the arm never left
its rest pose; in 12 more it went out to the block and did not close there. Looking again every 25
actions cannot be used with these policies as they are.

| | E30, a look every 100 | E31, a look every 25 | never left the rest pose (E31) | went out, no closing at the block | closed at the block |
|---|---|---|---|---|---|
| T7 | 8 of 12 | 0 | 11 | 1 | 0 |
| T10 first run | 5 of 12 | 3 | 1 | 6 | 5 (4 on it) |
| T10 seed 3 | 8 of 12 | 0 | 7 | 5 | 0 |
| all three | 21 of 36 | 3 | 19 | 12 | 5 |

Same place and policy: delivered in E30 and not here 19, the other way 1 (exact McNemar p = 0.00004).
Figure `outputs/sim_t11/e32/e31_rest_pose.png` (`plot_e32.py` beside it): the jaw tip's distance from
where it started against time, every trial of both runs, with the demonstrations' range.

**How.** `EXTRA="-p n_action_steps:=25" ~/claude-scratch/places_run.sh e32 "<the twelve places of E30>"
T10s3=... T10s1=... T7=...` (T8 left out to keep the run to 85 minutes); everything else as E30: the
scripted expert puts the block at each place, 450 ticks per trial, film and joint log per trial. Run
directory `places_eval_e32_20261210_203638` on the desktop, copied to `outputs/sim_t11/e32/` (git-ignored).
That the setting took effect: the policy process carries the parameter, and the commands have a kink
every 25 ticks (median 0.066 rad over five joints at multiples of 25, 0.017 at other ticks; in E30 0.061
at multiples of 100 and 0.039 elsewhere). A look costs 9 ms on the desktop (42 ms between commands at
a look, 33 ms otherwise; none over 59 ms), so the timing of the commands is not what changed.

Placements: 33 of 36 within 30 mm (median 18 mm), 30 drops into the bowl; faces as the detector gave
them, not checked by eye this time: 21 studs, 14 hollow, 1 unclear. Block a median 9 mm from where it
lay for the same place and policy in E30.

**Why the arm stays.**

- The demonstrations rest for their first second: the leader (the action) has moved the jaw tip 2 cm at
  tick 33 (median; 30 to 41 over the 49), never within the first 25 actions.
- A plan made from the rest pose says the same. With 100 actions per look the command has the jaw tip
  2 cm out at tick 26 to 29 (medians per policy; 23 to 35 over the trials logged from the start).
- So the first 25 actions of a plan made at rest are the rest pose. Carried out, they leave the arm and
  both pictures as they were; the second look gives the same plan; and so on for the 15 s. In a trial
  where the arm stays, the command sits at the leader's rest pose throughout (T10 seed 3 at place 7:
  the command moves 0.01 to 0.07 rad per joint over the whole trial, the readings 0 to 0.025 rad).
- Which policy stays goes with when its plan begins to move. T10 first run starts earliest (2 cm out at
  tick 22 to 23, inside the first 25 actions) and stayed in 1 trial of 12; T10 seed 3 (tick 27 to 31)
  in 7; T7 (tick 26 to 27) in 11.
- **The sim does not show this**: with a look every 25, no trial of any policy stayed at rest there
  (0 of 48; E30's table: T10 seed 3 delivers 12 of 12, T10 first run 10). In the sim the arm follows
  the rest command, which is the leader's rest pose and not the follower's: by the second look it has
  moved 5 deg in the lift (0.09 rad; wrist flex 0.04, roll 0.04), and the plan from there goes on. The
  real arm lies on its rest and does not move (0.002 rad in the lift). T7 in the sim leaves at tick 5,
  as in E24 (it reads the rendered arm at rest as an arm in mid-reach).
- After the rest pose the same thing happens at the block. Of the 17 trials in which the arm went out,
  5 closed the jaws at the block, all T10 first run: 4 on the block (3 delivered, the fourth 13 s in,
  too late to carry) and 1 beside it at the very end (55 mm off; the gripper read -0.11 rad half a
  second later, which `closing_points.py` takes for a hold by one wall: at that distance it is not one,
  the class needs the distance as well). In the other 12 the jaw tip came within 9 to 52 mm of the block (median 26 mm) and the arm
  stayed there to the end, the gripper open or half open in nine (0.1 to 1.0 rad) and shut away from
  the block in three. The operator pauses over the block before closing, and a plan made in the pause
  begins with the pause.

This is the known weakness that ACT's chunks are there to cover: a pause in the demonstrations looks the
same at its start and at its end, and a policy that looks again inside the pause starts the pause over.
One look per 100 actions carries the arm through both pauses; that is how the baseline works at all.

**Also checked, against the day of the demonstrations (8 Dec).**

- The arm in the overhead picture at rest: its green outline in the first frame of the 49 demonstrations
  and in the 48 `before` pictures of E30 lies 0.4 px and 3.6 px apart (middle of the outline; about 4 mm
  at the arm's height), its far end 2.3 and 2.2 px; the demonstrations among themselves spread 1 to 4 px.
  The arm is where it was in the camera's picture.
- The rest pose as read: within 0.7 deg in pan, lift, elbow, wrist flex and gripper; **wrist roll 83.3
  deg against 90.7 (85.3 to 97.9 in the demonstrations)**, a start no demonstration has. In the sim it
  makes no difference: the four policies from today's rest readings deliver 35 of 48 at E30's spots
  (5, 7, 11, 12) against 37 from the sim's usual start, closings a median 17.6 mm from the
  demonstrations' middle against 17.7 (`simroll_*` in `outputs/sim_t11/e31/`).
- Not checked: the wrist camera's picture against 8 Dec. (Checked in E33: as it was.)

**The reset failed once, and is fixed.** After T7's trial at place 4 the arm was left pressed into its
rest pose (lift -1.727, wrist flex 1.310 rad against the usual -1.664, 1.233: T7 held it there for 15 s).
The arm model has the wrist 2.6 mm into the shoulder in that pose, over the 2 mm it allows, so the move
home and the next four moves of the expert were refused ("self collision"), the block stayed where it
lay, 144 mm from place 5, and T10 first run's trial at place 5 ran there (`placed` 0 in `trials.csv`).
By the next trial the arm had settled and everything went on. Now a move may start as deep in itself
as the arm already is (up to 6 mm), the allowance shrinking to the usual 2 mm by the end of the path
(`kinematics.self_tol_on_path`, used by the expert's `move` and by `tools/look_around.py`). In the
model: the refused move is allowed and is clear of itself from step 6 of 72; moves into a collision,
and from a pose 8 mm into itself, are refused as before.

**Not done / open.**

- Looking again only after the arm is under way: the policy node and `tools/sim_policy_eval.py` now take
  a length for the first plan (`-p first_action_steps:=50`, `--first-action-steps 50`). It deals with
  the rest pose and not with the pause at the block. In the sim at E30's spots it delivers as a look
  every 25 does (T7 0, T8 7, T10 first run 9, T10 seed 3 12 of 12; `sim50then25_*` in
  `outputs/sim_t11/e31/`); not run on the arm.
- Averaging overlapping plans (ACT's temporal ensembling), the way the ACT paper runs on a real arm: a
  look at every tick, old plans still count, so a pause is carried through. 9 ms per look allows it at
  30 Hz; the policy node takes `-p ensemble:=0.01`. In the sim it broke T7 (E24); not tried with the
  T10 runs or on the arm. (Run next, E32: 17 of 36, no gain.)
- Demonstrations without the rest at the start (cut the first second) and with no pause over the block
  would remove the cause; that is a change to the data.
- State at the end: follower parked, torque off; no relay, policy, expert or sim running.

## E32. Plans averaged at every tick on the real arm (ACT's temporal ensembling): no gain, and no second try (10 Dec 2026, 22:39, to 11 Dec, 00:07)

**Asked.** E31's open point. One look per 100 actions puts the jaws where a picture from seconds before
said; a look every 25 actions froze the arm in the demonstrations' pauses (E31). Averaging overlapping
plans is how the ACT paper runs on a real arm: a look at every tick, and the action sent is the average
of what every plan still in force says for that tick, so old plans carry the arm through a pause and new
ones can correct the aim. Does that deliver more blocks than one look per 100? Run hands-free, as E30.

**Answer.** No. **17 of 36 delivered, against 21 of 36 for the same policies at the same places with one
look per 100 actions (E30).** The pauses are carried: every trial left the rest pose and none hung over
the block. The first grasp is as good as before and no better: the block was taken at the arm's first
descent in 16 of 36 trials against 14. What is lost is the second try: after a miss the averaged plans
take the arm through its motions 3 to 6 cm above the block with the jaws half shut, and 1 trial was
delivered by a later try against 7. **The baseline keeps one look per 100 actions.**

| | E30, one look per 100 | E31, a look every 25 | E32, plans averaged | block taken at the first descent, E32 (E30) | delivered by a later try, E32 (E30) |
|---|---|---|---|---|---|
| T7 | 8 of 12 | 0 | 6 | 6 (5) | 0 (3) |
| T10 first run | 5 of 12 | 3 | 6 | 5 (2) | 1 (3) |
| T10 seed 3 | 8 of 12 | 0 | 5 | 5 (7) | 0 (1) |
| all three | 21 of 36 | 3 | 17 | 16 (14) | 1 (7) |

Same place and policy: delivered in E30 and not here 6, the other way 2 (exact McNemar p = 0.29; on 36
pairs the two totals cannot be told apart). Of the trials that missed at the first descent, 1 of 20 was
delivered here against 7 of 22 in E30 (Fisher exact p = 0.047). Faces as the detector gave them, not
checked by eye: studs up 9 of 20 delivered, hollow side up 8 of 14, unclear 0 of 2 (E30, the same three
policies: 10 of 21, 10 of 14, 1 of 1). Per place, delivered of three (E30 / here): 3/2, 3/1, 2/3, 1/1,
3/3, 3/1, 1/0, 0/0, 3/3, 0/1, 1/1, 1/1.

Figure `outputs/sim_t11/e34/e32_plan_averaging.png` (`plot_e34.py` beside it): the first descent of
every trial of both runs in the gripper's frame, with the demonstrations', and how the 36 trials ended.

**How.** `EXTRA='-p ensemble:=0.01' ~/claude-scratch/places_run.sh e34 "<the twelve places of E30>"
T10s3=... T10s1=... T7=...`; everything else as E30 and E31. Run directory
`places_eval_e34_20261210_223900` on the desktop, copied to `outputs/sim_t11/e34/` (git-ignored; with
`motion.py`, `plot_e34.py`, `first_descent.csv`, `motion_summary.csv`). The node runs lerobot's ACT with
`temporal_ensemble_coeff` 0.01 and one action per look: at every tick a new plan of 100 actions is made
and folded into a running average, a plan's weight being exp(-0.01 i) with i = 0 for the oldest. The
action sent is therefore close to a plain mean of what up to 100 plans (the last 3.3 s) say for that
tick, the oldest counting most (1 against 0.37 for the newest). That the setting took effect: the node's
start-up line reads "a look every 1 actions (plans averaged, ensemble 0.01)" and a look takes 9 ms in
the median (1 ms when there is one look per 100).

The reset held: 36 of 36 blocks within 30 mm of the place (median 14 mm, furthest 29 mm; a median 9 mm
from where the block lay for the same place and policy in E30), 67 placements by the expert. The expert
closed on nothing 7 times and took the block at its next try each time. No move was refused.

**Where the arm first comes down.** E30's measure, the jaws' position when they come to rest, does not
serve here: jaws that stop half shut on the way up come to rest late and high. So both runs are measured
at the lowest point of the arm's first descent at the block (`tools/analysis/first_descent.py`: after the
jaw tip has risen 4 cm on its way out, the lowest point of its first dip below 3 cm; the frame and the
arm model of `closing_points.py`; the block where `trials.csv` has it before the trial). By this measure
the 49 demonstrations lie a median 7.8 mm from their own middle (furthest 21.9 mm).

| | E30, one look per 100 | E32, plans averaged |
|---|---|---|
| first descent from the demonstrations' middle, median | 31.6 mm | 29.0 mm |
| block taken at the first descent | 14 of 36 | 16 of 36 |
| ... under 15 mm from the middle | 5 of 5 | 7 of 8 |
| ... 15 to 30 mm | 7 of 13 | 8 of 11 |
| ... 30 to 45 mm | 2 of 7 | 1 of 8 |
| ... over 45 mm | 0 of 11 | 0 of 9 |

Pair by pair the averaged plans come down nearer the demonstrations' middle in 23 of 36 (a median 5.5 mm
nearer; Wilcoxon p = 0.12). If averaging gains anything in aim it is a few millimetres where twenty are
wanted. Distance decides the grasp as in E30, whichever way the plan is made.

**After a miss.**

- At the miss itself the jaws do not shut. A second after the first descent the gripper reads -0.12 to
  +0.11 rad in all 20 misses here; in E30 it reads -0.15 (shut) in 14 of the 22.
- In E30, 21 of the 22 trials that missed closed again at the block: 23 closings, the jaw tip a median
  22 mm up (11 to 46), 16 shut on nothing and 7 on the block, which are the 7 deliveries by a later try.
- Here 11 of the 20 have a later closing within 9 cm of the block: 12 closings, a median 44 mm up (18 to
  60), the gripper at 0.00 rad in the median and resting where it was told to (1 of the 12 shut), 2 on
  the block: one delivered, one (T10 seed 3 at place 4) taken at 10.2 s and lost.
- Over the whole run: 41 closings within 9 cm of the block, 18 on it and 23 on nothing, of which 20
  with the jaws half shut and 20 above 30 mm. E30, the same three policies: 54 closings, 21 holds, 33 on
  nothing, all 33 shut, 11 above 30 mm.
- One trial in full (T10 seed 3 at place 8, readings): down to a tip height of 14 mm at 4.0 to 4.5 s,
  46 mm beside the block; jaws to -0.07 rad while the arm is already rising; up to 11 cm and 23 cm away
  by 6.5 s, the jaws opening to 0.4; back over the block at 9.5 to 10 s, 36 to 39 mm from it and 43 to
  45 mm up, the jaws going from 0.30 to -0.06; away again, and back a third time at 15 s. The grasp,
  the carry and the return are all there, every 5.3 s, at half depth.

The cause of the half measures was not taken further. What the logs show is the command itself at the
half-way values (the readings follow it within 0.02 rad), so it is the average that is half shut and
half way down, not the arm failing to follow.

**The pauses.** The jaw tip is 2 cm from its start 1.54 s after the policy starts (median; 0.80 to
1.68 s), against 1.05 s (0.87 to 1.40) in E30: the average of plans made at rest leaves half a second
later, and always leaves.

**The sim said otherwise.** At E30's spots in the sim (`tools/sim_policy_eval.py --ensemble 0.01`;
`simens_*` in `outputs/sim_t11/e31/`): T7 0, T8 8, T10 first run 10, T10 seed 3 10 of 12, against 6, 9,
10, 12 at one look per 100. T7 fails for its known reason (E24; only 3 of its 12 trials come down at
the block at all). For the two T10 the first descent moves from 16.9 mm to 10.4 mm from the
demonstrations' middle and the block is lifted at it in 24 of 24 (23 without averaging), 20 delivered.
On the arm the same two policies come down 30.9 mm from the middle against 31.8 mm and take the block
in 10 of 24 against 9. Averaging mends the sim arm's aim and not the real arm's, and the sim hardly
needs a second try, so it shows neither side of this result.

**Tools.**

- `tools/analysis/closing_points.py real`: a hold now needs the gripper's reading to rest above its
  command at some time in the half second after the closing (by 0.045 rad: across the block the gap is
  0.28 to 0.34, by the thin side 0.12 to 0.14, on a rim 0.05 to 0.06; jaws shut on nothing 0.03 to 0.04,
  jaws half shut where they were told to under 0.02). A hold by the thin side or a rim also needs the
  block's middle within 50 mm of the jaw tip (E31's open point). By the reading alone 19 of this run's
  closings on nothing counted as holds (11 by the thin side, 5 by a rim, 3 across the block). E30's
  classes do not change (25 across the block, 2 thin, 1 rim, 44 on nothing over its four policies); in
  E31 the closing 55 mm from the block is now on nothing, as the text there has it.
- `tools/analysis/first_descent.py`: new, the measure above for the demonstrations and any run
  directories.

**A false start (run e33).** The first start of this run ignored the setting: the node's start-up line
lacked the new text and a look took 1 ms in the median. The desktop's `so100_lerobot` package had been
installed as a copy on 8 Dec (`colcon build --packages-select so100_lerobot` without
`--symlink-install`), so `git pull` no longer reached the node that runs, and ROS drops a parameter the
node does not declare without a word. The installed `policy_node.py` was the same as the source from
3 Dec until commit 3ac2c68, so every earlier run used the code the record names (E31's look every 25
shows in its commands); the installed `auto_episode_node.py` differed in one sim-only default (`bowl_xy`,
under 1 mm). Rebuilt linked (`rm -rf build/so100_lerobot install/so100_lerobot; colcon build
--symlink-install --packages-select so100_lerobot`), and the start-up line now states the looks. The two
trials finished before the stop are two more at one look per 100: T10 seed 3 and T10 first run at
place 1, both delivered (studs up; hollow side up). They are counted nowhere.

**Not done / open.**

- The aim on the arm is as it was, whatever the way of planning: the first descent lies about 30 mm from
  where the demonstrations come down, against 17 mm (10 mm with averaging) for the two T10 in the sim
  and 8 mm for the demonstrations. The next check is of the bench itself against 8 Dec: the
  demonstrations' own commands sent to the arm again with the block at each demonstration's place, both
  cameras filmed (`tools/replay_real.py`, `tools/analysis/replay_set.py`). Done in E33: the bench is as
  it was.
- Other averaging weights were not tried. A scheme that counts new plans most acts like a look every
  few actions, which E31 showed to freeze in the pauses.
- Why the average stops half way after a miss (see above).
- State at the end: follower parked, torque off; no relay, policy, expert or sim running.

## E33. Six demonstrations replayed on the arm: arm and both cameras give what they gave on 8 Dec (11 Dec 2026, 00:38-00:56)

**Asked.** E30's open point, and the last one on the bench itself: the policies aim worse on the arm than
in the sim, so do the arm and the cameras still give what they gave on the day of the demonstrations
(8 Dec)? E31 checked the overhead picture and the readings at rest. Not checked until now: the arm away
from rest, and the wrist camera. The direct way: send a demonstration's own commands to the arm again,
with the block put where it lay in that demonstration, and compare the readings and both cameras'
pictures with the recording, tick for tick.

**Answer.** Yes, all three. The bench is not what makes the policies miss.

| place (episode) | block from the day's place, face up | delivered | jaw tip from where it was on the day, median (90th) | arm's outline in the overhead picture | wrist picture shifted by | wrist picture's brightness |
|---|---|---|---|---|---|---|
| 1 (40) | 13 mm, hollow | yes | 0.3 mm (0.6) | 1.0 px apart | -1.6, -0.2 px | 1.00 of the day's |
| 2 (33) | 14 mm, hollow | yes | 0.4 mm (0.9) | 1.0 px | -0.1, +0.1 px | 1.01 |
| 3 (28) | 9 mm, studs | yes | 0.4 mm (2.9) | 1.5 px | -2.6, +0.1 px | 0.94 |
| 4 (31) | 4 mm, studs | yes | 0.4 mm (1.1) | 1.2 px | -1.0, +5.1 px | 0.93 |
| 5 (7) | 12 mm, studs | yes | 0.4 mm (1.5) | no still tick | +0.3, -3.7 px | 0.99 |
| 6 (30) | 15 mm, hollow | no | 0.6 mm (2.2) | 1.1 px | +1.4, -1.6 px | 0.97 |

- **The arm**: sent the same commands, it is where it was at the same tick on 8 Dec to within half a
  millimetre at the jaw tip (median per trial 0.3 to 0.6 mm), every joint within 0.1 deg in the median.
- **The overhead camera**: at the ten ticks where the arm stands still after the start, its green outline
  lies 1.0 to 1.5 px from the demonstration's (median per trial; 1.7 px at the worst tick; the
  demonstrations among themselves at rest: 1 to 4 px, E31).
- **The wrist camera**: its picture at the end of the episode, the arm back at rest and looking at the
  bare mat between its jaws, is shifted against the day's by 0 to 3 px sideways and 0 to 5 px up or
  down (median of five ticks per trial; single ticks up to 13 px while the arm settles; 640 x 480
  picture; correlation 0.98 to 1.00), and is 0.93 to 1.01 times as bright. The scratches on the mat lie
  on each other.
- **A demonstration replayed blind takes the block 5 times in 6**, although the block lay 4 to 15 mm from
  its place and three times hollow side up (studs up in all six demonstrations). The miss is the one
  farthest off (15 mm, hollow side up; the jaws shut on nothing and pushed the block 35 mm).

Measured as in E32, the six replays first come down a median 10 mm from the demonstrations' middle (the
block's placement error is in that figure) and take the block at 5 of 6 descents; the policies come down
29 to 32 mm from it and take the block at 14 to 16 of 36. What is left to explain the aim on the arm is
the policy's reading of the real pictures. E25 had the same size of error with no arm in the loop: the
first reach planned from four real frames the policy never saw ends 5 to 41 mm from the block (T8).

Figure `outputs/sim_t11/e35/replay_p1_sheet.png`: for place 1, the overhead picture at the grasp and the
wrist picture at the end, the day, today, and both laid over each other (the day red, today cyan: grey
where they agree).

**How.**

- The six demonstrations: episodes 40, 33, 28, 31, 7 and 30 of `so100_real_teleop_v0_clean`, the block at
  x 0.17 to 0.28 m, y 0.02 to 0.18 m (`tools/analysis/replay_set.py <dir> --episodes ...` writes each
  episode's `action` as `p<n>.npy`, with `places.txt` and `episodes.csv`; here
  `outputs/sim_t11/replay_set/`, git-ignored).
- `tools/replay_real.py actions.npy`: refuses unless every arm joint reads within 0.4 rad of the first
  command (the demonstrations start at the leader's rest pose, where the relay leaves the follower),
  blends from the reading into the commands over 30 ticks as the policy node does, then sends them as
  recorded at 30 Hz with no limit of its own, holds the last for 1.5 s and ends. `--dry-run` checks the
  file and the start pose and sends nothing (tried first on the parked arm: refused, 1.6 rad off in wrist
  roll, as it should).
- The run: `WRIST_FILM=1 TOL_MM=15 FLIPS=2 ~/claude-scratch/places_run.sh e35 "$(cat places.txt)"
  demo=replay:<dir>`. `tools/policy_eval_places.sh` takes `<name>=replay:<dir>` in place of a checkpoint
  and with `WRIST_FILM=1` films the wrist camera too; the reset, the relay to the rest pose, the films
  and the scoring are those of every hands-free run. Run directory `places_eval_e35_20261211_003807` on
  the desktop, copied to `outputs/sim_t11/e35/` (git-ignored).
- `tools/analysis/replay_check.py <run dir> <replay set dir> [--sheet png]`: the logged commands against
  the file (all of them as in the file after the ramp, in all six trials); the readings against the
  demonstration's `observation.state` at the same tick, with the one shift that fits best (one tick in
  all six: the recorder and the joint logger pair reading and command a tick apart); the arm's green
  outline in the overhead film against the demonstration's frame at ticks where the arm is still; the
  wrist film against the demonstration's at the end of the episode (shift by intensity over the whole
  picture, ECC, translation only). Output above; per tick in `replay_check.csv`.
- Today's rest pose differs from the day's in wrist roll (83 deg against 85 to 98, E31); the ramp takes
  that up, and from tick 30 on the arm is on the day's path.

**Three things seen on the way.**

- **The replay tool's commands stalled in two trials** (four gaps over 50 ms in each; the longest 103 ms
  at place 3 and 358 ms at place 6, about a second into the episode). The arm fell behind for a moment,
  by up to 18 and 54 mm at the jaw tip, and was back on the day's path before the grasp (1.4 mm from it
  at place 6 when the jaws closed, so the stall is not why that trial missed). Probably the two films
  and the joint log starting up at the same moment; the script now waits 1.5 s before a replay begins
  (not yet run again). The policy node's commands were checked for this in E31 (none over 59 ms).
- **Leftovers on the desktop, cleared before the run.** Three `ros2 service call /follower/enable
  "{data: true}"` processes without an answer, 0.6, 1.1 and 5.5 hours old: `teleop_real.launch.py`
  starts one with every relay, and three of the day's (more than a hundred relay starts) never returned and
  outlived their launch. And the film and joint loggers of a trial cut short at 18:09, still writing
  (1.5 GB of film in `places_eval_e31_20261210_180923`). Now: the launch's call is bounded (`timeout -k
  2 8`), and `places_end.sh` stops such leftovers before it parks the arm.
- **The reset**: 6 of 6 blocks within 15 mm of the place. With two drops allowed for turning it, the
  block still lay hollow side up in three trials; one grasp of the expert closed on nothing and was
  repeated.

**Not done / open.**

- Why the policies read the real pictures 30 mm off was not taken further here. Not examined: the
  block's face (the demonstrations show studs, the hands-free runs about half hollow side up; hollow
  side up is not the worse half, E30), the room's light by the hour (the brightness of both pictures
  tonight is within 7 % of the day's), and whether 45 demonstrations are simply too few for an aim of
  10 mm.
- State at the end: follower parked, torque off; no relay, policy, expert, replay or sim running; no
  logger or enable call left behind.

## E34. The paper's model on the baseline's data: ViT-B/16 backbone and coordinate token, each alone and together, in the sim; friction sensitivity (11 Dec 2026)

**Note, 12 Dec.** vACT+ seed 1 (T14 seed 1) was first run from a damaged copy of its weights: 47 % of
one ViT layer's weights were zero, left so by the download from Modal (E36, 12 Dec). It was measured
again on 12 Dec with the intact file, and **every number of vACT+ below is the intact one**; what the
damaged file gave stands in E36 (12 Dec, "vACT+ seed 1 again") and in `outputs/sim_t12/damaged_T14s1/`.
Seeds 2 and 3 and every other run here were intact throughout. Nothing in the answer changes: seed 1
delivers 21 of 49 in the reset area in place of 19.

**Asked.** Daniel, 11 Dec: train the new model design (vACT+: ViT-B/16 in place of the ResNet-18, and
the block's place as a coordinate token) on the same dataset as the baseline, score it at the same sim
places, and run it on the arm as well. And: is the sim now close to the real bench, and would changing
anything else, such as the friction, bring it closer?

**Answer.**

- **In the sim vACT+ delivers about half of what plain ACT does**: 24 of 49 in the reset area against
  42, in each of three training runs. The ViT backbone without the coordinate delivers 8; the ResNet-18
  with the coordinate 41, the same as plain ACT.
- **The cause is located.** The ViT models do not read the block from the pictures. Without the
  coordinate they close the jaws with the block a median 36 mm to their side and at a turn no better
  than chance. The coordinate gives vACT+ the place, and it goes by it entirely (told the block lies
  40 mm from where it does, its first plan ends 34 to 42 mm that way). The coordinate does not carry
  the block's turn: vACT+ closes at a median 43 deg off square (a turn taken at random: 45; plain ACT:
  12; the demonstrations: 4), a jaw comes down on the block, and the block is lifted by a corner and
  lost on the way.
- **The ResNet-18 with the coordinate ignores it**: told 40 mm off, its plan moves by under 0.1 mm.
- **On the arm: E35**, run the same day once a mug had been taken off the mat (it stood inside the
  overhead picture and was not there in E33). vACT+ 13 of 18 at six places, plain ACT 4 of 5, and the
  same cause.
- **Friction makes no difference in the sim**: T10 seed 3 delivers 41 to 45 of 49 with the block's
  friction on the mat and in the jaws each scaled from a quarter to double.

Figure: `outputs/sim_t12/e34_model_grid.png` (`tools/analysis/model_grid.py --plot`).

**The four models.** T10's data and recipe throughout (E26: 49 real episodes, their 40 sim twins and
144 sim copies at new block places; 233 episodes, 55,058 frames trained, every tenth episode held out;
batch 8, lr 1e-5, 80,000 steps, Modal H100). Only the model differs.

| | backbone | coordinate token | parameters | runs | training time | held-out action error at the end (deg) |
|---|---|---|---|---|---|---|
| plain ACT (T10, E26, E27) | ResNet-18 | no | 51.6 M | 4 | E26 | E26, E27 |
| T16 | ResNet-18 | yes | 51,599,238 | seeds 1 to 3 | 60 min (21 it/s) | 5.71, 5.75, 5.63 |
| T15 | ViT-B/16 | no | 126,461,382 | seeds 1 to 3 | 115 min (11.5 it/s) | 5.23, 5.25, 5.38 |
| T14 = vACT+ | ViT-B/16 | yes | 126,463,430 | seeds 1 to 3 | 115 min | 4.75, 4.83, 4.65 |

- **Backbone** (`tools/training/act_vit.py`, `--backbone vit_b_16`): torchvision's ViT-B/16 with
  ImageNet weights; each picture resized to 224 x 224, its 196 patch tokens (class token dropped)
  through one linear layer (768 to 512), a learnt position per patch shared by the two cameras and a
  learnt embedding per camera. Everything else is lerobot's ACT (encoder, decoder, loss), so a run
  differs from plain ACT in the model only. Ported from the thesis model, without its completion head.
- **Coordinate token** (`--coord`): the block's (x, y) at the start of the episode, scaled to [-1, 1]
  over the detector's workspace (x 0.10 to 0.42 m, y -0.33 to 0.33 m), through one linear layer as one
  more encoder token (lerobot's `observation.environment_state`). In training the place comes from
  `tools/training/block_xy.json` (`block_xy.py`: the overhead detector on each real episode's first
  frame; the simulator's own block start for the sim sets; the twins agree with the detector on their
  source episodes to 0.0 mm). In the sim evaluator it is the block's true start; on the arm the policy
  node's `target_xy` parameter, which `policy_eval_places.sh` fills with where the detector saw the
  block before the trial. A checkpoint with the token refuses to start without it.

**In the bowl, of 49, per training run (mean).** Offline evaluator as E27: bench look, driver limits,
one look per 100 actions; the same 49 places per set for every model.

| | demonstrated places | near them (10 mm, 10 deg) | reset area | strip by the bowl |
|---|---|---|---|---|
| plain ACT (T10) | 45, 41, 45 (43.7) | 43, 44, 42 (43.0) | 42, 43, 37, 44 (41.5) | 32, 27, 29, 37 (31.2) |
| T16: ResNet-18 + coordinate | 44, 40, 44 (42.7) | 46, 39, 40 (41.7) | 41, 41, 41 (41.0) | 29, 25, 38 (30.7) |
| T15: ViT-B/16 | 18, 21, 17 (18.7) | 21, 16, 14 (17.0) | 13, 4, 7 (8.0) | 5, 9, 6 (6.7) |
| T14: vACT+ | 24, 32, 23 (26.3) | 27, 28, 20 (25.0) | 21, 25, 26 (24.0) | 31, 26, 24 (27.0) |

- Place by place against plain ACT (the share of runs delivering at each place, Wilcoxon): T16 no
  different in any set (p 0.34 to 0.73); T15 lower at 40 to 46 of the 49 places and higher at 1 to 4
  (p under 1e-7); vACT+ lower at 26 to 36 and higher at 1 to 5 in the first three sets (p under 1e-5),
  and in the strip by the bowl lower at 24 and higher at 17 (p = 0.06).
- vACT+ scores the same everywhere (24 to 27), the strip by the bowl included, where plain ACT is
  weakest: with the place given, where the block lies no longer matters.
- Lifted, reset area (mean of 49): plain ACT 46.5, T16 46.7, T15 17.7, vACT+ 43.7. vACT+ lifts nearly
  as many blocks as plain ACT and loses 20 of them before the bowl.
- Plain ACT's first run had no reset-area score (E27 gave three runs: 43, 37, 44). All four were run
  again here with the paths kept: 42, and 43, 37, 44 again, block for block.

**Where the jaws first close at the block, reset area** (`tools/analysis/closing_points.py sim`, the
first closing of each trial; all runs of a model together, per run in brackets).

| | trials with a closing at the block | of them on the block | turn off square, median (deg) | turn over 30 deg | block to the side of the jaws, median (mm) |
|---|---|---|---|---|---|
| the 49 real demonstrations | 49 of 49 | 49 | 4.3 | 0 | 5.7 |
| plain ACT (T10) | 195 of 196 | 176 | 12.0 (11, 15, 14, 9) | 39 (20 %) | 9.6 (11, 10, 7, 10) |
| T16: ResNet-18 + coordinate | 143 of 147 | 128 | 11.4 (11, 12, 10) | 30 (21 %) | 9.4 (9, 7, 12) |
| T15: ViT-B/16 | 96 of 147 | 37 | 37.7 (37, 39, 39) | 59 (61 %) | 36.2 (33, 42, 44) |
| T14: vACT+ | 143 of 147 | 119 | 42.9 (40, 48, 37) | 93 (65 %) | 18.9 (22, 16, 18) |

- A turn taken at random has a median of 45 deg. Both ViT models are there; both ResNet models turn
  the jaws to the block.
- The turn decides vACT+'s trials: delivered 26 deg, not delivered 57 deg (plain ACT: 10 and 41).
- In vACT+'s failing trials the jaw pads stay about 39 mm above the mat from tick 99 to tick 120,
  where its delivering trials and plain ACT's come down to 21 to 27 mm (medians over trials of the
  pads' height in `<tag>_area.npz`): a jaw stands on the block. The arm is a median of at most 2.5 deg
  from its command there, and the block has been pushed 15 to 20 mm before the jaws close (plain ACT:
  9 mm). (Measured with seed 1's damaged run; the pads' height with its intact run is the same,
  39 mm in the failing trials.)
- T15 closes at the block at all in two trials of three.

**Does a model go by the coordinate or by the pictures?** The reset area again with the place told
40 mm from where the block lies (`--coord-shift`); where the jaw pads stand at tick 99, the end of the
first plan, against the same trial told the truth (median over the 49 trials).

| run | told 40 mm off in x: jaws moved by (x, y mm) | in the bowl | told 40 mm off in y: jaws moved by | in the bowl | in the bowl told the truth |
|---|---|---|---|---|---|
| T16 seeds 1, 2, 3 | 0.0, 0.0 (each) | 42, 41, 42 | 0.0, 0.0 (each) | 41, 42, 43 | 41, 41, 41 |
| T14 seed 1 | +33.7, -5.0 | 2 | -6.1, +38.1 | 6 | 21 |
| T14 seed 2 | +39.8, 0.0 | 0 | -5.7, +40.3 | 2 | 25 |
| T14 seed 3 | +37.7, -0.5 | 2 | -7.5, +42.1 | 3 | 26 |

- vACT+ goes where it is told, to within a few mm. The ResNet-18 model's plan does not move (its
  score changes by a block or two, so the token does reach the model).
- This differs from the paper, where a model trained with one block ignored the coordinate until
  training forced the ambiguity of two blocks. Here the one-block ViT model follows it fully and the
  one-block ResNet model ignores it. My reading: the coordinate is used when the pictures do not
  already give the place. Not tested further.

**On real frames, no arm** (`heldout_error.py` on the four real episodes no run was trained on;
`first_chunk_aim.py`: the first plan from a real first frame, how far from the block it ends).

| | held-out action error (deg) | first reach on the four held-out real frames, mean per run (mm) | jaw line over 30 deg off at the end of the plan, 49 demonstrated places, sim picture at the rest pose |
|---|---|---|---|
| plain ACT (T10) | 10.8, 10.4, 10.3, 10.4 | 39, 24, 23, 21 | 4, 3, 3, 5 of 49 |
| T16: ResNet-18 + coordinate | 9.9, 9.2, 9.8 | 22, 26, 28 | 3, 2, 4 |
| T15: ViT-B/16 | 10.0, 10.8, 10.4 | 57, 70, 60 | 20, 9, 25 |
| T14: vACT+ | 9.6, 10.0, 9.4 | 23, 18, 12 | 22, 26, 24 |

- On real pictures the ViT without the coordinate misses the place as it does in the sim (57 to 70 mm
  against 21 to 39 mm for plain ACT); with the coordinate it ends as near the block as plain ACT or
  nearer.
- The wrong turn is already in the first plan (last column). The four held-out real frames cannot
  tell the models apart on the turn: at tick 99 every model, plain ACT included, stands 15 to 88 deg
  off there.
- Action error does not show any of this: vACT+ has the lowest on the held-out episodes in training
  (4.7 to 4.8 deg; T15 5.2 to 5.4; T16 5.6 to 5.8) and one as low as any on the four real episodes, and
  half of plain ACT's result in closed loop.
- From the 49 real first frames (45 of them trained on) every model's first reach ends 15 to 20 mm
  from the block: all four reproduce what they were trained on.

**What the ViT is given.** The pictures are 640 x 480. The ResNet-18 takes them whole. The ViT takes
them squeezed to 224 x 224: the block, 54 x 27 px in the overhead picture, becomes 19 x 13 px, and one
16 px patch covers 54 x 41 mm of the mat (T15 closes with the block 36 mm to the side). Whether the
resolution is the cause was not tested.

**Friction** (`sim_policy_eval.py --friction "mat,pads"`, a factor on the block's sliding friction on
the mat, scene value 0.5, and in the jaws, scene value 2; T10 seed 3, the 49 reset-area places).

| factor | on the mat: in the bowl (lifted) | in the jaws: in the bowl (lifted) |
|---|---|---|
| 0.25 | 41 (47) | 45 (47) |
| 0.5 | 43 (48) | 43 (47) |
| 1, the scene as it is | 44 (48) | 44 (48) |
| 2 | 41 (47) | 44 (48) |

- All within 41 to 45, inside what the same recipe varies by from run to run (E27). The scene's
  friction was left as it is.
- How far a missed grasp pushes the block, arm against sim (E30's records): in the 20 failed real
  trials the block moved a median 21 mm (quartiles 8 and 30, at most 69); of the 11 failed sim trials
  at the same spots, the 5 that never lifted the block moved it 0, 6, 12, 24 and 28 mm. The same
  order; too few sim cases to say more.

**Is the sim close to the bench?** As answered to Daniel: close in geometry and motion, not in what the
policy sees.

- Matched: layout and cameras (about 1 mm, 1 to 2 px; E21, E22), the driver's limits (E17), the
  demonstrations replayed (40 of 49 delivered in the sim, E25; 5 of 6 on the arm, E33).
- Not matched, in the order the evidence gives them weight: the pictures (T7: 7 of 8 on the arm, 18 of
  49 in the sim; the wrist camera's rendering is not settled); the arm standing lower with reach
  (14 mm at 0.30 m, E17 to E19); the jaws (3 mm wider, about 7 mm of give); the arm at rest (the sim's
  creeps, the real one lies still, E31); friction (never measured on the bench).
- The sim is the kinder of the two: 23 of 29 against 14 of 29 at the same spots (E30).
- Friction is not where the evidence points: every real failure was a miss before contact, and every
  hold ended in the bowl. If the scene is to be brought closer, the order would be the droop, the
  jaws, the wrist camera. Scene changes are Daniel's to decide; none was made.

**How.**

```
# training, per condition seeds 1 to 3 (outputs/sim_t12/launch.sh, arm.sh; git-ignored)
SO100_MODAL_GPU=H100 SO100_MODAL_CPU=32 SO100_MODAL_MEM=65536 modal run --detach tools/training/modal_train.py \
  --dataset danbhf/so100_real_teleop_v0_clean,danbhf/so100_sim_replay_teleop_v0,danbhf/so100_sim_replay_teleop_v0_turned \
  --steps 80000 --batch-size 8 --lr 1e-5 --workers 16 --cache --run <run> --extra "--val_freq 4000 --seed N <model options>"
#   T14: --backbone vit_b_16 --coord   run real_sim_twin_turned_v0_b8_T14_vit_coord_sN
#   T15: --backbone vit_b_16           run real_sim_twin_turned_v0_b8_T15_vit_sN
#   T16: --coord                       run real_sim_twin_turned_v0_b8_T16_resnet_coord_sN
# scoring, per run (outputs/sim_t12/eval.sh <tag> <run>): the four sets of E27 with --csv and --traj, and for
# a checkpoint with the token the reset area with --coord-shift 40,0 and 0,40; then the real-frame measures
python tools/sim_policy_eval.py <ckpt> --look bench --max-velocity 1.5 --max-lag 0.2 --trials 49 --seed 0 [--coord-shift 40,0]
python tools/analysis/closing_points.py sim outputs/sim_t12/<tag>_area.npz <tag> --out outputs/sim_t12/closings
python tools/analysis/model_grid.py --plot outputs/sim_t12/e34_model_grid.png      # every table above
```

**Not done / open.**

- **The run on the arm is E35**: the three vACT+ runs and T10 seed 3 as the same-session control,
  hands-free, at the first six of E30's twelve places. The checkpoints are on the desktop
  (`outputs/train/real_sim_twin_turned_v0_b8_T14_vit_coord_s1`, `_s2`, `_s3`, checksums equal); a
  12-step vACT+ checkpoint was run dry on the real cameras before (it loads, takes `target_xy`, and
  its first look takes 94 ms against 9 ms for the ResNet).
- **What would give the ViT the block's turn** was not tried. Candidates, each a change to the paper's
  model or recipe and so Daniel's to choose: a larger input than 224 x 224 (the position embeddings
  interpolated; four times the tokens at 448), the pictures cropped to the workspace before the
  resize, the block's angle told with its place, more demonstrations.
- A first-descent measure (the first dip of the jaw pads under 3 cm) was tried and does not serve here:
  with a jaw standing on the block the pads stay higher and the first dip found is the one into the
  bowl. The closing points were used.
- Nothing new was pushed to the Hub; the runs are on the Modal volume `so100-train` and on the Windows
  machine.
- The desktop wants a reboot: an unattended upgrade on 11 Dec at 06:09 replaced the NVIDIA libraries
  (595.99 to 595.112) and `nvidia-smi` reports a driver/library mismatch. CUDA in the venv still works
  (checked with a real operation). Not rebooted.
- State at the end of the sim work: follower parked, torque off; drivers and cameras running; no
  relay, policy, expert or sim running on the desktop. The arm run and its end state: E35.

## E35. vACT+ on the real arm, hands-free: 13 of 18 at six places, plain ACT 4 of 5; the sim at the same spots (11 Dec 2026, 12:44-13:46)

**Note, 12 Dec.** Run 1 of vACT+ (T14 seed 1: 6 of 6 below) ran from a damaged copy of its weights,
the same file as on the Windows machine (E34: checksums equal; the fault: E36, 12 Dec). Runs 2 and 3
and plain ACT are intact.

**Asked.** The arm run of E34 (Daniel, 11 Dec: "We can also do a run in the real too"): the three vACT+
training runs on the real arm, with plain ACT in the same session as the control.

**Answer.**

- **vACT+ put the block in the bowl in 13 of 18 trials** (the three training runs 6, 4 and 3 of 6);
  plain ACT (T10 seed 3) in 4 of 5. Half of the planned run: it stopped after six of the twelve
  places, when the block had ended up out of the arm's reach (below).
- One of the 13 was let go by the script and not by the policy (run 1 at place 1: it missed, took the
  block at its second try and stood over the bowl with it at the last tick). By the policy's own
  release: 12 of 18.
- **The arm shows what the sim showed (E34).** vACT+ goes to the place it is told, and fast: the jaws
  first close after 4.0 s with the block 17 mm to their side (plain ACT in this session: 7.4 s and
  28 mm). The jaws' turn does not follow the block: a median 29 deg off square, 8 of 17 first closings
  over 30 deg (plain ACT here 13 deg and none of 5; the demonstrations 4 deg).
- **The turn decides every trial.** Under 55 deg off square 13 of 13 delivered; over 55 deg none of 4
  (Fisher, p = 0.0004). The fifth failure shut its jaws on the block's 64 mm length. Every first
  closing that held the block delivered it (12 of 12).
- **The sim at the same spots gives the same rate and not the same trials.** With the block where it
  lay in each real trial the same checkpoints deliver 10 of 18 in the sim (the three runs at all 23
  spots: 40 of 69). Outcomes agree in 9 of the 18 trials, and the jaws close at a heading a median
  35 deg from the sim's, always to the same side (plain ACT: 14 deg, to either side, 5 trials).
- **After delivering, vACT+ starts again and reaches for the place it was told**, where nothing lies
  any more: all 12 trials that delivered at the first hold went out again, and 8 of them had shut the
  jaws there a second time within the 15 s. In the sim (E34's reset-area trials) it does so in 69 of 70 delivered trials; plain
  ACT in 1 of 166, the ResNet-18 with the coordinate in 3 of 123, the ViT without it in 7 of 24.
- The ViT does not disturb the command stream: commands leave every 33 ms, 44 ms at a look (plain
  ACT 41 ms), 56 ms at most.

Figure: `outputs/sim_t12/e34v/e35_real_run.png` (`plot_e35.py` beside it; table of all trials
`e35_pairs.csv`).

**The run.** `tools/policy_eval_places.sh` as E30 (the expert puts the block at each place, the policy
has 450 ticks at 30 Hz, one look per 100 actions, scoring from the overhead picture with the arm at
home), tag `e34v`. The first six of E30's twelve places; per place T10 seed 3 and the three vACT+
runs, their order alternating. vACT+ is told the block's place as the detector saw it just before the
trial (`target_xy`; log: "coordinate token: block at 0.282, 0.017 m -> [0.138, 0.052]"). 24 trials in
62 minutes. Before the start: a fresh overhead picture against E33's (the mug gone, mat clear, block
studs up, follower parked).

In brackets: degrees off square at the first closing at the block.

| place: where the block lay (x, y m; turn deg) | plain ACT (T10 seed 3) | vACT+ run 1 | run 2 | run 3 | sim, same spots (plain, runs 1, 2, 3) |
|---|---|---|---|---|---|
| 1: 0.27 to 0.28, 0.02; 18 to 21 | yes (13) | yes, let go by the script (19, on nothing; took it at the second try) | yes (52) | no (72) | yes, yes, yes, yes |
| 2: 0.17 to 0.19, 0.17 to 0.18; -26 to -33 | yes (7, on nothing; took it at the second try) | yes (45) | no (67) | no (68) | yes, no, no, no |
| 3: 0.25, 0.13 to 0.14; 11 to 14 | yes (11) | yes (24) | yes (3) | yes (32) | yes, yes, yes, no |
| 4: 0.18 to 0.20, 0.17 to 0.18; 13 to 17 | no (22; block hollow side up) | yes (10) | yes (6) | yes (22; held by the thin side) | yes, no, no, yes |
| 5: 0.25 to 0.28, 0.05; -1 to -5 | yes (13) | yes (5) | yes (29) | yes (12) | yes, yes, no, yes |
| 6: 0.27 to 0.28, 0.03 to 0.05; 44 to 50 | no block (see below) | yes (48) | no (90) | no (jaws shut on the block's length at the last tick) | -, no, yes, yes |
| in the bowl | 4 of 5 | 6 of 6 | 4 of 6 | 3 of 6 | 5 of 5; 3, 3, 4 of 6 |

- Block face (not controlled, E29): vACT+ studs up 4 of 8, hollow side up 9 of 10. Four of its five
  failures were studs up; all five lay across the jaws. Too few trials to separate face from turn.
- T10 seed 3 in E30: 8 of 12 at the twelve places. Here 4 of 5: the control behaves as before.

**The first closing at the block, arm against sim at the same spots** (`closing_points.py real` and
`sim`, medians; the sim trial is the same checkpoint with the block where the detector saw it).

| | vACT+ on the arm (17 closings in 18 trials) | vACT+ in the sim (18) | plain ACT on the arm (5) | plain ACT in the sim (5) | the 49 demonstrations |
|---|---|---|---|---|---|
| time of the first closing (s) | 4.0 | 3.7 | 7.4 | 3.8 | 4.3 |
| block to the side of the jaws (mm) | 16.9 | 16.6 | 28.4 | 6.7 | 5.7 |
| turn off square (deg) | 29.0 | 35.9 | 12.7 | 4.2 | 4.3 |
| turn over 30 deg | 8 | 10 | 0 | 0 | 0 |
| the closing held the block | 12 of 18 | 16 of 18 | 3 of 5 | 5 of 5 | 49 |
| delivered | 13 | 10 | 4 | 5 | |

- vACT+ on the arm by the turn of its first closing: 0 to 35 deg 10 of 10 delivered, 35 to 55 deg 3 of
  3, over 55 deg 0 of 4. In the sim at the same spots: 8 of 9, 2 of 5, 0 of 4. Between 35 and 55 deg
  the real jaws took every block and the sim's fewer; 3 and 5 trials do not settle it.
- The jaws' heading follows the place and not the block. On the arm by place (the heading square to
  the block in brackets): place 1 89, 57, 36 deg (108); place 2 108, 123, 127 (60); place 3 107, 136,
  127 (104); place 4 128, 112, 111 (105); place 5 93, 56, 77 (87); place 6 92, 50 (137). Places 3, 4
  and 5 happen to suit, place 2 does not.
- Arm against sim, the same checkpoint at the same spot: vACT+'s jaws close at a heading 5 to 73 deg
  smaller on the arm (median 35 deg, all 17 the same way); plain ACT's -14 to +25 deg (5 trials). The
  jaws' turn is the part of vACT+'s motion the coordinate does not fix, and there the real pictures
  and the sim's lead the ViT to different motions. Outcomes: both delivered 7, arm only 6, sim only 3,
  neither 2 (exact test on the 9 that differ: p = 0.51).
- Why 13 of 18 here against 23 of 49 in the sim's reset area: there the block's turn is drawn at
  random (first closings a median 44 deg off, 66 % over 30 deg); at these six places 9 of 17 lay within
  30 deg of the jaws.

**vACT+ does the task twice.** Its first cycle is over after about 8 s (plain ACT's first closing
alone comes at 5 to 12 s here), the arm is back at the rest pose, and the next look starts the task
again: the arm goes to the told place and shuts its jaws there.

- On the arm: all 12 trials that delivered at the first hold left the rest pose again at 9 to 11 s
  and reached out with the jaws opening (joint logs); 8 of them had shut the jaws on nothing at the
  place before the 15 s were over. After a miss the second try comes too late: run 1 at place 1 held the block over the bowl at the last tick, run 3 at place 1 held it
  at the place (scored a failure), run 3 at place 6 had just shut its jaws on it.
- In the sim (E34's reset-area trajectories; the jaw pads back within 4 cm of where the block had
  lain and under 5 cm, after the block has left): vACT+ 19 of 19, 24 of 25 and 26 of 26 delivered
  trials, at a median 12 s; plain ACT 1 of 166; T16 3 of 123; T15 7 of 24.
- So with the coordinate the ViT model acts on the place alone: it does not need to see a block there.
  My reading. For the two-block experiment this is what the coordinate is for (which block), and it
  also means the trial has to stop when the block is in the bowl, or the second reach will disturb
  whatever lies at the place.

**Timing.** Inference at the first look 90 to 93 ms (plain ACT 154 to 157 ms; both include the first
call). Gaps between commands (`p*_joints.csv`): vACT+ median 33 ms, 99th percentile 44 ms, largest
56 ms over 7,683 commands; plain ACT 33, 41 and 54 ms over 2,644. The four later looks of a trial
each show as one gap of 44 ms (41 ms).

**How the run ended, and what was changed.**

- Run 3 at place 6 missed, came back, and at the last tick was shutting its jaws on the block the long
  way (command -0.18 rad, reading 0.50 rad: the block's 64 mm between the jaws). The script's home
  move opens the jaws before it leaves, to 0.5 rad, which did not let go of a block that holds them at
  0.50. The block rode home in the jaws, stayed there through plain ACT's trial at place 6 (its
  gripper read 0.49 rad throughout; the trial is left out), and fell out when the arm looked around
  for it with the wrist camera: it lies on the mat at about x 0.50, y -0.14 m, 0.48 m from the base,
  below the lower edge of the overhead picture and out of reach.
- `tools/look_around.py --home` now opens the jaws to 0.95 rad (as wide as the policies and the
  demonstrations open them) for 1.2 s before the arm leaves. Tried on the arm with nothing in the
  jaws: reading 0.949 rad, then home.
- `tools/policy_eval_places.sh` writes `held_end` to `trials.csv`: the gripper's reading if the jaws
  held something when the policy stopped (the reading stays more than 0.045 rad above the last
  command), else empty. The arm lets go where it stands, so a block held over the bowl at the last
  tick still counts as delivered; such a success is now marked. On this run's logs the rule marks
  exactly the three trials named above and plain ACT's at place 6.
- **The same rule on the joint logs of the earlier runs** (E30's 48 trials, E31's 36, E32's 36, E33's
  6): one more trial ended with a hold, and it was scored a success. T7 at place 9 in E30 (block
  hollow side up) took the block at 5 s and never let go: over the bowl at 6.5 s, back at the rest
  pose with it at 10 s, out again, and over the bowl side with it at the last tick (reading 0.14 rad
  against a command of 0.09), where the script's opening dropped it in. By the policies' own release
  E30 reads: T7 7 of 12 (hollow side up 5 of 7), all four policies 27 of 48 (hollow side up 13 of
  19); studs up unchanged at 14 of 29. E28 and E29 have no joint logs; one success of E29 (T8 at
  place 5) ended with the gripper at 0.054 rad, where a hold by a rim or the thin side reads 0.05 to
  0.06: not resolvable.

**How.**

```
# desktop, hands-free (wrapper ~/claude-scratch/places_run.sh; places 1 to 12 of E30, stopped after 6)
tools/policy_eval_places.sh e34v "<the twelve places>" T10s3=<T10_s3/final> T14s1=<T14_vit_coord_s1/final> T14s2=... T14s3=...
# run directory places_eval_e34v_20261211_124447, copied to outputs/sim_t12/e34v/ (git-ignored; run.log beside it)
python tools/analysis/closing_points.py real outputs/sim_t12/e34v --out outputs/sim_t12/closings
# the sim with the block where it lay in each placed trial (23 spots, trials.csv order), per checkpoint
python tools/sim_policy_eval.py <ckpt> --look bench --max-velocity 1.5 --max-lag 0.2 --at "<x,y,yaw;...>" \
  --csv outputs/sim_t12/<tag>_e34vspots.csv --traj outputs/sim_t12/<tag>_e34vspots.npz
python tools/analysis/closing_points.py sim outputs/sim_t12/<tag>_e34vspots.npz e34vspots_<tag> --out outputs/sim_t12/closings
python outputs/sim_t12/e34v/plot_e35.py      # every number above, e35_pairs.csv, the figure
```

**Not done / open.**

- **Places 7 to 12** (24 trials) and plain ACT at place 6. They need the block back on the mat by
  hand. 18 trials leave vACT+'s rate between about 47 and 90 % (95 %). Started on 12 Dec and stopped
  after three trials at place 7 (below); places 8 to 10 and one trial at place 11 run in the night to
  13 Dec (below). Still open, 15 trials: place 11 (vACT+ runs 3 and 1, plain ACT), place 12 (all
  four), vACT+ run 1 with its intact weights at places 1 to 7, plain ACT at place 6.
- The second reach was not looked for in plain ACT's earlier real runs.
- What would give the ViT the block's turn (E34's open point) stands as it was; the arm confirms that
  this is what vACT+ lacks here.
- State at the end: follower parked, torque off, jaws open at 0.5 rad; drivers and cameras running;
  no relay, policy, expert or sim running on the desktop; the block on the mat out of reach (above).

### E35, 12 Dec: the second half started; three trials at place 7, then plain ACT flung the block off the mat (14:17-14:27)

Daniel had restarted the desktop and put the block back on the mat ("the area clear if you did need to
drive the real robot").

**Before the arm moved.**

- vACT+ seed 1 on the desktop replaced by the intact weights (SHA-256 `0819f398e1ba`, the damaged copy
  kept beside it as `model.safetensors.damaged`); all four checkpoints equal by SHA-256 to the verified
  ones on the Windows machine. Desktop at commit `63b405c`.
- Drivers and cameras started (the arms are found by their USB serial numbers, the wrist camera by its
  USB port, the overhead colour device by its interface, so a restart cannot swap them): overhead
  30.0 Hz, wrist 28 Hz, no "cannot open".
- Fresh overhead picture against 11 Dec's pre-trial pictures: the bowl at (0.2608, -0.1824) m against
  (0.2605 to 0.2612, -0.1824 to -0.1826); the picture 3 % brighter (mean of the mat patch 54.7, 58.1,
  68.3 against 50.6 to 52.3, 55.7 to 57.2, 65.3 to 66.2, BGR); mat clear; the block on the mat studs
  up at (0.247, 0.111). The leader at rest within 0.005 rad of where the follower stood at the first
  tick of 11 Dec's first trial (gripper 0.017). The wrist picture at the parked pose is dark as on
  11 Dec.

**The run.** `FIRST=7 ~/claude-scratch/places_run.sh e35b "<the twelve places>" T10s3=... T14s1=...
T14s2=... T14s3=...` (`policy_eval_places.sh` has `FIRST` and `LAST` now: only those places, with their
numbers and the policies' order as in the whole run). Run directory
`places_eval_e35b_20261212_141709`, copied to `outputs/sim_t12/e35b/`.

| place 7 (0.264, 0.081, -68 deg) | block lay at | face | result | first closing (`closing_points.py real`) |
|---|---|---|---|---|
| vACT+ run 2 | 0.286, 0.079, -69 deg | studs | in the bowl | at 5.0 s on the block, 13 mm to the side, 70 deg off square, held (0.137 rad) |
| vACT+ run 3 | 0.279, 0.090, -69 deg | hollow (one drop did not turn it) | no: block left at 0.239, 0.121 | at 5.2 s on nothing, 32 mm to the side, 90 deg off square |
| plain ACT (T10 seed 3) | 0.275, 0.106, -72 deg | studs (on its side after the first drop, studs up after the second) | no: block flung off the mat | none found at the block; jaws shut on nothing at 5 s (-0.153 rad) |
| vACT+ run 1 (intact weights) | | | not run | |

- **How it ended.** Plain ACT shut its jaws at the block at 4 to 5 s and read -0.153 rad, shut on
  nothing; the block left its place with the gripper all the same (film: under the gripper from 4.6 s,
  not between the pads). When the arm swung to the bowl the block flew off (frames 77 and 80 of
  `p7_T10s3_trial.mp4`, 6.4 and 6.7 s; contact sheet `p7_T10s3_flung_sheet.png`): up and out of the
  overhead picture past the arm's base. It lies behind the base, off the mat.
- The look-around with the wrist camera reported four places 0.9 to 1.4 m from the base, all false (a
  keyboard and other bright things beside the bench, `p7_T14s1_lost/sheet.png`); the run stopped itself
  ("the block is out of the overhead picture").
- vACT+ run 2 delivered a block lying 70 deg off square to its jaws, above the 55 deg over which none
  of 4 delivered on 11 Dec. One trial.
- **Twice in two sessions the block has left the mat** (11 Dec: carried home along its length and
  dropped out of reach; 12 Dec: flung in the swing), each time after fewer than 25 trials; E30 to E32
  had run their 48, 36 and 36 trials to the end. A hands-free run of 24 trials cannot be counted on to
  finish as the bench is. A rim round the mat would keep the block in reach; that is a change to the bench and Daniel's to
  decide.
- State at the end: follower parked, torque off, jaws shut; drivers and cameras running; no relay,
  policy or expert running; the block off the mat behind the arm's base.

### E35, night to 13 Dec: places 8 to 10 and one trial at place 11; then the reset lost the block out of reach (12 Dec 23:58 to 13 Dec 00:36)

Daniel, 12 Dec about 23:50: "No rim around the mat. It wouldnt' work any way. I'm back now and have
replaced the block."

**Before the arm moved** (23:53 to 23:58).

- The desktop up since the afternoon's restart, drivers and cameras as left: overhead 29.98 Hz, wrist
  30.03 Hz, follower and leader joint states 30.00 and 30.24 Hz. Nothing else running.
- The four checkpoints equal by SHA-256 to the verified ones (`b3209b81177c`, `0819f398e1ba`,
  `e8c6e3d45cd7`, `1a79ec8fd72b`). Desktop pulled to `5796df5`.
- Fresh overhead picture beside the afternoon's pre-trial picture, by eye: bowl where it was, mat
  clear, the block on the mat studs up. The leader's rest pose equal to the afternoon's to 0.001 rad.
  The wrist picture at the parked pose dark as before.

**The run.** One script on the desktop (`~/claude-scratch/places_chain_e35.sh`) for the 28 trials still
open, in the order that loses least if the block goes: places 8 to 12 with all four policies (tag
`e35c`), then places 1 to 7 with vACT+ run 1 alone, then place 6 with plain ACT alone, the follower
parked between them. 14 trials ran, all in the first part. Run directory
`places_eval_e35c_20261212_235833`, copied to `outputs/sim_t12/e35c/` (`run.log`,
`closings_real_e35c.csv`, `after_run_overhead.png` beside it).

In brackets: degrees off square at the first closing at the block (`closing_points.py real`).

| place: where the block lay (x, y m; turn deg) | plain ACT (T10 seed 3) | vACT+ run 1 (intact weights) | run 2 | run 3 |
|---|---|---|---|---|
| 8: 0.23 to 0.24, 0.18 to 0.19; -22 to -25 | yes (54, on nothing; took it at the second try, 17) | yes (44) | no (62, on nothing; block hollow side up; held by its thin side at the last tick) | no (66, on nothing; took it at 13.8 s and held it at the last tick) |
| 9: 0.25 to 0.26, 0.04 to 0.05; -36 to -40 | no (3, on nothing, 32 mm to the side; no second try) | yes (23) | yes (8) | yes (10) |
| 10: 0.29 to 0.30, 0.00; 41 to 44 | no (44, on nothing, 64 mm to the side) | no (no closing at the block; the block ended 26 cm to the side) | no (50, on nothing); block put down 36 mm from the place, 6 mm over the tolerance: not a placed trial | no (68, on nothing, the jaw tip 48 mm up) |
| 11: 0.20, 0.14; -78 | not run | not run | no (76, on nothing; the block pushed 17 cm outward) | run with the block out of reach: not a trial |
| in the bowl, placed trials | 1 of 3 | 2 of 3 | 1 of 3 | 1 of 3 |

- **E35 so far, placed trials at places 1 to 11:** plain ACT 5 of 9; vACT+ run 1 6 of 6 with the
  damaged weights and 2 of 3 with the intact ones, run 2 6 of 10, run 3 4 of 10: vACT+ 18 of 29.
- **The turn still decides vACT+'s trials.** Tonight, first closings at the block under 55 deg off
  square: 4 of 4 delivered; over 55 deg: none of 4. With 11 Dec and place 7: under 55 deg 17 of 17,
  over 55 deg 1 of 10 (placed trials with a closing at the block). The one trial put down outside the
  tolerance closed at 50 deg on nothing.
- **No policy delivered at place 10** (x 0.29, the farthest of the twelve; block lying 44 deg). Plain
  ACT closed 64 mm to the block's side; vACT+ run 1 never closed within 9 cm of it.
- vACT+ run 3 at place 8 and run 2 at place 8 had the block in the jaws when the 15 s ran out
  (`held_end` 0.122 and -0.024 rad), both away from the bowl: scored as failures.
- **How it ended.** vACT+ run 2 at place 11 shut its jaws on nothing at 3.4 s, 76 deg off square, and
  pushed the block 17 cm outward to (0.323, 0.253), 0.41 m from the pan axis. The reset took it there
  and lost it in the lift; it came to rest leaning at (0.361, 0.298), 0.47 m from the pan axis, where
  the expert refuses ("cannot be reached, not even low"). The script then ran vACT+ run 3's trial with
  the block lying there (`placed` 0: not a trial) and began plain ACT's; stopped by hand at 00:36.
- `policy_eval_places.sh` now ends the run when the expert reports the block out of reach (commit
  `6945182`, pulled on the desktop).
- **Three sessions, three stops by the block**: carried home and dropped (11 Dec), flung by plain ACT
  (12 Dec), lost by the reset after a policy pushed it to the edge of reach (13 Dec). No rim (Daniel,
  above): the block goes back by hand each time.
- **The sim at the same spots** (`outputs/sim_t12/e35c/sim_spots.sh`: each of the four checkpoints with
  the block where it lay in each of the 13 trials): plain ACT 11 of 13; vACT+ 7, 5 and 4 of 13. At
  each run's own placed spots vACT+ delivers 4 of 9 in the sim and 4 of 9 on the arm, with the same
  outcome in 3 of the 9 trials; plain ACT 3 of 3 in the sim against 1 of 3 on the arm.
- **By place the sim and the arm disagree for vACT+.** Place 10: no delivery on the arm; in the sim 11
  of 12 (the three runs at the four spots). Place 9: 3 of 3 on the arm; in the sim 3 of 12 (run 1 3 of
  4, runs 2 and 3 none). Place 8: 1 of 3 on the arm, 1 of 12 in the sim. With 11 Dec the outcomes agree
  in 12 of 27 vACT+ trials: the sim gives vACT+'s rate on the arm (14 of 27 against 17 of 27) and not
  the trials or the places where it delivers.
- Not done: the 15 trials listed under "Not done / open" above
  (`~/claude-scratch/places_chain_e35b2.sh` is ready for them, not started).
- State at the end: follower parked, torque off, jaws open at 0.5 rad; drivers and cameras running; no
  relay, policy or expert running; the block at the mat's far left corner, out of reach.

## E36. Two identical blocks in the sim: the one-block models in front of two; the paper's experiments set up, their training stopped part-way (11 Dec 2026, afternoon to 21:30; 12 Dec: the checkpoints brought here, a download fault found)

**Asked.** Daniel, 11 Dec: "let's do the two block test in sim compare the two policies", and after the
first result: "please can you recreate the paper in SIM only. Then we'll try the real." The paper is the
CoRL 2026 vACT+ paper (`D:\git\ai\overleaf-thesis\main.tex`).

**Where it stands.** Done: the two-block scene and evaluator, the first comparison (the models of E34,
trained on one block, in front of two), the two-block training data, the paper's other models and probes
in the trainer and the evaluator, and the 5 x 5 grid for plain ACT and vACT+. **Not done: any model
trained on two blocks.** The 30 training runs were stopped by Modal at 20,000 to 60,000 of their 80,000
steps (below), and the attempt to finish them on this machine was stopped for lack of memory. Nothing
below is the paper's main experiment yet.

**Answer so far: the models trained on one block, shown two.** 49 scenes, each with either block meant
(98 trials a run); scored as the paper scores, by which block first rises above 5 cm.

| trained on one block (E34) | told | meant block picked up | other block picked up | no pick | meant block in the bowl | other block in the bowl |
|---|---|---|---|---|---|---|
| plain ACT (T10, 4 runs) | nothing | 39.8 % (42, 42, 37, 39) | 39.8 % | 20.4 % | 31.8 of 98 (34, 31, 32, 30) | 31.8 |
| T16: ResNet-18 + coordinate | the meant block's place | 41.5 % (42, 38, 45) | 40.5 % (40, 39, 43) | 18.0 % | 25.7 (22, 27, 28) | 25.0 (21, 24, 30) |
| T15: ViT-B/16 | nothing | 21.8 % (23, 19, 22) | 21.8 % | 56.5 % | 12.7 (13, 12, 13) | 12.7 |
| T14 = vACT+: ViT-B/16 + coordinate | the meant block's place | 76.2 % (76, 72, 81) | 0 % | 23.8 % | 41.7 (37, 46, 42) | 0 (0 of 294 trials) |

A model that is told nothing sees the same thing whichever block is meant, so its one trial per scene
counts for both meanings and its two pick columns are equal by construction.

- **vACT+ takes the block it is told and never the other one**: 224 picks, 224 of them the meant block;
  it touches the meant block first in 93 of 98 trials and lifts the other one in 2 of 294. It was never
  shown two blocks. The other block is pushed more than 10 mm in 25 of 294 trials.
- **This is not what the paper found for its one-block model** (there the model trained on one block
  ignored the coordinate: the wrong block in 24 and 38 % of trials, n = 20, which is the paper's reason
  for training on scenes with two). Here the ViT does not read the block from the 224 x 224 pictures
  (E34), so the coordinate is all it has to go by, with one block as with two.
- **Plain ACT takes one of the two and cannot know which is meant.** It delivers a block in 127 of 196
  scenes, and which one follows the layout: the one at larger y (further from the bowl side) in 107 of
  the 127. Half of its picks are right by construction, so 32 of 98.
- **The ResNet-18 with the coordinate ignores it with two blocks as with one** (E34): 122 of its 241
  picks are the meant block. It pushes the other block in 185 of 294 trials.
- **A second block on the mat costs each model something.** The meant block alone at the same 98 places
  (controls): plain ACT 76.0 in the bowl (77, 73, 74, 80), T16 76.0, T15 16.7, vACT+ 45.7 (42, 44, 51).
  With two blocks vACT+ delivers 41.7, and its losses are grasps, not choices: 21 % of its trials lift
  the meant block and lose it on the way (the jaws do not turn to the block, E34 and E35).
- By how far apart the blocks lie (90 to 421 mm) nothing changes for vACT+: no wrong block at any
  distance.

Figures: `outputs/two_block/e36_two_blocks.png` (in the bowl, with the one-block controls),
`outputs/two_block/e36_selection.png` (picks, the paper's scoring).

**One block on a 5 x 5 grid** (the paper's spatial test; 23 cells, 20 trials a cell, 460 trials a run;
pickup: the block rises above 5 cm; approach: the jaw pads' midpoint comes within 6 cm of the block).

| trained on one block | pickup | approach | in the bowl | pickup, trained region (12 cells) | pickup, the other 11 cells |
|---|---|---|---|---|---|
| plain ACT (T10, 4 runs) | 57.7 % (59, 58, 53, 62) | 84.9 % | 43.5 % | 86.4 % | 26.5 % |
| vACT+ (T14, 3 runs) | 62.0 % (59, 65, 62) | 95.0 % | 29.8 % | 81.0 % | 41.2 % |
| T16, one run of three | 60.4 % | 89.6 % | 39.1 % | 89.6 % | 28.6 % |

- The paper's vACT+ trained on continuous places: 67.9 % pickup and 97.3 % approach on its grid. vACT+
  here: 62 % and 95 %. (Corrected 14 Dec: the paper's two numbers are for its trained region; like
  for like in E36, 14 Dec 10:31.) It reaches every cell but the far corner (x 0.34, y 0.28: 15 %).
  Plain ACT does not reach the two far cells at y 0.28 (25 and 0 %). Both pick up little in the
  column by the bowl (y -0.06: plain ACT 5 to 36 %, vACT+ 8 to 20 % and 70 % at x 0.34).
- Outside the places the demonstrations cover vACT+ picks up more than plain ACT (41 against 27 %);
  inside them less (81 against 86 %), and it delivers less everywhere (30 against 44 %): the lost
  grasps again.
- T15 (three runs) and two runs of T16 were being scored when the queue was stopped; they are missing.
- Figure: `outputs/two_block/e36_grid.png`. Trained region: the cells with at least five of the 233
  training places within 40 mm of the centre.

**What the paper has and this cannot show as it stands** (for Daniel to decide):

- Its "Tier A" (a model trained at two fixed places, 8 % pickup on the grid) has no counterpart: no
  such training data exists here; all demonstrations are at scattered places.
- The bowl moved by 22.5 cm and the overhead camera moved by 1 to 5 cm: the bowl and the bench are a
  photograph in the overhead picture (E17), so neither can be moved without changing how the picture
  is made.
- The paper's blocks stand at two fixed places ("Block 1", "Block 2"); here both lie anywhere in the
  reset area, so its per-block columns become one pooled number.

### E36 how: scene, evaluator, scoring

- **Scene.** `sim_replay.Sim(blocks=2)` (or 3): the scene file is unchanged; the extra blocks are copies
  of the `duplo` body and of its ten contact pairs, made from the file's text when it is loaded
  (`two_block_xml`). Checked: one block as before (E34's reset-area run of T10 seed 3 byte for byte,
  CSV and trajectories), 20 joints and 22 contact pairs with two blocks, both drawn in the bench look.
- **The set.** `tools/sim_policy_eval.py <checkpoint> --look bench --max-velocity 1.5 --max-lag 0.2
  --trials 49 --seed 0 --second area --second-seed 1 --min-sep 0.09`: block A at the 49 reset-area
  places of E27 and E34 (x 0.17 to 0.30, y -0.05 to 0.20 m), block B at random in the same area at least
  90 mm from A, centre to centre, at a random heading. A checkpoint that is told runs every scene twice
  (told A, told B); the scene is the same both times. `--trials 100` keeps the first 49 scenes as they
  are (the set meant for the two-block models). `--alone a|b`: one block alone at the same places.
- **A trial** ends when a block has lain in the bowl, out of both jaws, for 15 ticks, or after 450
  ticks: vACT+ goes back to the told place after delivering (E35) and would otherwise disturb the
  count. One look per 100 actions, as everywhere.
- **Scoring**, the paper's definitions (`tools/analysis/paper_sim.py`): correct or wrong pick by which
  block is first above 5 cm, no pick if none is; task success: the meant block in the bowl; the meant
  block's end as never picked up / dropped on the way (lifted, ends on the mat more than 12 cm from
  the bowl) / missed the bowl / still held. `tools/analysis/two_block.py` gives the same runs by what
  ends in the bowl, with the one-block controls trial by trial.
- **The grid.** `--grid "0.10,0.34,5;-0.06,0.28,5" --per-cell 20 --cell-radius 0.02`: the block within
  20 mm of each cell's centre at a random heading. Two cells (x 0.10 and 0.16 at y 0.025) lie under the
  resting arm and get no trials; a draw that touches the arm or the bowl elsewhere is drawn again.
- The evaluator now renders the pictures only at the ticks the policy looks (it takes the next action
  of its plan otherwise): results identical, CSV and trajectories, in half the time.
- Result files: `outputs/two_block/<run>_two.{csv,npz,log}` (two blocks), `<run>_b` (B alone; A alone
  is E34's `outputs/sim_t12/<run>_area`), `<run>_grid`.

### E36 data: two-block demonstrations made from the one-block sim episodes

The paper's "forced ambiguity": every scene is in the data twice, once with each block picked, so the
pictures cannot tell which block is meant.

- `python tools/sim_two_block_dataset.py danbhf/so100_sim_replay_teleop_v0 danbhf/so100_sim_replay_teleop_v0_turned`
  -> `danbhf/so100_sim_replay_teleop_v0_two` (40 episodes, 10,457 frames) and
  `danbhf/so100_sim_replay_teleop_v0_turned_two` (144 episodes, 37,416 frames). Each of the 184 sim
  episodes of T10's data is replayed from its own commands with a partner episode's block lying where
  the partner's block started; the partner is replayed with this one's. A pair is kept only if both
  replays deliver and leave the other block where it lay (within 2 mm and 2 deg).
- Pairs are drawn within the 166 trained episodes and within the 18 held-out ones (every tenth), so
  the held-out frames stay held out. All 184 episodes are in mirrored pairs; episode order and numbers
  are those of the one-block sets.
- 193 replays tried: 2 did not deliver, 1 moved the second block. The two blocks lie 76 to 421 mm
  apart (quartiles 101, 142, 195). The second block moved 0.00 mm at most. The joints against the
  one-block recording: median 0.06 deg, over 1 deg in 9 episodes (grasps on a knife edge, from real
  episodes 21, 26 and 40).
- Two episodes (both from real episode 21) do not deliver from their recorded start, with or without
  a second block: the start is stored rounded to 0.1 mm. They start within that rounding
  (`block_start_used` in `meta/sim_replay.json`).
- A pair looked at: the same first picture, a different block picked (`outputs/two_block/pair_check.png`).
- `tools/training/block_xy.py` on all five sets: per episode the meant block's place, its pixel in the
  overhead picture and the second block's place (`block_xy.json`). The meant block's place is the same
  in the two-block sets as in the one-block sets, episode for episode.

### E36 models: what was started, and where it stopped

T10's recipe (batch 8, lr 1e-5, 80,000 steps, `--val_freq 4000`), three seeds each, on the 49 real
one-block episodes with the two two-block sim sets (T23 and T24: the two sim sets alone).

| runs | model | trainer options | checkpoints on the Modal volume, steps (seeds 1, 2, 3) |
|---|---|---|---|
| T17 | plain ACT | | 60,000, 50,000, 50,000 |
| T18 | vACT+ | `--backbone vit_b_16 --coord` | 30,000, 30,000, 20,000 |
| T19 | ResNet-18 + coordinate | `--coord` | 40,000 each |
| T20 | ViT-B/16 | `--backbone vit_b_16` | 20,000 each |
| T21 | vACT+, wrist camera only | `--backbone vit_b_16 --coord --cameras wrist_cam` | 50,000 (cut short, see 12 Dec: 40,000 is used), 40,000, 40,000 |
| T22 | vACT+, overhead camera only | `--backbone vit_b_16 --coord --cameras overhead_cam` | 40,000 each |
| T23 | plain ACT, sim data only | | 50,000, 50,000, 30,000 |
| T24 | vACT+, sim data only | `--backbone vit_b_16 --coord` | 20,000 each |
| T25 | ViT-B/16 + instruction | `--backbone vit_b_16 --language` | 20,000 each |
| T26 | ViT-B/16 + marker | `--backbone vit_b_16 --marker` | 20,000 each |

Run names `real_sim_twin_turned_two_v0_b8_T17_resnet_s1` and so on (`outputs/two_block/round1.sh`,
`round1b.sh`); T23 and T24 `sim_twin_turned_two_v0_b8_...`.

- **Stopped by Modal.** 24 runs started at 20:19 and 6 at 20:33, each on an H100. At about 21:15 every
  one ended with `ConflictError: workspace ac-JibDlM0FobWHTvTXcCIuuS is disabled` (about 26 GPU-hours
  in all). The cause (Daniel, 12 Dec): the credits were used up. Nothing was relaunched on Modal. The volume `so100-train` is readable and holds a checkpoint with its training state every
  10,000 steps.
- **Stopped on this machine.** The runs can be finished from those checkpoints on the RTX 5090
  (`outputs/two_block/local_one.sh`, `local_queue.sh`; frames decoded once to `D:\so100_frame_cache`,
  about 112 GB). The decoding and the grid queue running beside it were stopped at 21:23 because the
  machine was low on memory (63 GB, of which WSL holds 15). No run was resumed. A quarter of the first
  set is decoded (23 GB on D:).
- The language model (`--language`): the instruction's frozen SigLIP-base text embedding (768 numbers,
  `tools/training/language_embeddings.json`, computed once with the thesis repo's environment) through
  one linear layer in the coordinate token's slot; "pick the block on the left" for the block at larger
  y, "on the right" for the other, "pick the block" for a real episode with one block (49, 18 and 22
  episodes in a smoke run on the real set and the first two-block set).
- The marker model (`--marker`): a disc of radius 10 px, colour (255, 60, 60), at the meant block's
  pixel in the overhead picture, nothing else told. Checked: the disc lies on the meant block
  (`outputs/two_block/marker_check.png`) and is the same in the trainer's and the evaluator's picture
  formats.
- Every option trained six steps on this machine and its checkpoint ran in the evaluator (plain, vACT+,
  wrist camera only, instruction, marker).

### E36, 12 Dec: the checkpoints brought to this machine, a download fault found, resuming checked

Daniel, 12 Dec: "Yeah I'm out of credits, I'm using the machine now, but I'll restart the machine in a
bit and we can train on here." Nothing was trained on 12 Dec before that restart; what was done is light
work: the checkpoints fetched and checked, the queue written.

**The checkpoints.** The last checkpoint of each of the 30 runs was fetched from the volume to
`E:\so100_train\<run>\` (35 GB; a junction at `outputs/train/<run>`; `outputs/two_block/fetch_all.sh`).
T21 seed 1's checkpoint at 50,000 is cut short on the volume itself (its training state is 218 MB of
1,012: the run was stopped while writing it), so that run goes on from 40,000; the cut one is kept in
`E:\so100_train_damaged`.

**The download fault.** `modal volume get` now and then leaves the end of an 8 MiB block unwritten: the
file has its full size, and 2.9 to 4.4 MiB of it are zeros, ending on a multiple of 8 MiB. No error is
reported. How it was found: the resume check below failed on one file, `torch.load` refused two, and
two downloads of the same file differed. Loading proves nothing either way: a training state with one
bit flipped loads without complaint (tried), safetensors has no checksum, and two of the four damaged
files of 12 Dec loaded.

| file | fetched | zeros | what they stand in | used for |
|---|---|---|---|---|
| T14 seed 1 (vACT+, one-block data), `final/model.safetensors` | 11 Dec 10:52 | 4.25 MiB | 47 % of `backbone.vit.encoder.layers.encoder_layer_8.mlp.0.weight` (1,114,112 of 2,359,296 values) | **every result of this run so far**: E34, E35 run 1 (the desktop's copy has the same checksum), E36 |
| T19 seed 3, checkpoint 40,000, `model.safetensors` | 12 Dec | 4.06 MiB | 45 % of `backbone.layer4.0.conv2.weight` | nothing: found before training went on from it; it loaded without error |
| T21 seed 2 (40,000), T22 seed 1 (40,000), T25 seed 3 (20,000), `training_state.pt` | 12 Dec | 4.44, 3.13, 4.44 MiB | optimizer moments | nothing; T22's loaded without error |
| T11_real56, T16 seeds 1 and 3, `final/training_state.pt` | before 12 Dec | 4.06, 3.81, 2.94 MiB | optimizer moments | nothing: a finished run's training state is not used |

- **Every file was fetched a second time and compared by SHA-256**; where two copies differed, more
  were fetched until two agreed (`outputs/two_block/verify_fetch.py`). The 30 checkpoints: 240 files,
  34.9 GiB: 236 equal, the 4 above replaced; one of the second copies was itself damaged and a third
  settled it. The finished runs: `final` without the training state of the 32 run folders that are on
  the volume, 224 files, 7.8 GiB: all equal once T14 seed 1's weights were replaced. The three damaged
  training states of finished runs were replaced as well. Ten run folders here were trained on this
  machine and are not on the volume.
- `outputs/two_block/zero_holes.py` reads every `model.safetensors` and `training_state.pt` and reports
  runs of 64 KiB or more of zeros. After the repair the only ones left are two runs of 0.996 MiB at
  the same place in every training state (optimizer moments of a parameter that gets no gradient).
  All 30 checkpoints load, weights and state, with the step their name says
  (`check_checkpoints.py`).
- In all: 9 damaged copies in about 250 downloads of a file over 100 MB.
- **What the damage did to vACT+ seed 1, open loop:** nearly nothing. Held-out error of the damaged
  file 4.74 deg (per joint 3.60, 5.10, 4.97, 4.79, 6.25, 3.72), of the intact one 4.75 (3.60, 5.10,
  4.95, 4.80, 6.34, 3.71); Modal's log at the end of training: 4.75 (3.61, 5.11, 4.96, 4.80, 6.34,
  3.71). Scored by resuming a copy of each for 20 steps at a learning rate of 1e-7. Closed loop it is
  not measured yet; seed 1 was the weakest of the three in E34 (19 of 49; 25, 26) and in E36 (68 picks
  of 98; 72, 81). The damaged file is kept as `final/model.safetensors.damaged`.

**Does a Modal checkpoint go on correctly here?** One run of each of the ten configurations: a copy of
its checkpoint trained 100 steps on this machine (one process, frames decoded from the videos), then
scored on the held-out frames; beside it the Modal run's own held-out error at the checkpoint
(`outputs/two_block/resume_test.sh`). Same weights, 100 more steps, so close and not equal.

| run | checkpoint | held-out error here after 100 steps, deg | Modal's at the checkpoint, deg |
|---|---|---|---|
| T17 seed 1, plain ACT | 60,000 | 6.12 | 6.15 |
| T18 seed 3, vACT+ | 20,000 | 5.97 | 5.84 |
| T19 seed 1, ResNet-18 + coordinate | 40,000 | 6.22 | 6.16 |
| T20 seed 1, ViT-B/16 | 20,000 | 6.15 | 6.14 |
| T25 seed 1, instruction | 20,000 | 6.39 | 6.53 |
| T26 seed 1, marker | 20,000 | 6.44 | 6.33 |
| T21 seed 2, wrist camera only | 40,000 | 5.15 | 5.19 |
| T22 seed 1, overhead camera only | 40,000 | 5.98 | 5.99 |
| T23 seed 1, plain ACT, sim data only | 50,000 | 5.53 | 5.49 at 48,000, 5.44 at 52,000 |
| T24 seed 1, vACT+, sim data only | 20,000 | 5.22 | 5.41 |

- Every configuration goes on where it stopped: the learning rate printed is the schedule's at that
  step, the training loss is at Modal's level, the held-out error within 0.2 deg. This covers the
  weights, the normalisation, the held-out split, the coordinate, the instruction and the marker as
  the trainer feeds them here.
- A resumed run is not the run an uninterrupted one would have been: after the checkpoint the batches
  are drawn afresh from the seed's start.
- Both machines decode the videos with PyAV (here 15.1.0; Modal's image did not pin it and its version
  was not recorded).

**Written for the training here** (`outputs/two_block/`): `local_train.sh [runs at a time] [loader
workers]` decodes the frames to `D:\so100_frame_cache` if that is not done, checks them, and goes
through `local_all.txt` (plain ACT, vACT+, ResNet-18 + coordinate, ViT-B/16, instruction, marker,
wrist camera, overhead camera, the two sim-only variants; seeds 1 to 3 each); a finished run is
skipped, a run being trained is locked, an interrupted one goes on from its last checkpoint (saved
every 20,000 steps here). `tools/training/frame_cache.py check` (new) decodes 24 frames of each set
again and compares them and their state, action and episode with the cache; the queue does not start
unless they are equal (tried on a made-up set: equal passes; one changed pixel, one changed action and
a wrong frame count are each caught). The builder now flushes what it has written every 1,600 frames.
`resume_compare.py` puts the Modal log's losses past the checkpoint beside this machine's.
`score_all.sh` runs the scoring lists, plain ACT and vACT+ first; the grid at 10 a cell with the place
told exactly (`_grid10`, the baseline of the noise and snap runs) is in the lists now.

### E36, 12 Dec afternoon: training started on this machine; vACT+ seed 1 again; how fast this card trains

Daniel, after restarting the machine: "you can start training now". 43.9 GB of 63 GB free at the start.

**The frames.** `local_train.sh` decoded the three sets to `D:\so100_frame_cache` in 18 minutes (60,862
frames, 106 GB: 12,989 real, 10,457 and 37,416 two-block sim; 55 to 69 frames a second with 10
workers), and `frame_cache.py check` found the 24 frames it decoded again in each set equal to the
cache (largest pixel difference 0; state, action and episode equal).

- **The builder is what ran the machine out of memory on 11 Dec.** Windows keeps the pages of a written
  memory map in the writer's working set: 21 GB after 22 GB written, with 11 GB left free while six
  evaluators ran beside it. Released by hand (`EmptyWorkingSet`), free memory went back to 27 GB at
  once, and a watcher did the same every 15 s until the build ended (17 times). The builder now does
  it itself after every flush (`drop_written_pages`; tried on a 1.3 GB map: working set 1.77 GB to
  0.00, content unchanged). Commit `63b405c`.

**vACT+ seed 1 again, intact weights** (`outputs/sim_t12/remeasure_T14s1.sh`; the results made from the
damaged file are in `outputs/sim_t12/damaged_T14s1/` and `outputs/two_block/damaged_T14s1/`).

- Two controls first, on seed 2, whose file was never damaged: its reset-area set and the 23 spots of
  E35 came out byte for byte as on 10 and 11 Dec (CSV and trajectories). So the evaluator and the
  machine are as they were, and the 23 spots rebuilt from the old result file are the same spots.

| vACT+ seed 1 | intact weights | damaged weights |
|---|---|---|
| demonstrated places, in the bowl of 49 (lifted) | 24 (43) | 21 (36) |
| near them (10 mm, 10 deg) | 27 (43) | 21 (40) |
| reset area | 21 (43) | 19 (39) |
| strip by the bowl | 31 (46) | 28 (43) |
| reset area, told 40 mm off in x; in y | 2; 6 | 2; 6 |
| the 23 spots of E35's arm trials | 13 (20) | 14 (19) |
| two blocks, 98 trials: the told block in the bowl; the other | 37; 0 | 34; 0 |
| block B alone, of 49 | 21 (39) | 21 (39) |
| grid, of 460 (lifted) | 135 (296) | 138 (275) |
| action error on the four real episodes no run saw, deg | 9.59 | 9.34 |
| first reach on the four held-out real frames, mean mm | 23 | 25 |

- The intact file delivers 2 to 6 blocks more in four of the one-block sets and the same or a block or
  three fewer in the others; it lifts as many or more in every set but one. Seed 1 stays the weakest of the three vACT+
  runs in the reset area (21; 25, 26). No conclusion of E34 or E36 changes: the tables there now carry
  the intact numbers (vACT+ reset area 24.0 for 23.3; two-block picks 76.2 % for 73.8 %, the other
  block still never).
- E35's table is left as it was measured: its run 1 on the arm and its sim trials at the same spots
  both used the damaged file, so they are like for like. `plot_e35.py` reads
  `outputs/sim_t12/T14s1_e34vspots.*`, which is now the intact run; to draw E35's figure again point it
  at `damaged_T14s1/`.
- The desktop's copy is replaced (E35, 12 Dec).

**Training, as started** (`local_train.sh`, lane 1 at 14:13, a second lane beside it at 14:18):

| | steps a second |
|---|---|
| plain ACT (ResNet-18, two cameras), one run on the card, evaluators running beside it | 11.6 to 11.9 |
| two such runs side by side | 6.5 to 6.8 each, 13.3 to 13.6 together |
| three (the third a 300-step test) | 4.5 to 5.2 each, about 14.5 together |

- One run keeps one CPU core fully busy (107 % of a core for the trainer, 4 % for each of its four
  loader workers) and the card at 92 %; two runs put the card at 97 % and 480 W. The card is the limit:
  a second lane adds 12 %, a third about 7 % more. Two lanes are kept.
- The H100 did 21 steps a second on the same run; this card does 13 to 14.
- **What would make it faster** (`outputs/two_block/bench_speed.sh`: 300 steps from scratch, the rate of
  the last 100, each run as a third process beside the two lanes, so the ratios count and not the
  numbers):

| | vACT+ (ViT-B/16, two cameras) | plain ACT (ResNet-18) |
|---|---|---|
| as the trainer is | 2.8 | 4.5 |
| `torch.backends.cudnn.benchmark` | | 4.6 |
| TF32 for matrix products (`torch.backends.cuda.matmul.allow_tf32`) | 4.4 (x 1.57) | |
| both | 4.3 | 5.2 (x 1.16) |
| `--amp` (bfloat16 forward pass) | 3.8 (x 1.36) | |

- lerobot's own training script turns both settings on; `tools/training/train_act.py` never did, on
  Modal or here. With TF32 the inputs of float32 matrix products are rounded to 10 bits of mantissa on
  this kind of card; convolutions already run so by default (PyTorch's default, on Modal and here).
  **Not switched on**: the second part of each run would be computed at a lower precision than its
  first part, and unevenly so (the ViT runs have more steps left). For Daniel to decide; it would take
  about a third off the ViT runs' time.
- Checkpoints every 10,000 steps from 14:35 on (20,000 before: a stopped ViT lane would have lost up to
  two hours).
- Scoring beside the training from 14:35 (`score_all.sh 6`; 35 GB free before it started): the 100-scene
  two-block set and both controls for the 13 one-block checkpoints, and the five grid runs stopped on
  11 Dec. `pq.sh` no longer fetches a missing checkpoint from the volume by itself.

### E36, night to 13 Dec: the paper's main comparison scored (plain ACT and vACT+ trained on two blocks); nine runs finished; two faults of mine

**Trained.** Nine of the 30 runs were finished by 13 Dec 00:39: plain ACT (T17) at 15:17, 15:50 and
16:31, vACT+ (T18) at 19:04, 19:46 and 22:51, the ResNet-18 with the coordinate (T19) at 21:27, 23:07
and 00:39.

| held-out error at 80,000 steps, deg | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| plain ACT (T17) | 6.08 | 6.57 | 6.24 |
| vACT+ (T18) | 4.84 | 5.11 | 4.95 |
| ResNet-18 + coordinate (T19) | 6.01 | 7.27 | 6.57 |

- **The runs carry on from Modal's as they should** (`resume_compare.py`: Modal's own log went on past
  each checkpoint until the workspace stopped): on the steps both logs hold, the training loss differs
  by 0.003 at most (T18 seed 3 at 22,500: 0.0916 and 0.0944) and the held-out error by 0.04 to 0.20 deg
  (the five steps that four of the six runs share with Modal's log).
- **Speed.** A ViT run with two cameras goes at 4.3 to 4.4 steps a second per lane, the same beside
  another ViT run as beside a ResNet-18 (which then does 6.7 to 6.9); the H100 did 10.7 to 11.3. With
  six evaluators beside them the ViT lanes drop to 3.9. The 2.8 of the short test (above) was the rate
  of a third process and too low.
- **Left at 00:40:** 696,500 steps of ViT runs with two cameras, 240,000 with one camera (not measured
  yet), 110,000 of ResNet-18: about 30 hours with two lanes, so Monday 14 Dec in the morning; about 20
  hours with TF32. TF32 is still off and still Daniel's decision.

**Two faults of mine, 12 Dec.**

- **The text logs of plain ACT seeds 1 and 2 are overwritten.** I changed `--save_freq` in
  `local_one.sh` at 14:35 while both lanes' shells were inside it. Bash reads a script as it goes: when
  the two trainings ended, each shell went on at its old position in the changed file, ran the tail of
  a line as a command (`rame_cache ... > $L`) and so emptied the run's log. The models are not touched
  (both finished at step 80,000, `final` written at 15:17 and 15:50, before the shell misread), and
  the curves are in the TensorBoard files (`<run>/tb`), which is where the 6.08 and 6.57 deg above
  come from. A script that a shell is running is not edited again.
- **Scoring stood still from 15:18 to 23:57.** 38 of the 39 jobs for the one-block models were done by
  15:18; the 39th (vACT+ seed 3, block A alone) hung in a copy of a picture to the GPU
  (`py-spy dump`: `lerobot/processor/device_processor.py:114`, `tensor.to(device)`, called from the
  evaluator's `pre(obs)`), spinning on one core for 8.9 hours. No display-driver event in the Windows
  log; the training lanes beside it ran on. The queue had no time limit and waited behind it, and its
  log showed nothing because `grep -v` into a file buffers. So none of the two-block models
  (eight finished by 23:07) was scored until I looked at 23:55. `pq.sh` now gives every evaluator two hours
  and one more try, `score_all.sh` writes each result as it comes. Restarted at 00:01.

**A fault in the test scenes, found while reading the first table.** vACT+ showed one wrong pick in
200 in each of six runs, always the same trial: scene 76 with block A meant. There block B is put at
(0.182, 0.003), inside the resting gripper, and is thrown 0.72 m up while the scene settles, before the
policy sees anything; "the block that first rises above 5 cm" is then B.

- The sampler for the second block (and for the places after the first 49) does not keep clear of the
  resting arm. **In 8 of the 100 scenes a block does not lie where it was put when the trial begins**
  (scenes 39, 55, 75, 76, 84, 85, 87, 94: a block put at x 0.17 to 0.19, y -0.03 to 0.02, pushed 2 to
  35 mm by the arm and mostly left tilted; scene 76 thrown). They are the same 8 for every model. In the
  other 92 every block lies within 0.1 mm of its place at its resting height.
- In those 8 the place told to vACT+ is not where the block lies, and a block can count as picked
  that no policy touched. `paper_sim.py` now leaves out every trial in which a block is not at its
  place (to 1 mm) when the trial begins, and lists what it left out; `--keep-all` gives the numbers
  as scored. One block alone: 1 of the 100 A places and 7 of the B places. The grid: none of 460.
  The first 49 scenes (E36's first set, above): scene 39 only.
- The sampler is left as it is until all 30 models are scored on the same 100 scenes; a new set should
  reject such places when it is drawn.

**The paper's main experiment** (its Table 1, `tab:two_block_selective`, and the plain-ACT cell of its
ablation, `tab:backbone_ablation`): models trained on two identical blocks, one of them meant. Here:
the 92 clean scenes of the 100 two-block scenes of this record (block A at a reset-area place, block B
anywhere in the area, at least 9 cm apart), each scene with either block meant for vACT+ (184 trials a
run) and once for plain ACT, which is told nothing (its correct and wrong picks are equal by
construction). Three training runs each; mean and standard deviation over runs
(`tools/analysis/paper_sim.py`, log `outputs/two_block/paper_sim_1213.log`; all 100 scenes:
`paper_sim_1213_all.log`). Figure: `outputs/two_block/e36_selection.png`.

| % of trials | correct pick | wrong pick | no pick | task success | picks that are the meant block |
|---|---|---|---|---|---|
| plain ACT, trained on two blocks | 23.9 +- 3.8 (20, 26, 26) | 23.9 +- 3.8 | 52.2 +- 7.5 (61, 48, 48) | 14.5 +- 4.6 (9, 16, 18) | half, by construction |
| vACT+, trained on two blocks | 77.9 +- 6.1 (79, 71, 83) | 0.0 | 22.1 +- 6.1 (21, 29, 17) | 44.4 +- 8.1 (53, 38, 42) | 430 of 430 |
| plain ACT, trained on one block (E34's runs) | 41.0 +- 2.3 | 41.0 +- 2.3 | 17.9 +- 4.6 | 33.0 +- 1.6 | half |
| ResNet-18 + coordinate, one block | 41.7 +- 1.7 | 41.8 +- 0.5 | 16.5 +- 1.9 | 28.3 +- 0.9 | 230 of 461 = 49.9 % |
| ViT-B/16, one block | 21.6 +- 2.1 | 21.6 +- 2.1 | 56.9 +- 4.1 | 12.5 +- 0.0 | half |
| vACT+, trained on one block | 80.3 +- 5.0 (83, 74, 84) | 0.0 | 19.7 +- 5.0 | 47.1 +- 0.8 (47, 48, 46) | 443 of 443 |
| the paper's vACT+, Block 1; Block 2 | 80.0 +- 5.3; 72.0 +- 5.0 | 2.7 +- 1.2; 1.7 +- 1.5 | 17.3 +- 4.6; 26.3 +- 3.5 | 60.0 +- 4.6; 54.0 +- 12.1 | 587 of 600 = 97.8 % |
| the paper's ResNet-18 without the coordinate, Block 1; Block 2 | 52.3 +- 14.3; 13.0 +- 3.6 | 7.3 +- 3.2; 46.7 +- 14.2 | | | |

As scored, all 100 scenes: plain ACT on two blocks 23.5, 23.5, 53.0, 13.7 %; vACT+ on two blocks 74.8
+- 7.0, 0.5 (scene 76, once in each run), 24.7, 42.5 +- 7.8 %, 449 of 452 picks; vACT+ on one block
76.3, 0.5, 23.2, 43.8 %.

- **The paper's main result holds in this simulator.** vACT+ trained on two blocks picks up the block
  it is told in 77.9 % of trials and never the other, 430 picks of 430 (the paper: 80 and 72 %
  correct, 2.7 and 1.7 % wrong). By which block is meant: A 78.3 +- 4.7 %, B 77.5 +- 7.6 %. Plain ACT
  on the same data picks either block as often as the other and neither in half the scenes.
- **vACT+ needed no two-block data for it.** The runs trained on one block (E34) pick the meant block
  as often (80.3 %, 443 of 443 picks) and deliver as often (47.1 %). The paper's one-block model
  ignored the coordinate (the wrong block in 24 and 38 %, n = 20), which is its reason for two-block
  data; here the turned one-block episodes already tie the coordinate to the place.
- **Task success is lower than the paper's** (44.4 % against 60 and 54 %): by block, A 43.5 +- 10.5 %
  (55, 36, 39), B 45.3 +- 6.0 % (51, 39, 46). Of the trials for the meant block, 22.1 % never pick it
  up, 19.0 % drop it on the way, 1.8 % miss the bowl and 12.7 % still hold it at the end. This is the
  grasp of E34 (the ViT does not get the block's turn), not the choice of block.
- **Two-block data made plain ACT worse at everything in the sim.** One block alone at the same places:
  22.3 +- 8.8 % in the bowl (15, 32, 20) against 74.5 +- 2.8 % for the runs trained on one block; on
  the grid 23.8 +- 2.8 % picked up against 57.7 %, the jaws within 6 cm in 55.7 % of trials against
  84.9 %. Its sim training pictures now always show two blocks with nothing to say which the
  demonstration goes for. Its error on the held-out real episodes is 6.1 to 6.6 deg. So plain ACT's
  14.5 % with two blocks is a general loss and not only wrong choices; of the 132 scenes where it
  picks a block, 90 are the one at larger y and 44 the one nearer the bowl.
- vACT+ with one block alone at the same places: 44.0 +- 7.0 % (49, 36, 47), as with two (44.4 %): the
  second block costs it nothing.

**One block on the 5 x 5 grid** (23 cells, 20 trials a cell). Figure: `outputs/two_block/e36_grid.png`.

| % of trials | picked up | jaws within 6 cm | in the bowl | trained region: picked up | outside it: picked up |
|---|---|---|---|---|---|
| plain ACT, two blocks | 23.8 +- 2.8 (21, 26, 25) | 55.7 +- 6.7 | 12.2 +- 3.6 (8, 15, 14) | 40.8 +- 6.2 | 5.3 +- 1.8 |
| vACT+, two blocks | 61.2 +- 2.7 (62, 58, 63) | 94.8 +- 0.8 | 30.7 +- 5.3 (37, 26, 29) | 81.4 +- 3.1 | 39.2 +- 2.3 |
| plain ACT, one block | 57.7 +- 3.8 | 84.9 +- 3.5 | 43.5 +- 3.4 | 86.4 +- 3.7 | 26.5 +- 5.2 |
| vACT+, one block | 62.0 +- 2.7 | 95.0 +- 0.9 | 29.8 +- 1.2 | 81.0 +- 2.8 | 41.2 +- 3.1 |

- vACT+ on the grid is the same model whichever data it had: 61 % picked up, the jaws at the block in
  95 % (the paper's vACT+ on its grid: 67.9 % and 97.3 %; corrected 14 Dec: those are for its
  trained region, like for like in the entry of 14 Dec 10:31).
- A check on the table: as scored, the three vACT+ runs trained on one block put 88, 88 and 87 of 200
  told blocks in the bowl (and the ViT without the coordinate 24, 24 and 23 of 100). The runs are not copies: the
  weight files differ and the outcomes agree in 136 to 143 of the 200 trials (66 to 71 of 100).

### E36, 13 Dec morning: the ResNet-18 with the coordinate trained on two blocks; the paper's probes on vACT+; first scores of the ViT without the coordinate

**Trained.** Eleven of the 30 runs were finished by 04:53: the ViT without the coordinate (T20) seed 1
at 03:09 and seed 2 at 04:53, held-out error 5.43 and 5.44 deg. At 07:15 its seed 3 stood at 76,000
of 80,000 steps and the instruction model (T25) seed 1 at 52,000. Left at 07:15: 512,000 steps of ViT
runs with two cameras, 240,000 with one camera, 110,000 of ResNet-18: about 26 hours with two lanes,
so Monday 14 Dec in the morning. TF32 is still off and still Daniel's decision.

Added 08:20: T20 seed 3 finished at 07:31 (held-out error 5.38 deg), the twelfth run, and was scored
by 08:14; the T20 rows and the bullet on it below are completed with it. With no evaluator beside
them the two ViT lanes go at 4.6 and 4.8 steps a second.

**Scored.** The queue restarted at 00:01 ran through at 07:06: 105 evaluator runs, none over its time
limit. It scored T19 (two blocks, each block alone, the grid), the grid for T15 and for T16 seeds 2
and 3, and the paper's probes on the three vACT+ runs trained on two blocks. Started again at 07:06
for the two finished T20 runs.

**The analysis tool** (`tools/analysis/paper_sim.py`, logs `outputs/two_block/paper_sim_1213b.log`
and, as scored, `paper_sim_1213b_all.log`):

- My filter of the night before unpacked a whole trajectory file once per trial, so the full analysis
  took over ten minutes. It reads each file once now and takes under a minute; the numbers are the
  same.
- New: the noise probe read by the error itself (`noise_trials`). The evaluator draws the error from a
  generator of its own, two numbers a trial in order, so the same draws are made again in the
  analysis. Checked: within one noise level (sigma 2 cm) the correct picks fall from 78 % in the
  quarter of trials with the smallest error to 28 % in the quarter with the largest; with the errors
  shuffled among the trials the four quarters give 56, 49, 52 and 55 %.

**Backbone and coordinate, all trained on two blocks** (the paper's `tab:backbone_ablation`). The 92
clean scenes, three training runs each. Figure: `outputs/two_block/e36_selection.png`. Logs with all
twelve runs: `paper_sim_1213c.log`, as scored `paper_sim_1213c_all.log`.

| % of trials | correct pick | wrong pick | no pick | task success | picks that are the meant block |
|---|---|---|---|---|---|
| plain ACT: ResNet-18 (T17) | 23.9 +- 3.8 (20, 26, 26) | 23.9 +- 3.8 | 52.2 +- 7.5 | 14.5 +- 4.6 | half, by construction |
| ResNet-18 + coordinate (T19) | 63.8 +- 14.3 (47, 73, 71) | 4.5 +- 3.2 (8, 3, 2) | 31.7 +- 11.2 (45, 24, 27) | 39.5 +- 13.4 (24, 50, 44) | 352 of 377 = 93.4 % |
| ViT-B/16 (T20) | 10.7 +- 2.5 (9, 9, 14) | 10.7 +- 2.5 | 78.6 +- 5.0 (82, 82, 73) | 5.4 +- 2.8 (4, 4, 9) | half, by construction |
| vACT+: ViT-B/16 + coordinate (T18) | 77.9 +- 6.1 (79, 71, 83) | 0.0 | 22.1 +- 6.1 | 44.4 +- 8.1 (53, 38, 42) | 430 of 430 |
| the paper's ResNet-18, Block 1; Block 2 | 52.3 +- 14.3; 13.0 +- 3.6 | 7.3 +- 3.2; 46.7 +- 14.2 | | | |
| the paper's ResNet-18 + coordinate | 69.0 +- 18.4; 28.7 +- 21.1 | 2.3 +- 2.5; 20.0 +- 22.9 | | | |
| the paper's ViT-B/16 | 43.7 +- 8.5; 23.0 +- 8.2 | 19.7 +- 10.5; 40.3 +- 9.3 | | | |
| the paper's vACT+ | 80.0 +- 5.3; 72.0 +- 5.0 | 2.7 +- 1.2; 1.7 +- 1.5 | 17.3; 26.3 | 60.0; 54.0 | 587 of 600 |

As scored, all 100 scenes: the ResNet-18 with the coordinate 61.7 +- 13.6, 5.0 +- 3.5, 33.3, 37.5 +-
13.0 %, 370 of 400 picks; the ViT without it 10.7 +- 2.1, 10.7, 78.7, 5.3 +- 2.4 %.

- **Trained on two blocks, the ResNet-18 goes by the coordinate too.** 93 % of its picks are the meant
  block (352 of 377); trained on one block it ignored the coordinate (230 of 461, above). By which
  block is meant: A 67.4 +- 16.1 % correct and 4.7 % wrong, B 60.1 +- 12.6 % and 4.3 %.
- **It is less sure of the block than vACT+ and varies more between runs.** 25 wrong picks against
  none in 430, each time the other block alone, and not where the blocks lie closer together (median
  120 mm apart against 124 mm for all trials); scenes 89 and 93 in all three runs. The runs: 47, 73
  and 71 % correct. The paper found the same spread (+- 18 and +- 21).
- **It delivers about as much as vACT+**: 39.5 +- 13.4 % against 44.4 +- 8.1 %, and with one block
  alone at the same places more (54.9 +- 10.4 %: 44, 65, 56; vACT+ 44.0 +- 7.0 %). Of its trials 35.9 %
  never pick the meant block up, 11.2 % drop it on the way (vACT+ 19.0 %), 1.3 % miss the bowl, 12.1 %
  still hold it at the end; the other block ends in the bowl in 2.0 %.
- Two-block data cost the ResNet-18 with the coordinate as it cost plain ACT, but less: one block
  alone 54.9 % in the bowl against 73.2 +- 5.2 % for the runs trained on one block.
- **The ViT without the coordinate, trained on two blocks, picks up almost nothing.** A block rises
  in 21 % of the scenes and the meant one reaches the bowl in 5.4 +- 2.8 % (4, 4, 9). With one block
  alone at the same places: 2.8 +- 3.5 % in the bowl (1, 1, 7), 7.3 % picked up. The arm moves as far
  as any policy's and does not arrive: at the A places the jaws come within 6 cm of the single block
  in 28 and 38 of 100 trials for seeds 1 and 2 (seed 1 of the others: vACT+ 100, plain ACT on two
  blocks 69, the ViT trained on one block 85), and on the grid in 29.6 % of trials (below). Its error
  on the held-out real episodes is the lowest after vACT+'s. The paper's ViT without the coordinate
  picked a block up in 63 % of trials; its blocks lay at two fixed places, here they lie anywhere.

**The grid**, with the rows that were missing (23 cells, 20 trials a cell; `e36_grid.png`):

| % of trials | picked up | jaws within 6 cm | in the bowl | trained region: picked up | outside it: picked up |
|---|---|---|---|---|---|
| ResNet-18 + coordinate, two blocks | 52.8 +- 6.8 (45, 56, 58) | 86.4 +- 5.0 | 31.9 +- 4.3 (27, 33, 35) | 77.8 +- 9.0 | 25.6 +- 5.7 |
| vACT+, two blocks (above) | 61.2 +- 2.7 | 94.8 +- 0.8 | 30.7 +- 5.3 | 81.4 +- 3.1 | 39.2 +- 2.3 |
| ResNet-18 + coordinate, one block | 61.2 +- 4.2 (60, 57, 66) | 88.0 +- 2.1 | 44.1 +- 7.2 (39, 41, 52) | 89.2 +- 3.6 | 30.6 +- 5.1 |
| ViT-B/16, one block | 17.5 +- 1.5 | 50.3 +- 1.0 | 8.6 +- 1.0 | 31.1 +- 1.0 | 2.7 +- 2.1 |
| ViT-B/16, two blocks | 5.8 +- 0.8 (5, 6, 7) | 29.6 +- 3.1 (28, 33, 27) | 1.7 +- 0.9 | 9.2 +- 1.1 | 2.1 +- 1.7 |

- **The paper's gap between the backbones on the grid is not here.** The paper gives about 18 % picked
  up for the ResNet-18 with the coordinate against 68 % for the ViT. Here 52.8 against 61.2 %, and the
  same in the bowl (31.9 and 30.7 %). What the ViT adds on the grid is the approach (94.8 against
  86.4 %) and the cells outside the demonstrated places (39.2 against 25.6 % picked up).

**The paper's probes on vACT+ trained on two blocks** (T18, three runs; none changes the model, only
the scene or what is told). Figures: `outputs/two_block/e36_probes.png`, `e36_three_blocks.png`.

*The place told is off* (`--coord-noise`: a Gaussian draw of that sigma in x and in y, one per trial,
the same draws for every run; the 92 clean scenes, 184 trials a run):

| sigma | correct pick | wrong pick | no pick | task success | the paper, correct, Block 1; 2 | the paper, wrong |
|---|---|---|---|---|---|---|
| 0 | 77.9 +- 6.1 | 0.0 | 22.1 | 44.4 +- 8.1 | 80.0; 70.7 | 2.7; 1.7 |
| 1 cm | 72.1 +- 4.7 (77, 68, 71) | 0.0 | 27.9 | 40.2 +- 7.3 | 79.0; 71.7 | 4.3; 0.7 |
| 2 cm | 52.9 +- 1.9 (55, 51, 53) | 0.0 | 47.1 | 28.8 +- 3.3 | 77.3; 68.3 | 4.3; 0.3 |
| 5 cm | 19.4 +- 0.6 (20, 19, 19) | 3.8 +- 1.1 | 76.8 | 8.7 +- 2.9 | 74.3; 61.3 | 2.3; 1.3 |
| 10 cm | 8.7 +- 2.0 (10, 7, 9) | 3.1 +- 0.6 | 88.2 | 4.2 +- 1.4 | 58.3; 56.3 | 10.3; 11.7 |
| 20 cm | 2.5 +- 0.3 (3, 2, 3) | 2.0 +- 0.3 | 95.5 | 1.1 +- 0.5 | 47.3; 45.7 | 16.0; 21.3 |

The same 2,760 trials (sigma 1 to 20 cm, three runs) by how far the place told lay from the meant
block:

| place told to the meant block | correct pick | wrong pick | no pick | task success | trials |
|---|---|---|---|---|---|
| 0 to 10 mm | 78.6 | 0.0 | 21.4 | 45.0 | 309 |
| 10 to 20 mm | 71.3 | 0.0 | 28.7 | 36.9 | 450 |
| 20 to 30 mm | 51.3 | 0.0 | 48.7 | 28.7 | 279 |
| 30 to 40 mm | 40.3 | 0.0 | 59.7 | 21.4 | 201 |
| 40 to 60 mm | 17.5 | 0.9 | 81.6 | 8.5 | 234 |
| 60 to 100 mm | 4.9 | 4.4 | 90.8 | 1.8 | 390 |
| 100 to 200 mm | 2.1 | 6.0 | 91.9 | 0.6 | 480 |
| over 200 mm | 0.2 | 0.2 | 99.5 | 0.0 | 417 |
| place told nearer the other block than the meant one | 0.5 | 11.0 | 88.6 | 0.0 | 420 |
| place told within 20 mm of the other block | 0.0 | 80.0 | 20.0 | 0.0 | 15 |
| place told 20 to 40 mm from the other block | 1.8 | 36.8 | 61.4 | 0.0 | 57 |

- **vACT+ goes to the place it is told and takes what lies within about 3 cm of it.** Within 1 cm
  nothing is lost (78.6 % against 77.9 % with the true place), 1 to 2 cm costs 7 points, 2 to 4 cm a
  third to a half, and beyond 6 cm it picks up next to nothing. Its wrong picks under noise are the
  model doing as told: where the place told falls within 2 cm of the other block it takes that one
  (12 of 15).
- **The paper's model lost far less** (74 and 61 % correct at 5 cm, here 19 %). My reading: the
  paper's two-block model was trained with the blocks at two fixed places, so a coordinate off by
  5 cm still says which of the two; here blocks lie anywhere and the coordinate has to say where. The
  paper's own continuously sampled model loses as this one does (the grid, below).
- For the arm: the place the detector gives has to be right to about 1 cm.

*Colour* (`--recolour`: one block red, never seen in training):

| | correct pick | wrong pick | no pick | task success | picks that are the meant block |
|---|---|---|---|---|---|
| both white | 77.9 +- 6.1 | 0.0 | 22.1 | 44.4 +- 8.1 | 430 of 430 |
| the meant block red | 70.8 +- 5.4 (75, 65, 73) | 0.0 | 29.2 | 39.3 +- 4.2 | 391 of 391 |
| the other block red | 77.2 +- 8.7 (76, 69, 86) | 0.0 | 22.8 | 44.0 +- 8.4 | 426 of 426 |

- As in the paper (79.3 and 70.3 % correct with the white and the red block meant, the right block in
  all its red-target trials): colour does not move the choice. A red block is picked up 7 points less
  often.

*The two blocks close together* (`--pair`: 100 pairs about (0.25, 0.11), either block meant, 200
trials a run; no scene left out). A Duplo is 64 x 32 mm: at 4 cm centre to centre the gap between the
two blocks is 2 to 8 mm (median 4), at 6 cm 2 to 22 mm (median 8), at 8 cm 9 to 42 mm (median 24).

| centre to centre | correct pick | wrong pick | of the wrong picks: both blocks rise together | no pick | task success |
|---|---|---|---|---|---|
| 4 cm | 66.2 +- 7.8 (64, 60, 75) | 11.0 +- 1.8 | 49 of 66 | 22.8 | 31.8 +- 4.5 |
| 6 cm | 78.3 +- 5.8 (72, 80, 84) | 4.7 +- 2.8 | 25 of 28 | 17.0 | 43.2 +- 3.1 |
| 8 cm | 86.3 +- 3.2 (84, 84, 90) | 0.3 +- 0.3 | 0 of 2 | 13.3 | 48.5 +- 3.6 |
| 10 cm | 87.8 +- 4.8 (88, 83, 92) | 0.0 | | 12.2 | 51.5 +- 2.3 |
| 12 cm | 88.2 +- 3.8 (86, 86, 92) | 0.0 | | 11.8 | 48.3 +- 3.1 |
| 15 cm | 88.2 +- 5.0 (88, 84, 94) | 0.0 | | 11.8 | 49.5 +- 7.9 |

- From 8 cm on the choice is as sure as anywhere: 2 wrong picks in 2,400 trials. The paper reports no
  wrong pick at any separation from 4 to 15 cm (one training run).
- At 4 and 6 cm the jaws do not fit between the blocks and mostly lift both at once, which the scoring
  counts as wrong. The other block alone is picked in 17 of 600 trials at 4 cm and in 3 of 600 at
  6 cm.

*Three identical blocks* (`--third area`: a third block anywhere in the area, each of the three meant
in turn; never seen in training). 18 of the 100 scenes have a block against the resting arm and are
left out: 246 trials a run.

| | correct pick | wrong pick | no pick | task success |
|---|---|---|---|---|
| vACT+, all three meant in turn | 73.0 +- 5.3 (74, 67, 78) | 0.1 +- 0.2 (1 pick of 540) | 26.8 +- 5.3 | 38.5 +- 4.1 (43, 35, 38) |
| the meant block at the largest y of the three | 85.0 +- 4.9 | | | |
| between the other two in y | 77.6 +- 8.1 | | | |
| at the smallest y | 56.5 +- 13.0 (65, 41, 63) | | | |
| the paper's vACT+: Block 1; Block 2; the new middle place | 73.3; 70.0; 45.3 | 10.0; 5.0; 24.0 | 16.7; 25.0; 30.7 | 48.7; 52.0; 16.0 |

As scored, all 100 scenes: 66.6 +- 5.2, 2.9 +- 0.2, 30.6, 33.9 %.

- A third block changes nothing about the choice: 539 of 540 picks are the meant block. The paper's
  test puts the third block at a place its model never saw; here no place is new, the blocks of the
  training set lie anywhere. So this is not the paper's test of a new place, and the instruction and
  marker models it is meant to be compared with are not trained yet.
- The block at the smallest y is picked up less often. There are no wrong picks there, so this is how
  well a block is picked up at those places, not which block.

*The place told, off or coarse, with one block on the grid* (10 trials a cell, both cameras; the
paper's one-camera models, T21 and T22 here, are not trained yet):

| pickup, % | whole grid | trained region | the paper, trained region: wrist camera only; overhead only |
|---|---|---|---|
| as trained | 62.9 +- 3.2 | 84.4 +- 2.1 | 83; 63 |
| off by sigma 2 cm | 46.1 +- 2.6 | 59.7 +- 2.5 | 68; 62 |
| off by sigma 4 cm | 30.3 +- 2.6 | 38.9 +- 5.5 | 50; 50 |
| snapped to a 1 cm grid | 64.1 +- 2.7 | 86.1 +- 1.7 | 80.0 (wrist only) |
| 2 cm | 63.6 +- 2.7 | 83.6 +- 2.9 | 77.4 |
| 4 cm | 58.7 +- 2.4 | 76.1 +- 4.2 | 72.0 |
| 8 cm | 41.2 +- 1.1 | 58.3 +- 4.3 | 60.0 |

- A coarse place costs as in the paper: nothing to 2 cm, little at 4 cm, a third of the pickups at
  8 cm (the paper: a quarter).
- A wrong place costs more than in the paper: at sigma 4 cm 39 % against 50 %.

**What holds of the paper in this simulator so far, and what does not** (my reading; twelve of the 30
runs are behind the main rows):

- Holds: the coordinate with two-block data gives the choice of block; without the coordinate there
  is none; colour does not move it; it holds with three blocks and down to 8 cm between two; a coarse
  place is enough to 2 to 4 cm.
- Does not hold: (1) the ViT is not what makes the coordinate work here. The ResNet-18 with the
  coordinate chooses right in 93 % of its picks, delivers as much and picks up nearly as much on the
  grid. The ViT gives no wrong pick at all, less spread between runs, the approach, the places outside
  the demonstrations, and a model that goes by the coordinate without two-block data. (2) The
  tolerance to a wrong place is far smaller here. (3) Two-block data is not needed for vACT+ (above).
- Task success of vACT+ stays below the paper's (44 % against 60 and 54 %).

### E36, 13 Dec afternoon: an instruction in place of the coordinate (the paper's language baseline), trained on two blocks

**Trained.** The instruction model (T25: ViT-B/16, `--language`) finished at 08:56, 11:09 and 12:36,
runs 13 to 15 of the 30. Held-out error at 80,000 steps 5.56, 5.64, 5.63 deg (vACT+ 4.84 to 5.11, the
ViT without the coordinate 5.38 to 5.44). Left at 13:50: the marker model (T26) seed 1 at 62,000 and
seed 2 at 38,500 of 80,000 steps, 4.7 steps a second each, then T26 seed 3, T21, T22, T23, T24:
650,000 steps, about 19 hours at this speed. Daniel is using the machine beside it since the early
afternoon (8 GB of memory free against 34 GB before; the lanes keep their speed).

**Scored.** By the scoring loop, rounds 2 to 4 (08:59 to 09:59, 11:15 to 12:15, 12:40 to 13:41): 21
jobs, none without a result. Tables: `tools/analysis/paper_sim.py --plots outputs/two_block`, output in
`outputs/two_block/paper_sim_1213e.log` (`paper_sim_1213e_all.log` with all 100 scenes); figures
`outputs/two_block/e36_selection.png` (new row) and `e36_three_blocks.png` (second panel).

**What it is told.** `act_io.prompt_for`, the same function in the trainer and in the evaluator: "pick
the block on the left" for the block at larger y (the robot's left) when another block lies on the
mat, "pick the block on the right" for the one at smaller y, "pick the block" with one block alone,
"pick the block in the middle" with a block on either side in y (three blocks; never trained). The
instruction goes in as its frozen SigLIP text embedding, not normalised, as in the paper's code. The
training logs of all three runs: 92 episodes "on the left", 92 "on the right", 49 "pick the block"
(the real one-block episodes).

**Checked before the numbers were taken** (13 Dec):

- Trainer and evaluator take the instruction from the same function and its embedding from the same
  file (`tools/training/language_embeddings.json`).
- The embeddings differ enough to be told apart: each is about 20.6 long; "on the left" and "on the
  right" are 0.981 alike (cosine) and their difference is 4.0 long (largest element 0.44).
- The instruction moves the arm (table "where the jaws go" below): the jaws come near the meant
  block more than twice as often as near the other.
- The tool's new tables give what a separate script gave for the same files (the split by the
  instruction, the wrong picks with three blocks, where the jaws go).

*Two blocks, 92 scenes, either block meant* (% of trials, mean +- sd of three runs, runs in brackets):

| | correct pick | wrong pick | no pick | task success | picks that are the meant block |
|---|---|---|---|---|---|
| ViT-B/16 + instruction (T25) | 21.4 +- 4.4 (23, 24, 16) | 5.6 +- 4.2 (2, 10, 4) | 73.0 +- 7.2 (74, 65, 79) | 9.4 +- 2.7 (12, 8, 8) | 118 of 149 = 79.2 % |
| the left block meant ("on the left") | 23.9 +- 6.1 (30, 23, 18) | 0.4 +- 0.6 | 75.7 +- 6.0 | 10.5 +- 7.6 (18, 3, 10) | |
| the right block meant ("on the right") | 18.8 +- 6.4 (16, 26, 14) | 10.9 +- 7.8 (4, 20, 9) | 70.3 +- 13.8 | 8.3 +- 3.1 (7, 12, 7) | |
| vACT+ (T18), the same scenes | 77.9 +- 6.1 | 0 | 22.1 | 44.4 +- 8.1 | 430 of 430 |
| vACT+: the left block meant; the right | 84.4 +- 5.0; 71.4 +- 9.1 | 0; 0 | 15.6; 28.6 | 44.9; 43.8 | |
| ViT-B/16 told nothing (T20) | 10.7 +- 2.5 | 10.7 | 78.6 +- 5.0 | 5.4 +- 2.8 | half, by construction |
| the paper's instruction model: Block 1 ("left"); Block 2 ("right") | 79.7 +- 5.5; 62.7 +- 6.8 | 5.7 +- 4.6; 0.0 | 14.6; 37.3 | not given | |
| the paper's vACT+: Block 1; Block 2 | 80.0 +- 5.3; 72.0 +- 5.0 | 2.7; 1.7 | 17.3; 26.3 | 60.0; 54.0 | |

As scored, all 100 scenes: 20.7 +- 3.2, 6.5 +- 4.1, 72.8, 8.8 +- 2.3 %; 124 of 163 picks the meant
block. How its trials end for the meant block: in the bowl 9.4 %, never picked up 78.4 %, dropped on
the way 5.4 %, missed the bowl 0.4 %, still held 6.3 %; the other block in the bowl 2.7 %. With one
block alone at the same places it delivers 5.2 +- 1.4 % (7, 5, 4) and picks up 14.5 +- 1.3 %; it is
then told "pick the block", which training gave only with real pictures.

*Where the jaws go, two blocks* (new table in `paper_sim.py`: the pads' midpoint within 6 cm of a
block, as "approach" on the grid, each block followed where it goes; % of trials):

| trained on two blocks | the meant block | the other block | neither | nearer the meant block than the other | with no pick: the meant; the other; neither |
|---|---|---|---|---|---|
| plain ACT (T17) | 57.8 +- 2.7 | 57.8 | 11.2 +- 3.5 | half, by construction | 53.3; 53.3; 21.2 |
| ResNet-18 + coordinate (T19) | 95.5 +- 5.0 (90, 98, 98) | 19.4 +- 9.0 | 2.4 +- 2.7 | 92.8 +- 7.5 (84, 98, 96) | 92.5; 23.2; 6.3 |
| ViT-B/16 told nothing (T20) | 43.7 +- 1.9 | 43.7 | 29.3 +- 2.9 | half, by construction | 39.5; 39.5; 37.3 |
| vACT+ (T18) | 99.8 +- 0.3 | 11.1 +- 1.1 | 0.2 +- 0.3 | 98.6 +- 0.3 | 98.9; 14.8; 1.1 |
| ViT-B/16 + instruction (T25) | 64.5 +- 5.8 (70, 66, 58) | 27.5 +- 6.0 (23, 34, 26) | 21.6 +- 5.6 | 73.4 +- 6.2 (80, 69, 71) | 56.7; 26.0; 29.3 |

*One block on the grid* (as the rows of 13 Dec morning): the instruction model picks up 10.9 +- 1.9 %
(12, 9, 12), comes within 6 cm in 33.7 +- 4.2 %, delivers 4.3 +- 0.4 %; in the trained region 19.6 +-
2.9 % picked up and 46.2 % approached, outside it 1.4 % picked up. The ViT told nothing: 5.8, 29.6,
1.7 %; vACT+: 61.2, 94.8, 30.7 %. Told "pick the block" here too.

*The instruction in other words* (the paper's paraphrase test; the same 92 scenes; correct / wrong
pick %):

| | either block: correct; wrong; task success | the left block meant | the right block meant |
|---|---|---|---|
| as trained: "on the left / right" | 21.4 +- 4.4; 5.6 +- 4.2; 9.4 | 23.9 +- 6.1 / 0.4 | 18.8 +- 6.4 / 10.9 +- 7.8 |
| "on the left / right side" | 13.2 +- 2.8; 9.6 +- 1.1; 4.5 | 22.1 +- 5.5 / 0.4 | 4.3 +- 1.9 (5, 2, 5) / 18.8 +- 2.7 (16, 22, 18) |
| "the leftmost / rightmost block" | 20.3 +- 1.3; 7.1 +- 5.2; 8.0 | 22.8 +- 2.9 / 2.2 +- 1.1 | 17.8 +- 0.6 / 12.0 +- 11.5 (3, 25, 8) |
| the paper | | "leftmost": correct falls to 42 % | "right side": correct from 65 to 12 %, wrong 50 % |

How alike the embeddings are (cosine): "on the right side" is 0.990 like "on the left side", 0.942
like the trained "on the left" and 0.939 like the trained "on the right"; "on the left side" 0.958 and
0.937; "leftmost" 0.878 and 0.875; "rightmost" 0.899 and 0.920.

*Three identical blocks* (82 scenes, 246 trials a run; the block between the other two in y is told
"in the middle", which no training episode had):

| the meant block | told | correct pick | wrong pick | no pick | task success | vACT+ here: correct / wrong | the paper's instruction model | the paper's vACT+ |
|---|---|---|---|---|---|---|---|---|
| at the largest y | "on the left" | 28.9 +- 7.5 (35, 30, 21) | 4.5 +- 3.7 | 66.7 | 12.6 +- 4.3 | 85.0 / 0 | 80.3 / 7.7 | 73.3 / 10.0 |
| between the other two | "in the middle" | 8.9 +- 1.9 (9, 11, 7) | 15.9 +- 6.5 (9, 21, 18) | 75.2 | 4.1 +- 1.9 | 77.6 / 0.4 | 19.7 / 48.7 (its new place) | 45.3 / 24.0 |
| at the smallest y | "on the right" | 10.6 +- 4.6 (9, 16, 7) | 17.9 +- 13.4 (2, 27, 24) | 71.5 | 4.5 +- 3.7 | 56.5 / 0 | 67.7 / 8.0 | 70.0 / 5.0 |
| all three in turn | | 16.1 +- 3.8 (17, 19, 12) | 12.7 +- 5.4 (7, 16, 15) | 71.1 | 7.0 +- 2.6 | 73.0 / 0.1 | | |

Its 94 wrong picks, meant -> taken, three runs together: middle -> left 24, middle -> right 15, right
-> left 22, right -> middle 22, left -> middle 10, left -> right 1. As scored, all 100 scenes: 16.8 +-
2.8, 15.1 +- 5.1, 68.1, 7.6 %.

*By how far apart in y the two blocks lie* (two blocks, all runs; correct / wrong pick %): 0 to 30 mm
21 / 21 (5 and 5 picks in 24 trials); 30 to 80 mm 27 / 4 (n 78); 80 to 300 mm 20 / 5 (n 450). vACT+:
62 / 0, 77 / 0, 79 / 0.

What the numbers say:

- **The instruction is used.** 79 % of the picks are the meant block (by run 43 of 47, 45 of 64, 30
  of 38), and the jaws come within 6 cm of the meant block in 65 % of trials against 28 % for the
  other; the ViT told nothing comes that near to each block in 44 %.
- **It still picks up little: the meant block in 21 % of trials, against 80 and 63 % in the paper,
  where the instruction model was level with vACT+.** Nothing is lifted in 73 % of trials, nearly as
  with the ViT told nothing (79 %). In 57 % of the trials without a pick the jaws had come within
  6 cm of the meant block: it goes to the right block and does not get it. vACT+ comes within 6 cm in
  99.8 %.
- The wrong picks are one-sided: told "on the left" it takes the left block or none (0.4 % wrong),
  told "on the right" it takes the left one in 11 % of trials. The ViT told nothing also prefers the
  block at larger y (43 of 59 scenes, 13 Dec morning).
- "On the right side" is taken as left: correct falls from 19 to 4 % (in every run: 16, 26, 14 to
  5, 2, 5 %), wrong rises from 11 to 19 %; "on the left side" changes nothing. The paper found the
  same for "right side" (65 to 12 % correct, 50 % wrong). "Leftmost / rightmost" changes nothing
  here; in the paper it broke the left target.
- "In the middle", never trained, gives no direction: 22 of the 61 picks then are the meant block,
  chance being one in three. The paper's fell below chance at its new place (19.7 % correct, 48.7 %
  wrong).
- With the two blocks within 30 mm in y the instruction decides nothing (5 picks each way; 24
  trials, so only a hint).

My reading. The paper says that language prompts, markers and coordinates "perform comparably on
trained targets". That does not hold in this simulator: the instruction is far behind. The
instruction says which block and the coordinate says where the block is. In the paper's set the
blocks lay at two fixed places, so "left" gave the place as well. Here blocks lie anywhere in the
reset area, the place has to come from the pictures, and the ViT of this pipeline does not get it
from them: without any telling it comes within 6 cm of a single block in 30 % of grid trials (13 Dec
morning), with the instruction in 34 %. So the instruction model is held down by the same thing as
the ViT alone, and the instruction lifts it only from 11 to 21 % correct. What the coordinate gives
vACT+ here is mostly the place, and the choice of block comes with it.

Not tried: the instruction model with one block in the sim is told "pick the block", which it had
only with real pictures. Whether "on the left" or "on the right" serves it better there is open
(`--prompt`, three grid jobs); it does not touch the two-block rows.

### E36, 13 Dec 17:32: training and scoring stopped by the session's memory guard

At 17:32 the session ended all four background jobs because the machine was critically short of
memory: both training lanes, the scoring loop and the watcher for the marker model. Daniel was using
the machine for other work (free memory 8 GB at 13:45, 23 GB at the scoring rounds of 14:57 and 16:22,
34 GB again at 17:33 with training gone). Nothing was started again: that is Daniel's to say.

| | at the stop | resumes from | lost |
|---|---|---|---|
| marker model (T26) seed 1, seed 2 | finished 14:53 and 16:19 (held-out error 5.64, 5.70 deg), scored by 15:46 and 17:07 | | |
| marker model (T26) seed 3 | step 62,000 of 80,000, 4.9 steps a second | `checkpoint_060000` (written 17:23) | 2,000 steps, 7 minutes |
| vACT+ wrist camera only (T21) seed 1 | step 70,000, 7.7 steps a second | `checkpoint_070000` (written 17:32:15, as the stop came) | nothing |
| scoring loop | idle, no job open (rounds 5 and 6: 10 jobs, none without a result) | | |

Checked after the stop (13 Dec 17:35): no Python process left, the card idle; the three checkpoints
concerned (T21 seed 1 at 70,000 and 60,000, T26 seed 3 at 60,000) have every file at its full size
and load: weights finite, no tensor with stretches of zeros, training state and metadata at the
checkpoint's step. Each of the two interrupted runs left its `.running` folder behind;
`local_one.sh` takes a run over when the process named there is gone.

Measured on the way: a one-camera ViT run goes at 7.7 steps a second beside a two-camera one (the
two-camera runs 4.7 to 4.9). Left: T26 seed 3 20,000 steps, T21 90,000, T22 120,000, T23 110,000,
T24 180,000: 520,000 steps, about 13 hours with two lanes and scoring beside.

The marker model so far (two of three runs; `outputs/two_block/paper_sim_1213f.log`): correct pick
15.5 % (14, 17), wrong 10.6 %, no pick 73.9 %, task success 6.2 %; 57 of 96 picks the meant block.
The paper's marker model picked the meant block in 69 and 72 %. Not read further before the third
run is in and the marker's path is looked at once more.

### E36, 13 Dec 20:35: training and scoring started again

Daniel at 20:34: start the training again. Before the start: 46 GB of 63 GB free, no Python process,
the card idle.

Done before the start, both for the two interrupted runs:

- Their logs up to the stop are kept as `outputs/two_block/local_T26s3_until_1213_1732.log` and
  `local_T21s1_until_1213_1732.log` (`local_one.sh` writes a run's log anew when it takes the run).
- Their `.running` folders, left behind by the stop, were removed by hand (the processes named in
  them, 27485 and 32165, were gone). Left in place they are a hazard with two lanes: `mkdir` fails
  for both lanes, both find the old process gone, and two lanes started close together could take
  the same run. `local_one.sh` is not changed for it now (it is in use by the running lanes); the
  second lane is started only when the first has taken its run.

Started: lane 1 at 20:35 (`local_train.sh 1 4`, log appended to `local_train.log`), lane 2 at 20:36
(`local_train_lane2.log`), the scoring loop at 20:36 (`score_loop.sh 6 40`, appended to
`score_loop.log`, ends by itself on 15 Dec 12:36 at the latest), a watcher for the marker model's
three runs.

| check (20:39) | T26 seed 3 (marker), lane 1 | T21 seed 1 (wrist camera only), lane 2 |
|---|---|---|
| resumed from | `checkpoint_060000`, step 60,000 | `checkpoint_070000`, step 70,000 |
| learning rate, log against the cosine schedule | 1.48e-06 at 60,500, schedule 1.48e-06 | 4.06e-07 at 71,000, schedule 4.06e-07 |
| loss before the stop | 0.0523, 0.0525 (60,500, 61,000) | 0.0512, 0.0513 (69,500, 70,000) |
| loss after the restart | 0.0526, 0.0524 (60,500, 61,000) | 0.0515, 0.0510 (70,500, 71,000) |
| steps a second | 4.9 to 5.1 | 7.0 to 7.1 |

No error in either log; 30 GB of memory free with both lanes running, the card at 96 % with 13 GB.
The marker model's third run repeats steps 60,000 to 62,000 with another order of batches than
before the stop, so it is not bit for bit the run it would have been without the stop (as every
resumed run here).

Left at the restart: 520,000 steps in 13 runs, about 13 hours with two lanes, so to about 10:00 on
14 Dec if nothing stops it. If the memory guard stops it again, it is reported and not started again
without Daniel's word.

### E36, 13 Dec evening: a marker in the overhead picture in place of the coordinate (the paper's marker baseline), trained on two blocks

**Trained:** T26, ViT-B/16 with `--marker`, three runs, the same data and recipe as vACT+ (T18). A
red disc (255, 60, 60; radius 10 px in the 640 x 480 picture, "as the paper's code") is drawn in the
overhead picture at the pixel of the meant block's start, on every frame; nothing else says which
block is meant; the wrist picture is untouched. Finished 13 Dec 14:53, 16:19 and 21:55 (the third
run went through the stop of 17:32). Held-out error 5.64, 5.70, 5.53 deg (the ViT told nothing 5.43,
5.44, 5.38; the instruction 5.56, 5.64, 5.63; vACT+ 4.84, 5.11, 4.95): the disc did not help the
model fit the demonstrations either.

**Scored:** as every told model (15 jobs: 100 two-block scenes with each block meant, each block
alone, the grid, three blocks); the evaluator draws the disc with the trainer's `draw_marker` at the
registered camera's pixel of the block that is meant. `outputs/two_block/paper_sim_1213h.log` (92
clean scenes), `paper_sim_1213h_all.log` (as scored); figures `e36_selection.png`,
`e36_three_blocks.png` (third panel).

| % of trials, 92 scenes, either block meant | meant block picked up | other block picked up | no block | meant block in the bowl | picks that are the meant block |
|---|---|---|---|---|---|
| ViT-B/16 + marker (T26) | 14.1 +- 2.7 (14, 17, 11) | 11.6 +- 1.7 (10, 11, 14) | 74.3 +- 1.7 | 6.9 +- 1.4 (5, 7, 8) | 78 of 142 = 54.9 % |
| ViT-B/16 told nothing (T20) | 10.7 +- 2.5 | 10.7 | 78.6 | 5.4 +- 2.8 | half, by construction |
| ViT-B/16 + instruction (T25) | 21.4 +- 4.4 | 5.6 +- 4.2 | 73.0 | 9.4 +- 2.7 | 118 of 149 = 79.2 % |
| vACT+ (T18) | 77.9 +- 6.1 | 0 | 22.1 | 44.4 +- 8.1 | 430 of 430 |
| the paper's marker model (three blocks, its two trained places): Block 1; Block 2 | 69.0 +- 5.9; 71.7 +- 4.5 | 10.7 +- 2.4; 4.3 +- 4.0 | 20.3; 24.0 | 39.0 +- 9.9; 54.0 +- 7.9 | |

78 of 142: at one half, 78 or more comes in 14 % of cases; the marker model is not told from a model
that is told nothing. Block A meant: 12.7 % correct, 12.7 % wrong; block B meant: 15.6 and 10.5 %.
As scored, all 100 scenes: 13.8 +- 3.0, 12.0 +- 1.3, 74.2, 6.7 +- 1.0 %; 83 of 155. How its trials
end for the meant block: in the bowl 6.9 %, never picked up 85.9 %, dropped on the way 3.3 %, missed
the bowl 0.4 %, still held 3.6 %; the other block in the bowl 5.4 %. With one block alone (the disc
on it) it delivers 5.3 +- 1.4 % and picks up 13.6 +- 2.0 %. On the grid: 5.9 +- 1.3 % picked up, the
jaws within 6 cm in 35.3 +- 2.7 %, 2.5 % delivered (the ViT told nothing: 5.8, 29.6, 1.7 %).

*Does the disc change what the model does?* A told model does every scene twice, once with each
block meant; nothing else differs between the two trials. The first plan (100 actions) is made from
the first look alone, so where the jaws are at tick 99 shows what the telling did to it (new table
in `paper_sim.py`, "each block meant in turn"; the two blocks lie 12.4 cm apart in the median):

| trained on two blocks | jaws at tick 99 apart between the two trials, cm (median of the scenes) | scenes with them under 1 cm apart | scenes where the jaws come nearest the same block both times | where the jaws go: within 6 cm of the meant block; of the other; nearer the meant |
|---|---|---|---|---|
| vACT+ (T18) | 13.6 +- 1.1 | 0.7 % | 2.9 +- 0.6 % | 99.8; 11.1; 98.6 % |
| ResNet-18 + coordinate (T19) | 9.0 +- 1.7 | 1.1 % | 14.5 +- 15.0 % (32, 3, 9) | 95.5; 19.4; 92.8 % |
| ViT-B/16 + instruction (T25) | 13.2 +- 1.0 | 2.2 % | 37.3 +- 4.9 % | 64.5; 27.5; 73.4 % |
| ViT-B/16 + marker (T26) | 1.6 +- 0.5 (1.0, 2.1, 1.6) | 36.6 +- 10.9 % (48, 26, 36) | 79.3 +- 2.9 % (83, 78, 77) | 48.9 +- 4.6; 46.2 +- 5.2; 52.4 +- 3.6 % |

The disc is not without effect (the plans differ a little in most scenes), but it does not send the
arm to the block it is on. Which block the marker model takes when it takes one: the one at the
larger y, the robot's left, in 117 of 142 picks (40 of 45, 43 of 51, 34 of 46); the ViT told nothing
43 of 59, the instruction model 96 of 149.

*Three identical blocks* (82 scenes, 246 trials a run):

| the meant block | correct pick | wrong pick | no pick | task success | vACT+ here: correct / wrong | the paper's marker model | the paper's vACT+ |
|---|---|---|---|---|---|---|---|
| at the largest y | 19.5 +- 6.8 (13, 27, 18) | 11.8 +- 2.5 | 68.7 | 10.6 +- 3.5 | 85.0 / 0 | 69.0 / 10.7 | 73.3 / 10.0 |
| between the other two | 12.6 +- 0.7 (13, 12, 12) | 21.1 +- 3.7 | 66.3 | 6.5 +- 0.7 | 77.6 / 0.4 | 26.7 / 33.7 (its new place) | 45.3 / 24.0 |
| at the smallest y | 2.8 +- 1.4 (1, 4, 4) | 26.0 +- 9.5 (18, 37, 23) | 71.2 | 2.0 +- 1.9 | 56.5 / 0 | 71.7 / 4.3 | 70.0 / 5.0 |
| all three in turn | 11.7 +- 2.5 (9, 14, 11) | 19.6 +- 3.8 (15, 23, 21) | 68.7 | 6.4 +- 1.6 | 73.0 / 0.1 | | |

Its 145 wrong picks, meant -> taken: middle -> left 49, right -> left 49, left -> middle 22, right ->
middle 15, left -> right 7, middle -> right 3: the left block in 98 of them. As scored: 12.0, 20.1,
67.9, 5.7 %. By how far apart in y the two blocks lie (two-block set, correct / wrong): 0 to 30 mm
17 / 8 (n 24), 30 to 80 mm 15 / 15 (n 78), 80 to 300 mm 14 / 11 (n 450).

**The marker's path, checked once more** (it was the first thing to doubt with a result this far from
the paper's):

| check | result |
|---|---|
| the table's pixels against the registered camera's projection of the table's places, today's camera file (233 episodes) | at most 0.05 px apart (rounding) |
| what the trainer's own classes hand out (`CachedFrames` -> `WithCoord` with `frame_uv`), first frame of every episode: pixels changed | 308 to 318 per picture (a disc of radius 10 px has 314), every one of them (255, 60, 60) |
| the block's middle in the unmarked picture against the disc's middle: real set (49 episodes) | mean 2.1 px, largest 4.7 px |
| the same: the two sim sets (40 and 144 episodes) | mean 1.4 px, largest 2.9 px |
| the block in the picture | about 47 x 49 px, 1,400 px; the disc covers 22 % of it (least 19 %) |
| the marked picture as the ViT gets it (bilinear to 224 x 224) | 52 to 55 clearly red pixels, the disc's middle at full colour (the disc is about 7 x 9 px there, a patch 16 x 16) |
| the evaluator's pictures (`sim_policy_eval.py --sheet`, T26 seed 2, the first two scenes, each block meant) | the disc on the meant block in all four trials, staying at its start when the block is carried off, none in the wrist picture: as in training |
| trainer and evaluator | the same `act_io.draw_marker` and `MARKER`, the same camera file |

`tools/training/check_marker.py outputs/two_block/marker_check` (new; pictures and its log there,
with the evaluator's sheet `eval_sheet_T26s2.png`). I looked at the crops of all three sets and at
the sheet: the disc sits on the block's middle.

**What the numbers say.** The disc reaches the model as designed and the trained model does not go
by it: which block it takes, where its jaws go and how often it picks one up are those of the ViT
told nothing. The paper's marker model picked the meant block in 69 and 72 % at its trained places.

**My reading.** To use the disc the model has to turn "the red patch is here in the picture" into a
place for the arm. That is the same step as finding the block itself in the picture, and it is what
this ViT does not manage: told nothing, its jaws come within 6 cm of a single block in 30 % of grid
trials. The instruction gets further (73 % nearest the meant block) because its one bit comes as a
token of its own and "left" narrows the place a little. In the paper the blocks lay at two fixed
places, where a disc, an instruction and a coordinate all only have to say which of two; its own
remark on the marker ("one more visual pattern the policy must learn invariantly ... does not
generalise to untrained marker locations") fits what happens here when every episode has the disc
at another place. The paper's sentence that markers, instructions and coordinates "perform comparably
on trained targets" does not hold in this pipeline: 78 %, 21 % and 14 % of trials.

**Not tried:** a larger disc, the disc in the wrist picture too, or the marker on the ResNet-18
(whose feature map keeps the place and which goes by the coordinate in 93 % of its picks). All are
changes to the paper's baseline: for Daniel.

### E36, 14 Dec 00:11: vACT+ with the wrist camera only (the paper's camera ablation, first half)

**Trained:** T21, vACT+ with `--cameras wrist_cam`, three runs, the data and recipe of vACT+ with both
cameras (T18). Finished 13 Dec 20:58, 22:39 and 23:36 (the first went through the stop of 17:32 and
on from 70,000 steps, the other two from their checkpoints at 40,000). Held-out error 4.89, 4.75,
4.88 deg (both cameras 4.84, 5.11, 4.95).

**Checked, what these models take in:** `final/config.json` of all three runs lists the arm's state
(6), `observation.images.wrist_cam` (3 x 480 x 640) and the coordinate (2), and no overhead picture;
`training_metadata.json` has cameras `['wrist_cam']`; the evaluator's result line says "cameras:
wrist_cam". T18's three runs list both pictures.

**Scored:** 33 jobs, all with a result at 14 Dec 00:11: per run the 100 two-block scenes with each
block meant, each block alone, the grid with 20 trials a cell, and the grid with 10 a cell as
trained, with the place told off by sigma 2 and 4 cm, and snapped to 1, 2, 4 and 8 cm.
`outputs/two_block/paper_sim_1214b.log` (92 clean scenes), `paper_sim_1214b_all.log` (as scored);
figures `e36_selection.png` (last row), `e36_grid.png` (last column), `e36_cameras.png` (new, drawn
by `paper_sim.py --plots`).

| % of trials, 92 scenes, either block meant | meant block picked up | other block picked up | no block | meant block in the bowl | picks that are the meant block |
|---|---|---|---|---|---|
| vACT+, wrist camera only (T21) | 78.4 +- 11.5 (86, 84, 65) | 0.2 +- 0.3 (0, 0, 1 trial) | 21.4 +- 11.2 | 49.1 +- 6.5 (57, 46, 45) | 433 of 434 |
| vACT+, both cameras (T18) | 77.9 +- 6.1 (79, 71, 83) | 0 | 22.1 +- 6.1 | 44.4 +- 8.1 (53, 38, 42) | 430 of 430 |

Block A meant: 76.8 % correct, 0.4 % wrong; block B meant: 80.1 % and 0. As scored, all 100 scenes:
75.3 +- 10.8, 0.7 +- 0.3, 24.0, 47.3 +- 6.3 %; 452 of 456.

| | wrist camera only (T21) | both cameras (T18) |
|---|---|---|
| how the trials end for the meant block: in the bowl; never picked up; dropped on the way; missed the bowl; still held | 49.1; 21.4; 19.0; 2.5; 8.0 % | 44.4; 22.1; 19.0; 1.8; 12.7 % |
| one block alone at the same places: in the bowl; picked up | 51.2 +- 5.4; 81.1 +- 8.1 % | 44.0 +- 7.0; 80.3 +- 3.7 % |
| the jaws within 6 cm of the meant block; of the other; nearer the meant than the other | 99.5; 10.5; 99.1 % | 99.8; 11.1; 98.6 % |
| each block meant in turn: jaws at tick 99 apart; scenes under 1 cm apart; nearest the same block both times | 13.2 +- 0.3 cm; 2.9 %; 1.8 % | 13.6 +- 1.1 cm; 0.7 %; 2.9 % |
| the grid, 20 a cell: picked up; jaws within 6 cm; in the bowl | 61.9 +- 3.8 (65, 63, 58); 93.8 +- 1.5; 34.9 +- 1.5 % | 61.2 +- 2.7; 94.8 +- 0.8; 30.7 +- 5.3 % |
| the grid's 12 cells at the demonstrated places: picked up; jaws within 6 cm | 83.8 +- 7.2 (88, 88, 75); 100 % | 81.4 +- 3.1; 100 % |
| the grid's other cells: picked up | 38.0 +- 2.5 % | 39.2 +- 2.3 % |
| the paper's grid (its camera table): picked up; approach | 82.7 +- 4.9; 100 % | 67.9 +- 9.8; 96 % (overhead only: 62.7 +- 5.0; 99 %) |

*The one wrong pick* (run 3, scene 18, block A meant). Block B lies 3.0 cm from the resting jaws
there (B at (0.171, 0.016), the pads at rest at (0.150, -0.006)). By the trajectory: in the first
plan the arm swings towards the bowl and back and pushes B 1.3 cm; in the second it goes to A's
place (the pads within 5.0 cm of A at tick 204) and carries B along (B's middle 6 cm above the mat
at tick 150, 13 cm at most), then drops it short of the bowl. It is a block caught by the jaws where they
start, not the arm going to the other block. The other two runs pick A up in this scene. Three of
the 92 scenes have a block within 5 cm of the resting jaws (18, 24, 88).

*The place told, off or coarse, with one block on the grid* (10 trials a cell; picked up, %; figure
`e36_cameras.png`):

| | wrist only: whole grid | wrist only: demonstrated places | both cameras: whole grid | both cameras: demonstrated places | the paper, wrist only | the paper, overhead only |
|---|---|---|---|---|---|---|
| as trained | 63.9 +- 5.8 | 86.9 +- 9.4 (89, 95, 77) | 62.9 +- 3.2 | 84.4 +- 2.1 | 82.6 +- 5.0 | 63 |
| off by sigma 2 cm | 50.0 +- 4.5 | 64.7 +- 7.3 | 46.1 +- 2.6 | 59.7 +- 2.5 | 68 | 62 |
| off by sigma 4 cm | 26.5 +- 3.7 | 34.2 +- 4.4 | 30.3 +- 2.6 | 38.9 +- 5.5 | 50 | 50 |
| snapped to a 1 cm grid | 63.5 +- 5.8 | 86.9 +- 7.5 | 64.1 +- 2.7 | 86.1 +- 1.7 | 80.0 +- 5.7 | |
| 2 cm | 62.0 +- 6.0 | 84.4 +- 9.0 | 63.6 +- 2.7 | 83.6 +- 2.9 | 77.4 +- 5.0 | |
| 4 cm | 60.0 +- 3.1 | 81.4 +- 3.9 | 58.7 +- 2.4 | 76.1 +- 4.2 | 72.0 +- 5.5 | |
| 8 cm | 37.4 +- 3.9 | 56.7 +- 4.4 | 41.2 +- 1.1 | 58.3 +- 4.3 | 60.0 +- 3.3 | |

*The three runs side by side* (two blocks, meant block picked up, %; n the trials in the band):

| | all | the meant block at y -0.1 to 0 m (n 26) | 0 to 0.1 (n 82) | 0.1 to 0.2 (n 76) | x 0.10 to 0.20 m (n 39) | 0.20 to 0.25 (n 62) | 0.25 to 0.30 (n 83) | in the bowl | dropped on the way | held-out error, deg |
|---|---|---|---|---|---|---|---|---|---|---|
| run 1 | 86.4 | 73 | 84 | 93 | 64 | 90 | 94 | 56.5 | 17.4 | 4.89 |
| run 2 | 83.7 | 73 | 83 | 88 | 72 | 85 | 88 | 46.2 | 26.1 | 4.75 |
| run 3 | 65.2 | 50 | 61 | 75 | 49 | 71 | 69 | 44.6 | 13.6 | 4.88 |

**What the numbers say.**

- Without the overhead picture vACT+ chooses, reaches and picks up as it does with it: those
  numbers lie within the spread between the two-camera model's runs. It delivers 5 to 7 points more
  (two blocks 49 against 44 %, one block alone 51 against 44 %), which three runs each do not tell
  apart (the runs: 57, 46, 45 against 53, 38, 42; alone 57, 48, 48 against 49, 36, 47).
- The paper's order (wrist camera only ahead of both cameras, 83 against 68 % on its grid) is not
  seen here: 84 against 81 % at the demonstrated places, 62 against 61 % on the whole grid.
- A wrong place told costs the same with and without the overhead picture (sigma 2 cm: 65 and 60 %;
  4 cm: 34 and 39 %). Against the paper's wrist-camera model it costs the same at 2 cm (68 %) and
  more at 4 cm (50 %). A coarse place costs little to 4 cm and a third of the pickups at 8 cm (the
  paper: a quarter).
- Run 3 picks up less at every place (65 % against 86 and 84 %; the grid's demonstrated places 75
  against 88 and 88 %). Its held-out error is that of run 1: the held-out error does not tell a
  weaker run from a stronger one here.

**My reading.** In this pipeline the ViT does not get the block's place from its pictures (E34; the
ViT told nothing and the marker model above), so vACT+ goes by the coordinate, and the overhead
picture has nothing to add to that. This is also why seeing the block from above does not help
when the place told is wrong. The paper explains its wrist camera's lead by the second block
confusing the overhead view; here the two-camera model takes the other block in none of 430 picks,
so there is nothing for the wrist camera to gain. Whether the overhead picture alone, where the
block can be seen from the start, tolerates a wrong place better (the paper: 63, 62, 50 %) is
T22's question.

**For the arm (for Daniel, nothing changed):** a wrist-camera-only vACT+ would take nothing from the
overhead camera but the detector's coordinate; the overhead picture's look (white balance, light)
would not reach the policy. It loses nothing in the sim. The wrist camera's own match between sim
and bench is then all the more what counts.

### E36, 14 Dec 04:29: vACT+ with the overhead camera only (the paper's camera ablation, second half): it picks up most

**Trained:** T22, vACT+ with `--cameras overhead_cam`, three runs, the data and recipe of T18.
Finished 14 Dec 00:24, 01:20 and 02:07 (each from its checkpoint at 40,000 steps). Held-out error
5.77, 6.41, 6.20 deg (both cameras 4.84, 5.11, 4.95; wrist camera only 4.89, 4.75, 4.88).

**Checked, what these models take in:** `final/config.json` of all three runs lists the arm's state
(6), `observation.images.overhead_cam` (3 x 480 x 640) and the coordinate (2), and no wrist picture;
`training_metadata.json` has cameras `['overhead_cam']`; the evaluator's result line says "cameras:
overhead_cam".

**Scored:** 33 jobs, as for the wrist camera (above), all with a result at 14 Dec 04:29.
`outputs/two_block/paper_sim_1214c.log` (92 clean scenes), `paper_sim_1214c_all.log` (as scored);
figures `e36_selection.png` (last row), `e36_grid.png` (last column), `e36_cameras.png` (third
line).

| % of trials, 92 scenes, either block meant | meant block picked up | other block picked up | no block | meant block in the bowl | picks that are the meant block |
|---|---|---|---|---|---|
| vACT+, overhead camera only (T22) | 90.8 +- 1.1 (91, 90, 92) | 0.2 +- 0.3 (0, 1, 0 trial) | 9.1 +- 0.8 | 54.3 +- 7.6 (49, 51, 63) | 501 of 502 |
| vACT+, wrist camera only (T21) | 78.4 +- 11.5 (86, 84, 65) | 0.2 +- 0.3 | 21.4 +- 11.2 | 49.1 +- 6.5 (57, 46, 45) | 433 of 434 |
| vACT+, both cameras (T18) | 77.9 +- 6.1 (79, 71, 83) | 0 | 22.1 +- 6.1 | 44.4 +- 8.1 (53, 38, 42) | 430 of 430 |

Block A meant: 92.8 % correct, 0 wrong; block B meant: 88.8 % and 0.4 %. As scored, all 100 scenes:
87.8 +- 0.6, 0.7 +- 0.3, 11.5, 52.5 +- 7.1 %; 527 of 531.

| | overhead camera only (T22) | wrist camera only (T21) | both cameras (T18) |
|---|---|---|---|
| how the trials end for the meant block: in the bowl; never picked up; dropped on the way; missed the bowl; still held | 54.3; 9.2; 20.8; 2.5; 13.0 % | 49.1; 21.4; 19.0; 2.5; 8.0 % | 44.4; 22.1; 19.0; 1.8; 12.7 % |
| in the bowl, of the blocks picked up | 60 % | 63 % | 57 % |
| one block alone at the same places: in the bowl; picked up | 55.4 +- 2.6; 91.8 +- 1.2 (93, 91, 91) % | 51.2 +- 5.4; 81.1 +- 8.1 (87, 84, 72) % | 44.0 +- 7.0; 80.3 +- 3.7 (80, 77, 84) % |
| the jaws within 6 cm of the meant block; of the other; nearer the meant than the other | 99.8; 10.1; 99.5 % | 99.5; 10.5; 99.1 % | 99.8; 11.1; 98.6 % |
| each block meant in turn: jaws at tick 99 apart; scenes under 1 cm apart; nearest the same block both times | 12.8 +- 0.7 cm; 0 %; 1.1 % | 13.2 +- 0.3 cm; 2.9 %; 1.8 % | 13.6 +- 1.1 cm; 0.7 %; 2.9 % |
| the grid, 20 a cell: picked up; jaws within 6 cm; in the bowl | 67.4 +- 1.6 (69, 67, 66); 93.7 +- 1.2; 34.5 +- 4.6 % | 61.9 +- 3.8 (65, 63, 58); 93.8 +- 1.5; 34.9 +- 1.5 % | 61.2 +- 2.7 (62, 58, 63); 94.8 +- 0.8; 30.7 +- 5.3 % |
| the grid's 12 cells at the demonstrated places: picked up | 90.4 +- 1.5 (90, 89, 92) % | 83.8 +- 7.2 (88, 88, 75) % | 81.4 +- 3.1 (82, 78, 84) % |
| the grid's other cells: picked up | 42.3 +- 4.3 % | 38.0 +- 2.5 % | 39.2 +- 2.3 % |
| the paper's grid (its camera table): picked up; approach | 62.7 +- 5.0; 99 % | 82.7 +- 4.9; 100 % | 67.9 +- 9.8; 96 % |
| the paper, one block alone to two blocks, picked up (one seed) | 80.0 to 62.7 % | 91.8 to 82.7 % | |

The three runs by where the meant block lies (two blocks, picked up, %): y -0.1 to 0 m 85, 77, 77;
0 to 0.1 m 93, 90, 91; 0.1 to 0.2 m 91, 93, 97; x 0.10 to 0.20 m 77, 77, 82; 0.20 to 0.25 m 92, 85,
90; 0.25 to 0.30 m 96, 99, 98. No run stands apart.

*The two trials with the other block.* Run 2, scene 29, B meant (the blocks 9.0 cm apart, the
least the scenes have): reaching for B the arm knocks A 6.8 cm towards B's place and pushes B
3.9 cm away; A then lies 2.3 cm from the place told, and a later try there picks A up. Run 2,
scene 21, B meant: B is picked up first and dropped on the mat, then A is picked up and put in the
bowl (the one trial of 552 in which the other block ends in the bowl; the two-camera and the
wrist-camera model have none).

*The place told, off or coarse, with one block on the grid* (10 trials a cell; picked up, %, at the
demonstrated places; whole grid in brackets; figure `e36_cameras.png`):

| | overhead only (T22) | wrist only (T21) | both cameras (T18) | the paper, overhead only | the paper, wrist only |
|---|---|---|---|---|---|
| as trained | 91.1 +- 5.0 (68.1) | 86.9 +- 9.4 (63.9) | 84.4 +- 2.1 (62.9) | 63 | 82.6 +- 5.0 |
| off by sigma 2 cm | 72.5 +- 3.8 (55.5) | 64.7 +- 7.3 (50.0) | 59.7 +- 2.5 (46.1) | 62 | 68 |
| off by sigma 4 cm | 43.1 +- 3.4 (32.2) | 34.2 +- 4.4 (26.5) | 38.9 +- 5.5 (30.3) | 50 | 50 |
| snapped to a 1 cm grid | 89.2 +- 3.6 (67.0) | 86.9 +- 7.5 (63.5) | 86.1 +- 1.7 (64.1) | | 80.0 +- 5.7 |
| 2 cm | 88.1 +- 1.7 (66.7) | 84.4 +- 9.0 (62.0) | 83.6 +- 2.9 (63.6) | | 77.4 +- 5.0 |
| 4 cm | 84.2 +- 5.0 (63.5) | 81.4 +- 3.9 (60.0) | 76.1 +- 4.2 (58.7) | | 72.0 +- 5.5 |
| 8 cm | 59.7 +- 1.7 (43.3) | 56.7 +- 4.4 (37.4) | 58.3 +- 4.3 (41.2) | | 60.0 +- 3.3 |

*Where the overhead-only model gains: the jaws' first closing at the block, one block alone*
(`tools/analysis/closing_points.py sim` on each run's `_a100.npz` and `_b100.npz`, the 192 clean
places, 576 trials a camera set; csv files in `outputs/two_block/closings/`; mean of the runs, the
runs in brackets). The pickups counted from these files agree with the table above to 0.1 point
(91.8, 81.1, 80.4 %).

| | overhead only (T22) | wrist only (T21) | both cameras (T18) |
|---|---|---|---|
| trials with a closing at the block | 565 of 576 | 524 | 541 |
| trials without one, % | 1.9 (2.1, 2.6, 1.0) | 9.0 (4.2, 18.8, 4.2) | 6.1 (4.2, 8.3, 5.7) |
| the first closing has the block, % of first closings | 84 (82, 84, 86) | 77 (82, 80, 71) | 76 (78, 72, 80) |
| after a first closing on nothing: a second closing at the block, % | 77 (85, 83, 63) | 57 (59, 52, 61) | 62 (49, 67, 70) |
| after a first closing on nothing: the block picked up later in the trial, % | 54 (64, 55, 44) | 35 (38, 45, 22) | 29 (20, 26, 40) |
| the first closing has the block: picked up (above 5 cm), % | 99 | 97 | 98 |
| the first closing at, median s | 4.21 (4.30, 4.20, 4.13) | 3.42 (3.37, 3.43, 3.47) | 3.60 (3.23, 3.85, 3.73) |
| jaws' turn off square at the first closing, median deg | 42.3 (44.9, 41.2, 40.9) | 41.8 (43.3, 40.4, 41.7) | 41.7 (41.8, 43.2, 40.1) |
| turn over 30 deg, % | 65 | 63 | 62 |
| block to the side of the jaws, median mm | 18.6 | 15.5 | 15.4 |
| delivered by the turn: under 15 deg; 15 to 30; 30 to 45; 45 to 60; over 60 deg, % | 89; 58; 66; 41; 35 | 88; 82; 56; 39; 21 | 83; 70; 46; 28; 16 |

**What the numbers say.**

- The overhead-only model picks up most: every one of its three runs is above every run of the
  other two camera sets with two blocks (90 to 92 % against 65 to 86 %), with one block alone (91 to
  93 % against 72 to 87 %) and on the grid (66 to 69 % against 58 to 65 %; at the demonstrated
  places 89 to 92 % against 75 to 88 %). Its runs agree to 2 points where the others spread over 12
  and 21.
- It delivers 54 % against 49 and 44 %, with runs that overlap (49, 51, 63; 57, 46, 45; 53, 38, 42).
  Of the blocks it picks up it loses as many on the way as the others (in the bowl 60 % of them;
  63 and 57 %).
- It chooses as well: 501 of 502 picks the meant block.
- The gain is at the grasp, and not in the jaws' turn. The turn is as wide of the block as before
  in all three (42 deg off square; a turn taken at random 45). The overhead-only model closes at
  the block in nearly every trial, its first closing has the block more often, and after a closing
  on nothing it comes back to the block more often (77 against 57 and 62 %) and gets it more often
  (54 against 35 and 29 %). It closes 0.6 to 0.8 s later.
- A wrong place told costs it what it costs the others: 91, 73 and 43 % as trained and off by 2 and
  4 cm. The paper's overhead-only model lost nothing to 2 cm (63, 62, 50 %) and its wrist-only
  model fell from 83 to 68 and 50 %.
- A second block costs none of the three camera sets anything (picked up alone to with two: 91.8 to
  90.8, 81.1 to 78.4, 80.3 to 77.9 %); the paper's overhead-only model lost 17 points to it.
- The held-out error orders the camera sets the wrong way round: the overhead-only model is about
  1.2 deg worse on the held-out demonstrations (5.8 to 6.4 against 4.8 to 5.1 deg) and picks up 13
  points more.

**Against the paper.** Its order of cameras (wrist only 83 %, both 68 %, overhead only 63 %) is
turned round here (84, 81, 90 % at the demonstrated places; 78, 78, 91 % with two blocks). Its two
explanations do not apply here: the second block confuses none of these models, and the
overhead-only model does not ride out a wrong place by seeing the block.

**My reading.** All three go to the place told (the jaws within 6 cm in 94 to 95 % of grid trials,
whatever the cameras). What differs is what happens at the block. With the wrist picture the arm
more often closes on nothing and then more often goes on without the block; without it the model
closes later and comes back after a miss. I have not tested why. One candidate: in the
demonstrations the wrist picture shows the block between the jaws just before every closing, so a
model that has it can learn "block in the wrist picture, close and carry", which goes wrong when
the jaws are not turned to the block; without the wrist picture the model has the gripper's own
reading and the picture from above to tell whether the block came along. The lower held-out error
with the wrist picture fits this: the wrist picture helps to say what the demonstrator does next,
which is not the same as recovering from a miss the demonstrations never show.

**For the arm (for Daniel, nothing changed):** in the sim the wrist picture is not needed by vACT+
and costs pickups; the arm runs of E35 used both cameras, the set that does no better than the wrist
camera alone here and worse than the overhead camera alone. Whether an overhead-only vACT+ holds on
the real arm is not known: it would lean on the overhead picture alone, whose look differs between
sim and bench (white balance, light), where the wrist-only model would lean on the wrist picture
alone. The jaws' turn stays what loses the blocks in every camera set.

**Not tried:** what the two-camera model does with one picture blanked at test time (which picture
it leans on); the overhead-only and wrist-only models on the arm.

### E36, 14 Dec 05:23: plain ACT on the two-block sim demonstrations alone (T23)

**Trained:** T23, plain ACT (ResNet-18, both cameras, told nothing) on the two two-block sim sets
alone: 184 episodes, 43,153 training frames (18 episodes held out), 22 and 78 % of the draws from
the two sets. T17 is the same with the 49 real one-block episodes added (233 episodes, 55,058
frames, 21.6 % of the draws real). Finished 14 Dec 02:42, 03:22 and 04:58 (from their checkpoints at
50,000, 50,000 and 30,000 steps). Held-out error 5.38, 6.96, 6.72 deg on the 18 held-out sim
episodes; not to be set against T17's 6.24 deg, whose held-out set has four real episodes too.

**Scored:** 12 jobs (per run the 100 two-block scenes once, each block alone, the grid), all with a
result at 05:23. `outputs/two_block/paper_sim_1214d.log`, `paper_sim_1214d_all.log`; figure
`e36_selection.png` (last group).

| % of trials (told nothing: one trial a scene stands for both meanings) | a given block picked up | no block | a given block in the bowl | one block alone: in the bowl; picked up | grid: picked up; jaws within 6 cm; in the bowl | grid, demonstrated places: picked up; jaws within 6 cm |
|---|---|---|---|---|---|---|
| plain ACT, sim demonstrations alone (T23) | 21.2 +- 1.6 (21, 20, 23) | 57.6 +- 3.3 | 12.1 +- 0.8 (11, 12, 13) | 14.9 +- 1.1; 26.3 +- 1.8 | 18.2 +- 2.5; 46.5 +- 5.0; 8.7 +- 1.9 | 31.5 +- 5.4; 64.3 +- 8.9 |
| plain ACT, with the real one-block episodes (T17) | 23.9 +- 3.8 (20, 26, 26) | 52.2 +- 7.5 | 14.5 +- 4.6 (9, 16, 18) | 22.3 +- 8.8; 36.2 +- 11.2 | 23.8 +- 2.8; 55.7 +- 6.7; 12.2 +- 3.6 | 40.8 +- 6.2; 78.3 +- 11.2 |
| plain ACT trained on one block (T10) | 41.0 +- 2.3 | 17.9 +- 4.6 | 33.0 +- 1.6 | 74.5 +- 2.8; 84.8 +- 1.3 | 57.7 +- 3.8; 84.9 +- 3.5; 43.5 +- 3.4 | 86.4 +- 3.7; 98.2 +- 1.1 |

Of the scenes where T23 picks a block, it is the one at the larger y (the robot's left) in 84 of
117 and the one nearer the bowl in 35 (T17: 90 and 44 of 132). As scored, all 100 scenes: 21.3 +-
1.6, 57.3, 11.5 +- 0.9 %.

**What the numbers say.** Plain ACT is as poor on the two-block sim demonstrations alone as with
the real one-block episodes added, and a little lower on every measure: within the spread of T17's
runs with two blocks and with one block alone; on the grid every sim-only run is below every run of
T17 (picked up 15, 20, 19 % against 21, 26, 25 %). So the mix of real one-block and sim two-block
episodes is not what makes plain ACT poor on this data; the real episodes rather help a little. What remains is what was said for T17: its pictures show two blocks
and nothing says which one the demonstration goes for.

**Not yet:** the sim-only vACT+ (T24), which with T23 is the nearest thing here to the paper's own
setting (everything in the simulator). To be read together when T24 is scored.

### E36, 14 Dec 10:31: vACT+ on the two-block sim demonstrations alone (T24); all 30 runs trained and scored

**Trained:** T24, vACT+ (ViT-B/16, both cameras, the coordinate) on the two two-block sim sets
alone: the 184 episodes of T23, 43,153 training frames, the same 18 episodes held out, 21.7 and
78.3 % of the draws from the two sets. T18 is the same with the 49 real one-block episodes added
(55,058 frames). Finished 14 Dec 07:28, 08:53 and 10:07, each from its checkpoint at 20,000 steps;
the third ran alone on the card at the end, at 8.9 steps a second. Held-out error 4.38, 4.35 and
4.26 deg on the 18 held-out sim episodes (plain ACT on the same data and the same episodes, T23:
5.38, 6.96, 6.72 deg). Not to be set against T18's 4.84 to 5.11 deg, whose held-out set has four
real episodes too.

**Checked:** the three final models list the joint readings, both pictures and the coordinate as
inputs; their training records name the two sim sets only, ViT-B/16, seeds 1 to 3 and step 80,000.
Each of the 12 scoring jobs has one result line and no error. The counts in the result lines are
those of the tables as scored: the told block in the bowl in 83, 85 and 96 of 200 two-block
trials, with one block alone in 46 and 36, 39 and 44, 47 and 44 of 100, on the grid in 124, 125
and 136 of 460. No traceback in either lane's log.

**Scored:** 12 jobs (per run the 100 two-block scenes with either block meant, each block alone,
the grid), all with a result at 10:28. `outputs/two_block/paper_sim_1214e.log`,
`paper_sim_1214e_all.log`; figure `e36_selection.png` (last group).

| % of trials, either block meant | meant block picked up | other block picked up | no block | meant block in the bowl | one block alone: in the bowl; picked up | grid: picked up; jaws within 6 cm; in the bowl | grid, demonstrated places: picked up; jaws within 6 cm |
|---|---|---|---|---|---|---|---|
| vACT+, sim demonstrations alone (T24) | 82.6 +- 5.7 (83, 77, 88) | 0 (456 of 456 picks the meant block) | 17.4 +- 5.7 | 46.4 +- 4.6 (44, 43, 52) | 44.4 +- 2.6; 87.5 +- 3.1 (84, 88, 90) | 59.2 +- 0.8 (60, 58, 60); 93.1 +- 1.2; 27.9 +- 1.4 | 81.8 +- 5.8 (87, 75, 83); 100 |
| vACT+, with the real one-block episodes (T18) | 77.9 +- 6.1 (79, 71, 83) | 0 (430 of 430) | 22.1 +- 6.1 | 44.4 +- 8.1 (53, 38, 42) | 44.0 +- 7.0; 80.3 +- 3.7 (80, 77, 84) | 61.2 +- 2.7 (62, 58, 63); 94.8 +- 0.8; 30.7 +- 5.3 | 81.4 +- 3.1 (82, 78, 84); 100 |
| plain ACT, sim demonstrations alone (T23) | 21.2 +- 1.6 (21, 20, 23) | 21.2 (told nothing) | 57.6 +- 3.3 | 12.1 +- 0.8 (11, 12, 13) | 14.9 +- 1.1; 26.3 +- 1.8 | 18.2 +- 2.5; 46.5 +- 5.0; 8.7 +- 1.9 | 31.5 +- 5.4; 64.3 +- 8.9 |
| the paper's vACT+, Block 1; Block 2 (grid: three seeds) | 80.0; 72.0 | 2.7; 1.7 | 17.3; 26.3 | 60.0; 54.0 | not given | its whole grid: 45.3 +- 6.8; 74.7 +- 4.9; not given | its trained region: 67.9 (56, 68, 80); 97.3 |

By the block meant, T24: A 82.6 +- 6.5 % (83, 76, 89), B 82.6 +- 5.0 % (84, 77, 87), never the
other. How its trials end for the meant block: in the bowl 46.4 %, never picked up 17.4 %, dropped
on the way 22.5 %, missed the bowl 2.5 %, still held or up 11.2 % (T18: 44.4, 22.1, 19.0, 1.8,
12.7 %). As scored, all 100 scenes: 78.0 +- 4.5 % (78, 74, 82), 0.7 +- 0.3 %, 21.3 %, 44.0 +-
3.5 %; 468 of 472 picks the meant block, the four others in the eight scenes that are left out.

**What the numbers say.**

- The sim-only vACT+ is the vACT+ trained with the real episodes in. With two blocks, on the grid
  and at the demonstrated places the runs of the two lie among each other (picked up 83, 77, 88
  against 79, 71, 83 %; delivered 44, 43, 52 against 53, 38, 42 %; grid 60, 58, 60 against 62, 58,
  63 %; demonstrated places 87, 75, 83 against 82, 78, 84 %). With one block alone it picks up
  somewhat more (84, 88, 90 against 80, 77, 84 %) and delivers the same (44 %). It never takes the
  other block.
- So the 49 real one-block episodes neither help nor hurt either model in the sim (plain ACT: the
  entry above). They are in the training set for the arm: a policy reads real pictures only if it
  was trained on them (E25). The sim gives no reason to take them out.
- The sim-only pair is the nearest thing here to the paper's own setting, everything in the
  simulator: plain ACT picks the meant block up in 21 % of trials and the other in 21 %, vACT+ in
  83 % and never. The paper's vACT+: 80 and 72 %, the other in 2.7 and 1.7 %. Delivered: 46 %
  here, 60 and 54 % in the paper.
- On the same 18 held-out episodes vACT+ is 4.3 deg off and plain ACT 5.4 to 7.0 deg. Here the
  held-out error orders the two models as the sim does. For the camera sets it did not (14 Dec
  04:29).

**A correction of mine: the paper's grid numbers.** The paper's 67.9 % pickup and 97.3 % approach
are for the trained region of its grid; over its whole grid it has 45.3 +- 6.8 % and 74.7 +- 4.9 %
(its table of "Tier A" against "Tier C"). The entries of 11 Dec and of the night to 13 Dec, and
the summary at the top until today, set the 67.9 and 97.3 % against this grid's whole-grid numbers
(61 and 95 %). Like for like: the whole grid here 61 % and 95 % against 45 % and 75 %; the
demonstrated places here 81 % and 100 % against 68 % and 97 %. The two regions are not drawn the
same way (here: the 12 cells with at least five training places within 40 mm; the paper: the cells
within the bounds its training places were drawn from). The camera entries of 14 Dec compare the
demonstrated places with the paper's trained region and stand. No conclusion changes: vACT+ covers
the grid here at least as well as the paper's.

**The end of training.** Lane 1 ended at 08:53 and lane 2 at 10:07 on 14 Dec, both with nothing
left to take. Daniel was working on the machine again that morning: at 08:53 14.7 GB of the 63 GB
of memory were free, and the scoring loop starts a round at 14 GB or more. It stood between rounds,
so it was stopped and started again with two evaluators at a time for six (`score_loop.sh 2 8`,
08:54). The last two rounds ran at 08:59 and 10:12 with 16 and 39 GB free; the loop ended by
itself at 10:33 (`score_loop: all 30 runs finished and scored`). Nothing was stopped by the
memory guard.

### E36 not done, open

- **The paper's main experiment, every model trained on two blocks: done.** All 30 runs trained
  on this machine from 12 Dec 14:13 to 14 Dec 10:07, two at a time (stopped by the memory guard
  on 13 Dec from 17:32 to 20:35, above), and scored by 14 Dec 10:31: plain ACT, the ResNet-18
  with the coordinate, the ViT without the coordinate, vACT+, the instruction, the marker, vACT+
  with the wrist camera only and with the overhead camera only, plain ACT and vACT+ on the sim
  demonstrations alone (three runs each).
- The probes on vACT+ (13 Dec morning), on the instruction model (three blocks, other words;
  13 Dec afternoon) and on the marker model (three blocks; 13 Dec evening) are done. The place told
  off or coarse on the grid is done for both one-camera models (14 Dec). No probe is left.
- The marker on another model or drawn otherwise (a larger disc, in the wrist picture too, on the
  ResNet-18): not tried, for Daniel (13 Dec evening).
- The two-camera vACT+ with one picture blanked at test time, and the one-camera models on the
  arm: not tried (14 Dec 04:29). For Daniel.
- vACT+ seed 1 with its intact weights: done in the sim (above); on the arm at places 8 to 10 (E35,
  night to 13 Dec).
- Per run as it finishes, from the job lists (`outputs/two_block/jobs.sh`, `pq.sh`, `score_all.sh`): the
  two-block set with 100 scenes, each block alone, the grid.
- The grid for T15 and two runs of T16 and the 100-scene set for the 13 one-block checkpoints: done.
- The three-block scenes do not test a place the model never saw (the paper's point with them): blocks
  lie anywhere in this training set. A counterpart would need a region kept free of blocks in
  training. For Daniel.
- With the blocks anywhere, "left" and "right" in the instruction are told by y alone. Read by the
  blocks' distance in y (13 Dec afternoon): within 30 mm the instruction model takes either block (5
  picks each way in 24 trials), beyond that mostly the meant one.
- The instruction model with one block in the sim: "pick the block" against "on the left / right"
  (13 Dec afternoon, not tried).

## E37. vACT+ on the real arm with the block put down by hand; towards two blocks (16 Dec 2026, from 22:30)

Daniel cleared the bench and put the block on the mat; the detector was watched live first
(`tools/analysis/bench/coord_view.py`). New script for a single trial with the block, or the two blocks,
where they lie: `tools/policy_trial_here.sh` (steps and settings of `policy_eval_places.sh`; with two
blocks the candidate nearest to the place named on the command line is the one told; it does not start while
something moves on the bench; it parks the follower, torque off).

**Before.** Bowl 0.3 mm from its reference, the light as on 12 Dec (mean of the picture 58, 66, 69
against 60, 68, 70), cameras and joint readings at 29 to 31 Hz, leader at rest, the three vACT+ files on
the desktop equal to this machine's (SHA-256). The detector on five pictures of the block left alone:
within 0.2 mm and 0.7 deg. It reads the block 63 x 37 mm: 5 mm too wide, the side wall that shows away
from the picture's middle, so the centre may be a few mm off; not measured against a ruler.
The follower's USB link has dropped and come back several times since 12 Dec (last 16 Dec 14:40).

| trial | model | block: x, y m; turn; face | nearest training places | result |
|---|---|---|---|---|
| one1, 22:37 | vACT+ one block, seed 1 (T14) | 0.267, 0.213; -37 deg; studs | real 45 mm; 8 sim ones (turned) within 40 mm | **in the bowl**, let go by the policy about 5 s after it started to move |

After the delivery the arm went out again to the place it was told and shut on nothing, as in E35.
Commands every 33 ms, 46 ms at most, with the live window open beside it. Film, joints and pictures:
`outputs/two_block_real/one1/`.

**Two blocks: the second one is orange.** Daniel has one white block; the other is an orange Duplo of the
same size. The window and `policy_trial_here.sh` find it by the same steps with another colour range
(`ORANGE_HSV` in `coord_view.py`; the detector itself still knows white only). `coord_view.py --guide`
draws outlines of where the blocks should be put.

The sim on the layouts before the arm moves (the three one-block vACT+ runs, the orange block coloured so,
12 placements each within 6 mm and 8 deg, `--look bench --max-velocity 1.5 --max-lag 0.2`):

| white at (x, y; turn) | orange at | told white: delivered, runs 1, 2, 3 of 12 | told orange |
|---|---|---|---|
| 0.146, 0.169; 110 deg (as first put down) | 0.257, 0.206; -35 deg | 0, 0, 0 | 3, 1, 2 |
| 0.265, 0.050; -3 deg | 0.190, 0.172; 15 deg | 12, 2, 12 | 4, 6, 4 |
| 0.190, 0.172; 15 deg | 0.265, 0.050; -3 deg | 1, 2, 8 | 11, 6, 7 |

In all 216 the first block touched is the one told, and the other is never lifted. The second and third
layouts are places 5 and 4 of E35, where vACT+ delivered 3 of 3 each on the arm. (A first pass without the
bench look and the driver's limits delivered next to nothing at every layout; not used.)

| trial | model | white at; turn | orange at; turn | told | result |
|---|---|---|---|---|---|
| two1_orange, 16 Dec 23:20 | vACT+ one block, seed 1 (T14) | 0.266, 0.052; 1 deg | 0.195, 0.168; 13 deg | orange | **orange in the bowl**, let go by the policy about 5 s after the first command; white not moved (same place to the mm before and after) |

- The model was trained on one white block at a time; it never saw two blocks or an orange one.
- On its second go (nothing tells it that it is done) it went back to the place it was told, empty by
  then, past the white block, which was in the wrist picture.
- The face reading calls the orange block "side" (its red test is for the white block's label); studs were
  up. Commands every 33 ms, 47 ms at most. `outputs/two_block_real/two1_orange/`.
- The layout was chosen for the grasp (above), so a delivery here is no measure of the success rate.

**Unattended, 16 Dec 23:42 to 17 Dec 00:15** (Daniel: "can you do this without me, reset the block etc").
`tools/two_block_trials.py <tag> <plan.json>` lays both blocks out with the scripted expert, runs the policy
for 450 ticks, and reads from the overhead picture where each block ended. The expert handles the orange
block through `tools/one_block_cam.py`, which passes the camera pictures on with the block in question
painted white and the other dark; the policy sees the real pictures. Plan: 21 trials, the layout above
and six drawn at random, each with either block told, vACT+ (T14 run 1) first, then plain ACT. The blocks
stand where the expert left them (within 30 mm and 30 deg of the plan), and the place told is the one
detected. Eleven trials were done:

| trial | layout | white at; turn; face | orange at; turn; face | told | jaws off square at the first closing, deg | told block |
|---|---|---|---|---|---|---|
| 1 | 0 | 0.266, 0.052; 1; studs | 0.194, 0.178; 22; hollow | white | 5 | **in the bowl** |
| 2 | 1 | 0.261, 0.149; 3; hollow | 0.267, 0.011; -75; hollow | white | 13 | **in the bowl** |
| 3 | 1 | 0.297, 0.161; 12; unclear | 0.267, 0.010; -75; hollow | orange | 42 | **in the bowl** |
| 4 | 2 | 0.291, 0.084; -52; studs | 0.283, 0.182; -5; hollow | orange | 22 | **in the bowl** |
| 5 | 2 | 0.291, 0.085; -52; studs | 0.308, 0.193; -11; studs | white | 9 | **in the bowl** |
| 6 | 3 | 0.273, 0.224; 83; hollow | 0.267, 0.058; 41; studs | white | 30 | **in the bowl** |
| 7 | 3 | 0.275, 0.216; 82; studs | 0.267, 0.058; 41; studs | orange | 87 | not delivered: ended on its side, 20 mm away |
| 8 | 4 | 0.288, 0.184; 10; studs | 0.234, -0.003; 58; hollow | orange | 62 | **in the bowl** (second try) |
| 9 | 4 | 0.288, 0.184; 10; studs | 0.219, -0.012; 54; studs | white | 17 | **in the bowl** |
| 10 | 5 | 0.300, 0.192; -80; hollow | 0.217, 0.064; 4; hollow | white | 57 | not delivered: pushed 54 mm |
| 11 | 5 | 0.298, 0.186; -83; hollow | 0.218, 0.064; 4; hollow | orange | 25 | **in the bowl** |

![before and after](figures/e37_two_blocks_real.jpg)

With two1_orange, 12 trials:

- **The told block is the one it acted on in 12 of 12; the other moved 0 or 1 mm in all of them.** The
  blocks stood 98 to 208 mm apart.
- **The told block ended in the bowl in 10 of 12** (6 told white: 5; 6 told orange: 5; at the five
  random layouts 8 of 10). All ten were let go by the policy, not by the script's home move: the block lay
  still in the bowl 7 to 9 s before the last command in nine, and in trial 8 the policy's own command
  opened the jaws over the bowl 0.1 s before the end (gripper log and film).
- **What it loses blocks to is the turn, as in E35.** Closings under 45 deg off square: 9 of 9 delivered
  at that try. Over 55 deg: 0 of 3 at that try (trials 7, 8, 10); trial 8 got it at the second. Median 24 deg
  (9 deg in trial two1_orange).
- The same 12 placements in the sim: the told block touched first in 36 of 36, the other never lifted;
  delivered 5, 5 and 3 of 12 for runs 1, 2 and 3. So the sim gives the choice and is lower than
  the arm on the delivery; run 1 was also the best on the arm in E35. Twelve trials of one training
  run are few: 10 of 12 goes with a true rate anywhere from 52 to 98 % (95 % interval).
- Plain ACT in the sim at the six told-white placements, for later comparison (3 runs, 18 trials): touched
  white first in 16, orange in 1, neither in 1; delivered white 5, orange 1.

Not a fair test of: two blocks of the same colour (the model could in principle use the colour, though
nothing tells it one; the sim's 100 scenes have identical blocks), and places nearer than 98 mm.

**What stopped it.**

- 00:01, trial 8: the orange block, on its side after trial 7, was "not seen". It was in plain view: the
  lamp's glare on its flat side was no longer orange to the colour range. `one_block_cam.py` now fills the
  outline of an orange patch (60 of 60 blocks found in the night's pictures), and a block on its
  side is dropped into the bowl and laid out again. Resumed at 00:02 from trial 8.
- 00:15, trial 12: laying out the orange block knocked the white one to 0.317, 0.199; two grasps by the
  expert failed there and the second carried it to 0.400, 0.291, 0.49 m from the arm's base, out of
  reach. The reset lost it, not the policy. Not run: trials 12 to 21, so **all of plain ACT**.
- At the end: follower parked, torque off, no evaluation left running.

Files (not in git): `outputs/two_block_real/first`, `rest`, `rest2`, `all_trials.csv`, `sim/`.

**Plain ACT with the same two blocks, 17 Dec 07:42 to 07:57** (Daniel put the white block back; T10 run 3,
told nothing; `two_block_trials.py plain --first 14`). Bench clear, light as the night before, both blocks
studs up in reach.

| trial | layout | white at; turn; face | orange at; turn; face | result |
|---|---|---|---|---|
| 14 | 0 | 0.291, 0.061; 1; studs | 0.207, 0.180; 12; studs | nothing delivered: two closings at the white block on nothing; white pushed 44 mm, orange 84 mm |
| 15 | 0 | 0.271, 0.057; 3; studs | 0.206, 0.182; 13; studs | white in the bowl at the second try; then out to the orange one, pushed 15 mm |
| 16 | 1 | 0.257, 0.149; 11; hollow | 0.270, 0.005; -72; studs | white in the bowl at the second try |
| 17 | 2 | 0.288, 0.084; -56; hollow | 0.311, 0.200; -11; unclear | white in the bowl at the second try |

- All three were let go by the policy (block at rest in the bowl before the last command; film). The
  jaws at the closings that took the block: 21, 16 and 10 deg off square.
- It went to the white block first in 4 of 4. Half of the meanings are then right by construction, as in
  the sim: told "white" it would count 3 of 4, told "orange" 0 of 4.
- **The orange colour spoils this comparison.** Plain ACT was trained on a white block only. In the sim, the
  16 real placements of both nights, 3 runs of T10 (48 trials each):

  | colours | first touched: at the white block's places | at the orange block's places | neither | delivered |
  |---|---|---|---|---|
  | as on the bench (second block orange) | 42 | 4 | 2 | 15; 1 |
  | both white | 37 | 5 | 6 | 6; 5 |
  | colours swapped | 26 | 19 | 3 | 9; 12 |

  Most of its preference at these placements is the place; the colour adds to it. vACT+ is not touched by
  this: it took the orange block as readily as the white one (5 of 6 each).

**What stopped it, 07:56, trial 18, and the night's second stop: one fault of mine.** The runner checks
whether the place for a block is taken by the other one, but left that check out for a block coming from
the bowl. In trial 12 the orange block was put down 66 mm from the white one, in trial 18 the white one
52 mm from the orange one; the jaws shoved the other block, and the next grasps pushed it out of reach
(orange now at 0.358, 0.231, 0.43 m from the pan axis). Now the block in the way is moved first in every case,
and within 100 mm, not 80 (`CLEAR` in `two_block_trials.py`); not yet tried on the arm. Not run: trials
18 to 21. Follower parked, torque off, nothing left running.

**Does the ResNet-18 turn the jaws when it goes by the coordinate?** Asked by Daniel's "maybe RESNET would be
better". From the saved sim runs of E36 with one block alone (the A and the B places, 200 trials a run;
first closing at the block; `outputs/two_block/backbone_turn.py`):

| model | jaws off square, median deg (runs) | over 30 deg | delivered |
|---|---|---|---|
| plain ACT, trained on one block (T10) | 14 (14, 17, 14, 12) | 27 % | 73 % |
| ResNet-18 + coordinate, one block (T16; ignores the coordinate) | 14 (16, 15, 10) | 26 % | 72 % |
| vACT+, one block (T14) | 40 (39, 42, 37) | 63 % | 46 % |
| plain ACT, two blocks (T17) | 23 (36, 26, 12) | 42 % | 22 % |
| **ResNet-18 + coordinate, two blocks (T19)** | **15 (17, 14, 15)** | 30 % | 53 % |
| vACT+, two blocks (T18) | 43 (43, 43, 41) | 63 % | 43 % |

- T19 is the only model here that both goes by the place told (93 % of its picks, E36) and turns its jaws to the
  block. With two blocks it still delivers no more than vACT+ (39.5 against 44.4 %), picks the wrong block
  now and then (25 of 377) and its runs differ widely (47, 73, 71 % picked up right).
- In the thesis repo's evaluator the block's turn is drawn over the full circle too
  (`eval_selective_pickup.py`, `randomize`). The paper counts which block is picked up; the jaws' turn was not
  measured there. Its vACT+ picks up 80 and 72 % and delivers 60 and 54 %.

### E37, 17 and 21 Dec: the ResNet-18 with the coordinate (T19) on the real arm, two blocks: 2 of 12 in the bowl (vACT+ 10 of 12); its jaws come down 40 mm from the block

**Asked.** Daniel, 17 Dec: "Okay let's do the test using resnet + coordinate." Checkpoint: T19 run 2
(`real_sim_twin_turned_two_v0_b8_T19_resnet_coord_s2/final`, step 80,000; the best of its three runs in
the sim), SHA-256 8ab9dbdb... on both machines. Plan: the 12 trials vACT+ had, same layouts and order
(`~/claude-scratch/plan_e37_resnet.json`, wrapper `two_blocks_run_resnet.sh`).

**17 Dec 13:30, first start: no trial.** Laying out, the expert's wrist look put its aim about 19 mm off
(the orange block's end wall too dark), the block slipped in the lift and came down under the bowl's
near-left rim, out of reach. Left until Daniel was back. 17 Dec 14:14: the orange block still under the
rim; two cables newly on the mat (one by the bowl, one near the round fitting bottom right). Daniel took
them off and put the block back.

**21 Dec 06:21-06:32, run `resnet2`.** The desktop had been restarted (Daniel); the arm driver and the
cameras started again with `start_dual_arm.sh 1.5` and `start_cameras.sh` (overhead 41.6 Hz in the first
6 s, 29.8 Hz over 15 s; wrist 30.1). Bench picture against the one before trial 8 of 17 Dec: the mat as
then, cables gone. The checkpoint loads on the arm and takes the place told
(`coordinate token: block at 0.173, 0.171 m -> [-0.544, 0.518]`).

| trial | layout | told | white at (x, y m, deg) | orange at | told block | other block | gripper |
|---|---|---|---|---|---|---|---|
| 1 | 0 | orange | 0.292, 0.056, 1 | 0.173, 0.171, 7 | moved 75 mm | 0 mm | first closing on air beside it; to the bowl empty; second closing caught it badly, pushed it away |
| 2 | 0 | white | 0.292, 0.056, 1 | 0.210, 0.181, 11 | **bowl** | 0 mm | closed on it (0.12) first time, let go over the bowl at 6.3 s |
| 3 | 1 | white | 0.264, 0.157, 5 | 0.266, 0.015, -72 | **bowl** | 0 mm | the same: first closing, let go at 6.3 s |
| 4 | 1 | orange | 0.276, 0.161, 7 | 0.266, 0.015, -72 | moved 112 mm | 0 mm | first closing on air; to the bowl empty; then half a grip (0.64), the block left on its side at 0.159, -0.018, beside the base |

- It went to the block told in 4 of 4 and never moved the other. White in the bowl 2 of 2, each at the
  first closing; orange 0 of 2, each missed at the first closing (jaws shut to -0.15, nothing between).
- vACT+ at the same two layouts: 4 of 4 in the bowl (orange at layout 0 on 16 Dec, the rest trials 1 to 3
  of 17 Dec). The places differ from vACT+'s by up to 21 mm (orange, trial 1) and 30 mm (white, trial 3,
  0.264 against 0.297): the reset counts a block within 30 mm and 30 deg of its place as there (`TOL_M`).
- Four trials. The colour split is what plain ACT showed (E37, 17 Dec: white 3 of 4, orange 0), and
  T19's real training pictures have the white block only; whether it is the colour or chance is open.
- **Stopped by me at 06:31.** The orange block lay on its side beside the base: the expert could not
  reach above it (`hover pose unreachable`), four drops were used up, and the runner went on to set up
  trial 5 (told orange) with it still on its side. Fixed in `two_block_trials.py`: an unreachable block on
  its side, or one still on its side after the drops, now stops the run. Follower parked, torque off, the
  orange block under its jaws; nothing left running.

**21 Dec 07:59-08:23, runs `resnet3` (trials 5 to 11) and `resnet4` (11, 12).** Daniel put the orange block
back. Trial 5's first reset hung at its start for 300 s (the expert's log stops after the scene line; the
traceback is from the kill) and the second go put the block down. In setting up trial 11 the orange block
was **not seen** and the run stopped: a glare band across its studs split it into two orange patches, each
filled on its own, the band left dark (picture `t11/lay4.png`). Fixed in `one_block_cam.py`: patches up to
about 14 px apart are grouped before the outline is filled. On the 143 saved overhead pictures of E37 (286
blocks) 274 readings are unchanged, the block is now found in `lay4.png`, and 11 readings of the orange
block at one place (trials 9 to 11) move by 9 mm: the old one had half the block. So trial 9 (told orange)
was given a place about 9 mm off. Trials 11 and 12 ran with the fix, bench picture checked first.

| trial | layout | told | white at | orange at | told block | other block |
|---|---|---|---|---|---|---|
| 5 | 2 | orange | 0.277, 0.085, -58 | 0.286, 0.198, -16 | moved 4 mm | **moved 24 mm** |
| 6 | 2 | white | 0.293, 0.068, -57 | 0.288, 0.202, -10 | moved 3 mm | 0 mm |
| 7 | 3 | white | 0.273, 0.206, 83 | 0.293, 0.094, 48 | moved 12 mm | 0 mm |
| 8 | 3 | orange | 0.284, 0.203, -67 | 0.293, 0.094, 48 | moved 12 mm | 0 mm |
| 9 | 4 | orange | 0.295, 0.185, 10 | 0.224, -0.017, 56 (about 9 mm off, above) | moved 8 mm | 0 mm |
| 10 | 4 | white | 0.295, 0.185, 10 | 0.224, -0.017, 56 | moved 22 mm | 0 mm |
| 11 | 5 | white | 0.296, 0.191, -81 | 0.209, 0.064, 1 | moved 19 mm | 0 mm |
| 12 | 5 | orange | 0.295, 0.188, -85 | 0.209, 0.064, 1 | 0 mm | 0 mm |

**All 12: in the bowl 2 (white, trials 2 and 3); vACT+ at the same layouts 10 of 12** (Fisher's exact test
p = 0.003; 95 % intervals 2 to 48 % and 52 to 98 %). White 2 of 6, orange 0 of 6. In every failed trial the
jaws shut on air (-0.15) at each closing; they never held a block.

Where the jaws first came to rest closed near the table (`outputs/two_block_real/first_close.py`, the
joint log through the model's kinematics; block places from the detector):

| | first closing, from the told block's centre (median) | nearer the told block than the other | jaws on a block at that closing | jaws off square (median) | in the bowl |
|---|---|---|---|---|---|
| vACT+ (T14 run 1), 16-17 Dec | 17 mm | 12 of 12 | 8 of 12 | 24 deg | 10 of 12 |
| ResNet-18 + coordinate (T19 run 2), 21 Dec | 40 mm | 9 of 11 (trial 6: no closing below 6 cm) | 2 of 11 | 31 deg | 2 of 12 |

- **The ResNet's aim is off on the real arm**, by 18 to 199 mm (median 40): too far to grip a 32 mm wide
  block. The jaws' turn is no better than vACT+'s here (31 against 24 deg), though in the sim it was (15
  against 43, above). Trial 10 is the plainest: the white block almost square (10 deg) at a place vACT+
  delivered from, and it missed by 38 mm.
- It went for the other block twice: trial 5 (its first closing 108 mm from the white, 199 from the orange
  told; the white then moved 24 mm) and trial 12 (57 mm from the white, 97 from the orange told). vACT+:
  never. In the sim T19 took the wrong block in 25 of 377 picks.
- Orange 0 of 6, white 2 of 6: with misses on both colours the colour is not the main cause.
- One checkpoint (T19 run 2), 12 trials, places within 30 mm of vACT+'s. Why the aim is worse on real
  pictures is not measured; untested ideas: the two-block sim data take a larger share of its training
  (the real pictures show one white block), so less of what it learned is from real pictures; T10 (plain
  ACT, ResNet-18, one block) aims well enough on the arm (E30, E35).

```
# desktop: ~/claude-scratch/two_blocks_run_resnet.sh resnet2 --hours 1.2; ... resnet3 --first 5 --hours 1.0;
#          ... resnet4 --first 11 --hours 0.5
# results ~/claude-scratch/two_blocks_resnet{2,3,4}_20261221_*/ (trials.csv, tNN/ films, joints, pictures);
# here outputs/two_block_real/resnet/ (git-ignored: the 12 trial folders and one trials.csv)
# gripper traces and contact sheets: outputs/two_block_real/sheet.py <trial dir>
# first closings: outputs/two_block_real/first_close.py
```

## E38. Does the ViT see the block's turn? It does at 224 x 224; vACT+ loses it between the transformer encoder and the plan (21 Dec 2026)

**Asked.** Daniel, 21 Dec: "lets dig into our hypothesis that the vit resolution is too small, how can we 'see'
the features we learn?" The hypothesis (E34, E37): vACT+ closes its jaws far off square (sim 40 deg against the
ResNet-18's 14) because the ViT's 224 x 224 picture is too small to show the block's turn. All offline; no arm.

**What it is given** (`docs/figures/e38_vit_input_224.png`, real trial 7 of E37, the one closed 87 deg off). The
640 x 480 picture squashed to 224 x 224 (x by 0.35, y by 0.47, bilinear) in 16 px patches: the orange block,
58 x 60 px, becomes about 20 x 28 px over 2 x 2 patches, its outline and turn still plain to the eye. At the
first look the wrist camera shows the mat only. On the real arm the node looks every 100 actions from the
first tick: 7 of vACT+'s 12 first closings (E37) came before 3.3 s, so from the plan made at the rest pose,
where only the overhead picture shows the block. In the sim the first plan holds the closing in 3 of 24
(the sweep below): there the jaws close after the second look.

**Where the jaws point** (`docs/figures/e38_jaws_follow_block.png`; E36's closed-loop sim runs, one block
alone, first closing at the block; the block's heading recovered as jaw heading - turn - 90). Circular
correlation of the doubled angles of the jaws' heading and the square grip: 1 follows the block, 0 ignores it.

| model | first closings | follows the block | off square, median |
|---|---|---|---|
| plain ACT, ResNet-18 (T10, four runs) | 779 | 0.71 | 14 deg |
| ResNet-18 + coordinate, one block (T16) | 581 | 0.74 | 14 deg |
| ResNet-18 + coordinate, two blocks (T19) | 580 | 0.70 | 15 deg |
| plain ACT, two blocks (T17) | 433 | 0.21 | 23 deg |
| **vACT+, one block (T14)** | 543 | **0.12** | 40 deg |
| **vACT+, two blocks (T18)** | 556 | **0.10** | 43 deg |

- The ResNet models turn the jaws with the block (the points lie along the square-grip line, wrapping at 90).
  vACT+ holds its jaws between about 90 and 150 deg whatever the block's turn, and delivers when the block
  happens to lie at 0 to 60 deg. **It does not use the turn.**

**Is the turn in the ViT's features?** A linear read-out (ridge regression) of the block's heading, as
(cos 2h, sin 2h), from the backbone's outputs about the block: the 3 x 3 patches round its centre at 224 (the
same mat, 6 x 6 patches, at 448), the 3 x 3 cells of the ResNet-18's last feature map (stride 32). 2500 sim
pictures (bench look, arm at rest, one white block at a random place and heading in the reset area): 1500 to
fit, 500 to choose the ridge strength, 500 to score. Chance is 45 deg. The block's place is read as a check.

| backbone (overhead picture) | heading error, median | 90th percentile | within 15 deg | place error, median |
|---|---|---|---|---|
| ResNet-18 of plain ACT (T10 run 3) | 2.0 deg | 5.1 | 100 % | 5.5 mm |
| ViT-B/16 of vACT+ (T14 run 1), 224 | 5.2 deg | 14.5 | 91 % | 3.3 mm |
| the same, given 448 (positions resampled) | 7.7 deg | 23.2 | 78 % | 2.2 mm |
| ViT-B/16, ImageNet weights only, 224 | 1.7 deg | 4.8 | 100 % | 3.5 mm |
| ViT-B/16, ImageNet weights only, 448 | 2.1 deg | 6.0 | 99 % | 1.9 mm |

- **The resolution is not what loses the turn.** At 224 the ImageNet ViT's patches give the block's heading
  to 1.7 deg, as well as the ResNet-18's features (2.0) and no worse than at 448 (2.1). The hypothesis does not
  hold at the backbone.
- Training vACT+ made the turn harder to read (1.7 to 5.2 deg) but did not remove it: 91 % within 15 deg, where
  its jaws close within 15 deg of square in 23 % (the ResNet-18 of plain ACT: 52 %).
- So the turn is lost after the backbone; where, below.
- Limits: sim pictures; the read-out is told where the block is (vACT+ is too, by its coordinate); a linear
  read-out of 3 x 3 patches; one trained run of each model.

**Where in the policy the turn is lost** (Daniel: "Yes please", 21 Dec). The same read-out at each stage of the
whole policy, given both pictures (the wrist picture rendered for the same 2500 scenes), the rest pose and, for the
models that take one, the block's place: the backbone and the projection to the model width at the block (3 x 3),
the transformer encoder's output at the block's overhead tokens, the mean of all its overhead tokens, the decoder's
output at actions 0, 25, 50, 75 and 99, and the plan (100 x 6 actions as the network gives them, normalised).
T14 against T16 is the clean pair: the same data and the coordinate, only the backbone differs.
(`docs/figures/e38_angle_by_stage.png`)

| stage: heading error, median (within 15 deg) | ResNet + coordinate (T16) | vACT+ (T14) | plain ACT (T10) | ViT, no coordinate (T15) |
|---|---|---|---|---|
| backbone at the block | 1.9 (100 %) | 5.2 (91 %) | 2.0 (100 %) | 4.7 (93 %) |
| projection at the block | 1.5 (100 %) | 5.5 (91 %) | 1.5 (100 %) | 4.5 (92 %) |
| encoder out at the block | 1.9 (100 %) | **4.8 (90 %)** | 1.8 (100 %) | 4.6 (93 %) |
| encoder out, mean of the overhead tokens | 2.3 (100 %) | **28.7 (30 %)** | 3.1 (98 %) | 29.1 (30 %) |
| decoder out | 2.3 (99 %) | **25.9 (34 %)** | 2.4 (98 %) | 20.6 (41 %) |
| the plan | 3.3 (96 %) | **27.0 (31 %)** | 3.9 (93 %) | 36.1 (21 %) |

- **The turn reaches the transformer encoder's output in both, and only the ResNet models carry it into the
  plan.** In the ViT models it stays in the few tokens at the block (4.8 deg there) and is mostly gone from the
  decoder's output and the plan (26 and 27 deg; chance 45). In the ResNet models it is in the plan (3.3 deg) from
  the first look, at the rest pose.
- Averaged over the whole overhead picture, the ResNet models' encoder tokens still give the turn (2.3 deg), the
  ViT models' do not (29): in the ResNet models it is spread through many tokens, in the ViT models it is local.
  The decoder reads the encoder by attention from 100 learnt queries; that it does not pick the block's few
  tokens out in the ViT models is my reading, not measured.
- The coordinate does not change this: T14 (told the place) loses the turn as T15 (not told) does.
- Why the ViT keeps it local and the ResNet spreads it is not known. Differences after the backbone: learnt
  positions for the 196 ViT tokens against lerobot's fixed sine positions for the 300 ResNet cells; the ViT's
  features themselves (12 layers of attention). Ways to bring the turn to the decoder are changes to the model or
  the training and so Daniel's to choose; candidates: a token made from the patches at the place told (vACT+
  knows where the block is), a sharp crop about that place as a further picture, a training loss on the
  block's turn (the sim knows it).

The planned-jaws sweep (`sweep`: the block turned in 15 deg steps, the policy's first plan) was tried and does
not serve in the sim: the first plan holds a closing in 3 of 24 scenes for vACT+ and 0 of 24 for plain ACT.

```
# all on this machine, the RTX 5090; outputs/vit_probe/ (git-ignored)
PYTHONUTF8=1 .venv-train/Scripts/python.exe tools/analysis/vit_angle_probe.py render --n 2500     # 9 ms a picture
TORCH_HOME=F:/torch_home ... tools/analysis/vit_angle_probe.py probe                              # 1 min; ImageNet weights on F:
... tools/analysis/vit_angle_probe.py stages T16 T14 T10 T15                                    # 4 min; outputs/vit_probe/stages.csv
PYTHONUTF8=1 .venv-train/Scripts/python.exe tools/analysis/stages_plot.py                     # the figure
PYTHONUTF8=1 .venv-train/Scripts/python.exe tools/analysis/jaws_follow_block.py               # where the jaws point, from E36's closings
```

**Which tokens carry the turn, and where the decoder looks** (21 Dec, for the explainer Daniel asked for:
https://claude.ai/artifact/UozFUzTjSQz5JW9i1s7ioq, source `docs/e38_explainer.html`). The read-out from one
token at a time, at each offset from the block's token (ViT within 6 tokens, ResNet within 8), at the backbone's
output and at the transformer encoder's output; and the decoder's attention (its one layer, each of its 8 heads)
over the encoder's tokens. T14 (vACT+) against T10 (plain ACT), the same 2500 pictures and split.
(`docs/figures/e38_token_maps.png`, `docs/figures/e38_decoder_attention.png`)

| | vACT+ (T14) | plain ACT (T10) |
|---|---|---|
| backbone output: tokens giving the turn to within 15 deg | **136 of 165** | 84 of 254 (those near the block) |
| backbone output: the block's own token | 4.0 deg | 2.5 deg |
| encoder output: tokens within 15 deg | **1 of 165** (the block's own, 6.9 deg) | **254 of 254** (block's own 2.9) |
| decoder attention: wrist picture / overhead / latent, joints, coordinate | 61 % / 39 % / 0.4 % | 61 % / 39 % / 0.2 % |
| decoder attention on the block's 3 x 3 tokens (even spread over the overhead share) | 1.9 % (1.8 %) | 1.2 % (1.2 %) |
| the most any one head gives the block over its even spread | x 1.19 | x 1.14 |

- **Correction to the bullet above:** the ViT does not keep the turn local. Its own output carries it in most
  tokens, far from the block too (12 layers of attention). ACT's transformer encoder is what confines it: after
  the encoder only the block's own token gives it. In plain ACT the same encoder does the opposite: from 84 tokens
  near the block to every token. Why the encoder learnt these opposite things is not known.
- **The decoder does not look for the block in either model.** Each head spreads its attention about evenly over
  the overhead picture; 61 % goes to the wrist picture, which at the first look shows no block; the coordinate
  token gets about 0.1 %. Plain ACT gets the turn into the plan because every token it averages carries it; in
  vACT+ the one token that does is one of about 390.
- So a fix has to put the turn where an evenly-spread decoder gets it: the block's pooled features added to every
  decoder query (one more token would be averaged away like the coordinate token), fewer ACT encoder layers or a
  skip round them on the ViT, or a loss on the turn. Daniel's to choose.

```
... tools/analysis/vit_angle_probe.py maps T14 T10 --example 2305      # 1.5 min; outputs/vit_probe/maps_<run>.npz
PYTHONUTF8=1 .venv-train/Scripts/python.exe tools/analysis/maps_plot.py  # the two figures
```
