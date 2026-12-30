# Build page: the domino and the pillow

Goal: `r2s run domino` turns one real video into `show.mp4`, a film for people that shows the recording and the simulation side by side and then in one picture, and into
a scene that can be run again. `r2s run pillow` does the same for a thing that bends. Most of this page was written for the domino, the first clip; what holds for
the pillow says so. Formats: `docs/contract.md`.

Words used here. A **take** is one recording; the scene was filmed twice. The **driver** is a thing moved from outside, here the stick. The **plate**
is the picture of the empty scene. The **stage** is the folder `runs/stage/` with stored results. A **gate** is a limit a result has to keep. The
**exam** is the scoring of take 2. The **pick** is the technology chosen for a function.

## Recipes

`r2s run WHAT` takes the name of a recipe, its file, or a video. It fetches the clips that the recipe names, and its last line is the path of the film. What is done
with a clip and what the clip is are two files; `recipes/toy.toml` explains the format.

- **A chain** in `recipes/chains/` holds the steps and asks in words for what they have to be told: `things.toml` for rigid things of any shape that slide, roll, fall and
  run into each other, `rigid.toml` for boxes of one size that a turning stick tips over, `soft.toml` for a weight let down on something soft, `crash.toml` for a car that runs into something.
- **The recipe of a clip** extends a chain, brings the things and the video, and answers each question once.
- **The scores** are a recipe on top of the clip's: they ask the engine up to ten times more, and nobody needs them for the film.

| Recipe | What it is | Needs beside a clone |
|---|---|---|
| `offline` | the drawn domino in 20 seconds, with stand-ins for everything slow; every test run does it | nothing |
| `synthetic-soft` | a weight let down on a drawn pillow, moved by MuJoCo | a small file: `uv run r2s fetch mock-pillow` |
| `domino`, `domino-score` | the first clip; its scores, and take 2 predicted from its first 81 frames | a Modal account |
| `pillow`, `pillow-score` | the second clip; its scores | the account, and the weights of SAM 3.1 and Memor, which are given out by hand: `python -m real2sim.strong.probe` says whether your account may use them |
| `balls`, `ball-train` | two tennis balls that roll into each other, and one that rolls into two others, each from one video and the size of the balls | the account |
| `synthetic-bounce`, `-push`, `-roll`, `-drop` | four drawn clips for the same chain, each step beside the truth: a box slides and a ball bounces; a pusher shoves a bracket with a can on it; a ball rolls into a cup; a box is dropped on its edge | the account, or with `--local` Blender on your computer |
| `synthetic`, `mock-pillow` | the same steps on two drawn clips, each step beside the truth. Only networks that need a graphics card have a stand-in, and the folds of the pillow, which need one too, are left out | the account, or with `--local` Blender on your computer, for the pillow also SuperDex and the small file |
| `domino-cpu` | take 1 of the domino from its masks on | with `--local` Blender on your computer |
| `mock-crash` | the steps of a crash on one that a formula makes up, with the finite element model of a real car, each answer beside the truth: camera, speed and first touch are measured in its film, the pictures are flat | nothing |
| `crash` | that car in a real test: its film, the model, and a motion that was computed before | the account, or with `--local` Blender on your computer |
| `crash-plain`, `crash-engine`, `crash-score` | the same in plain colours; with the motion computed anew; its scores | as `crash`; the account; as `crash` |
| `crash-sealed`, `crash-unseal` | another test of the same kind of car that nobody here has seen, foretold from its first pictures, and its one score. Written before anything of it was opened. Only whoever leads the project runs them | |
| `crash-lab` | the page on which anybody changes the crash, so far with crashes that the formula makes up: four minutes of a processor, then `python -m real2sim.crash.lab` and the folder that it names | nothing |
| `crash-page` | the same page with the computed crash of `crash`, its camera and its film | what `crash` needs |
| `crash-lab-rival` | what a neural solver makes of the same crashes beside the small model of that page, asked for crashes from which neither has learned | the account; or `--local` with PhysicsNeMo installed, hours of a processor |
| `pillow-drop-score` | a sealed prediction beside its film | the account |
| `bench` | our engine beside measured motion | the account, and the recordings that its first lines name |

`.github/workflows/first.yml` tries this on every push to a release branch. The other recipes read results from the stage, which is not in the repository.

**The pillow needs a graphics card for its three networks alone**, `masks`, `eye` and `points`; folds and pictures are only faster with one. With `--local` the other steps
run on your computer, given Blender and SuperDex. `folds` is the exception, its solver lives in an image. Built for a processor, that image took 35 minutes on the four
cores of a free runner for a drawn pillow of the film's size and length; another runner was half as fast. `folds.toml` has this one step and two inputs, `roll.rollout`
and `shape.assets` among the artifacts of the run before. The next run of `pillow` finds the result in the store.

```bash
docker build --build-arg BACKEND=cpu -t zozo src/real2sim/engines/zozo
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e R2S_CACHE=/cache -v "$HOME/.cache/real2sim:/cache" \
    -v "$PWD:/repo" -w /repo -e PYTHONPATH=/repo/src:/opt/ppf zozo \
    python -c "import sys; from real2sim.cli import main; sys.exit(main())" run folds.toml --local
```

## Areas and modules

One area of the code, one job. Areas meet only in the contract types and in the few public functions named below. † marks what is not in the
repository yet. What is there has not all been proven: see "Merged, not proven".

| Area | Modules (inputs → outputs) |
|---|---|
| `ingest` | `ingest.clip`: file → `clip` |
| `segment` | `segment.track`: `clip` → `masks` |
| `strong` | models whose makers give out the weights by hand. `strong.sam31.track`: `clip` → `masks`, in the place of `segment.track`, also by words; `strong.sam3d.whole`: `clip`, `masks`, `camera` → `assets`, `poses` of one thing, its back imagined; `strong.memor` for `geometry.start`. `python -m real2sim.strong.probe` says which of them your account may use, `python -m real2sim.strong.fetch` brings the weights once |
| `geometry` | a first camera for scenes with few boxes or none. `geometry.start` (Memor; `geometry.start_pi4` asks pi4): `clip`, optional `masks` → `camera`, a guess with its point map and sigmas. `geometry.refine`: `clip`, `camera`, optional `masks` → `camera` after the straight lines and round rims of the picture, or a refusal |
| `register` | `register.solve`: `clip`, `masks`, optional `first` → `camera`, `assets` (blocks, stick; `wall` and `disc` as background), `poses`. `first` is a camera to start from; it counts only while the blocks, asked without it, agree within 3 sigmas; `register.place`: held-out `clip`, `masks` + `camera`, `assets`, `poses` of the main take → `poses` (blocks and stick, frames 0–80 only) |
| `track` | `track.poses`: `clip`, `masks`, `camera`, `assets`, `poses` of `register` → `poses` of every frame. Exposure and readout have to be given. For a scene in which something hangs: `track.place`: `clip`, `masks`, `camera`, `assets`, `poses` of the lying things → `poses` up to the frame `last`, none after it is read; `track.hanging`: the same → the hanging thing in all frames, for the fit and the score, never for the start; `track.tie`: `tracks`, `camera`, `assets`, `poses` → `tracks` tied to the nodes of the soft things; `track.band`: `clip`, `masks`, `camera`, `assets`, `poses` of `track.hanging` → `pull`: what the rubber band above the thing carries, read off its width |
| `things` | rigid things of any shape and size, many at once, in the place of `register.solve` and `track.poses`. `things.shapes`: `clip`, `masks`, optional `first` (a camera), `models`, `seen` → `camera`, `assets`, `poses`: balls, boxes, cans, cups with their sizes, and given models, from the frames in which everything lies still; one known size gives all others, and the four corners of a sheet of paper give the lens. With `seen`, the poses of a first round, frames in which things move have a say as well. Where the table ends in the picture it ends in `assets.support`, for the plate and the lamps. `things.track`: `clip`, `masks`, `camera`, `assets`, `poses` → `poses` of every frame, for the fit and the scores. `things.start`: the same → `poses` of the first moments, from which `scene.build` takes how everything sets out, at rest, sliding, rolling, in flight or pushed; nothing after its first touch is read. `things/conditions.py` lists in plain words which scenes it takes, and what to film instead |
| `points` | `points.track`: `clip`, `masks` → `tracks`: marked places on the surface of things, in every frame with a sigma of its own. `points.robotracker` and `points.lucas_kanade` do the same with other trackers |
| `scene`, `engines/mujoco` | `scene.build`: `camera`, `assets`, `poses` → `scene`; `engines.mujoco.rollout`: `scene`, `params` → `rollout`, with soft solids and ropes as well |
| `softshape` | pillows, the weight above them and the room around them. `softshape.build`: `clip`, `masks`, `camera` → `camera`, `assets`, `poses`, from one still picture and a few frames before the contact; the recipe says from how large panels a pillow was sewn. `softshape.fill`: `assets` → `assets` with the filling cut anew |
| `sheet` | a thin sheet that a hand lays down. `sheet.place`: `clip`, `camera`, `assets`, `poses` → the same `assets`, `poses` with the sheet and what holds it, read from the frames before it touches; `sheet.scene`: `camera`, `assets`, `poses` → `scene` of the sheet alone, with what stands still around it; `sheet.roll`: `scene`, `params` → `rollout`, with MuJoCo; `sheet.join`: `rollout`, `other` → one `rollout` of two parts of a picture that never touch |
| `fall` | things that are let go above two pillows, for a prediction that nobody can have fitted. `fall.cut`: `clip` → `clip` up to the last frame before anything touches; all other steps read that copy. `fall.start`: `clip`, `masks` → `camera`, `assets`, `poses`, with the lengths from what falls, checked by gravity; `fall.material`: `assets`, `params` → `params`, the numbers that a fit to another clip has left open; `fall.predict`: `scene`, `params`, `camera`, `poses`, `material` → `rollout` of the best numbers, and a `report` on one run for every draw; `fall.seal`: all of these → `report` with `prediction.json` and its sha256; `fall.score`: `sealed`, `masks` of the whole film → `report`, for that very file only |
| `engines/superdex` | `engines.superdex.rollout`: `scene`, `params` → `rollout`: fillings under a loose woven cover, the weight on them and its band, in one step on a CPU, in a container of its own. The engine of `pillow.toml` |
| `engines/zozo` | `engines.zozo.folds`: `rollout`, `assets` → the same `rollout` but for `drawn` of a pillow under one weight: its cover as a woven cloth with edges of 3 mm, pressed along the way that the weight took. On a graphics card, in a container of its own. It reads how the cloth was cut from `<id>_panels.npz` of `softshape.build`. Public for `bench.soft`: `press.put()`, `surface.Closed` |
| `engines/newton` | `engines.newton.rollout`: `scene`, `params`, optional `assets` → `rollout`, with one soft solid under a loose cover, on a graphics card. A second opinion, not the default |
| `engines/bullet4` † | `engines.bullet4.rollout`: the same |
| `engines/courant` | `engines.courant.settle`: `deck`, `structure`, `impact`, optional `state` → `state`: the car comes to stand on its springs while it rolls; `engines.courant.run`: the same → `course`, `state`. A car that runs into a wall, a pole or a block, by OpenCourant in a container of its own; it may stop and go on |
| `sysid` | `sysid.priors`: `masks`, `assets` → `params`; `sysid.fit`: `scene`, `params`, `poses`, `camera`, `assets` → `params`, `shared` (`params.shared()`, for other takes); `sysid.soft`: `scene`, `params`, `poses`, `tracks`, `masks`, `camera`, `assets` → `params`, `shared`: one weight on a rope that sinks into one soft thing. With the optional `pull`, `sysid.priors` knows the share at which the hand stops and `sysid.soft` has a scale in newtons; `scene.build` takes the band's stretch and length from it. `fluffed` of `sysid.priors` names soft things that were shaken up before the take |
| `render` | `render.skin`: `clip`, `masks`, `camera`, `assets`, `poses`, `appearance` → `appearance`: what moves is painted with pictures of it from before the event; `render.frames`: `assets`, `camera`, `appearance`, `rollout` → `frames`; `mode = "full"` draws table and wall as well, without a pixel of the video; `render.crash`: `skin`, `course`, `impact`, `camera`, `appearance`, and `riders` with their `ride` when somebody sits in the car, and `haze` when there is smoke → `frames` of a crash; `render.plain`: `structure`, `course`, `impact`, `camera` → `frames` in plain colours, before there is a hall or a paint, also with everything faded that hides the steel and the cabin, and with `riders`, their `ride` and an `appearance` that says what they look like in it; public `layers()`, `crash_layers()`, `fit_paint()` |
| `debris` | what comes off a car that crashes, for the eye alone: no limit of an exam looks at it, and the course stays as it is. `debris.mirrors`: `skin`, `course`, `impact` → `loose`, a `rollout` of the pieces of the skin that the car does not carry any more: door mirrors fold ahead about their hinges, knock against the car, and may lose cap and glass; `debris.smoke`: `structure`, `course`, `skin`, `riders`, `ride`, `impact`, `camera`, `appearance`, and `loose` when the mirrors fold → `haze`: what the airbags let out, as the air around the car carries it on and the lamps of the hall light it |
| `plate` | `plate.build`: `clip`, `masks` → `appearance` (plate, camera profile). A clip that begins or ends with nothing in it is its own plate. Behind things that lie in the picture to the end the wall is taken as bright as when nothing shades it; `leave_out` names boxes in which something has no mask; `plate.regain`: held-out `clip`, `masks`, `appearance` → `appearance` (three colour gains, nothing else) |
| `light` | `light.fit`: `clip`, `masks`, `camera`, `assets`, `poses`, `appearance` → `assets`, `appearance`. With two still windows, before and after the event, or with one, for a clip whose things never leave the picture: then something rigid has to throw a shadow on the scenery behind it, or it refuses (`no_shadow`) |
| `evaluate` | `evaluate.physics`, `evaluate.look`, `evaluate.speed`, `evaluate.compare`, `evaluate.audit`, `evaluate.summary` → `report`; `evaluate.bends`: `rollout`, `clip`, `masks`, `poses`, `camera`, `assets`, and `tracks`, `scene`, `params` when they are there → `report`: a thing that bends beside the film; `evaluate.cloth`: `frames`, `rollout`, `clip`, `masks`, `camera`, `assets`, `poses`, and `scene` when it is there → `report`: how it looks beside the film; `evaluate.film`: `frames`, `clip` → `clip`, so that masks and tracks can be made of a render; `evaluate.views`: `impact`, `course` and for each camera the film and its drawing, and the drawing of the bare steel → `report` with the film for people of a crash, all cameras on one clock |
| `crash/camera` | where the cameras of a crash laboratory stand and how the car comes, from pictures of before the first touch, with the car's model as the ruler. `crash.camera.solve`: `clip`, `structure` → `camera`, and `impact` with a sigma for speed, stance and touch; `crash.camera.beside`: the `clip` of another camera, `structure`, `impact` → its `camera` in the same world. Each says in its note `trust` whether anything speaks against the result, and with `strict` it refuses then |
| `crash/exam` | how near a computed crash comes to the real one, by the frozen lines of `evaluate/gates-crash.toml`. `crash.exam.watch`: `clip`, `impact` → `tracks`, the round targets of the film, found by themselves in the last picture before the touch and followed to both ends; `crash.exam.score`: `clip`, `camera`, `structure`, `impact`, `course`, `tracks`, `channels` (the laboratory's zip), and, when they are there, `second` (another car in the same test), `appearance` (the empty hall) and `before` (the last report) → `report` with `exam.png`; `crash.exam.steel`: the same film, three courses with steel of three strengths and the report on the first → `report` with the one factor that `[fit]` allows. The sealed test: `crash.exam.first`: `clip` → `report` with its first picture; `crash.exam.cut`: `clip` → `clip` up to two pictures before the trigger; `crash.exam.unseal` → `report`, once. A second sealed test, with a pole, by `evaluate/gates-crash-pole.toml`: `crash.exam.pole`: `structure`, `course`, `channels`, `wall` (the channels of the first test, which the guess is made of), `other` (those of test 7144, another car against the same pole), `before` and, when they are there, `nearer` and `farther` (the pole 3 cm to either side, told and not counted) → `report`, once |
| `judge` | `judge.sheets`: `clip`, `masks`, `frames` of one or two takes → picture pairs for ten judges and a sealed `key`; `judge.read`: pairs, `key`, answers → `report`; `judge.viewer_video`: ten numbered pairs in two minutes, for a person; the steps between them: `recipes/judge.toml` |
| `shapes` | `shapes.dress`: `clip`, `masks`, `camera`, `assets`, `poses` of `track` → `assets` (`visual` and `texture` of one stick that turns on a disc, with the tape that the recipe describes); later `shapes.generate` †: objects that are no simple shape → `assets` |
| `intake` | `r2s new VIDEO`: a bare video → a draft of its recipe on `chains/rigid.toml`, facts, picture sheet, and a list of what nobody can tell without looking at the pictures; or a refusal that says what to film instead. `r2s run VIDEO` begins with it. `known_sizes.toml`: sizes of common things with their sources, to copy from |
| `bench` | real trials measured by motion capture (GAUGE): `bench.gauge` → the artifacts of one event, `bench.score`: `poses`, `rollout` → `report`, `bench.compare`: all events. `python -m real2sim.bench` puts our engine beside the published simulators in seconds. `python -m real2sim.bench.soft ENGINE SCENE` does the same for soft things: MuJoCo here, SuperDex, Newton and ZOZO's solver in containers |
| `iq` | the benchmark's own score of a film: `iq.film`: `frames` → `clip` (frames 90 to 239, as a contestant hands them in), `iq.score`: such clips of one to three views → `report`, `iq.published` → `report` with the scores of others' films beside the published ones. `python -m real2sim.iq SCENE VIEW=FRAMES` asks first whether the film is a fair entry, then scores it |
| `car` | a car that somebody has cut into finite elements. `car.read`: `archive` (the zip of the model) → `structure`: parts with their looks and groups by their makers' names, and which of them anybody sees |
| `crash` | a thing that crumples against an obstacle. `crash.mock`: `structure`, `impact` → `course` by a formula, for tests and for whoever waits for an engine. `crash.placed`: `course`, `structure`, `impact` → the same `course` in the world of this film, when it is one of this crash; for that of riders `within` is the course of their car. `crash.staged`: `structure` → `camera`, `impact` as they are in the film of a real test; `crash.draw`: `structure`, `course`, `impact`, `camera` → `frames` in flat colours, a second each; `crash.filmed`: `frames` → `clip`, stored slowly as laboratories do. `crash.hall.build`: `clip`, `camera`, `structure`, `impact` → `appearance`: the hall without the car, its lamps with their places as the car mirrors them, and what the camera makes of light; with `empty`, a film of the empty hall from the other side, also what the car always hides. `crash.hall.below`: the same for a camera that looks up through a glass floor, with the dirt, seams and ropes that lie over the car |
| `riders` | two test dummies in a car that crumples, with their belts and airbags. `riders.build`: `structure` → `riders`, a `structure` of what one sees of them as they sat before the touch, and `folded`, their two bags as the engine folded them; the recipe says how the laboratory seated them. `riders.run`: `structure`, `course`, `riders`, `folded` → `course` of the riders: a second, small run of `engines.courant` in the cabin that the first one moved. For the picture: `riders.skin`: `riders`, `course` → `skin`, a group for each paint; `riders.dress`: `appearance` → `appearance` with the materials `riders/<paint>` |
| `crash.lab` | what becomes of one computed crash when somebody changes it. `crash.lab.plan`: `structure` → `plan`: which crashes to compute for so much money, in an order whose every beginning is of use; `crash.lab.impact` → what the engine is told for one of them; `crash.lab.digest`: `structure`, `impact`, `course` → `digest`, what the cabin sees of it at equal steps of its way; `crash.lab.reduce`: such digests → `library`: the car cut into patches that move alike, and how far the weighted sum of the runs is from each one that was left out; `crash.lab.export` → `page`, a folder that needs no server behind it. `crash.lab.rehearse` makes up all the runs by the formula, `crash.lab.rival` asks a neural solver the same questions |
| `parents` | what the technologies we build on make of take 1: `parents.align`: `rollout` of another world, `poses`, `assets` → `rollout` in ours; `parents.mujoco_defaults`: `scene` → `rollout`. None was scored on take 2, so nothing says which is stronger |

Later: robots, a drawn background instead of the video's own, videos nobody prepared a recipe for.

## Wiring

`recipes/chains/rigid.toml` is the reference; this is what is easy to get wrong.

- **Assets are made three times**: `register` → `shapes.dress`, a step that the domino adds for its stick → `light`. The later two change `visual`, `texture` and mesh files only; frame,
  collision, volume, inertia and surface stay as `register` made them. `render` reads the last ones, everything else (`track`, `scene`, `sysid`,
  engines, `evaluate.physics`) reads `register`'s, so a new look never reruns the physics.
- **Poses**: `scene` reads `register`'s in take 1 and `register.place`'s in take 2, so both takes start from the same estimator. `track` feeds the
  fit, the look and the evaluation, never the start.
- **Take 2 is cut before anything else sees it**: `start2` = `ingest.clip` of take 2, frames 0–80 only → `masks2` → `place2` → `scene2` in
  `domino-score.toml`, and `plate.regain`. The whole take appears only in the exam recipe, so by ancestry no later frame reaches the engine. The scene still lasts
  8 s: its clock is the camera of take 1.
- **Params**: `rollout` of take 1 reads `fit.params`, of take 2 `fit.shared`.
- **A pillow has two rollouts.** `folds` is `roll` with a finer cloth to look at. `frames` and `evaluate.cloth` read it, whatever judges the motion reads `roll`.
- **Take 2 will be scored by a recipe of its own**, `recipes/domino-exam.toml`, which is not in the repository yet: frames, comparison, physics, look, audit
  and summary of take 2. `domino-score.toml` ends for take 2 at the rollout and `evaluate.preflight`, which refuses a broken prediction (the driver touches
  nothing, or things move before it arrives) without reading the take. Every run of the exam is counted, three at most.
- **The gates' sha256** goes into `evaluate` as a param, so that a changed gate never reuses an old verdict.
- **Frame numbers belong to a clip** (0–80, 4–80, 160–239): they are facts in its recipe, never defaults in code. Some steps count [first, last], others
  [first, stop); the words under `[asks]` say which. One window serves both where a frame more or less does no harm.
- **Three licences reach the results.** What comes out of `points.track` (CoWTracker2), `geometry.start` (Memor) and `geometry.start_pi4`, and whatever is
  fitted or filmed with it, is for noncommercial research only. `r2s run` says so in its last lines. For a free chain change two steps: `points.robotracker`
  follows the places, and the camera comes from boxes of known size (`register.solve`) or is made by hand. No module here reads it off a single
  still picture for free use; `domino.toml` needs none of the three.

## Merged, not proven

Since 28 December 2026 every step of `domino.toml` is a module of this repository, and `.github/workflows/whole.yml` runs whole recipes on a free runner. The
drawn domino went from its video to the scores of both takes, the first real clip from the masks of take 1 to its film, its scores and the audit, both with
twelve pictures instead of all (`recipes/synthetic.toml`, `recipes/domino-cpu.toml`). Not run yet: `domino.toml` itself, on rented computers with
`segment.track` and every picture, and the exam on take 2.

The film on the front page was drawn that day, before the last modules were there: from masks of a simple colour classifier, a first rough
track, and a look put together by a script. It was not drawn again.

- **The camera of this clip.** The film uses a camera with a roll of +0.08 ± 0.14°, and friction of 0.108 between blocks and 0.179 on the table. As it is
  now `register.solve` gives +0.07 ± 0.15° and a focal length of 1600 ± 31 px, and with the engine's new contact rule `sysid.fit` finds 0.104 and 0.179. An
  earlier version had given +0.49 ± 0.18°, because it trusted the outline of the turntable's lid, which is rounded; now it asks the lid and leaves it out here.
  With a trace of noise in the pictures (1 in 10,000) the answer moves inside of its own sigma: the roll comes out at 0.07 or at 0.21°, the focal length at 1599 or
  1582 px, and the stick stays the same.
- **The wall of this clip stands 50 ± 5 mm behind the line that `register.solve` takes for its foot.** That line is the end of the table. The shadow of the stick on
  the wall says so, in frames 227 to 239 of take 1, with the lamps that the shadows on the table told. `light.fit` sets the wall back by `wall_behind_m` and ends the
  table there, in the look alone. Pixels around the stick that are off in frame 239 (`driver_off_share`, 0.025 allowed): 0.019, and 0.046 without it. **A person
  still reads `wall_behind_m` off the film**, from a shadow on the wall: no module does.
- **Whether the stick has a point, the recipe says** (`square_end` of `register.solve`). To let the better fit decide hung on rounding: one computer solved a clip that
  another refused.
- `register.solve` puts each block within 0.7 to 1.3 mm of its place on synthetic clips; 0.5 mm was asked for.
- A first camera from one picture, focal length off by (rms) on six real pictures whose cameras are known: Memor 3.9 %, pi4 8.2 %. Both take a lens for wider
  than it is where the picture says little (18 and 14 % on the pillow). `geometry.refine` brings it to 1 or 2 % where lines tell enough, and refuses otherwise, the
  first domino clip among them. A lens that is known is worth more than either model (`focal_px`).
- Masks: on two synthetic dominos SAM 2.1 and SAM 3.1 are equal at rest (IoU 0.985); in motion SAM 2.1 is better (0.835 against 0.775 at worst). At the edge of a white
  pillow before a grey wall SAM 3.1 is (0.46 against 0.77 px). `segment.track` stays the default.
- `strong.sam31.track` and `strong.sam3d.whole` have not run on a GPU as modules: their networks have, and the modules worked on the stored answers.
- SAM 3D Objects imagines the back of a kettlebell well and makes a pillow 12 cm too short; where somebody measures, a shape made by hand is closer.
- The three trackers of `points`, on two synthetic films with a bending sheet and a turning ball, error in px, median and 95 %: CoWTracker2 0.08 to 0.09 and
  0.27 to 0.34, RoboTracker 0.07 to 0.14 and 0.45 to 0.68, Lucas-Kanade 0.08 to 0.15 and 0.61 to 2.33. None of them can hold the plain top of a white
  pillow around a contact, and all take reflections on black iron for texture without noticing: leave glossy things out (`things`).
- `track.place` has found a hanging weight in one real take and two drawn ones, never in a second real take.
- `track.poses` follows all six blocks of the first real clip, yellow until it has left the picture in frame 110. The only judge of that is an eye on the pictures:
  the clip has no truth. On the drawn domino, 384 pixels wide, the same source gives other results on other computers: 1.27° off in the median while the blocks move in one
  run, 1.69° in another, 1.5° allowed (`test_every_block_is_found_in_every_frame`, marked as a failure that may come). It misreads the resting place of a block that the edge of the picture cuts when `register` says nothing about it. And a recipe has to say when everything rests: a clip
  with fewer than ten quiet frames at its end is else followed forwards only. Measuring exposure and readout ran to a bound on it, so both are params.
- `plate.build` has 95 % of the plate within 3.2 levels of the synthetic truth; the bar is 3. Where a thing never leaves its place, a patch at its foot
  stays wrong: in the synthetic clip of a pushed bracket 1.2 % of the table, by 5 to more than 18 levels.
- `r2s new` (`intake`): its finder is not robust yet. On slightly changed synthetic films it fails 15 of 52 runs, and in two of them it lists a piece of shade as
  a thing without a warning. Compare `sheet.jpg` with the list before you go on.
- `light.fit` with two still windows, the domino's way, keeps its limits on a drawn clip whose lamps are known (`tests/light`, 35 minutes on a free runner), three of them
  barely, so the next run may show one of them red: a lamp 9.9 % too weak and a table that mirrors up to 9.5 % too much (10 % allowed), and a plate 5.3 levels off at 95 %
  (6 allowed). The lamps stand 1.2 and 0.2° from where they were. All of this after one factor, 0.82, is taken off lamps, paint and photograph alike: a picture does not
  tell bright light on pale paint from dim light on strong paint, so the factor is read off the table.
  The light in the photograph of black tape comes out at 0.79, 0.74 and 0.68 where 0.80, 0.72 and 0.65 are true; it had seemed to be 0.46, because the photograph of
  the test lacked the shine of the varnish, which on black is as bright as the paint. The way with one window, the pillow's, has run on the real clip, and only its
  shadows are tested against a known truth.
- **The drawn pillow is an oval cushion, and `softshape.build` sews rectangles.** Its corners stand out by 40 and 85 px of 1280, with the right size of the panels. What
  `synthetic-soft.toml` and `mock-pillow.toml` say about its outline and its look carries that.

- **`pillow.toml` has not run from end to end.** Most of its modules have run on the real clip one by one. These have not: `strong.sam31.track` as a module,
  `sysid.soft` with the engine itself (it runs on the drawn pillow, `tests/engines_superdex/test_superdex_fit.py`), and the steps of `pillow-score.toml` that ask SuperDex
  again, in its container. A whole run takes by estimate 6 to 9 minutes of 16 cores for the fit, by the speed of a free runner, 10 minutes of one core for the
  engine, 10 of a graphics card for the folds and 4 of five for the pictures; the scores take more than an hour.
- `engines.zozo.folds` has not run on a graphics card as a step; its kernels for one are compiled in its image. Without one it has pressed a drawn pillow as large and as
  fine as the film's from end to end, 24,701 nodes of cloth and 29,055 of filling, 109 mm deep, in one start. It cuts the bodies of the last film as the scripts before it
  did, and makes that film's cloth out of the solver's stored answer to 0.3 mm.
- `fall.predict` made the sealed runs below with an earlier adapter of SuperDex. With the one that is here it has run on a small drawn pillow only: with even steps its loop
  gives the adapter's own run back, to 0.01 mm (`tests/engines_superdex/test_superdex_fall.py`).
- `plate.build`, `light.fit`, `render.skin` and `render.frames` ran one after the other on the pillow, with nothing set by hand in between. Beside pictures that were
  made with scripts from the same run they are 1.0 level apart in the median at frame 88 and 1.7 at frame 200 (95 %: 7.0 and 11.3). The clip itself is 13 to 14
  levels away from both at the end.

## Facts about the clip, all measured

- Input: `data/clips/physiq-block-domino`, centre view, take 1 (file 0035). Held out: take 2 (0233), centre view. Side views
  (0034, 0036 and 0232, 0234) are only for checking 3-D positions, never an input. The right camera moved 2.9 px between the
  takes and the left clock slipped by one frame: solve pose and clock per side view and take, compare only standing and resting
  blocks.
- What may be read from take 2: frames 0–80 (place and yaw of each block, angle and speed of the stick, three colour gains
  from the empty table). Never sizes, friction, light, materials, focal length, or a frame from 86 on. One exception: `judge` shows take 2 from
  frame 92 on in its pairs of two real videos. Judges look at it, no parameter comes from it.
- 240 frames, 30 per second, 3840 × 2160; working grid 1280 × 720. The centre camera did not move
  between the takes (< 0.1 px).
- Exposure 12–16 ms, rolling shutter about 30 ms from first to last row, no visible lens distortion (a straight line bows
  0.7 px over 1,218 px of a 1080p frame). Focal length about 1635 px (1593–1669) at 1280 × 720, distance about 46 cm, tilt 24.5°.
- Six blocks in a row, from left to right as they fall: purple, blue, green, pink, red, yellow. All 15 × 25 × 75 mm within 4 %.
  A standing block covers about 60 × 270 px. Spacing 15–23 mm; it differs by up to 1.7 mm between takes.
- The stick turns at a constant 23.1°/s (take 1) and 23.5°/s (take 2), also while it pushes; it slopes by 4.6°.
  It stands at the same angle at frame 88 in both takes.
  **Driver rule:** its motion is two numbers per take, angle and speed, fitted on frames 4–80 only and carried on from there. A
  measured series through the contact would smuggle the real event into the simulation.
- Blocks start to tip in frames 88.3, 92.6, 96.9, 99.9, 101.4, 103.0 (take 1) and 87.8, 91.9, 95.4, 98.1, 99.9, 101.2
  (take 2), same order as the list. All movement lies in frames 86–128 (take 1) and 86–122 (take 2).
- After the fall the stack slides apart on its feet; purple drops flat on the table at frame 121 (take 1) and 113 (take 2).
  This second phase is the hard one: unfitted friction gives the right order and onsets within 2 frames and a final stack that is
  about 120 px (at 640 px width) away.
- Take 1 against take 2, tracks at 640 px width, frames 86–124: median 4.4 px, 95 % 32.9 px. This is the bar for physics.
- Sizes from 0.7 to 1.5 times the true ones pass the image test once friction is refitted: gravity does not give the scale here.
- The picture: 62 % untouched background, up to 26 % background whose light the blocks change by more than 5 %, 11–12 % blocks,
  stick and tape. The table mirrors: up to +58 % red below the pink block; a neutral reflection of about 0.037 (linear).
- The file is 6 Mbit/s H.264: 96–99 % of still pixels are bit-identical from frame to frame.
- Cycles: 64 samples and denoising are enough, 2.6 to 4.3 s per frame at 1280 × 720 on a T4, about 0.0012 USD per frame.
- In our own test (20 boxes, 2 ms step, one core, our settings; the script is not in this repository) MuJoCo 4.2.0 ran 60–90 times faster than real
  time and Bullet 4 1.2–1.4 times faster than that. With MuJoCo's pyramidal friction cone sliding depends on the direction, so our adapter uses the
  elliptic one. Bullet 4 takes friction, mass and restitution only through its body records.
- MuJoCo's own solver lifts everything that slides, by friction times slip. Our adapter solves each step until that lift is gone
  (`engines/mujoco/contact.py`) and is then twice as slow: about 12 times faster than real time for the domino.
- **Soft things in MuJoCo 4.2.0: let the surface triangles touch, not the tetrahedra.** Between the tetrahedra of a flex and any other shape (box,
  convex mesh; collision flags change nothing) MuJoCo loses contacts, each for a single step: with a cube of foam under a plate in 13 of 235 steps, 1 to
  4 of the 25 contacts. A pressed node that has lost its contact is millimetres deep one step later: 7.3 mm there, where the triangles lost none and
  stayed within 0.5 to 1.2 mm. `engines/mujoco/soft.py` puts a second flex of triangles on the same nodes, which is also the cover.
- **What a picture does not show of a pillow is a guess with a known error.** On drawn pillows, seen from the front only, `softshape.build` is 2 mm off in the
  hidden part in the median and 17 mm at 95 % when it is told the right size of the panels, 10 and 58 mm when that is 2 to 4 cm too short. One picture does not
  tell the size, so the recipe assumes a common one, 0.508 × 0.66 m. Against the clip's two side views, which no step reads, the outlines are 3 to 4 px off in the
  median, and the top before the weight lies up to 8 mm too high.
- **Thin sheets in MuJoCo 4.2.0**, four traps. A body made with `explicitinertial` needs `ipos = [0, 0, 0]`: left out, the centre of mass lies as far from the body as the body from the origin. A body whose place is set in every step needs
  `gravcomp = 1`: else it falls a little within the step, and a clamp made of such bodies bends like a hinge (sag 17 % too large). The convex pieces of a pillow meet in steps of up to 1 mm, and the edge of a sheet catches on them; a height
  field does not have them. The rows of a height field in XML start with the highest y.
- **A soft scene misses the limit for speed today** (gate 7, real time): with the step as it ships 24.9 s for 6.5 s of a weight on a pillow with 895 nodes, a
  quarter of it; with a step four times as long 0.37 of it, and the force is then 0.6 N off. The law, the cells, the contacts and the rope are tested against
  formulas (`tests/engines/test_filling.py`, `test_pillows.py`). The numbers of the real pillow are first guesses, fitted to nothing yet.
- **With the true numbers the engine gives the drawn pillow back**: the weight touches at 1.079 s instead of 1.075, and has sunk 143.5 mm instead of 144.6 after
  2.5 s. The same law on a mesh with four times as many nodes made that truth, so this shows what mesh and step cost, about one percent of the depth, and
  not that a real pillow follows the law.
- A pillow has a cover that only touches its filling. This adapter ties covers to the filling and refuses a loose one: in a probe MuJoCo's flex let its
  nodes through.

## The engine beside measured motion

GAUGE recorded 27 events by motion capture, about 20 times each: cubes, wedges and a ball that slide, tip and fall. `python -m real2sim.bench` repeats
them with the measured mass, friction and restitution, nothing fitted. The number is the error over the spread of the recordings, as a geometric
mean; the other three columns are the ones printed in the paper (arXiv 2608.05948).

| | our MuJoCo adapter | Isaac Sim | Genesis | Newton |
|---|---|---|---|---|
| all 27 events | 0.84 | 1.06 | 1.27 | 4.47 |
| without the three in which a cube only has to stay where it is | 1.36 | 1.68 | 1.95 | 3.90 |

- The second line is the one that speaks of motion: in the three events it leaves out, hundredths of a millimetre decide. It is above 1, so nothing here
  is closer to the recordings than they are to each other.
- The table says who is close, not who is right. The paper does not name the friction rule or the motor's motion that its simulators were given, so
  they may have had another start than ours.
- The contact rule of our adapter changed after the first scoring, which gave 0.82 and 1.33. Its author had seen this column at five time steps before
  it was known to be an exam. No parameter was chosen by it: the step is 1/960 s as before. The rule was repaired once more after that, because a
  test with a known answer found every rebound 2 % too weak; the two means stayed what they are here.

## Engines for soft things beside known answers

Four scenes whose answer comes from outside the engines. All solids have the same law, ours. "Cost" is seconds of computing per simulated second on one core of a
rented computer, without loading.

| | MuJoCo 4.2.0 flex | SuperDex 1.2.0 | Newton 1.9.0 VBD, on the CPU |
|---|---|---|---|
| cube pressed by 60 %, 116.6 N | −0.7 % (step 1 ms); cost 0.87 at 2 ms | +0.3 %; 0.16 | 0.0 %; 2.1 |
| foam beam, sags by 3.446 mm, 525 nodes | −15.8 %, with quadratic cells −0.2 % | −15.9 %, has no others | 235 mm |
| four pillows under a plate (US patent 7,682,693), one stiffness each, rms | 5.0, 6.1, 16.5, 8.7 mm; 14 | 2.4, 3.1, 15.9, 4.7 mm; 2.9 | not run |
| 13.6 kg on a drawn pillow, 910 and 3,520 nodes; the depth goes to 140 mm | 127.0 and 134.6 mm; 3 and 13 | 126.7 and 133.6 mm; 2.1 and 9.6 | 124.6 mm; 19 |

- SuperDex is the pick for a pillow, MuJoCo for a single sheet or a rope, because only it was measured there. A stiffness belongs to the mesh it was fitted on.
- **`engines/superdex` moves the pillow of `pillow.toml`.** The laws of filling and cover are compiled into the engine's library when the image is built, and checked
  against their formulas there: 8e-6 and 2e-5 off. With a cover of 13 mm edges 6.5 s of the clip take 565 s of one core; a bare filling is about real time.
- **Pressed yarns decide how high the seam rises.** The weight led along the film's way, frame 129, six places on the seam from left to right in px of 1280, and the
  force at a depth of 104 mm:

  | Cover | Seam | Force, N |
  |---|---|---|
  | the film | 18 17 14 10 8 6 | 25.8 |
  | yarns that only pull, edges of 13 mm | 50 39 28 22 29 37 | 21.8 |
  | yarns that push as well, 13 mm | 33 29 24 21 19 16 | 24.0 |
  | the same, 25 mm | 26 24 20 21 18 19 | 25.2 |

- **What is not right yet.** In the free run the weight arrives as in the film (frame 88.5, 94 mm/s down). Then it lies 18 mm too high at frame 129 and ends 15 mm
  too deep, and the seam's left end rises to 31 px, not 18. Why it rises that far is not explained.
  Depth and front are two faults. With 0.734 of the weight in the hand instead of 0.64 the kettlebell ends as deep as the film's to 0.1 %, and the front stays
  as wrong as it was: its movement off by 0.98 of itself, the seam 6.3 px of 640 too far in the median. What the film's band allows for that share, 0.47 to 0.75,
  covers the first fault and not the second.
- **What to know before trusting a number of it.** With this cover the solver does not come down to its own tolerance in any step. Beside a run with 40 iterations the
  force is 0.7 % off at most, the rim 1.1 px and the seam 0.4 px of 1280. Before a film the engine looks for the shape at rest: on a pillow as large as the clip's that
  takes some 340 steps, 3 minutes on one core. The engine's own rest lies beside the seen shape, by up to 13 mm at one node
  of the filling and 38 mm at an empty corner of the cloth. That much is taken off what is written down, and given back around the weight within 0.4 s of the
  touch (`start_beside_mm` in the settings of the rollout). `softshape.build` lets crushed corners of a
  cover out again (`softshape/ears.py`): on the body of the clip the smallest share that a triangle has of its cut goes from 1 % to 59 %, and 109 more pixels of the wall
  behind the gap are covered. With the numbers of the last fit the crushed cover creeps by up to 1.9 mm in 0.3 s before anything touches it, the other one by 0.5; that
  one also ran through all 6.5 s and is touched in frame 89.0, the film in 88.5.
- **Whether this pillow starts at all hangs on its numbers and not on that corner.** Of eight random sets from the first guess six start with either body. The same two fail
  with both, those with the loosest top: it has 3 % of the stiffness below it. The two pillows of `pillow-drop.toml` found no start until their corners were let out.
- **`sysid.soft` fits a pillow to one weight that sinks into it**, frames up to 130 only: a few hundred runs with the weight led along its measured way, a fast stand-in
  learnt from them, and draws that keep the doubt. What it says holds for one engine, one library and one mesh. `young` is known to about 25 % inside of
  the law; another law moves it by a third. The film prefers a pillow whose top is still loose, by 10 to 20 to 1, and that hangs on the law of the cover. **How high the seam rises is not explained**: the
  size of the cloth's movement is a free factor in the fit and comes out at 0.45. As a step the module has run with the engine itself on a drawn pillow only: 18 runs
  brought a stiffness that was guessed at 3,900 Pa to 2,626, and 2,600 is true.
- **`exponent` of a fibre filling is 3** (van Wyk). Four real pillows pressed by a plate up to 100 N lean to it and never against it, without the film. Logarithm of the
  evidence against exponent 3, all four together, range of three seeds:

  | How far the small model is trusted | exponent 0 | 1 | 3 |
  |---|---|---|---|
  | 5 % of the force | −4.0 to −4.7 | −1.8 to −2.7 | 0 |
  | 10 % | −0.5 | −0.2 | 0 |

  The strength hangs on the round model of the pillow with which the curves were read. A prediction therefore carries 0, 1 and 3 with the weights 0.1, 0.25 and
  0.65.
- **Whoever builds the library gets the same machine code.** Sources, compiler and packages are fixed by commit, version and date. Three builds on different computers of
  GitHub had the same code, byte for byte (`.github/workflows/engine.yml`, 11 to 16 minutes); the files differ in one text with date and kernel of the building
  computer. The runs above were made with a library from the same sources and another compiler, whose code differs.
- On GAUGE's six recordings of foam blocks both are 0.2 to 5.5 spreads of a repetition off, the three simulators in the paper 1.7 to 58.4. The blocks are led by
  their ends, so this tests the shape and hardly the stiffness.
- `engines/newton` solves a filling, its loose woven cover and the weight in one step, with our laws in the place of Newton's. It has run as an adapter only on a CPU with a
  tiny pillow. It refuses a `tension` other than 1. Its cloth only pulls where its edges are longer than 13.5 mm, the bound of the contract; every run so far had
  that bound at 6.2 mm, so 13.5 has not been tried. Where the contact is stiffer than about ten times a cell of the filling, things jump apart and nothing warns: look at
  `squeeze` and the force.
- Folds come from ZOZO's solver: `engines.zozo.folds` presses a woven cover of 3 mm edges around a loose filling, along the way that the weight took in a finished
  run. **The cover does not act back on the weight.** And the weight drags the cloth: in frame 104 the left end of the seam differs by 17 px of 1280 for the same
  pillow, depending on whether the weight slides 14 mm towards the camera or 7 mm away. So the seam tells as much about that way as about the pillow.
- **What that cloth taught.** Start it from the lengths of the seen cloth and not from the flat cut: the flat cut is 3 to 4 % longer, this solver's
  cloth pushes its rim outwards with the surplus, and the seam sank by 15 to 35 px before the touch instead of 4 to 8. The second pillow has to be there as an
  obstacle: the cloth leans on it. Numbers do not travel between engines: those that were fitted with SuperDex lift the left end of the seam to 28 px here in
  frame 129, unfitted ones to 20, the film shows 18. In the best run so far six places on the seam are 2.8 px rms off from frame 96 on, and its right end
  still rises too far, 13 px against 6.

## What the benchmark of our clips says

The domino and the pillow are scenes of Physics-IQ. `python -m real2sim.iq` scores a film with the code of Physics-IQ Verified, unchanged, in a
container. On `weight-on-pillow` the published scores come out: within 0.0004 in every view for the two films that know nothing (a picture held still,
the input in a loop), within 0.008 for the four films of Laplace, an agent that rebuilds each clip.

Our film of the domino gets 0.980 on the centre view of the first release, the films of Laplace 0.594 on the same files. **Ours is no fair entry**: an entry may
use only the first 3 seconds of a clip, and friction, look and places of ours come from the whole take. No entry of ours exists yet.

## Public functions between areas

| Function | Owner | Users |
|---|---|---|
| `render.layers(assets, camera, look, motion, t, *, samples, hide, per_light, paint)` | render | light, evaluate |
| `render.crash_layers(worn, impact, camera, look, t, *, samples, quick, size, per_light, things_only, paint, riders)` | render | car.look, crash.hall |
| `car.look.Worn(skin, course, loose)`: `surface(t)`, `normals(places)`, `pose(name, t)`, `wear(t)`, `there(t)`: a skin on its way through a course | car.look | render, evaluate, debris |
| `contract.look.finish(layers, look, seed)` | contract | render, light |
| `contract.load_engine(name, scene, params).run(candidates)` | engines | sysid, evaluate |
| `contract.mesh`: rounded box, OBJ, mass properties | contract | register, shapes, scene, render |
| `register.fit`: residuals and solver for a known body in a picture | register | track |
| `track.rim`: `form_of(mesh)`, `rim(form, camera, pos, quat)`: the visible outline of any closed mesh and the pixels it covers; `through(form, camera, pos, quat, pixel)`: the place of its surface that a pixel shows | track | whoever measures an outline |
| `track.outline`: `Film`, `fit`, `halfway`; `track.tie`: `tie`, `wanders` | track | — |
| `scene.hang`: `body`: which rope holds which thing; `held`: the bar it lies around | scene | track |
| `shapes.patch`: sheets, their charts, an OBJ file with several materials; `shapes.bake.bake`: a texture from the frames that see it | shapes | whoever draws a sheet |
| `core.stage.publish / latest` | core | everybody |
| `dashboard.libraries`: what others wrote for a page, fetched once and checked | dashboard | `crash.lab` |

## Gates (fixed before the first full run, in `src/real2sim/evaluate/gates.toml`; the recipe names its sha256)

The `source` lines of `gates.toml` name working papers that are not published. The file stays as it was written, because its sha256 shows that no
limit moved: `sha256sum src/real2sim/evaluate/gates.toml` and the number in `recipes/domino-score.toml` are the same.

Take 1 is reported as fitted. **The test is take 2**, predicted with the numbers fitted on take 1. Timing alone proves
nothing (15–35 % of random physics passes it), so the resting picture counts too.

| # | What, for take 2 | Limit | The two real takes |
|---|---|---|---|
| 1 | until the stick touches purple (frames 0–86) no block moves | ≤ 1 px at 640 px width and ≤ 0.5° | — |
| 2 | purple passes 3° of lean | within 2 frames | 0.5 |
| 3 | same order; the other five counted from purple | rms ≤ 1.6 frames, none above 2.0 | 1.09 and 1.39 |
| 4 | the same final arrangement: purple flat on the table and off blue, blue on green on pink on red, yellow gone | yes | yes |
| 5 | resting places along the row, five blocks | rms ≤ 4 % of the block height (3 mm) | 2.9 % |
| 6 | deepest overlap of two bodies | never above 1 mm for more than 10 ms | — |
| 7 | physics speed for one scene, with loading, at the shipped settings | real-time factor ≥ 1 | MuJoCo beside it |
| 8 | look check list | the `look` lines of `gates.toml` | the real clip |

Reported beside them: when purple drops flat (the takes differ by 7.5 frames), when everything rests, the track error at 640 px width
over the moving frames next to real against real (about 11–13 px rms) and to a scene that does not move (59 px), the score of
the unfitted first guess and of the fit with both frictions × 1.5, render time per frame, the whole time from video to result, how many
numbers were fitted. Every score on take 2 is counted; at most three.

`evaluate.audit` checks for short cuts, in `domino-score.toml` and `pillow-score.toml`. It runs the engine again and compares every sample; it tracks the rendered frames and
compares them with the rollout; it renders with all things hidden and finds no block; it refits the driver on frames 4–80; it
sends real frames through the same picture path and gets them back unchanged.

**Two of its checks were changed on 28 December 2026, after they had refused the first run of the domino that came to its end.** No limit moved.

- *Things*, drawn as they are simulated. Before: the drawn stick may nowhere be shorter than the simulated one by more than 2 % of its length, nor deeper
  than that inside the first block it touches. It refused 15.3 mm at the stick's inner end. That end lies under the tape on the turntable, `register` cannot see
  where it ends and assumes a length, `shapes.dress` ends it below the tape, and nothing ever touches it. Now: a driver is compared where it touches, with
  every body that it touches, at their first touch, and the drawn one may be neither inside of it nor away from it by more than 2 % of that body's length. In
  that run it is 0.02 mm from purple. What falls is compared all over, as before.
- *Driver*, one constant motion. Before: the refit on frames 4–80 weighed each pose by what its one picture tells of all six numbers, which knows yaw and pitch of a
  thin stick only together, and lay 9.4 and 9.8° off in two runs. Now it is a line through the poses, each as well known as its picture tells the turn about the
  driver's own fixed axis: the same runs lie 0.18 and 0.12° off, 0.5 allowed. When three sigmas of the refit are more than the limit, the check is left out and the
  report says why. So it is on the drawn domino, whose stick arrives after nine frames: they tell the motion to 2° at the end of the clip.

### For a weight on a pillow

A pillow has no resting place to compare. `evaluate.bends` compares what the film shows of it, when both have sunk equally deep: the dark cord along its
front seam, its outline, followed places on the cloth, and the pillow's force, which the width of the rubber strap tells. Equally deep, because
the hand decides when.

- `gates-weight-on-pillow.toml` was frozen on 28 December 2026 before any simulation had been compared with the clip. It lets the hand carry at most 0.3 of
  the weight in its extra runs; the film's hand carries about 0.68, which was measured afterwards.
- `gates-weight-on-pillow-2.toml` differs in the lines on the hand and adds the force. It was written after one simulation had been scored with the first,
  and its head says which numbers its authors had seen. **Both stay in force**: every result shows both columns, and whoever says "inside the limits"
  says of which one.
- `frozen.toml` holds the sha256 of what may not change any more. `gates.read` refuses a file in which a frozen line was touched.
- Every line has a control: a mistake that breaks it, tried on a drawn pillow or on the film itself.
- `evaluate.cloth` reads the 15 lines on the look: light and folds of the front, the back that comes into view beside the weight, the weight's parts, and
  shadows. One of them asks too much: in `look/strap_off_share` the film itself breaks the limit when its strap hangs half a pixel aside. It stays as frozen;
  `strap_off_between` beside it does not have that fault. No film that somebody called good has tried these limits.
- A weight on a rope swings before it touches anything. The audit lets the engine run with the hand held still and asks whether the weight swings and turns
  as a pendulum does that no engine computed.
- For every broken line the report says whether the frames a fit may see (up to 130) show it already. Only those may lead to a change.

**What the runs kept**, on take 1, the recording whose frames up to 130 the numbers were fitted to. Take 2 is untouched. Kept / broken / not measured, when the engine
is asked again for a run of equal depth:

| Free run in SuperDex | First version, of 26 | Second, of 30 | Front of the pillow, error over movement |
|---|---|---|---|
| even filling, a cover alike in all directions | 11 / 13 / 2 | 14 / 14 / 2 | 0.95 |
| loose top of the filling, top before the weight 1 cm lower | 12 / 14 / 0 | 17 / 13 / 0 | 0.57 |
| **the same body in a woven cover, on a band that resists turning, numbers from the last fit: the film on the front page** | 11 / 14 / 1 | 15 / 15 / 0 | 0.98 |

- So the last run is not the best by this count. It arrives as the filmed weight does, in the right frame, with the right speeds, and turns as it does; the run
  before kept two more lines. The front of its pillow moves no better than one that does not move at all.
- With the fine cloth that was pressed along it afterwards, which is what the film shows, the front is 0.54 off, read in the drawn run itself and not at equal depth.
- Of the 15 lines on the look that film keeps 5, and the line on speed is broken: 565 s of one core for 6.5 s, where the limit is real time.
- The audit keeps 10 checks of that run, breaks one and leaves 7 out. The broken one: with the hand held still the pillow moves by itself, by 1.8 px of 640, at a
  fold in the corner that the camera does not see. No place that it sees moves by more than 0.11 px.

### A sealed prediction: a ball and a block on the same two pillows

The numbers of the pillow were fitted to one slow press. Another clip of the benchmark, `ball-and-block-fall`, lets a tennis ball and a block fall on the same two
pillows. Its frames up to 90, in which both are let go, told where things are. Then 40 runs, with numbers drawn from what the fit had left open, were written into one
file (36 came to an end), and its sha256 was noted before anybody looked at a later frame:
`87b3b76e22989d04670d3eb23e65cd6992f14bcf55511f876af973f22db22ae5`.
[The file](https://github.com/younghwan91/real2sim/releases/download/data/ball-and-block-prediction-1.json) is unchanged, and free for noncommercial use.

**It was half right.** Of 16 numbers read off the film 6 lie in the middle 68 % of the runs and 8 in the middle 95 %. A prediction that knows its own doubt would have
had 11 and 15.

| Take 1, first and only score | Film | Predicted, median |
|---|---|---|
| lowest place of the ball, row of the picture | 523 | 519 |
| lowest place of the block | 458.6 | 458.7 |
| where the block comes to rest, px | 971, 446 | 986, 448 |
| how high the ball bounces from its lowest place | 2.5 cm | 13 cm |
| how long after its touch the ball lies still | 0.2 s | 1.2 s |

- **Right: how deep both sink, and where the block comes to rest.** The stiffness from a slow press holds for a blow that is many times as fast.
- **Wrong: what comes after.** The real pillow gives back about 9 % of the blow, ours 48 %. Our `loss` comes from slow presses of a filling that had been pressed
  before, and the engine takes the same share every time. This film cannot tell what is missing: that a faster press loses more, or that the first press does.
- The rest of this take has been seen now and cannot be a test again. Take 2 has not been opened.

`recipes/pillow-drop.toml` makes such a file, and `recipes/pillow-drop-score.toml` holds the sealed one against the film and fetches both. What was known, what was assumed and what might go wrong stood in it before the score.

## When a pick has lost

Written down before the measurements. The pick is replaced by its fallback, and the numbers are reported.

| Function | The pick is replaced when |
|---|---|
| camera | on the synthetic clip, known corners miss by more than 1 px or the focal length by more than 1 % |
| masks, pose | IoU below 0.95 at rest or two objects swapped; pose worse than 2 mm / 1.5°, or worse than the fallback on the same clip |
| shape, robot placement | box size off by more than 1 %; for generated meshes and robots, outline error in pixels larger than the fallback's |
| first physics values | friction no better than the table, or its error range misses the measured value |
| fitting | at equal rollouts the agent does not beat the fixed order by more than the spread over seeds |
| engine | it does not build; or it misses a test that MuJoCo passes by more than 0.5 mm of resting height, 3 % of sliding distance or 10 % of rebound; or it is more than 20 % slower for one scene and slower for many; or a change of a parameter costs more than the rollout; or, fitted, its error on take 2 is above 1.1 times MuJoCo's |

A row for the look, our render against a plain paste of the real things on the plate, was struck out before anything was measured: no step makes such
frames. The look stands or falls with gate 8 and with the judges.

That this works better than the projects it builds on may be said only when both hold: predicting take 2, tipping times **and** resting places are
closer than those of a domino that an agent builds with RoboSimStudio; and the same judges spot the simulation less often in our pairs than in the
two pairs on Narcissus's project page. The second comparison is weak evidence, because scenes, cameras and compression differ. If one fails, we say so.

## Review focus

What the modules' own tests are most likely to miss, and who pins it:

1. The fit hides an upstream error (camera, size, spacing) in friction. `sysid` compares the time before the first contact and
   refuses to fit when it is already off.
2. Two takes look alike because something leaked from take 2. The runner checks ancestry; `evaluate` prints the first state it used.
3. Bent and smeared blocks are fitted as if the picture were sharp and taken at one instant. `track` tests against synthetic frames
   with 15 ms exposure and 30 ms readout.
4. The look is right at rest and wrong in motion. `evaluate.look` runs on frames 98–108 too.
5. A clip that is not the domino: other frame rate, portrait, moving camera, object leaving the picture. Every module refuses
   with a code or copes; two other clips try it.

## After the domino: what other clips need

`near` is the clip `physiq-dominos-with-space`: seven other dominoes. `far` is `physiq-ball-train`: three tennis balls, no driver.

One change of the contract, then one task per area. Nothing here changes a result of the domino: a field that is missing means what holds today.

| Ability | Change of the contract | Who | Shown by |
|---|---|---|---|
| Balls, cylinders, boxes of several sizes | none; `symmetry` = `sphere` or `cylinder` means: turns nobody can see get zero `info` | register (outline of a sphere, one size per object), track (`form_of`), evaluate (no lean for them) | far, all three balls |
| What `size_m` means | "Objects": outer extents along the object's own axes, as a ruler gives them: box 3 numbers, cylinder diameter and length, sphere diameter | contract, intake, register | far: 0.067 could be read as radius |
| The table ends | `Assets.support`: (N, 2) m, outline of the table top seen from above; None = endless | register (finds the edges), scene (a slab instead of the plane), render (`_ground` takes no light outside it), evaluate (`gone` = left the table or the picture) | far: orange falls off at frame 118 |
| Rolling slows down | `PARAMETERS`: `/pairs/<a>__<b>:rolling`, "m; lever arm of the rolling resistance"; missing = 0 | scene and bullet4 (`condim = 6`), sysid (a prior, then fitted) | far: brown and grey stand still 2.2 s after the hit |
| Hollow things | object key `wall_m`; `Asset.inertia` of the shell, `volume` stays the outer one, density = mass / outer volume | contract (`mesh.solid` less the inner solid), register, sysid (density of balls) | far: a tennis ball is a shell; solid 2/5 m r², thin shell 2/3 |
| Things that come in later | `Scene.enters`: `{id: s}`, state0 holds at that time; before it the body takes no part and is not drawn | scene (first 0.2 s in which it is seen), engines (parked until then), render, evaluate (`starts` from there) | far: grey comes out of a pipe at 2.6 s |
| Things in front | none: a `background` mesh in front already hides what is behind it; somebody has to make it | register or shapes | far: the pipe the ball comes out of |

Order: sizes and shapes first (without them far stops at `register`), then the table's edge and late entry (far has no motion without them), then rolling, then hollow.

`things.*` does sizes and shapes, rolling and hollow things, and finds where the table ends; nothing falls over that end yet. Things that come in late or lie in front are still to be built.

Another clip names a gate file of its own, written before anything of it was simulated. The one for `physiq-dominos-with-space` is
`src/real2sim/evaluate/gates-dominos-with-space.toml`, sha256 `cd202c33ba2a7bf933b0c473f0ef4b298996c7f1258f9d65ebe6e1c6ee9ebd0d`. Its limits are those of 28 December 2026,
01:03 (`eb770f6a80e7e4c760e6d573e3ab22c7345d3db8c872397e193faaa14c97fa52`); only the words of its comments were changed since.
