<div align="center">

# real2sim

**One video in, a simulation out that looks filmed by the same camera and moves by its own physics.**

You give it a short clip of things that fall, slide, hit each other or sink into something soft. It measures the scene, computes the motion with a
physics engine and draws the result as if your camera had filmed it.

[![CI](https://github.com/younghwan91/real2sim/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/younghwan91/real2sim/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[How it is built](docs/build.md) · [File formats](docs/contract.md) · [Developer tools](docs/dev.md) · [What is new](CHANGELOG.md)

</div>

<p align="center">
  <img alt="A stick on a turntable tips the first of six painted blocks and the row falls: the real video and the simulation side by side, then slower, then both in one picture with a line between them" src="docs/media/domino.gif" width="960">
</p>

<p align="center"><sub>The real video beside the simulation: first in real time, then slower, then in one picture with a travelling line, the recording on its left and the simulation on
its right. Recording: scene <code>block-domino</code> (take 1, centre view) of the <a href="https://github.com/google-deepmind/physics-IQ-benchmark">Physics-IQ benchmark</a> by S. Motamed, L. Culp, K. Swersky,
P. Jaini and R. Geirhos, © 2024 DeepMind Technologies Limited, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>; changed: shortened, slowed down in
parts, scaled down, labelled, converted to GIF. In the simulation the empty table and wall are taken from the same recording; blocks, stick, shadows, mirror images and every motion of the blocks are computed.</sub></p>

> [!NOTE]
> Early days. You cannot run your own clip yet. Two clips have been taken from video to film, some of their steps still by hand, and you can
> still tell which side is the simulation. The goal is that you cannot.

## Quick start

```bash
git clone https://github.com/younghwan91/real2sim && cd real2sim
uv sync --all-extras
uv run r2s run offline
```

This tests the physics part only. The recipe draws a small film of falling blocks, so every true value is known. It hands the true camera, sizes,
start positions and friction to the simulation; none of them is measured from the film. The engine computes the fall, and the fall of a second
take of which it gets only the first 0.3 seconds. Both are scored against the truth.

The last line is the path of the film, `show.mp4`: the input and the simulation side by side, then slowly, then in one picture. Both are drawn by the same
simple renderer; the one for real clips needs a container on Modal. Beside it lie `report.json` (first take), `report2.json` (second take) and
`compare.mp4`, the plain pair. `uv run r2s show offline-<time>` prints what every step did.

The run takes about 20 seconds on a desktop processor and needs no account and no graphics card. You need Linux with EGL (`libegl1` on Debian and
Ubuntu), [uv](https://docs.astral.sh/uv/) and ffmpeg. macOS and Windows do not work yet.

A real clip is one command too: `uv run r2s run domino` and `uv run r2s run pillow` fetch the video, take it through every step on [Modal](https://modal.com) and end with
the path of the film. Neither has gone through in one piece yet, see [What you should know](#what-you-should-know).

## In the browser

```bash
uv run r2s dashboard
```

This prints an address and opens it: a page on this computer, in English or Korean. Whoever has no scene yet finds the drawn one being made. In the page you lay the simulation over
the video, take a block out of the row and let it go, vary one number and see which value comes nearest to the video, and begin with a video of your own. That
takes rows of equal boxes so far that a turning stick tips over, and it has not been proven on a stranger's video. What costs money starts only after its price and a second press.

<p align="center">
  <img alt="Four views of the page: the first page, with the place for a new video, what works today and the scenes; a video and its simulation with a line between them that can be dragged; the same scene live, with its things to take and move; the grip of the blocks varied through a range, and the value that comes nearest to the video" src="docs/media/dashboard.jpg" width="960">
</p>

<p align="center"><sub>Recording in the pictures: scene <code>block-domino</code> of the same benchmark, © 2024 DeepMind Technologies Limited, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>;
changed: shortened, scaled down. In Move and beside the video in Try out, table and wall are the recording's, the things are computed and drawn.</sub></p>

## How it works

```
video ─► masks ─► camera, sizes, first poses ─► scene ─► physics engine ─► drawn frames ─► side by side + report
           └────► empty scene, light, materials ────────────────────────────▲
                  friction, with its uncertainty ─────────▲
```

- **The motion is computed, never copied.** The engine gets two things about the motion: where everything stands at the start, and how an outside
  hand or stick moves before it touches anything. It does the rest in one run. Camera, sizes, friction and light are fitted to the video as
  constant numbers.
- **What is done, and what it is done to.** A chain such as [`rigid.toml`](recipes/chains/rigid.toml) names the modules, what each one reads, and what it has to be told
  about a clip. The recipe of a clip, such as [`domino.toml`](recipes/domino.toml), answers that once. Drawn clips whose truth is known go through the same steps.
- **One module per function.** You replace a technology by changing the `use` line of its step, and its `inputs` when the new module reads something else.
- **Modules are tested against a known truth.** A synthetic scene supplies the true camera, poses, friction and light, and tests check how well a
  module finds them. Not covered yet: the segmentation network itself. The tests of `register` and `track` on whole clips are slow and run by hand.
- **It refuses instead of guessing.** A clip it cannot handle ends with a reason such as `moving_camera` or `no_known_size`.

<p align="center">
  <img alt="Eight moments of the fall in two pairs of rows, the recording above and the simulation below it" src="docs/media/domino-sheet.jpg" width="960">
</p>

<p align="center"><sub>Eight moments of the same film with their frame numbers. In each pair of rows the recording (Physics-IQ, © 2024 DeepMind Technologies Limited, CC BY 4.0; single frames,
scaled down) is above and the simulation, on the recording's table and wall, below.</sub></p>

## How close it is

The limits were written down before the first full run was scored ([`gates.toml`](src/real2sim/evaluate/gates.toml)). Those for the picture have not been measured
yet. The motion in the film above:

| | Simulation | Limit | A second real take |
|---|---|---|---|
| First block starts to tip | 0.9 frames off | 2 | 0.5 |
| The other five, counted from the first | 0.5 frames off (rms) | 1.6 | 1.1 |
| Same order, same final arrangement | yes | yes | yes |
| Where the blocks come to rest | 1.3 % of the block height off | 4 % | 2.9 % |

Friction was fitted on this very recording, so this is no test yet. The test is a second recording of the same scene: it is predicted from its first
81 frames, and scored at most three times. Its result will stand here, whatever it is.

## The second clip: something soft

<p align="center">
  <img alt="A kettlebell on a rubber band is let down on a pillow and sinks in: the real video and the simulation side by side, in real time and then three times slower" src="docs/media/pillow.gif" width="860">
</p>

<p align="center"><sub>A kettlebell of 13.6 kg let down on a pillow by a rubber band. Recording: scene <code>weight-on-pillow</code> (take 1, centre view) of the same benchmark, © 2024 DeepMind
Technologies Limited, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>; changed: cropped to its left half, shortened, slowed down in parts, scaled down, labelled, converted to GIF. In the
simulation wall, table and the paint of cloth and iron, with the folds that the cloth had at the start, are taken from pictures of the same recording; the motion of weight, band, pillow and folds, the light and the
shadows are computed. Height of the camera and depth of the first picture come from <a href="https://arxiv.org/abs/2611.23144">pi4</a> (Wang et al., 2026, CC BY-NC 4.0): this film is not for commercial use.</sub></p>

The pillow is made as pillows are: two flat panels sewn together and stuffed with a filling that only touches them. [SuperDex](https://github.com/facebookresearch/project_superdex) moves the weight on
its band and the filling, [ZOZO's contact solver](https://github.com/st-tech/ppf-contact-solver) presses the folds of the cloth afterwards. How stiff the filling is was fitted to this recording, on the frames
up to 130 of 239. How the hand lets the weight down is read from the frames before the touch; only how much of the weight it keeps at the end is read from the later ones.

**It does not pass yet.** The limits for this clip were frozen twice, because the first version took the rubber band for a stiff strap, and both stay in force
([how they came about](docs/build.md#for-a-weight-on-a-pillow)). By the second:

| | Kept | What breaks the others |
|---|---|---|
| Motion | 15 of 30 (first version: 11 of 26) | the weight lags at first, up to 18 mm, and ends 15 mm too deep; the front of the pillow rises too early and too far |
| Look | 5 of 15 | no shadow of the weight on the wall to its right; too dark below the seam; behind the weight too dark on the left and too bright on the right |
| Speed | 0 of 1 | 565 seconds of one processor core for 6.5 seconds of the clip; the limit is real time |
| Our own check for short cuts | 10 of 11, 7 more not asked | a fold in the corner that the camera does not see moves before anything touches the pillow |

Right are the frame of the touch (88.5, as filmed), the speeds of the weight at that moment and how it stops turning.

## What you should know

- **Boxes on a table and a weight on a pillow, seen by a camera that stands still.** Balls, cans and other shapes are in work.
- **Neither recipe has run from end to end yet.** All steps of `domino.toml` and `pillow.toml` are in this repository, but both films were made in parts from
  stored results, some of them put together by hand. [How it is built](docs/build.md) lists what has not proven itself.
- **Some models bind what you make with them.** Memor reads a first camera off a picture (`geometry.start`), CoWTracker2 follows places on cloth
  (`points.track`). Both are for noncommercial research only, and so is every result of a run that uses one of them; `r2s run` says so at its end. pi4, which
  can take Memor's place, forbids commercial use as well. The recipe of the pillow uses Memor and CoWTracker2, that of the domino none of them. For a free chain let `points.robotracker` follow the places, and
  take the camera from boxes of known size (`register.solve`) or make it by hand: no module here reads it off a single picture for free use.
- **Much of it runs on rented computers** through [Modal](https://modal.com): masks and drawing, for the pillow also its fit and its engine. A whole run costs about
  0.30 USD for the domino and by estimate 1.30 USD for the pillow. You need an account of your own there.

## Docs

| Page | What is inside |
|---|---|
| [How it is built](docs/build.md) | modules, wiring, facts about the first clip, all limits |
| [File formats](docs/contract.md) | what the modules hand to each other |
| [Developer tools](docs/dev.md) | tests and scripts in containers, spending caps, branches |
| [Credits](docs/credits.md) | which papers each part of the code follows, software and data with their licences |

## Built on

- [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0) moves rigid things, [SuperDex Physics](https://github.com/facebookresearch/project_superdex) (Apache-2.0) pillows, and
  [ZOZO's contact solver](https://github.com/st-tech/ppf-contact-solver) (Apache-2.0) presses folds into cloth.
- [SAM 2.1](https://github.com/facebookresearch/sam2) (Apache-2.0) finds the objects of the domino when its recipe runs; the film at the top was still made with masks from a
  simple colour classifier, because the network's masks were not ready then. For the pillow it is SAM 3.1 (SAM License), whose weights Meta gives out by hand.
- [Blender](https://www.blender.org/about/license/) (GPL-3.0-or-later) draws the frames with Cycles. It is fetched from blender.org into a container and is not part of this
  repository. One file, `src/real2sim/render/inside.py`, runs inside Blender and uses its Python API; like the rest it is MIT, which is compatible with the GPL.
- Most of the methods come from papers, and [Credits](docs/credits.md) says which part of the code follows which. Three shape the result most:
  [Narcissus](https://arxiv.org/abs/2612.26114) (Cao et al., 2026) for how the picture is put together, [GraftRay](https://arxiv.org/abs/2610.37036) (Ai and Nießner, 2026) for
  shadows that multiply the real table, and [Beaumont et al.](https://doi.org/10.1093/genetics/162.4.2025) (2002) for reading friction off thousands of runs. None of their code is used.
- The first clips come from [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark). No clip is in this repository, only frames of two in the pictures above:
  a run gets the one it needs from the source.

## Contributing

Found a clip it should handle, or a number that is wrong? Open an issue. Pull requests go to `develop`; [CLAUDE.md](CLAUDE.md) holds the rules of the code.

## License

[MIT](LICENSE) for the code and the texts. Your results may be bound by the licence of a model that made them, see [What you should know](#what-you-should-know). The film of the pillow is not for commercial use, see its caption. The pictures in `docs/media/` contain frames of [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark) (Copyright 2024 DeepMind Technologies
Limited, provided "as is" without warranties) and stay under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode); their captions say what was changed.
