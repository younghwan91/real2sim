# Changelog

## 0.1.0 (28 December 2026)

One short video in, a simulation out that is meant to look filmed by the same camera. Two clips of the Physics-IQ benchmark went that way: a stick that tips a row of painted
blocks, and a kettlebell let down on a pillow by a rubber band. You cannot run your own clip, and you can still tell which side is the simulation.

**What runs for you without an account**

- `uv run r2s run recipes/offline.toml`, on Linux with EGL, ffmpeg and [uv](https://docs.astral.sh/uv/): a small drawn film from its scene to scores and a side-by-side video, in
  20 seconds on a desktop processor and 50 on a free runner of GitHub.
- `uv run python scripts/dev/fetch_clip.py mock-pillow`, then `uv run r2s run recipes/synthetic-soft.toml`: a weight let down on a drawn pillow, moved by MuJoCo; two and a half
  minutes on the same runner.
- The engine of the pillow, SuperDex with two laws of our own, on a free runner of GitHub: switch Actions on in your fork and push a branch called `slow/engine`. It needs no
  secret. The engine is built from pinned sources, its laws are checked against their formulas, and its tests run, about 25 minutes in all. One of them is a whole fit: 18 runs in
  67 seconds bring the stiffness of a drawn pillow, guessed at 3,900 Pa, to 2,626. True is 2,600.
- `uv run pytest -n 4`: some 1,700 tests.
- `uv run python scripts/dev/fetch_clip.py physiq-weight-on-pillow`, then `uv run r2s check recipes/pillow.toml`: whether every step of the pillow fits the next. To run the recipes of
  the real clips you need a [Modal](https://modal.com) account, and for the pillow also the weights of SAM 3.1 and Memor, which Meta gives out by hand.

**What stands for the pillow**

- Every step is in the repository, but the recipe has not run from end to end. The film on the front page was made in parts from stored results, some of them put together by hand.
- It keeps 15 of 30 limits on the motion and 5 of 15 on the look. The weight arrives in the right frame and with the right speeds. Then it lags by up to 18 mm and ends 15 mm too
  deep, and the front of the pillow rises too early and too far.
- Our own check for short cuts refuses it on one count of eleven: with the hand held still, a fold in the corner that the camera does not see moves by itself.
- 6.5 seconds of the clip take 565 seconds of one processor core. The limit is real time.

**What stands for the domino**

- Its recipe has not run from end to end either.
- It keeps its limits on the motion, but on the recording that its friction was fitted to. The test, a second recording, has not been scored.

**What a sealed test said**

- With the numbers from the kettlebell, 40 runs of a tennis ball and a block that fall on the same two pillows were written into one file before anybody had seen what they do.
  `fetch_clip.py physiq-ball-and-block-fall` brings it with the film; its sha256 begins with `87b3b76e`.
- Of 16 numbers read off the film 6 lay in the middle 68 % of the runs and 8 in the middle 95 %. How deep both sink was right, and where the block comes to rest.
- What comes after was wrong. The real pillow gives back 9 % of the blow, ours 48 %, so our ball bounces 13 cm and the real one 2.5.

**What binds your results**

- The code is under the MIT licence. Three models reach further than their own files: whatever you make with Memor or CoWTracker2 is for noncommercial research only, and pi4
  forbids commercial use. `r2s run` names them in its last lines.
- The recipe of the pillow uses the first two. The film of the pillow on the front page and the sealed prediction were made with the help of pi4. The recipe of the domino uses none
  of them.

[How it is built](docs/build.md) lists module by module what has not proven itself.
