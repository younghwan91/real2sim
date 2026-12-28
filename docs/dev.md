# Developer tools

| You want to | Use |
|---|---|
| run a few quick tests (at most 20 CPU-seconds and 2 processes) | `uv run pytest -q -n 2 tests/contract` |
| run more tests, slow tests or GPU tests | `scripts/dev/test_remote.py` |
| run a script that needs many cores, much memory or a GPU | `scripts/dev/offload.py` |

Start them from the project folder, after one `uv sync --all-extras`. Each has a `--help`.

numpy and OpenCV take every core they see. On a computer you share, start with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`; for a job that
needs many cores use `offload.py`.

## Tests in a container: test_remote.py

    uv run python scripts/dev/test_remote.py -- tests/contract
    uv run python scripts/dev/test_remote.py --timeout 120 -- tests/engines

What follows `--` goes to pytest; with nothing there, the default tests run. `--gpu T4` runs the tests marked `gpu`, one at a time; there is
none yet.

- **Time.** The first output comes after 5 to 7 seconds; all default tests take about two minutes. The first run after a
  change of the dependencies builds the image: two minutes, once for everybody. `--prewarm` does that ahead.
- **Size.** 4 cores, 8 GiB and 300 seconds by default, 900 seconds at most (`--cores`, `--mem-gib`, `--timeout`).
- **Not sent:** `data/`, `runs/`, `docs/`, `spikes/`, `.cache/` and `uv.lock`. A test that reads them must skip itself
  when they are missing.
- **What is there:** the packages of `uv.lock` (extra `host`, group `dev`), ffmpeg, and Mesa for rendering on the CPU.
  Your area's own image is not used, and there is no `nvcc`.
- **Exit status:** pytest's own; 70 no verdict, the run broke; 75 refused, it does not fit the cap; 124 stopped at
  `--timeout`.
- **Slow tests.** Those marked `slow` do not run by themselves: `register` and `track` on whole synthetic clips, the spread of the fit in `sysid`. Run them
  when you change one of these areas. On GitHub they cost nothing: `git push origin HEAD:slow/register` runs those of `tests/register` on that
  commit, and a name that is no folder of `tests/` runs all of them (`.github/workflows/slow.yml`); delete the branch afterwards. `slow/render` and
  `slow/light` also fetch Blender and run every test of their folder. Nowhere else but in the `render` container are those run that draw. `slow/engine` builds SuperDex with our two
  laws and runs the tests that need it (`.github/workflows/engine.yml`), `slow/zozo` does the same with ZOZO's solver, without a graphics card
  (`.github/workflows/zozo.yml`). In a container one area costs about 0.03 USD:
  `uv run python scripts/dev/test_remote.py --timeout 600 -- tests/register -m slow`
- **Whole recipes.** `git push origin HEAD:whole/all` runs both drawn clips and the first real one from the video to the film and its scores
  (`.github/workflows/whole.yml`), with Blender and SuperDex on the processor and stand-ins for what needs a graphics card; `whole/synthetic`, `whole/pillow` or
  `whole/domino` only that one. Each run hands out its folder, without the store, for five days: `gh run download <id> -n synthetic`. Look at `sheet.png` in
  it before you believe the numbers. A branch that is pushed again goes on from its finished steps, a new name (`whole/domino-2`) begins with an empty store.
- **A crash as a film.** `git push origin HEAD:film/<run id>` takes the artifact `course` of that run (folders `structure`, `impact`, `course`) and lays it beside the
  films of the test: from the right, from the pit, and with the outer panels faded out (`.github/workflows/film.yml`, `scripts/dev/crash_film.py`). Ten runners draw a
  sixteenth each, the artifact `film` holds `show.mp4` and a sheet for each camera. `film/mock` does it with a crash by a formula, `film/mock-short` with every tenth
  picture. A picture takes 14 to 21 s there in plain colours and about 50 s in the car's own skin. EEVEE has no use without a graphics card: 100 to 157 s where Cycles
  took 35 to 45.
- **A stranger's first ten minutes.** On every push to a release branch `.github/workflows/first.yml` clones the project without a login, runs the quick start of
  the README word by word, asks `r2s check` for every recipe and lets a run fetch its clip.
- **Names.** pytest wants every test file name once in the whole project: `test_register_fit.py`, not `test_fit.py`.
- **Files that tests need.** What a program made, such as the stored answers of a network, is not kept in git, not even a small one. It lies in the release
  [`data`](https://github.com/younghwan91/real2sim/releases/tag/data) and has a `data/clips/mock-*/source.json` with its address and sha256;
  `uv run r2s fetch mock-soft mock-pillow` brings them, the workflow does that before the tests, and a test skips itself where it is missing. A file in the
  release is never replaced: another one gets the next number, so that older commits still find theirs.

## The page of the dashboard

`uv run r2s dashboard` serves it from `src/real2sim/dashboard/web`; there is no build step, a reload shows a change. `/ui` shows every part that the
views share. Colours, sizes and times stand in `css/tokens.css` alone, words in `words/{en,ko}.js`, one line each; two quick tests hold both.

    uv sync --all-extras --group browser && uv run playwright install chromium
    uv run pytest -q -p no:xdist tests/dashboard/browser -k compare    # one view; without -k all of them, about three minutes
    ENGINE=firefox uv run pytest -q -p no:xdist tests/dashboard/browser    # or webkit, the engine of Safari

It looks at each view as a person would and says what is wrong: errors, words that cannot be read on what is behind them, controls without a name or
too small for a finger, a page that scrolls sideways. Its pictures lie in `.cache/browser`. A new state of a view is one line in `states.py`.

## A script in a container: offload.py

    uv run python scripts/dev/offload.py --cpu 16 --data data/clips/physiq-block-domino \
        --out .cache/fit/out --spike fit -- .cache/fit/sweep.py --n 1000

The script gets `src/`, its own folder and every `--data` path, under the same relative paths as here. What it writes
under `--out` comes back. `--map 8` starts eight containers; each does the share that `OFFLOAD_INDEX` and
`OFFLOAD_COUNT` name.

## A step of a recipe in a container: `Runtime(where="modal")`

- **Image.** An area's `image.py` is built once for everybody: the same commands give the same image, whichever folder they
  come from, and editing other code rebuilds nothing. When a build fails, the step's log names `modal image logs <id>`.
- **Failure.** A step that raises, crashes or hangs comes back as failed, with its traceback and all it printed in
  `runs/<run>/logs/<step>.log`; so does an item of `job.map`. It is not tried again.
- **Cost.** A container is stopped at the module's `timeout_s`, so it costs at most that plus its start and the transfers. `r2s run --local` runs such a step on
  this computer, as long as it takes.
  `R2S_SPEND=<name> uv run r2s run ...` books on the cap of that name instead of the common item `pipeline-run`.
  `R2S_SPEND_AT_MOST=0.5 uv run r2s run ...` cannot cost more than 0.50 USD: no step gets more time than what is left can pay for if everything it rents
  runs until its limit. A step that would get less than 30 s is not started. The first build of an image and storage are not counted.
  When Modal says that the account is at its own limit, the run ends at once with that sentence. Finished steps are kept, and the
  same command goes on from them.
- **Stopping.** Ctrl-C or a `kill` ends the run's containers within ten seconds. After `kill -9` nobody ends them: `modal app list`.

## Branches

Git flow: work branches (`feat/`, `fix/`, `docs/`, `chore/`) go into `develop` as squashed pull requests, `main` holds releases only. A pull
request needs the checks `test` and `check-identity`. One pull request = one purpose that fits a sentence: an area, or areas that only make
sense together. Commit messages are English, `feat(<area>): …`, with the why in the body.

## Spending

Both container tools refuse to start a run that could pass a cap if it lasted until its timeout (containers x timeout x
price). A shorter `--timeout` makes it fit. `test_remote.py` books on the common item `test-remote`, `offload.py` on
the name given with `--spike`. The caps are 8 USD in all and 0.60 per name until you write your own into `docs/spend-caps.json`
(`{"total_usd": 5, "per_item_usd": 0.5, "items": {"fit": 1}}`, not in git); the runs are in `docs/spend.jsonl`, and
`uv run python scripts/research/spend.py total` adds them up.
