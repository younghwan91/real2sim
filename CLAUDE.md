# real2sim

One video in, a simulation out that looks filmed by the same camera and moves by its own physics. Code, comments and commit messages are in English.

## Rules
- The motion of simulated things never comes from the video. What may be read from it: the first state, and the motion of an outside driver before its
  first contact (`docs/contract.md`). One run of the engine does the rest.
- The second take of a clip is the exam. Nobody tunes on it, and a recipe cuts it before the event for everything but the scoring.
- Limits are written down before the first result (`src/real2sim/evaluate/gates.toml`, checked by its sha256). A limit is never moved after a result.
- One module per function: the newest or best technology we can use, measured against the older one it is meant to replace. When it loses, say so with numbers.
- A module is compared with the synthetic truth (`tests/conftest.py`) before it touches a real clip. It refuses with a code what it cannot handle; it never guesses.
- Third-party research code runs only in containers, at a pinned commit, with its licence in the module's docstring.
- Never commit videos, weights or results. A clip is a `source.json` with addresses and hashes; `r2s run` fetches what its recipe names.
- What is done with a clip stands in a chain (`recipes/chains/`), what is true of the clip in its own recipe, each fact once (`recipes/toy.toml`).

## Where things are

| Question | File |
|---|---|
| Modules, wiring, facts about the first clip, limits | `docs/build.md` |
| File formats between modules | `docs/contract.md`, `src/real2sim/contract/` |
| Tools | `docs/dev.md` |

An area is a folder in `src/real2sim/` with a `modules.py` and, when it needs packages the host lacks, an `image.py`. Areas meet only in the contract
types and the public functions listed in `docs/build.md`.

## Checks
```bash
uv sync --all-extras
uv run ruff check && uv run ruff format --check   # line length 120
uv run pytest -q -n 2 tests/contract              # quick tests; the full suite runs in CI
uv run r2s check synthetic                        # wiring only: the steps of the domino on a clip whose truth is known
uv run r2s run offline                            # a whole run without an account
```

## Branches (git flow)
- Work PRs (`feat/`, `fix/`, `docs/`, `chore/`) target `develop` and squash-merge. One PR = one purpose that fits a sentence.
- `main` takes only `release/x.y.z` (merge commit, then tag `vx.y.z`) and `hotfix/` (then merge `main` back into `develop`).
- Rulesets "main via PR" and "develop via PR" require `test` and `check-identity` on an up-to-date branch.
