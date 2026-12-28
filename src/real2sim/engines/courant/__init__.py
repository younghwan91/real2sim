"""OpenCourant (AGPL-3.0-or-later), the community's OpenRadioss: explicit finite elements for a car that runs into something.

`engines.courant.run` takes the model as its makers published it, for another solver, and what it runs into. It is a program of its own that is
called in its container; nothing of it is copied here. What this area decides:

- **The makers' files stay as they are.** What the engine's reader of LS-DYNA files loses or reads otherwise is said again in the engine's own
  words, `deck.py`, `sheets.py` and `foams.py`: the reader left 52 kg of wheels and hubs at rest while the car around them drove, gave every
  sheet the element, the thinning and the points through its thickness that the engine prefers and the deck does not ask for, took an element
  for foam that does not last, and made a contact that gives energy to pressed folds.
- **The car stands on its springs** before it touches anything, as low and as tilted as it was filmed, `settling.py`.
- **Nothing is fitted to the film or to the channels of the test.** The one free number, what a spring bears as the deck draws it, follows from
  the stance before the touch.
- **What the obstacle takes up is what the car loses**, `obstacle.py`: the engine's own books of that force are wrong by up to a third.
- **A run may stop and go on**, `state.py`: a tenth of a second takes hours on a few cores.
- **Not everything that the engine writes is a result.** When a value is no number any more it goes on for hours, calls its end normal and writes 0.5
  in the place of that value, in histories and pictures alike, `files.py`. Such a run is stopped, and its course ends where it still had numbers.
"""

RELEASE = "latest-20261011"
