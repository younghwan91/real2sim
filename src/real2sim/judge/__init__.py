"""Blind judging: can a viewer tell which of two pictures, or two videos, is the simulation?

    judge.sheets        picture pairs for ten fresh judges, and the sealed key
    judge.read          their answers and the key -> counts, controls, and the reasons as a list of what to fix
    judge.viewer_video  two minutes of ten numbered pairs for a human viewer, and the sealed key

`python -m real2sim.judge` hands the pairs to the judges and takes their answers back. `protocol.py` holds every rule that was
fixed before the first judge saw a picture.
"""
