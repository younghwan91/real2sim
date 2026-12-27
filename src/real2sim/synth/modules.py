"""Two ways to get the truth. `film`: the module `synth.film` makes a clip inside a recipe, and stand-ins hand its truth on, step by
step. `oracle`: the modules `oracle.<type>` hand out, or spoil, the truth of a clip that a test has made on this computer.
`against`: compares what the steps made with the truth.
"""

from . import against, film, oracle

__all__ = ["against", "film", "oracle"]
