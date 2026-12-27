# Credits

Which papers the code follows, and what it took from each of them.

**Unless a line says otherwise, nothing was copied:** the modules were written anew. Two lines do say otherwise. SAM 2.1 is its authors' own code and
weights, and `bench/published.py` repeats numbers from a table of GAUGE's paper.

A line means that the method is in the code today, not that the film on the front page used it. Where a method is older than the paper it was taken
from, the older work stands beside it. Paths are below `src/real2sim/`. Titles, authors, years and licences were looked up at the source (arXiv,
Crossref, the projects' own pages) on 28 December 2026. Something is missing or wrong? Please open an issue.

## Methods

| Where in the code | What it does | Follows | What was taken: idea, formula or code |
|---|---|---|---|
| `contract/look.py` (`shadow`, `behind`), `render/layers.py` (`layers`) | Puts the shadows and mirror images of drawn things on the real table. The table is drawn with and without the things: the ratio of the light it scatters multiplies the real picture, the difference of the light it mirrors is added. | Differential rendering: [Debevec 1998](https://doi.org/10.1145/280814.280864), section 6. As a ratio: [GraftRay](https://arxiv.org/abs/2610.37036), Ai and Nießner 2026, equation 6 | Idea and formula. Treating scattered and mirrored light apart was added here |
| `render/layers.py` (`layers` with `per_light`), `contract/look.py` (`mix`) | Draws one picture per lamp, which may be a flat area of light, and adds them up, each times the strength of its lamp. Finding the strengths is not in this repository yet. | [AHa-3D](https://arxiv.org/abs/2612.15487), Xu et al. 2026, equation 1; GraftRay, section 3.3. Older: [Debevec et al. 2000](https://doi.org/10.1145/344779.344855) | Formula, a weighted sum |
| `render/paint.py` (`fit_paint`) | Finds the paint with which table and wall look as in the real picture: draws them, compares, corrects, draws again. | Debevec 1998, section 7 | Idea |
| `render/cycles.py` (`Blender`), `render/inside.py` | Starts Blender once and keeps it: the scene stays loaded, and each picture is one line of JSON with the new poses. | [raiden-sim](https://github.com/TRI-ML/raiden-sim), the code released with [Raiden](https://arxiv.org/abs/2612.36361), TRI Raiden Team (Liang et al.) 2026 | Idea. None of that code is here; it is CC BY-NC 4.0 |
| `plate/`, `contract/look.py` (`finish`) | The recipe of the picture: the real empty scene behind, path-traced things in front, finished with the blur and noise that were measured in the footage. | [Narcissus](https://arxiv.org/abs/2612.26114), Cao et al. 2026, sections 2.2 and 2.3 | Idea. Its [code](https://github.com/robota-ai/robota) was announced and not out on 28 December 2026 |
| `contract/artifacts.py` (`CameraProfile`), `contract/look.py` (`vignette`, `finish`) | The form of the camera model: exposure, vignette, colour, response curve, in this order. For real clips the vignette stays 0 and the curve sRGB. | [PPISP](https://arxiv.org/abs/2601.18336), Deutsch et al. 2026; its vignette is that of [Goldman 2010](https://doi.org/10.1109/TPAMI.2010.55) | The form only, with the vignette as a polynomial in the squared radius |
| `plate/grain.py` (`Grain`), `contract/look.py` (`noise`) | Noise whose variance grows with the light: a · x + b. | [Foi et al. 2008](https://doi.org/10.1109/TIP.2008.2001399) | Formula. Finding a and b by sending known noise through the same encoder was added here |
| `plate/background.py` (`_carry_over`, `_continue`) | Fills a hole from another time of the clip without a visible border: the difference at the border is carried inwards. | [Pérez, Gangnet and Blake 2003](https://doi.org/10.1145/882262.882269), Poisson image editing | Idea |
| `plate/background.py` (`invent`) | Gives a place that was never seen the grain of the nearby patch whose surroundings look most alike. | [Efros and Leung 1999](https://doi.org/10.1109/ICCV.1999.790383); [Criminisi, Pérez and Toyama 2004](https://doi.org/10.1109/TIP.2004.833105) | Idea |
| `segment/sam.py`, `segment/image.py` | Finds the objects in every frame. | [SAM 2](https://arxiv.org/abs/2408.00714), Ravi et al. 2024, in version 2.1 | **Code and weights** (Apache-2.0), fetched into a container. Changed: fp16 numbers in place of bf16; our module reads the frames and keeps their features itself |
| `segment/edges.py` (`sharpen`) | Decides to which of two things a pixel on an outline belongs, by the share of each one's colour in it. | [Chuang et al. 2001](https://doi.org/10.1109/CVPR.2001.990970), equation 10 | Formula |
| `ingest/checks.py` (`camera_motion`) | Tells whether the camera stands still. Each tile of the picture finds its own shift by least squares; a tile without texture in both directions does not count. | [Lucas and Kanade 1981](https://www.ijcai.org/Proceedings/81-2/Papers/017.pdf); [Shi and Tomasi 1994](https://doi.org/10.1109/CVPR.1994.323794) | Formula |
| `register/calibrate.py` (`fit`), `register/start.py` (`standing`) | Describes the camera by its height, pitch and roll over the table. The known height of a thing that stands there gives the height of the camera. | [SceneRuler](https://arxiv.org/abs/2611.26994), He et al. 2026, appendix A.4. Older: [Criminisi, Reid and Zisserman 2000](https://doi.org/10.1023/A:1026598000963) | Idea |
| `register/calibrate.py` (`fit`) | Finds the sizes of the boxes and their poses in one fit, not one after the other. | [One Parametric CAD for a Whole Part Family](https://arxiv.org/abs/2612.07733), Han et al. 2026 | Idea. They use a depth camera; here the camera is one more unknown |
| `register/fit.py` (`search`, `fit_pose`) | Moves a box until its edges lie on those of the picture: across each edge it looks for the strongest change of colour, first far, then near. | [Harris and Stennett 1990](https://doi.org/10.5244/C.4.15); [Drummond and Cipolla 2002](https://doi.org/10.1109/TPAMI.2002.1017620). To a part of a pixel: [Edge-based Pose Optimization for 3D Foundation Models Revisited](https://arxiv.org/abs/2612.18375), D'Urso et al. 2026 | Idea |
| `sysid/search.py` (`Bench`) | Reads friction and its uncertainty off thousands of runs: a linear regression of the numbers on how far each run is from the video, read where that is zero. | [Beaumont, Zhang and Balding 2002](https://doi.org/10.1093/genetics/162.4.2025) | Formula |
| `sysid/fit.py` (`verdict`), `contract/artifacts.py` (`Quantity`) | Says so when the clip cannot tell a number: it ends at a bound, is tied to another one, or is hardly known better than before. | SceneRuler, appendix A.5; [newton-calibration](https://github.com/newton-physics/newton-calibration), The Newton Developers 2026 | Idea |
| `sysid/motion.py` (`residuals`) | A loss in which single large errors do not decide. | [Charbonnier et al. 1994](https://doi.org/10.1109/ICIP.1994.413553) | Formula |
| `sysid/priors.py` | First guesses of friction, before anything has moved. | Wood: [Alonso-Marroquín et al. 2014](https://arxiv.org/abs/1405.3049). Dominoes: [van Leeuwen 2004](https://arxiv.org/abs/physics/0401018). Steel on wood panels: [Kukla, Warguła and Biszczanik 2021](https://doi.org/10.37763/wr.1336-4561/66.5.789805). Rubber, steel, glass, plastics: the table of [engineeringtoolbox.com](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html) | Numbers |
| `synth/physics.py` (`_solref`) | The spring and damper that give a wanted rebound, in films whose truth is known. | [Schwager and Pöschel 2007](https://doi.org/10.1007/s10035-007-0065-z) | Formula |
| `evaluate/modules.py` (`physics`) | Scores a second real take of the scene beside the simulation, as the yardstick: reality does not repeat itself exactly either. | [Physics-IQ](https://arxiv.org/abs/2501.09038), Motamed et al. 2025, "physical variance" | Idea |
| `evaluate/audit.py` (`only_geometry`), `evaluate/modules.py` (`physics`) | Looks for short cuts, such as welded things, added forces and switched-off gravity, and scores runs that are known to be wrong beside the real one. | [RoboSimReady](https://arxiv.org/abs/2612.00957), Li et al. 2026, its rules and "broken twins"; Narcissus, sections 2.1 and 4.6 | Idea |
| `evaluate/picture.py` (`compare`) | Measures film and drawing with the same code: sharpness, colours, shadows, smear. | Narcissus, section 2.3 | Idea |
| `bench/score.py` (`rmse`, `dtw`, `spread`) | How far a simulated path is from the mean of the recorded ones, over how far these are from it themselves. | [GAUGE](https://arxiv.org/abs/2608.05948), Wang et al. 2026, section 3.2.2 | Formula |
| `bench/published.py` (`TABLE`) | What other engines reach in the same test. | GAUGE, table 6 | **Numbers, copied one by one** |
| `core/store.py` (`step_key`), `core/runner.py`, `core/recipe.py` (`shielded`) | Keeps each result under a hash of all that decides it, counts a refusal as a result, and keeps the held-out take away from what is fitted. | [Real2SimLab](https://arxiv.org/abs/2611.34849), Zhang et al. 2026 | Idea |

## Software and data

| What | Licence | What for |
|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco), [Todorov, Erez and Tassa 2012](https://doi.org/10.1109/IROS.2012.6386109) | Apache-2.0 | Computes the motion |
| [Blender](https://www.blender.org/about/license/) with Cycles | GPL-3.0-or-later | Draws the frames; fetched from blender.org into a container, not part of this repository |
| [Open Image Denoise](https://github.com/RenderKit/oidn) | Apache-2.0 | Takes the noise out of the drawn light (`render/denoise.py`); comes with Blender |
| [SAM 2.1](https://github.com/facebookresearch/sam2) on [PyTorch](https://github.com/pytorch/pytorch) | Apache-2.0; BSD-3-Clause | Finds the objects, see above |
| [OpenCV](https://github.com/opencv/opencv) | Apache-2.0 | Work on pictures |
| [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy), [PyOpenGL](https://github.com/mcfletch/pyopengl) | BSD-3-Clause | Arithmetic and solvers; the simple renderer for films whose truth is known |
| [Pillow](https://github.com/python-pillow/Pillow), [FFmpeg](https://ffmpeg.org/legal.html) | MIT-CMU; LGPL-2.1-or-later, some builds GPL | Read and write pictures and videos |
| [Modal](https://github.com/modal-labs/modal-client) client | Apache-2.0 | Runs steps on rented computers |
| [Physics-IQ benchmark](https://github.com/google-deepmind/physics-IQ-benchmark), © 2024 DeepMind Technologies Limited | Videos CC BY 4.0, software Apache-2.0 | The first clips; none is in this repository, only frames of one in `docs/media/` |
| [GAUGE dataset](https://huggingface.co/datasets/InternRobotics/GAUGE-Dataset) | MIT | Motion-capture recordings for `recipes/bench.toml`; fetched, not part of this repository |
