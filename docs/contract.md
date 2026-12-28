# The contract between modules (`r2s/1`)

Code: `src/real2sim/contract/`. The code decides; this page says why and how the parts fit. A change of the contract is a
pull request of its own, because every step of every recipe runs again after it.

## The chain

```
clip ─► masks ─► camera + assets + poses ─┬─► scene ─┬─► fit ◄─► engine      params (first guess) ─► params
                 (one fit, one frame,     │          │
                  one scale)              │          └─► engine(scene, params), once, start to end ─► rollout
                                          └─► appearance (plate, light, camera profile) ─► frames ◄──────┘
                                                                                             │
                      the held-out take, prepared by the same modules ─► report ◄────────────┘
```

| Type | What it holds | Made by |
|---|---|---|
| `clip` | the original video, its clock, the working size | `ingest` |
| `masks` | object ids, labels, roles, visible pixels | `segment` |
| `camera` | K, distortion, `T_world_cam`, frame times, scale anchor and its sigma; optional point map of a still picture | `register` |
| `assets` | collision shapes, visual mesh, volume, inertia per kg, surface name; of a soft thing its nodes and cells | `register`, `shapes` |
| `poses` | measured motion with full information per frame, NaN where not seen | `register`, `track` |
| `tracks` | places on surfaces, followed through the pictures, with a sigma: how a thing without a pose moves | `points` |
| `pull` | what one rope carries, read off its width: readings with their frames and sigmas; its stretch and length before the first contact | `track.band` |
| `robot` | model, base pose, joint angles, commands (planned) | `robot` |
| `params` | physical numbers with sigma, bounds, provenance | `sysid` |
| `scene` | MJCF geometry, first state, driver motion; soft bodies and ropes | `scene` |
| `rollout` | the engine's motion on a fine clock, overlap, first contacts; nodes of soft things, ends and pull of ropes | `engines.*` |
| `appearance` | clean plate, materials, lights, camera profile | `plate`, `light` |
| `frames` | the rendered pictures and the share taken from the plate | `render` |
| `report` | numbers, gates fixed before the run, the side-by-side video | `evaluate` |
| `archive` | a zip as somebody published it, such as a finite element model; a `.zip` as an input of a recipe becomes one | |
| `structure` | a thing of many thin parts: nodes, shells, solids; its parts with thickness, material and look; groups that people have a word for | `car.read` |
| `impact` | what an engine is told beside it: speed, place, obstacle, load; the first touch on the clock of the clip | `crash.camera` |
| `course` | how every node of a structure went, plastic strain, what broke away, signals | `engines.courant`, `crash.mock` |
| `skin` | what is seen of a structure: a fine mesh that hangs on its nodes | `car.look` |

## Rules that keep the result honest

1. **Physics runs free.** `scene` holds the state at `t0` and the motion of `driver` objects only. A driver is moved by
   something outside the scene (the motor that turns the stick) and is not affected by it, but for a hand that lays something
   down (`/drivers/<id>:leads`). No other pose measured after `t0` may reach the engine. No weld, no replay, no switched-off gravity.
   `pull` has seen the whole clip; `scene.build` takes two numbers from it, and these rest on the frames before the first contact alone.
2. **The fit may look at the whole fit clip**, but its result is one constant set of numbers.
3. **Held-out data.** A clip marked `holdout` may pass through `ingest`, `segment`, `register.place` and `track` with the
   camera, sizes and settings of the main clip. `scene.build` gets its start from `register.place`, which reads only the frames
   before the event, so by ancestry nothing later can reach the engine; `track` on a held-out clip feeds the evaluation alone.
   No `params`, `appearance`, `camera` or `assets` may have a held-out clip among its ancestors; the runner checks this and refuses.
   Two exceptions by name. `plate.regain` multiplies the plate and `CameraProfile.gain` by three colour gains, because a camera's white
   balance differs from take to take; `evaluate.audit` checks that nothing else changed. `crash.exam.cut` copies a held-out film up to before the
   first touch and refuses the film of another day: its copy is held out no longer, and a camera that stands elsewhere is measured in it.
   The engine gets the fit's second output, `shared`: the numbers without the start offsets and driver delays of the take they were fitted on.
   Only the evaluation sees the rest, and nobody tunes on a report made from it.
4. **Every number says where it came from** (`Quantity.provenance`). What the clip cannot tell stays a prior with
   `identifiable = False`; a value at its bound is not identified. Mass is not visible in a video.
5. **Contact values belong to one engine** (`Quantity.engine`). They are fitted again when the engine changes.
6. **Refuse instead of guessing.** `Refused("moving_camera", "...")` is a valid result of a module.
7. **The renderer draws the rollout**, never the tracked poses, in any result that is judged.

## Units, frames, time, colour

`geom.py` lists the conventions: SI, +Z up, support plane at z = 0, `T_a_b` maps b to a, quaternions wxyz, OpenCV
cameras with pixel centres at 0.5, z-depth. The world's origin lies on the support plane below the main camera; +Y is the
camera's viewing direction on that plane, so +X is to the right in the picture. A camera that did not move between takes
is reused, which keeps both takes in one world.

- **Lengths** are always written in metres as best known. `metric` on `camera`, `assets`, `poses` and `scene` says whether
  the common factor has been tied to something real; `Camera.scale_anchor` names it and `scale_sigma` says how well.
  `rescale()` changes all three together. `scene.build` refuses mixed flags; `sysid` and `evaluate` refuse
  `metric = False`.
- **Pixels** are pixels of the working grid `Clip.size`; the original video keeps its full size and is read through
  `Clip.read`.
- **The time of a frame** is the middle of its exposure (`Clip.t`, copied to `Camera.t` for the renderer). The shutter is
  open from `t − shutter/2` to `t + shutter/2`. Nobody corrects for a constant offset. The scene that is rendered starts
  at `t0 = 0` and lasts to the last frame.
- **Rolling shutter.** Most cameras read the rows one after another, so fast things bend. Row y of a frame is exposed around
  `geom.row_time(t, y, height, readout_s)`; `t` belongs to the middle of the picture, and so does a pose in `Poses`. The
  tracker estimates exposure and readout together with the motion, the renderer applies them.
- **Colours.** Pictures are display values, the numbers a player shows. "Linear" means `CameraProfile.to_linear` of them,
  which is sRGB when no curve was measured. Only `plate`, `light` and `render` use linear values.
  A camera sees stronger colours than an sRGB file can hold and cuts the channel that falls below 0, after every shine and
  mirror image is on top. So the plate, paint and lamps are in scene numbers, `CameraProfile.colors` turns them into the
  file's, and a fit compares pictures after the cut, in display values. `plate.build` chooses the matrix.

## The picture

A frame is made in two steps, and the look fit uses the same two functions as the final render, so that a fit that is right
in one is right in the other:

1. `real2sim.render.layers(assets, camera, look, motion, t, *, samples=64, hide=(), size=None, per_light=False) -> look.Layers`:
   linear light, blurred by motion, rolling shutter and focus. `motion` is anything with `at(object_id, t)`: a `Rollout` for
   results, `Poses` for diagnosis and look fitting. `size` draws a smaller picture for a fit. It needs Blender, so modules that
   call it run in the `render` image; many calls share one Blender process.
   With `per_light=True` it returns a list: one `Layers` for each of `look.lights`, in that order, made with radiance 1, 1, 1, and
   one last for the light of the `background` objects with their materials as they are. `look.mix(parts, strengths)` adds them up
   for any radiances, so the strengths of the lamps can be solved without rendering again.
2. `look.finish(layers, look, seed, frame=None)`: composes the layers over the plate and adds what the camera does. Numpy only.
   `frame` is needed when the camera changes its exposure while it films (`CameraProfile.gain_t`): plate, paint and lamps are
   in the light that is left after dividing every picture by that gain, and `finish` multiplies plate and things by it.

The table is a weak mirror as well as a matte surface. A shadow takes away scattered light, not mirrored light, so the plate is
changed as `(plate − gloss0) · shadow + gloss1`, where `shadow = lit / open` is the scattered light with the things over the
scattered light without them. The plate went through the real lens: no blur, no vignette. When the clip's
codec freezes the noise of still areas (`CameraProfile.noise_frozen`), the plate keeps its own noise and gets no new one.
Codecs keep colour less sharp than brightness; `CameraProfile.chroma_px` does the same to the drawn things and the pixels beside them.

- **A bent lens** is drawn as `Camera.dist` has it, on the grid of the clip and to 0.05 px; nothing is resampled. A lens that does not bend alike all
  around (p1, p2) is refused.
- **A sensor that is full.** `CameraProfile.limit` cuts each thing and the plate before the blur, because the lens and the file soften a picture that the
  sensor has cut already; only then follow `colors` and `curve`. So lamps turn cyan where red is full first, and white on red gets a dark rim.
- **Lamps with places.** `Light.picture` lets a lamp shine differently from place to place, so that many small ones in a frame are one light. A thing that
  passes them sees them move in its paint, which a picture at infinity would get wrong.
- **What is not alike all over the floor** stands in `Appearance.shine`, a factor on the mirrored light on the plate's grid. `Appearance.front` is what stands
  still before everything that moves.
- **A crash** has a function of its own, because each of its vertices goes its own way: `real2sim.render.crash_layers(worn, impact, camera, look, t)` with
  `t` in s after the first touch, the rest as `layers`. The car's materials are `car/<group>` of its skin, those of floor and wall `support` and `obstacle`.
  Who sits in the car is a second skin with a course of its own, in `riders/<group>`. Smoke is no body: a `Haze` says what it adds and takes along each line
  of sight, already in the light of the hall, and `look.finish` lays it over car and hall.
  While the shutter is open a vertex goes straight. A camera below the floor looks through glass. `Material.clear` is a pane that one sees through, `worn` what
  shows where paint has flaked off, `inner` the back of a sheet.

## Objects

The recipe lists the objects (`id`, `label`, `role`, `surface`, known size if any); `segment` gets the same list for
every clip. Every other module copies the role from `masks`.

- `dynamic`: physics moves it. `driver`: moves before anything touches it, and its motion does not change at contacts, but for a
  hand that lays something down (`/drivers/<id>:leads`).
  `static`: touched, never moves. `background`: never touched, only there to be reflected or to shade; its mesh is in
  world coordinates and it appears in `assets` and nowhere else. Its light is the plate seen through the camera, times the `base_color`
  of its material (1 when it has none); outside the picture the plate goes on with the value at its border.
  The things throw shadows and mirror images on it as on the table; `roughness` and `ior` of its material count for that.
  `drawn`: a strap or cable that nobody simulates as a thing. Its asset has the id of the rope that is its physics
  (`Scene.ropes`), and its place follows from the ends of that rope. It appears in `masks` and `assets` and nowhere else.
- `support` is the table top or floor. It may appear in `masks` (role static), never in `assets`, `poses` or
  `Scene.roles`. It has no end, unless `Assets.support` gives the corners of the table top.
- `Appearance.materials` is keyed by object id, `support`, or `<object>/<group>` for a `usemtl` group of its mesh.
- A texture belongs to one mesh. Whoever paints one writes `Assets.mesh_sha256` of that mesh into `Appearance.painted_on`, and
  `render.layers` refuses any other (`other_mesh`).
- Objects of one `surface` share contact values: six equal blocks need `/pairs/block__block`, `/pairs/block__support` and
  `/pairs/block__stick`, not 27 pairs.

## Things that bend, and ropes

- **A body of nodes and cells.** An asset with `soft` has no collision shape. Its body is `Assets.nodes` and `Assets.cells`: tetrahedra
  of a solid, triangles of a sheet, segments of a strand; `mesh.surface(cells)` gives the outer triangles. The nodes are the
  shape **as it is seen before anything moves**: bent by its own weight, leaning on its neighbours. The shape without any load
  depends on the stiffness, so an engine finds it for each candidate and writes it down (`Rollout.unloaded`).
- **Its place** is one pose in `Poses`, that of the asset frame, as long as nothing has touched it. `scene.build` puts the nodes there:
  `Scene.soft0` = R x + p. A video never shows poses of nodes. What it says about the movement is `tracks` and outlines.
- **Its mass** is the density times the volume of its cells at t0 (`Soft.volumes`), so that it does not depend on the stiffness.
- **What it is made of** has a name, `Soft.material`, and its numbers are `/materials/<material>:young` and so on; two pillows of one
  product share them. They hold for one engine and one mesh: set `Quantity.engine`, and write `mesh.digest(cells)` into `Params.fit`.
- **The law of a solid** is the same in every engine: the energy per unloaded volume is W = mu/2 (Ic − 3 − 2 ln J) plus a volume part with the
  pressure (la/n) (J^−n − 1). J is the volume as a share of the unloaded one and Ic the sum of the squared stretches.
  mu = young / (2 (1 + poisson)) and la = young · poisson / ((1 + poisson) (1 − 2 poisson)), so `young` and `poisson` say how it answers to small
  loads. n is `exponent`: 0 is the logarithm, −la ln J, and 3 a mass of fibres (van Wyk). With `poisson` = 0 the volume part vanishes.
- **`tension`** makes a filling weak when it is pulled, as loose fibres are. Written with the main stretches l1, l2, l3 the law is
  w(l1) + w(l2) + w(l3) + U(J), where w(l) = mu/2 (l² − 1 − 2 ln l) and U is the volume part. A term counts `tension` times where its l, or J,
  is above 1. All of them are 0 and flat at 1, so the force does not jump. 1 is the law as above, loose fibres have about 0.01.
- **A loose top.** A pillow that was shaken up is loose at the top until something presses it. That is a state of the thing at the
  start of a take, not its material: `/objects/<id>:fluffed` is how deep it goes, straight down from the upper surface of the filling at t0, and
  `:fluffed_share` how stiff it is there compared with the rest. `engine.firmness` gives the factor on `young` of every cell; `poisson` and `exponent`
  stay. Cells of the top should be no larger than 2 cm, or the edge of the loose part jumps by half a cell.
- **The cover** of a solid pulls along each of its two main directions with `cover` · (l / (1 + `slack`) − 1) newtons per metre of cloth, when
  that is positive, and never pushes: pressed cloth folds. Only a woven one does, see below. `Soft.cover` says how it sits.
  - `tied`: it shares the nodes of the solid's surface, and l counts from the unloaded filling. `slack` is the share by which it may lengthen first.
  - `loose`: a cloth of its own that only touches the filling, with the friction `rub`, and is fine enough to fold: `cover_nodes` and `cover_faces`
    in `Assets`, two panels cut alike and sewn together along their edge. `cover_flat` says where each node lay when they were cut. Both panels are
    laid out as seen from above, so a node of the seam has one place, and the triangles of the lower panel are turned (`mesh.turned`).
    The unloaded cloth does not depend on the filling: every edge has its flat length, but those of the seam (`mesh.seam` lists its nodes in
    order) are shorter by the share `Soft.gathered`. Without `cover_flat` it is the shape that is seen at t0. All of it is scaled by
    1 + `slack`, which is small then, −0.05 to 0.05, and below 0 holds the filling together.
    With `cover_shear` the cover is woven. Along each of its two yarns, x and y of `cover_flat`, it answers with `cover` · (l / (1 + `slack`) − 1)
    newtons per metre, pulled and pressed alike; between the yarns with `cover_shear` · sin a · cos a, both ways, where a is the angle by which they left
    the right angle. Pressed yarns fold the cloth, so its edges have to be fine enough for folds (13 mm; at 25 mm the seam of the first pillow lies 4 to
    7 px lower). The triangles along the seam have their gathered length there, not the flat one. As an energy it is `cover`/2 · (e_x² + e_y²) +
    `cover_shear`/2 · (y1 · y2)² per square metre of unloaded cloth, with e = l / (1 + `slack`) − 1 of each yarn, and y1 and y2 the two vectors that were
    their unit vectors. Another usual form, `cover_shear` · (1 − cos a), is the same for small angles; at 30 degrees ours pulls back 13 % less. For a
    test: a strip cut along a yarn has the stiffness `cover`, one cut at 45 degrees 4 / (2 / `cover` + 1 / `cover_shear`); 3000 and 45 N/m give 175.
    Without `cover_shear` the rule above holds: it pulls along its main directions, alike in all of them, and never pushes.
    The filling ends as far inside the cloth as the engines' contact between the two is thick, on the underside too, and the cloth is what lies on
    the table. Its weight is a part of the thing's mass, not an addition. `Rollout.cover` has the nodes of the cloth, in the order in which the engine
    got them even if it computes with finer ones, `Rollout.soft` those of the filling, and `Rollout.settings` the length of the edges.
    An engine that cannot do this refuses the scene.
- **`loss`** is the share of the work of one push that does not come back, not a time. An adapter that has only a damping time takes 0.05 times
  the length of the push for a loss of one half, and says so in `Rollout.settings`.
- **The drawn mesh** is finer than the body and hangs on its nodes, or on those of the cloth when the cover is loose. `outside` gives the nodes that
  count, in `Assets` at the start and in `Rollout` at any time, and `Rollout.surface(assets, id, t)` the vertices, for whoever draws or measures.
  `mesh.hang` makes the weights, once: they spread every vertex over many nodes, or a coarse body would show its facets. On a cloth it takes the
  places where the panels were cut, panel by panel. Followed places hang on the same nodes: `Assets.tie` ties them, `Tracks.ties` gives them back.
  `Rollout.drawn` is for an engine that solves the vertices one by one.
- **In a rollout** `Rollout.nodes(id, t)` gives the nodes at any time, in the order of the asset whatever the engine computes with;
  `soft[id][0]` is `Scene.soft0[id]` within 0.2 mm. They have a clock of their own, `Scene.soft_hz`: 60 per second for a thing
  that is let down slowly, 240 for one that falls and is stopped within 50 ms.
- **A rope** (`Rope`) is a strap in a hand. It keeps its length, or it is a rubber band: with `stretch` above 1 it pulls with
  (l − 1/l²) / (s − 1/s²) of the thing's weight, where s is `stretch`, l its length over its unstretched length, and `length` how long it is
  under the whole weight, as at t0. `Rope.pull` holds the law with its damping, and `Rope.reach` is its inverse. With a `width` it also resists
  turning: a flat band of width w that is l long and pulls with T newtons turns the body back with T w² / (12 l) newton metres per radian, about the line up
  to the hand (`Rope.twist`), because a twisted band lifts what hangs on it. `turn` is how far the body has to turn from its first state until the
  band is flat. An engine that does not apply this refuses a scene whose rope has a width (`only_simulated`). A loop counts as wider than its band: with its two strands a apart below and b above the moment is T a b / (4 l), that of
  a flat band √(3 a b) wide. Around a bar they are as far apart as the bar is thick. The hand lets its end down at a constant speed, slows down when the thing below
  carries part of the weight, and stops when the strap carries no more than `let_go` of it: speed · clip((pull / weight − let_go) / 0.15, 0, 1),
  where `pull` is its plain mean over the last 0.1 s and not a fading one (`Rope.pace`). A hand that also moves sideways does so with `drift`, until the thing first touches
  something. Before that the hand is an outside driver like any other: its upper end may follow the way that was measured (`path`), up to
  the last frame that the scene may look at. An engine asks `Rope.next` where the upper end goes. The rope pulls and never pushes, and nothing else holds the thing. It holds a rigid thing at a `point`
  of that thing's frame, a soft one by a `patch` of nodes. How a hand does this belongs to one take: `/ropes/<id>:let_go` and `:stretch`
  replace the scene's values and do not go to another take.
- **What a rope carries in the film** is a `Pull`. A rubber band that is let go gets wider, as its length to the power −0.48, so its width says
  how long it is and its length how hard it pulls. No picture shows a mass, so all of it is in shares of the body's weight: `share` is the rope's,
  `rest` what something else holds, which is more than what is missing while the body slows down. As long as nothing touches the body the rope
  carries everything; these `free` frames are the zero and say how far it is `stretch`ed. A reading rests on its own `frames` and on the free ones,
  on no others, so that a reader who may not look beyond a frame leaves out the readings that end later. Three of them read it: `scene.build`
  takes `stretch` and `length`; `sysid.soft` takes `rest` as a scale, in newtons by the mass in its parameters, and `lag`, what rubber keeps to itself
  while it gets shorter; `sysid.priors` takes the last `share` for `/ropes/<id>:let_go`, for by then the hand has come to a stop.
- A fit may move a thing as a `driver` along the way that was measured, to ask what a soft thing pushes back with:
  `Rollout.driver_force` is the sum of the contact forces on it. That is a question to the material, never a result: in what is judged,
  the thing is `dynamic`.
- **A hand that lays something down.** A patch of a soft thing that bears the id of a driver is held by it: its nodes move with it. With
  `/drivers/<id>:leads` above 0 that driver goes its own way only until what it holds first touches something. From then on the thing leads
  it sideways, at `leads` metres a second for every newton, while it goes on down at the pace of its way and slows down before it arrives.
  Without `leads` it goes its way like a machine. How a hand is led belongs to one take, and `evaluate.audit` names it.
- The rollout keeps both ends and the pull of every rope. `Rollout.at(rope id, t)` is the pose of the `drawn` asset with the same id: its
  mesh starts at the origin, where the rope holds the thing, and goes up along +z.

## Things that crumple

`Assets`, `Scene` and `Rollout` know things with a pose, or a few that bend. A car that runs into a wall is neither: every one of its nodes goes its own way.
Its types stand in `contract/crash.py`.

- **Two frames.** `Structure` is in the frame of its makers' files, in metres: +x ahead, +y to the left, +z up, tyres on z = 0. `Impact.T_world_car` puts the
  frame of its **body** into the world at the first touch, as it was filmed, nose up if it was. What was filmed of springs and tyres is `Impact.stance`: a
  measurement to compare an engine's settled car with.
- **Two clocks.** `Clip.t`, `Camera.t` and `Frames.t` are 0 in the first picture. `Course.t` is 0 at the first touch: the moment at which the foremost point,
  going on at its speed, reaches the face of the obstacle. Geometry finds it, never curves laid over each other. `Impact.touch_s` is that moment on the clock of
  the clip, and a picture taken at `t` shows `course.nodes(impact.since(t))`.
- **Before the touch** the car rolls towards the obstacle, `Impact.before(structure, t)`, or it is carried there on a platform and no wheel turns: `Impact.comes`.
  `Impact.rolled` is by how much its axles turn on their way. An engine begins a moment before the touch and a film earlier: `Course.with_run_up` puts rows before
  an engine's first one, with the car as the engine has it there.
- **A course may end before the film does**, because every hundredth of a second costs an engine minutes. After its last row nothing moves any more, so whoever
  draws or scores stops at `Course.t[-1]`.
- **Nothing after the touch comes from the film.** `crash.camera` reads pictures from before it. The engine gets `archive`, `structure` and `impact`, once.
- **Rows** of `Course.move` are those of `Structure.nodes`, of `strain` and `gone` those of `Structure.shells`; `Structure.node_ids` and `Part.id` are the numbers
  of the deck. `move` counts in steps of 0.1 mm and reaches 3.27 m.
- **A course says what it is of**: `Course.car` is the digest of the structure, `Course.told` what its engine was told, `Course.origin` in words who computed it and
  when. An engine needs hours and a camera is measured again and again, so a course that was computed before may be used: `crash.placed` moves it with
  `Course.into` into the world of the film, and refuses one of another car, obstacle, load, experiment or speed. The words go on with the pictures,
  `Frames.about`, to the last page of the film. Who rides in the car is a structure of its own with a course of its own, computed for the same impact, and
  is placed together with the car: `within`.
- **What a part looks like** is `Part.look`, by its makers' word for it; `Part.outside` is measured in depth pictures from 26 sides, windows open to the eye.
- **What the car weighs** is what its deck gives it, dummies and payload of the deck included. `Impact.load` is what comes on top until it weighs as much as the
  tested one. `Part.mass_kg` is that of the elements alone.
- **An experiment** is another `Impact`: speed, obstacle, `askew` for a car that does not go where its nose points, or `change`, such as `{"yield:front rails": 0.8}` for all parts of a group. `yield:steel` reaches
  every part whose card has the density and the stiffness of steel.
- **Signals** are `wall_force_x` in N on the obstacle, `accel:<sensor>:x` in m/s^2 along the axes of the sensor, which turn with the car,
  `energy:<kind>` in J and `added_mass` as a share, each with a clock of its own.
- **A course by a formula** says so: its engine is `mock@...` and `Course.made_up` is true. It is there for tests and for trying a picture out, and no score takes it
  for a result.
- **The skin** belongs to one structure and one course: where elements break it holds the surface before and after (`since`, `until`).
- **The riders** are a second `Structure` with a `Course` of its own, on the clock of their car's and in the same frames; `Course.told` is the same word for word.
  `riders.source["paint"]` names the paint of every part; `riders.skin` makes a group of each, and `riders.dress` adds their materials, `riders/<paint>`, to an
  appearance. Their weight is in the run of the car as mass that is fixed to it, so they do not push back on it a second time. Nothing of their motion comes from
  a film; what was chosen, and from where, stands in `riders/numbers.py`.

## `scene.xml` and who applies parameters

`scene.build` writes geometry only; an engine adapter turns parameters into its engine's physics.

- Body `<id>` is a child of `worldbody`; its frame is the asset frame. Dynamic: `<freejoint name="<id>"/>`. Static: no
  joint. Driver: no joint and `mocap="true"`, which only marks it.
- The ground is the plane geom `support` at z = 0. Corners of a table top are in `Scene.support`; an adapter that goes on with an
  endless plane says so in `Rollout.settings`.
- Soft things and ropes are not in it. An adapter builds them from `Scene.soft`, `soft0`, `cells` and `ropes`.
- `<inertial>` is written out for density 1000: mass = 1000 × `Asset.volume`, inertia = mass × `Asset.inertia`.
- A box is one `box` geom with its full outer size; `user="<radius>"` holds the rounding of its edges in metres. The rounding
  decides when a block tips (sharp blocks fall up to a frame later), so an adapter must honour it: in MuJoCo the box smaller by
  the radius on every side with the radius as contact margin (the same solid in one shape, all twelve edges round, three times
  as fast as boxes and capsules), or the convex hull of the rounded box. Never a sharp box.
- No friction, `solref`, contact pair or solver option.
- The adapter moves a driver along `driver_*` **and gives the solver its velocity**. In MuJoCo a mocap body counts as
  standing still; use a heavy free body whose `qpos` and `qvel` are set before every step.
- An adapter calls `contract.only_simulated` with the names it computes with: what it would pass over in silence is refused (`not_simulated`).
- `PARAMETERS` is the closed list. A pair value is the coefficient the contact really has, so there is no combination rule
  (in MuJoCo: explicit `<pair>`s). `rolling` is a length: the contact holds back the turning of one thing on the other, about every
  axis that lies in the surface, with `rolling` times its normal force. A ball of radius r that rolls at speed v stops after 0.7 v² r / (g · `rolling`).
  The world stands level on its table: when that leans, `lean_x` and `lean_y` say which way gravity pulls instead. The adapter refuses an unknown name, a touching pair without friction, and a contact
  value fitted for another engine.
- Start offsets (`dx`, `dy`, `dyaw`), driver delays, how a hand is led and the hands on the ropes belong to one take: the fit needs them, because an
  error of the start would otherwise end up in friction. `contract.placed(scene, values)` applies them for every engine;
  `Params.shared()` is what may be used on another take. Sizes and rounding are not parameters: a wrong one goes back to `register`.
- The settings an adapter ships with must keep the domino scene inside the overlap gate; the speed is measured with exactly
  those settings.

`load_engine(name, scene, params).run(candidates)` is the one call that the final rollout, the fit and the speed test
share: one rollout per candidate, all from the scene's first state, with the scene loaded once.

## Modules, images, stage

- A module is a function `(Job) -> None` registered with `@module` in `src/real2sim/<area>/modules.py` (areas may nest:
  `engines/mujoco/modules.py`). It reads its inputs and params, writes its outputs, notes numbers with `job.note`. Heavy
  imports go inside the function. `uses=("engines.{engine}",)` names other areas whose code decides the result, so that
  the cache knows. `reads=("id", "prompt")` names the keys of the recipe's objects that it looks at. It is handed no others, so a new number
  that only one step needs, such as how a pillow is sewn, does not make the others run again.
- Some licences reach the results of a program. A module that uses such a one notes it, `job.note(terms="...")`. The runner hands it on to everything
  that is made from the result: `terms` of each step in `run.json`, `note.json` on the stage, and the last lines of `r2s run`.
- `Runtime` says where it runs. Third-party stacks live in the area's own container image, `src/real2sim/<area>/image.py`,
  never in the host environment. An image needs NumPy 2.2 or newer: before that `np.savez_compressed` takes `allow_pickle=False` for one more array, and
  nobody can load the artifact. `job.map(fn, items)` splits work over containers; `items=Runtime(...)` gives those a runtime of their own, and the step's
  `timeout_s` covers the whole map, their start included. A step with a limit reads in `$R2S_ENDS_AT` when it will be stopped, in s since 1970, and one that
  computes for hours hands out what it has before that.
- Steps are cached by module code, the contract, the areas in `uses`, params, seed and input content.
- A recipe step names its inputs when more than one earlier step makes that type; the runner refuses to guess.
- Areas hand real results to each other through `runs/stage/<clip>/<type>/<NNN>/`; `LATEST` names the newest. A stage
  artifact is replaced by a new number, never edited. What becomes known about it later, such as a licence that nobody had noted, goes into
  `LATER.json` beside the numbers (`r2s stage later`); `terms` there bind everything that was made from it, too.
- A field that is added to the contract later is left out of the file while it holds its default (`artifacts._later`): what does
  not need it stays as it was, and older code still reads it.
  Publish with `made_from`: name the camera, assets and poses it was made from. Of things solved together, publish the
  camera first and name it for the others. A recipe that takes things which do not belong together is refused; newer assets
  or poses may stand in for the ones they were made from, a new camera never.
- Areas may import each other's public functions (the look fit calls the renderer's `layers`), never each other's files.
- Test a module in process with `real2sim.contract.call(module, inputs, out_dir, params)`; true inputs come from the
  fixtures in `tests/conftest.py`.
