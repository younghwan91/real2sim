"""Runs inside Blender and draws what `cycles.py` asks for. Needs only what Blender brings: bpy, numpy, OpenImageIO.

    blender -b --factory-startup --python inside.py -- <file descriptor for the answers>

One request per line on stdin, one answer per line, both JSON; arrays travel as files. `scene` replaces the whole scene,
`paint` the materials of some of its parts, `lamps` all light, `draw` renders. The things and the surfaces that the plate
shows are two collections, and each picture is a view layer that treats them in its own way:

    things    the things over nothing: the surfaces hide them, light them and stay transparent themselves
    with      the surfaces, lit and mirrored with the things, which are holes for the camera
    without   the surfaces alone
    whole     all of it as one picture, over nothing
"""

from __future__ import annotations

import json
import os
import sys
import time

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Matrix

FRAME = 10  # the shutter opens half a Blender frame before this one and closes half a frame after it
FLAKE = 0.0025  # m, of paint that comes off a bent sheet
RATE = 24  # Blender frames a second, in which Cycles counts the attribute `velocity`
LIGHT = ("Diffuse Direct", "Diffuse Indirect", "Diffuse Color", "Glossy Direct", "Glossy Indirect", "Glossy Color")
BRIGHTEST = 10.0  # the most that one ray may bring by way of two surfaces when it has to be quick; white paper is 1
NEAR = 1e-3  # m before the projector: of what is nearer or behind it, a place would have a number too large to look up
projector: dict = {}  # the camera through which pictures are thrown onto the surfaces, see `_picture`


def start() -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    scene = bpy.context.scene
    render, cycles, image = scene.render, scene.cycles, scene.render.image_settings
    render.engine = "CYCLES"
    render.film_transparent = True
    render.use_persistent_data = True
    render.use_compositing = render.use_sequencer = False
    render.motion_blur_shutter, render.motion_blur_position = 1.0, "CENTER"
    render.fps, render.fps_base = RATE, 1.0
    image.media_type = "MULTI_LAYER_IMAGE"
    image.file_format, image.color_depth, image.exr_codec = "OPEN_EXR_MULTILAYER", "32", "NONE"
    cycles.pixel_filter_type = "BOX"  # a pixel is the mean over its area; the lens comes later, in `look.finish`
    cycles.use_adaptive_sampling = False
    cycles.use_animated_seed = False
    cycles.max_bounces = cycles.diffuse_bounces = cycles.glossy_bounces = 8
    cycles.transparent_max_bounces = 24  # one looks through a car's windows, both sheets of each, and through its lamps
    cycles.sample_clamp_direct = 0.0
    cycles.denoiser = "OPENIMAGEDENOISE"
    things, surfaces = (bpy.data.collections.new(name) for name in ("things", "surfaces"))
    for collection in (things, surfaces):
        scene.collection.children.link(collection)
    first = scene.view_layers[0]
    first.name = "things"
    for layer in (first, *(scene.view_layers.new(name) for name in ("with", "without", "whole"))):
        inside = layer.layer_collection.children
        inside["surfaces"].holdout = layer.name == "things"
        inside["things"].holdout = layer.name == "with"
        inside["things"].exclude = layer.name == "without"
        layer.cycles.use_denoising = layer.name in ("things", "whole")
        if layer.name in ("with", "without"):
            layer.use_pass_normal = layer.use_pass_emit = layer.use_pass_object_index = layer.name == "without"
            for name in LIGHT:
                setattr(layer, "use_pass_" + name.lower().replace(" ", "_"), True)
    return {"blender": bpy.app.version_string, "device": _device(scene)}


def _device(scene) -> str:
    preferences = bpy.context.preferences.addons["cycles"].preferences
    try:
        preferences.compute_device_type = "CUDA"
        preferences.refresh_devices()
        gpus = [d for d in preferences.get_devices_for_type("CUDA") if d.type == "CUDA"]
    except TypeError:  # a machine without the driver does not offer CUDA
        gpus = []
    for d in preferences.devices:
        d.use = d.type == "CUDA"
    scene.cycles.device = "GPU" if gpus else "CPU"
    scene.cycles.denoising_use_gpu = bool(gpus)
    return gpus[0].name if gpus else "CPU"


# --- the scene ---------------------------------------------------------------------------------------


def build(camera: dict, plate: dict, parts: list, lamps: list) -> dict:
    """`parts`: {name, body, mesh (npz), plate: whether the plate shows it, soft, material}. Parts of one body move together. A part of
    many materials has a list of them, and its mesh says which face has which. `plate`: the camera that saw the plate, {size, K, T, dist}."""
    scene = bpy.context.scene
    projector.update(plate, same=all(plate[k] == camera[k] for k in ("size", "K", "T", "dist")))
    for data in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.cameras,
                 bpy.data.lights, bpy.data.worlds, bpy.data.actions):  # fmt: skip
        for item in list(data):
            data.remove(item)
    _camera(scene, camera)
    for part in parts:
        item = bpy.data.objects.new(part["name"], _mesh(part["name"], np.load(part["mesh"])))
        item["body"] = part["body"]
        item.rotation_mode = "QUATERNION"
        item.cycles.motion_steps = 5  # 33 poses while the shutter is open
        if part["soft"]:  # Cycles only looks for other shapes of a mesh when a modifier can change it
            cache = item.modifiers.new("bend", "MESH_CACHE")
            cache.cache_format, cache.play_mode, cache.time_mode = "PC2", "CUSTOM", "FRAME"
            cache.interpolation, cache.deform_mode = "LINEAR", "OVERWRITE"
            cache.forward_axis, cache.up_axis = "POS_Y", "POS_Z"  # as they are
        group = bpy.data.collections["surfaces" if part["plate"] else "things"].objects
        group.link(item)
        item.pass_index = len(group)
    paint({part["name"]: part["material"] for part in parts})
    light(lamps)
    return {}


def _camera(scene, camera: dict) -> None:
    width, height = camera["size"]
    K, T = np.array(camera["K"]), np.array(camera["T"])
    data = bpy.data.cameras.new("camera")
    data.sensor_fit, data.sensor_width = "HORIZONTAL", 36.0
    data.lens = K[0, 0] * data.sensor_width / width
    data.shift_x, data.shift_y = (width / 2 - K[0, 2]) / width, (K[1, 2] - height / 2) * K[0, 0] / K[1, 1] / width
    data.clip_start, data.clip_end = 1e-3, 1e3
    data["has_lens"] = bool(camera["focus_m"])
    if camera["focus_m"]:
        data.dof.focus_distance = camera["focus_m"]
        data.dof.aperture_fstop = data.lens / 1000 / camera["aperture_m"]
    item = bpy.data.objects.new("camera", data)
    scene.collection.objects.link(item)
    scene.camera = item
    T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])  # OpenCV looks along +z with y down, Blender along -z, y up
    item.matrix_world = Matrix(T.tolist())
    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = width, height, 100
    if camera["bend"]:
        _bent(data, camera["bend"], K[0, 0] * data.sensor_width / width)
        data.shift_y *= width / height  # here Blender counts it in heights of the picture
    ratio = K[0, 0] / K[1, 1]  # not square pixels: Blender wants both aspects >= 1
    render.pixel_aspect_x, render.pixel_aspect_y = max(1.0, 1 / ratio), max(1.0, ratio)
    share = camera["shutter_share"]
    render.use_motion_blur = share is not None
    scene.cycles.rolling_shutter_type = "NONE" if share in (None, 1.0) else "TOP"
    scene.cycles.rolling_shutter_duration = share or 0.0


def _bent(data, bend: list, focal_mm: float) -> None:
    """A lens that draws straight lines bent. A ray that lands the share r of the focal length beside the axis came in at the angle
    bend[0] r + bend[1] r^2 + ..., in rad."""
    data.type, data.panorama_type, data.fisheye_fov = "PANO", "FISHEYE_LENS_POLYNOMIAL", np.pi
    for power, share in enumerate([0.0, *bend]):
        setattr(data, f"fisheye_polynomial_k{power}", -share / focal_mm**power)


def _mesh(name: str, arrays) -> bpy.types.Mesh:
    """`vertices` (V, 3) and `faces` (F, 3), or (F, 4) where a triangle repeats its last corner. With `normals`, one for each corner of
    a triangle, or smooth: everywhere, or but for the edges that are bent by more than `crease` rad. `index` (F,): the material."""
    mesh = bpy.data.meshes.new(name)
    faces = arrays["faces"]
    real = np.ones(faces.shape, bool)
    real[:, 3:] = faces[:, 3:] != faces[:, 2:3]
    count = real.sum(1)
    mesh.vertices.add(len(arrays["vertices"]))
    mesh.vertices.foreach_set("co", arrays["vertices"].astype(np.float32).ravel())
    mesh.loops.add(int(count.sum()))
    mesh.loops.foreach_set("vertex_index", faces[real].astype(np.int32))
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", (np.cumsum(count) - count).astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    if "index" in arrays:
        mesh.polygons.foreach_set("material_index", arrays["index"].astype(np.int32))
    if "uv" in arrays:
        mesh.uv_layers.new(name="uv").data.foreach_set("uv", arrays["uv"].astype(np.float32).ravel())
    mesh.update(calc_edges=True)
    if "normals" in arrays:
        mesh.normals_split_custom_set(arrays["normals"].reshape(-1, 3))
    elif "crease" in arrays:
        mesh.set_sharp_from_angle(angle=float(arrays["crease"]))
    if "rest" in arrays:
        _attribute(mesh, "rest", "FLOAT_VECTOR", "POINT").foreach_set(
            "vector", arrays["rest"].astype(np.float32).ravel()
        )
    return mesh


# --- materials and lamps -----------------------------------------------------------------------------


def paint(materials: dict) -> dict:
    """{part: material, or a list of them}."""
    for name, given in materials.items():
        slots = bpy.data.objects[name].data.materials
        for number, m in enumerate(given if isinstance(given, list) else [given]):
            made = _material(f"{name}:{number}", m)
            if number < len(slots):
                old, slots[number] = slots[number], made
                bpy.data.materials.remove(old)
            else:
                slots.append(made)
    return {}


def _material(name: str, m: dict):
    """It looks as `_surface` says; another material `inner` on the back of the sheet, and another one `worn` where the first has come off."""
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    tree = made.node_tree
    tree.nodes.clear()
    shader = _surface(tree, made, m)
    if "inner" in m:
        back = tree.nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"]
        shader = _shader(tree, "MixShader", back, shader.outputs[0], _surface(tree, made, m["inner"]).outputs[0])
    if "worn" in m:
        shader = _shader(
            tree, "MixShader", _flaked(tree), shader.outputs[0], _surface(tree, made, m["worn"]).outputs[0]
        )
    tree.links.new(shader.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return made


def _flaked(tree):
    """1 on the flakes that have come off: each has a strength of its own, and `wear` has passed it."""
    wear, rest, flakes = (tree.nodes.new("ShaderNode" + kind) for kind in ("Attribute", "Attribute", "TexVoronoi"))
    wear.attribute_name, rest.attribute_name = "wear", "rest"
    flakes.inputs["Scale"].default_value = 1 / FLAKE
    tree.links.new(rest.outputs["Vector"], flakes.inputs["Vector"])
    strength = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(flakes.outputs["Color"], strength.inputs["Color"])
    return _node(tree, "Math", "GREATER_THAN", wear.outputs["Fac"], strength.outputs[0]).outputs[0]


def _surface(tree, made, m: dict):
    """It has a `base_color`, a `texture` on its mesh, a `scale` of colours for the attribute `value` of its faces, or the pictures
    `color`, `shine` and `rest` thrown onto it. One that `glows` has that look only for the camera; to everything else it gives off the
    light of the picture `glows` times `strength`. What is `clear` lets light straight through; `cover` is how much of a ghost is there."""
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    for key, value in (("Roughness", m["roughness"]), ("IOR", m["ior"]), ("Metallic", m["metallic"]), ("Coat Weight", m["coat"]),
                       ("Coat Roughness", m["coat_roughness"]), ("Alpha", m.get("cover", 1.0))):  # fmt: skip
        shader.inputs[key].default_value = value
    if m.get("glow"):
        shader.inputs["Emission Color"].default_value = (*m["glow"], 1.0)
        shader.inputs["Emission Strength"].default_value = 1.0
    if "texture" in m:
        texture = tree.nodes.new("ShaderNodeTexImage")
        texture.image = bpy.data.images.load(m["texture"], check_existing=True)
        texture.image.colorspace_settings.name = "sRGB"
        tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
        if "own" in m:
            own = tree.nodes.new("ShaderNodeTexImage")
            own.image = bpy.data.images.load(m["own"], check_existing=True)
            own.image.colorspace_settings.name = "sRGB"
            tree.links.new(own.outputs["Color"], shader.inputs["Emission Color"])
            shader.inputs["Emission Strength"].default_value = 1.0
            made.cycles.emission_sampling = "NONE"  # far too weak to be worth rays of its own
    elif "scale" in m:
        tree.links.new(_on_scale(tree, m["scale"]), shader.inputs["Base Color"])
    elif "color" not in m:
        shader.inputs["Base Color"].default_value = (*m["base_color"], 1.0)
    if m.get("through"):
        shader = _thin(tree, shader, m["through"])
    where = _seen_at(tree) if "color" in m or "glows" in m else None
    if "color" in m:
        shader = _painted(tree, shader, m, where)
        made.cycles.emission_sampling = "AUTO" if "glows" in m else "NONE"  # `rest` is not worth rays of its own
    if "glows" in m:
        shader = _glowing(tree, shader, m, where)
    return _clear(tree, m) if m.get("clear") else shader


def _thin(tree, shader, share: float):
    """The same as cloth or paper: this share of the light comes out on the other side."""
    color = shader.inputs["Base Color"]
    beyond = _shader(tree, "BsdfTranslucent", color.links[0].from_socket if color.is_linked else color.default_value[:])
    return _shader(tree, "MixShader", share, shader.outputs[0], beyond.outputs[0])


def _on_scale(tree, scale: list):
    """The colour that `scale`, [[place 0..1, [r, g, b]], ...], has for the attribute `value`."""
    value, ramp = tree.nodes.new("ShaderNodeAttribute"), tree.nodes.new("ShaderNodeValToRGB")
    value.attribute_name = "value"
    marks = ramp.color_ramp.elements
    while len(marks) < len(scale):
        marks.new(1.0)
    for mark, (place, color) in zip(marks, scale):
        mark.position, mark.color = place, (*color, 1.0)
    tree.links.new(value.outputs["Fac"], ramp.inputs["Fac"])
    return ramp.outputs["Color"]


def _clear(tree, m: dict):
    """A thin pane: it does not bend rays, and both of its faces mirror, together 2 F / (1 + F)."""
    back, ior = tree.nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"], m["ior"]
    # Seen from behind a surface the Fresnel node turns the ratio round. So do we, because a pane is alike from both sides
    turned = _node(tree, "Math", "MULTIPLY_ADD", back, 1 / ior - ior, ior)
    fresnel = tree.nodes.new("ShaderNodeFresnel")
    tree.links.new(turned.outputs[0], fresnel.inputs["IOR"])
    once = fresnel.outputs[0]
    twice, all_ = (_node(tree, "Math", kind, once, x).outputs[0] for kind, x in (("MULTIPLY", 2.0), ("ADD", 1.0)))
    through, mirror = tree.nodes.new("ShaderNodeBsdfTransparent"), tree.nodes.new("ShaderNodeBsdfAnisotropic")
    through.inputs["Color"].default_value = (*m["clear"], 1.0)
    mirror.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    mirror.inputs["Roughness"].default_value = m["roughness"]
    share = _node(tree, "Math", "MULTIPLY", _node(tree, "Math", "DIVIDE", twice, all_).outputs[0], m.get("cover", 1.0))
    return _shader(tree, "MixShader", share.outputs[0], through.outputs[0], mirror.outputs[0])


def _painted(tree, shader, m: dict, where):
    """`shader` in the colour of the picture `color`, with `shine` times the light it mirrors, and giving off the light `rest`."""
    color = _picture(tree, m["color"], where)
    matte = _shader(tree, "BsdfDiffuse", color)
    tree.links.new(color, shader.inputs["Base Color"])
    mixed = _shader(tree, "MixShader", _picture(tree, m["shine"], where), matte.outputs[0], shader.outputs[0])
    return _shader(
        tree, "AddShader", mixed.outputs[0], _shader(tree, "Emission", _picture(tree, m["rest"], where)).outputs[0]
    )


def _glowing(tree, surface, m: dict, where):
    """`surface` for the rays of the camera, a glow for all others."""
    light = _node(tree, "VectorMath", "MULTIPLY", _picture(tree, m["glows"], where), m["strength"]).outputs["Vector"]
    glow = _shader(tree, "Emission", light)
    glow.name = "glow"
    seen = tree.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
    return _shader(tree, "MixShader", seen, glow.outputs[0], surface.outputs[0])


def _seen_at(tree):
    """Where the `projector` sees the point, as the place in its picture; beside the projector and behind it, some place beyond the border."""
    rows, K, size = np.linalg.inv(projector["T"])[:3], np.array(projector["K"]), projector["size"]
    math = lambda kind, *inputs: _node(tree, "Math", kind, *inputs).outputs[0]
    place = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    x, y, z = (math("ADD", _node(tree, "VectorMath", "DOT_PRODUCT", place, row[:3]).outputs["Value"], row[3])
               for row in rows)  # fmt: skip
    ahead = math("MAXIMUM", z, NEAR)
    sides = [math("DIVIDE", side, ahead) for side in (x, y)]
    if any(projector["dist"]):  # the first, second and third power of the squared distance from the axis
        far = math("ADD", *(math("MULTIPLY", side, side) for side in sides))
        far = math("MINIMUM", far, projector["reach"] ** 2)
        k1, k2, k3 = projector["dist"]
        bend = math("MULTIPLY_ADD", math("MULTIPLY_ADD", math("MULTIPLY_ADD", far, k3, k2), far, k1), far, 1.0)
        sides = [math("MULTIPLY", side, bend) for side in sides]
    where = tree.nodes.new("ShaderNodeCombineXYZ")
    for axis, (side, way) in enumerate(zip(sides, (1, -1))):  # Blender counts the rows of a picture from below
        at = way * K[axis, 2] / size[axis] + (way < 0)
        tree.links.new(math("MULTIPLY_ADD", side, way * K[axis, axis] / size[axis], at), where.inputs[axis])
    return where.outputs[0]


def _picture(tree, path: str, where):
    """The colour of a picture at `where`; beyond its border the border goes on. Drawn through the projector itself, each
    pixel gets exactly its own colour."""
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image, texture.extension = _linear(path), "EXTEND"
    texture.interpolation = "Closest" if projector["same"] else "Linear"
    tree.links.new(where, texture.inputs["Vector"])
    return texture.outputs["Color"]


def _shader(tree, kind: str, *inputs):
    return _fed(tree, tree.nodes.new("ShaderNode" + kind), inputs)


def _node(tree, kind: str, operation: str, *inputs):
    """A Math or VectorMath node."""
    node = tree.nodes.new("ShaderNode" + kind)
    node.operation = operation
    return _fed(tree, node, inputs)


def _fed(tree, node, inputs: tuple):
    """Each input is a value or the output of another node."""
    for socket, given in zip(node.inputs, inputs):
        if isinstance(given, bpy.types.NodeSocket):
            tree.links.new(given, socket)
        else:
            socket.default_value = given
    return node


def _linear(path: str):
    """An array (H, W, 3) or (H, W) of linear values, which Blender takes as an EXR file."""
    exr = path.removesuffix(".npy") + ".exr"
    if not os.path.exists(exr):
        pixels = np.load(path)
        height, width = pixels.shape[:2]
        pixels = np.ascontiguousarray(
            np.broadcast_to(pixels.reshape(height, width, -1), (height, width, 3)), np.float32
        )
        file = oiio.ImageOutput.create(exr)
        file.open(exr, oiio.ImageSpec(width, height, 3, oiio.FLOAT))
        file.write_image(pixels)
        file.close()
    return bpy.data.images.load(exr, check_existing=True)


def light(lamps: list, glow: float = 1.0) -> dict:
    """[{kind, radiance, pos, quat, size, picture, seen}], as `contract.Light`; one that is `seen` stands in the picture itself. What is
    not in the list is dark. `glow` is a factor on the light of all parts that glow."""
    scene = bpy.context.scene
    for made in bpy.data.materials:
        if "glow" in made.node_tree.nodes:
            made.node_tree.nodes["glow"].inputs["Strength"].default_value = glow
    for data in list(bpy.data.lights):
        bpy.data.lights.remove(data)
    _sky(scene, [lamp for lamp in lamps if lamp["kind"] == "world"])
    for number, lamp in enumerate(lamps):
        radiance = np.array(lamp["radiance"], float)
        peak = radiance.max()
        if lamp["kind"] == "world" or peak <= 0:
            continue
        data = bpy.data.lights.new(f"lamp{number}", lamp["kind"].upper())
        if lamp["kind"] == "area":
            data.shape = "RECTANGLE"
            data.size, data.size_y = lamp["size"]
            data.energy = peak * np.pi * data.size * data.size_y  # Cycles: radiance = power / (pi area)
        else:
            data.angle = lamp["size"][0]
            data.energy = peak * np.pi * np.sin(data.angle / 2) ** 2  # light on a surface that faces the sun
        data.color = radiance / peak
        if lamp["picture"]:
            _pictured(data, lamp["picture"])
        item = bpy.data.objects.new(data.name, data)
        item.location, item.rotation_mode = lamp["pos"], "QUATERNION"
        item.rotation_quaternion = lamp["quat"]
        item.visible_camera = lamp.get("seen", False)
        scene.collection.objects.link(item)
    return {}


def _sky(scene, lamps: list) -> None:
    """The light from all around: the sum of these, each with its picture if it has one."""
    if scene.world is None:
        scene.world = bpy.data.worlds.new("world")
        scene.world.use_nodes = True
    tree = scene.world.node_tree
    tree.nodes.clear()
    shader = _shader(tree, "Background")
    shader.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    for lamp in lamps:
        one = _shader(tree, "Background")
        one.inputs["Color"].default_value = (*lamp["radiance"], 1.0)
        if lamp["picture"]:
            around = tree.nodes.new("ShaderNodeTexEnvironment")
            around.image = _linear(lamp["picture"])
            turn = tree.nodes.new("ShaderNodeMapping")  # Blender has +X in the middle column
            turn.inputs["Rotation"].default_value[2] = -np.pi / 2
            tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"], turn.inputs["Vector"])
            tree.links.new(turn.outputs["Vector"], around.inputs["Vector"])
            lit = _node(tree, "VectorMath", "MULTIPLY", around.outputs["Color"], lamp["radiance"]).outputs["Vector"]
            tree.links.new(lit, one.inputs["Color"])
        shader = _shader(tree, "AddShader", shader.outputs[0], one.outputs[0])
    tree.links.new(shader.outputs[0], tree.nodes.new("ShaderNodeOutputWorld").inputs["Surface"])


def _pictured(data, path: str) -> None:
    """An area lamp that shines from place to place as its picture says."""
    data.use_nodes = True
    tree = data.node_tree
    tree.nodes.clear()
    picture, emission = tree.nodes.new("ShaderNodeTexImage"), tree.nodes.new("ShaderNodeEmission")
    picture.image, picture.extension = _linear(path), "EXTEND"
    tree.links.new(tree.nodes.new("ShaderNodeNewGeometry").outputs["Parametric"], picture.inputs["Vector"])
    tree.links.new(picture.outputs["Color"], emission.inputs["Color"])
    emission.inputs["Strength"].default_value = 1.0
    tree.links.new(emission.outputs[0], tree.nodes.new("ShaderNodeOutputLight").inputs["Surface"])


# --- pictures ----------------------------------------------------------------------------------------


def draw(
    out: str,
    samples: dict,
    crop: list,
    seed: int,
    poses: dict,
    bends: dict,
    moves: dict,
    pinhole: bool = False,
    quick: bool = False,
) -> dict:
    """`samples` {view layer: rays per pixel}. `poses` {body: [positions, quaternions]}, one pose or as many as fit evenly between shutter
    opening and closing. `bends` {part of a soft body: [its places as a PC2 file, number of moments]}, likewise. `moves` {part: file}, see
    `_move`, for what goes straight while the shutter is open. What is in none of them is not drawn.
    `pinhole`: without the blur of the lens. `quick`: the denoiser takes a third of its time and is about one level off, and no single ray
    may be so bright that it leaves a speck. Writes `out`.npz with the arrays of `crop` = [x0, y0, x1, y1]."""
    began = time.perf_counter()
    scene = bpy.context.scene
    scene.cycles.samples, scene.cycles.seed = max(samples.values()), seed
    scene.cycles.sample_clamp_indirect = BRIGHTEST if quick else 0.0  # Blender by itself has a limit
    scene.cycles.denoising_quality, scene.cycles.denoising_prefilter = (
        ("FAST", "FAST") if quick else ("HIGH", "ACCURATE")
    )
    camera = scene.camera.data
    camera.dof.use_dof = camera["has_lens"] and not pinhole
    for item in (*bpy.data.collections["things"].objects, *bpy.data.collections["surfaces"].objects):
        item.hide_render = item["body"] not in poses and item.name not in bends and item.name not in moves
        if item.name in moves:
            _move(item, np.load(moves[item.name]))
        elif item.name in bends:
            _bend(item, *bends[item.name])
        elif not item.hide_render:
            _place(item, *poses[item["body"]])
    for layer in scene.view_layers:
        layer.use = layer.name in samples
        layer.samples = samples.get(layer.name, 0)
    render = scene.render
    width, height = render.resolution_x, render.resolution_y
    render.use_border = render.use_crop_to_border = True
    # Blender counts whole pixels up to a border that it keeps in 32 bits: a quarter of a pixel more, and none is lost
    render.border_min_x, render.border_max_x = ((x + 0.25) / width for x in (crop[0], crop[2]))
    render.border_min_y, render.border_max_y = ((height - y + 0.25) / height for y in (crop[3], crop[1]))
    scene.frame_set(FRAME)
    render.filepath = out + ".exr"
    bpy.ops.render.render(write_still=True)
    drawn = time.perf_counter()
    size = [crop[2] - crop[0], crop[3] - crop[1]]
    arrays = _read(out + ".exr", size)
    os.remove(out + ".exr")
    np.savez(out + ".npz", **arrays)
    return {"render_s": round(drawn - began, 3), "read_s": round(time.perf_counter() - drawn, 3)}


def _place(item, positions: list, quaternions: list) -> None:
    item.animation_data_clear()
    item.location, item.rotation_quaternion = positions[0], quaternions[0]
    if len(positions) == 1:
        return
    before = np.array(quaternions[0])
    for k, (position, quaternion) in enumerate(zip(positions, quaternions)):
        quaternion = np.array(quaternion) * (1 if np.dot(quaternion, before) >= 0 else -1)
        before = quaternion
        item.location, item.rotation_quaternion = position, quaternion
        frame = FRAME - 0.5 + k / (len(positions) - 1)
        item.keyframe_insert("location", frame=frame)
        item.keyframe_insert("rotation_quaternion", frame=frame)


def _move(item, arrays) -> None:
    """`places` (V, 3) m at the middle of the exposure, `way` (V, 3) m from the opening of the shutter to its closing, and what else has
    changed: `faces`, as `_mesh` had them, for those that are not there any more all corners in one; `value` (F,) for `scale`, `wear` (V,)
    for paint that comes off, `normals` (V, 3) to shade it with, when they are not those of the places."""
    mesh = item.data
    mesh.attributes["position"].data.foreach_set("vector", arrays["places"].ravel())
    _attribute(mesh, "velocity", "FLOAT_VECTOR", "POINT").foreach_set("vector", (RATE * arrays["way"]).ravel())
    if "faces" in arrays:
        mesh.loops.foreach_set("vertex_index", arrays["faces"])
    if "normals" in arrays:
        _attribute(mesh, "custom_normal", "FLOAT_VECTOR", "POINT").foreach_set("vector", arrays["normals"].ravel())
    for name, domain in (("value", "FACE"), ("wear", "POINT")):
        if name in arrays:
            _attribute(mesh, name, "FLOAT", domain).foreach_set("value", arrays[name])
    mesh.update()


def _attribute(mesh, name: str, kind: str, domain: str):
    return (mesh.attributes.get(name) or mesh.attributes.new(name, kind, domain)).data


def _bend(item, path: str, moments: int) -> None:
    item.animation_data_clear()
    cache = item.modifiers["bend"]
    cache.filepath, cache.eval_frame = path, 0.0
    item.cycles.use_deform_motion = moments > 1
    if moments > 1:
        item.cycles.motion_steps = (moments - 1).bit_length() - 1  # Cycles takes 2 ** steps + 1 moments
        for k in range(moments):  # one key for each, or the curve between two of them would decide what comes when
            cache.eval_frame = k
            cache.keyframe_insert("eval_frame", frame=FRAME - 0.5 + k / (moments - 1))


def _read(path: str, size: list) -> dict:
    """{`<view layer>/<pass>`: (H, W, C)} of a multilayer EXR file."""
    found: dict[str, dict[str, np.ndarray]] = {}
    count = oiio.ImageBuf(path).nsubimages
    for number in range(count):
        part = oiio.ImageBuf(path, number, 0)
        spec = part.spec()
        if [spec.width, spec.height] != size:
            raise RuntimeError(f"the picture is {spec.width} x {spec.height}, asked for {size}")
        pixels = np.asarray(part.get_pixels(oiio.FLOAT)).reshape(spec.height, spec.width, spec.nchannels)
        for index, channel in enumerate(spec.channelnames):
            name, _, letter = channel.rpartition(".")
            layer, _, kind = name.partition(".")
            if "Noisy" not in kind and "Denoising" not in kind:
                found.setdefault(f"{layer}/{kind}", {})[letter] = pixels[..., index]
    order = {name: "RGBA" if name.endswith("/Combined") else "RGBXYZ" for name in found}
    return {name: np.stack([found[name][c] for c in order[name] if c in found[name]], -1) for name in found}


def main() -> None:
    answers = os.fdopen(int(sys.argv[sys.argv.index("--") + 1]), "w")
    print(json.dumps(start()), file=answers, flush=True)
    calls = {"scene": build, "paint": paint, "lamps": light, "draw": draw}
    for line in sys.stdin:
        request = json.loads(line)
        print(json.dumps(calls[request.pop("do")](**request)), file=answers, flush=True)


main()
