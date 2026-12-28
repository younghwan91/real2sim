"""Runs inside Blender and draws what `cycles.py` asks for. Needs only what Blender brings: bpy, numpy, OpenImageIO.

    blender -b --factory-startup --python inside.py -- <file descriptor for the answers>

One request per line on stdin, one answer per line, both JSON; arrays travel as files. `scene` replaces the whole scene,
`paint` the materials of some of its parts, `lamps` all light, `draw` renders. The things and the surfaces that the plate
shows are two collections, and each picture is a view layer that treats them in its own way:

    things    the things over nothing: the surfaces hide them, light them and stay transparent themselves
    with      the surfaces, lit and mirrored with the things, which are holes for the camera
    without   the surfaces alone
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
LIGHT = ("Diffuse Direct", "Diffuse Indirect", "Diffuse Color", "Glossy Direct", "Glossy Indirect", "Glossy Color")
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
    image.media_type = "MULTI_LAYER_IMAGE"
    image.file_format, image.color_depth, image.exr_codec = "OPEN_EXR_MULTILAYER", "32", "NONE"
    cycles.pixel_filter_type = "BOX"  # a pixel is the mean over its area; the lens comes later, in `look.finish`
    cycles.use_adaptive_sampling = False
    cycles.use_animated_seed = False
    cycles.max_bounces = cycles.diffuse_bounces = cycles.glossy_bounces = 8
    cycles.sample_clamp_direct = cycles.sample_clamp_indirect = 0.0
    cycles.denoiser = "OPENIMAGEDENOISE"
    things, surfaces = (bpy.data.collections.new(name) for name in ("things", "surfaces"))
    for collection in (things, surfaces):
        scene.collection.children.link(collection)
    first = scene.view_layers[0]
    first.name = "things"
    for layer in (first, scene.view_layers.new("with"), scene.view_layers.new("without")):
        inside = layer.layer_collection.children
        inside["surfaces"].holdout = layer.name == "things"
        inside["things"].holdout = layer.name == "with"
        inside["things"].exclude = layer.name == "without"
        layer.cycles.use_denoising = layer.name == "things"
        if layer.name != "things":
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
    """`parts`: {name, body, mesh (npz), plate: whether the plate shows it, soft, material}. Parts of one body move together.
    `plate`: the camera that saw the plate, {size, K, T}."""
    scene = bpy.context.scene
    projector.update(plate, same=all(plate[k] == camera[k] for k in ("size", "K", "T")))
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
    ratio = K[0, 0] / K[1, 1]  # not square pixels: Blender wants both aspects >= 1
    render.pixel_aspect_x, render.pixel_aspect_y = max(1.0, 1 / ratio), max(1.0, ratio)
    share = camera["shutter_share"]
    render.use_motion_blur = share is not None
    scene.cycles.rolling_shutter_type = "NONE" if share in (None, 1.0) else "TOP"
    scene.cycles.rolling_shutter_duration = share or 0.0


def _mesh(name: str, arrays) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(arrays["vertices"], [], arrays["faces"])
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    if "uv" in arrays:
        mesh.uv_layers.new(name="uv").data.foreach_set("uv", arrays["uv"].astype(np.float32).ravel())
    mesh.update()
    mesh.normals_split_custom_set(arrays["normals"].reshape(-1, 3))
    return mesh


# --- materials and lamps -----------------------------------------------------------------------------


def paint(materials: dict) -> dict:
    """{part: material}, each with a `base_color`, a `texture` on its mesh, or the pictures `color`, `shine` and `rest` thrown
    onto it. One that `glows` has that look only for the camera; to everything else it gives off the light of the picture
    `glows` times `strength`."""
    for name, m in materials.items():
        item = bpy.data.objects[name]
        old = item.data.materials[0] if item.data.materials else None
        made = bpy.data.materials.new(name)
        made.use_nodes = True
        tree = made.node_tree
        tree.nodes.clear()
        shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
        for key, value in (("Roughness", m["roughness"]), ("IOR", m["ior"]), ("Metallic", m["metallic"]),
                           ("Coat Weight", m["coat"])):  # fmt: skip
            shader.inputs[key].default_value = value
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
        elif "color" not in m:
            shader.inputs["Base Color"].default_value = (*m["base_color"], 1.0)
        where = _seen_at(tree) if "color" in m or "glows" in m else None
        if "color" in m:
            shader = _painted(tree, shader, m, where)
            made.cycles.emission_sampling = "AUTO" if "glows" in m else "NONE"  # `rest` is not worth rays of its own
        if "glows" in m:
            shader = _glowing(tree, shader, m, where)
        tree.links.new(shader.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        item.data.materials.clear()
        item.data.materials.append(made)
        if old:
            bpy.data.materials.remove(old)
    return {}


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
    """Where the `projector` sees the point, as the place in its picture."""
    width, height = projector["size"]
    rows = np.array(projector["K"]) @ np.linalg.inv(projector["T"])[:3]
    rows = rows / [[width], [height], [1.0]]
    rows[1] = rows[2] - rows[1]  # Blender counts the rows of a picture from below
    place = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    sums = [_node(tree, "Math", "ADD", _node(tree, "VectorMath", "DOT_PRODUCT", place, row[:3]).outputs["Value"], row[3])
            for row in rows]  # fmt: skip
    where = tree.nodes.new("ShaderNodeCombineXYZ")
    for axis in (0, 1):
        share = _node(tree, "Math", "DIVIDE", sums[axis].outputs[0], sums[2].outputs[0])
        tree.links.new(share.outputs[0], where.inputs[axis])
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
    node = tree.nodes.new("ShaderNode" + kind)
    for socket, given in zip(node.inputs, inputs):
        tree.links.new(given, socket)
    return node


def _node(tree, kind: str, operation: str, *inputs):
    """A Math or VectorMath node; each input is a value or the output of another node."""
    node = tree.nodes.new("ShaderNode" + kind)
    node.operation = operation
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
    """[{kind, radiance, pos, quat, size}], as `contract.Light`. What is not in the list is dark. `glow` is a factor on
    the light of all parts that glow."""
    scene = bpy.context.scene
    for made in bpy.data.materials:
        if "glow" in made.node_tree.nodes:
            made.node_tree.nodes["glow"].inputs["Strength"].default_value = glow
    for data in list(bpy.data.lights):
        bpy.data.lights.remove(data)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("world")
        scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"].inputs
    total = np.sum([x["radiance"] for x in lamps if x["kind"] == "world"] or [[0.0] * 3], axis=0)
    sky["Color"].default_value, sky["Strength"].default_value = (*total, 1.0), 1.0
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
        item = bpy.data.objects.new(data.name, data)
        item.location, item.rotation_mode = lamp["pos"], "QUATERNION"
        item.rotation_quaternion = lamp["quat"]
        item.visible_camera = False
        scene.collection.objects.link(item)
    return {}


# --- pictures ----------------------------------------------------------------------------------------


def draw(
    out: str, layers: list, crop: list, samples: int, seed: int, poses: dict, bends: dict, pinhole: bool = False
) -> dict:
    """`poses` {body: [positions, quaternions]}, one pose or as many as fit evenly between shutter opening and closing.
    `bends` {part of a soft body: [its places as a PC2 file, number of moments]}, likewise. What is in neither is not drawn.
    `pinhole`: without the blur of the lens. Writes `out`.npz with the arrays of `crop` = [x0, y0, x1, y1]."""
    began = time.perf_counter()
    scene = bpy.context.scene
    scene.cycles.samples, scene.cycles.seed = samples, seed
    camera = scene.camera.data
    camera.dof.use_dof = camera["has_lens"] and not pinhole
    for item in (*bpy.data.collections["things"].objects, *bpy.data.collections["surfaces"].objects):
        item.hide_render = item["body"] not in poses and item.name not in bends
        if item.name in bends:
            _bend(item, *bends[item.name])
        elif not item.hide_render:
            _place(item, *poses[item["body"]])
    for layer in scene.view_layers:
        layer.use = layer.name in layers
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
