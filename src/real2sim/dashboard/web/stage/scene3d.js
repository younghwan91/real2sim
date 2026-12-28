// The live stage as a picture: the film's empty room, and in it the things where the physics has them, lit by the lamps of the look.

import * as THREE from "three";
import { bring } from "./bring.js";
import { Ground } from "./ground.js";
import { bodies } from "./model.js";
import { Outline } from "./outline3d.js";
import { unpack } from "./pack.js";
import { Shade } from "./shade3d.js";
import { CHANGE, DEPTH, ROOM, THING } from "./shaders.js";
import { drawn, encoded, mirrored, projection, solid, table, token } from "./shapes3d.js";

const CHANGE_PX = 640; // width of the picture that tells how the things change the light on the room
const FLIP = new THREE.Matrix4().makeScale(1, -1, -1); // the film's cameras look along +z with y down
const MIRROR = new THREE.Matrix4().makeScale(1, 1, -1);
const HIT = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }); // never drawn
const PLAIN = { color: [0.62, 0.6, 0.55], roughness: 0.6, ior: 1.5 }; // what somebody put in: it is not from the film, and looks it
const STILL = 1e-7; // m and quaternion: less than this nobody sees
const SMOOTH = { generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter };

/** @typedef {import("./model.js").Body} Body */
/** `solid` is what a pointer hits, `reach` how far the thing goes from its origin, `wide` the same as large as it is now.
 * @typedef {{thing: THREE.Mesh, casts: THREE.Mesh, solid: THREE.Mesh, reach: number, wide: number}} Its */

export class Scene3D {
  /** @param {HTMLCanvasElement} canvas @param {string} address where world.json lies @param {any} world @param {AbortSignal} [over] */
  static async open(canvas, address, world, over) {
    const { room, things, materials } = world;
    const picture = async (/** @type {string} */ name) => {
      const image = await createImageBitmap(await (await bring(`${address}/${name}`, over)).blob(), { imageOrientation: "flipY", colorSpaceConversion: "none" });
      return Object.assign(new THREE.Texture(image), { colorSpace: THREE.SRGBColorSpace, anisotropy: 4, ...SMOOTH, flipY: false, needsUpdate: true });
    };
    const mesh = async (/** @type {{id: string}} */ { id }) => /** @type {const} */ ([id, unpack(await (await bring(`${address}/mesh/${id}.bin`, over)).arrayBuffer())]);
    const names = [room.plate, room.table?.picture, ...room.things.map((/** @type {any} */ its) => its.picture), ...Object.values(materials).map((/** @type {any} */ its) => its.texture)];
    const [pictures, meshes] = await Promise.all([
      Promise.all([...new Set(names.filter(Boolean))].map(async (name) => [name, await picture(name).catch(() => null)])),
      Promise.all([...things, ...room.things].map(mesh)),
    ]);
    return new Scene3D(canvas, world, Object.fromEntries(pictures), Object.fromEntries(meshes));
  }

  /** @param {HTMLCanvasElement} canvas @param {any} world world.json @param {Record<string, THREE.Texture | null>} pictures by their names in it
   * @param {Record<string, any>} meshes by the things' ids */
  constructor(canvas, world, pictures, meshes) {
    this.world = world;
    this.pictures = pictures;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.autoClear = this.renderer.info.autoReset = false;
    const { camera } = world;
    const [width, height] = camera.size;
    this.film = new THREE.Matrix4().fromArray(camera.T_world_cam.flat()).transpose().multiply(FLIP);
    this.lens = projection(camera.K, width, height, 0.02, 20);

    const free = world.things.filter((/** @type {Body} */ { role }) => role === "dynamic");
    this.middle = new THREE.Vector3(...[0, 1, 2].map((axis) => free.reduce((/** @type {number} */ sum, /** @type {Body} */ { pos }) => sum + pos[axis] / free.length, 0)));
    this.shade = new Shade(world.lights, this.middle.toArray());
    this.mirror = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, ...SMOOTH });
    this.change = new THREE.WebGLRenderTarget(4, 4, { count: 3, type: THREE.HalfFloatType, ...SMOOTH });
    this.seen = new THREE.WebGLRenderTarget(width, height, { depthTexture: new THREE.DepthTexture(width, height, THREE.UnsignedIntType) });
    /** What several shaders are told. */
    this.tells = {
      ...this.shade.tells,
      recorded: { value: new THREE.Matrix3().fromArray(camera.colors.length ? camera.colors.flat() : [1, 0, 0, 0, 1, 0, 0, 0, 1]).transpose() },
      curved: { value: camera.curve.length > 0 },
      curve: { value: camera.curve.length ? encoded(camera.curve) : null },
      plate: { value: pictures[world.room.plate] },
      mirror: { value: this.mirror.texture },
      left: { value: this.change.textures[0] },
      before: { value: this.change.textures[1] },
      after: { value: this.change.textures[2] },
      seen: { value: this.seen.depthTexture },
      screen: { value: new THREE.Vector2(1, 1) },
      film: { value: this.lens.clone().multiply(this.film.clone().invert()) },
      stage: { value: token("--stage") },
      mirrored: { value: false },
      apart: { value: 0 }, // 1: one does not look through the film's camera
    };

    this.eye = new THREE.PerspectiveCamera();
    this.behind = new THREE.PerspectiveCamera(); // the eye below the table that sees what the table mirrors
    for (const one of [this.eye, this.behind]) one.matrixAutoUpdate = one.matrixWorldAutoUpdate = false;
    this.things = new THREE.Scene();
    this.room = new THREE.Scene();
    this.its = /** @type {Record<string, Its>} */ ({});
    this.stale = true; // something has changed since the last picture
    this.sent = /** @type {WebGLSync | null} */ (null); // the last picture, until the graphics card is done with it
    this.pointer = new THREE.Raycaster();
    this.outline = new Outline();
    this.marked = { chosen: "", pointed: "" };

    this.surfaces = /** @type {{mesh: THREE.Mesh, look: THREE.Material, change: THREE.Material}[]} */ ([]);
    this.ground = new Ground([]); // what stands still and can hold a thing, from above
    this.walls = /** @type {{id: string, normal: THREE.Vector3, point: THREE.Vector3, mesh?: THREE.Mesh}[]} */ ([]);
    this.look(this.film);
    this.furnish(meshes);
    for (const thing of world.things) this.add(thing, meshes[thing.id]);
    this.survey(meshes);
  }

  // --- the room ---

  /** The table, and what stands around it. @param {Record<string, any>} meshes */
  furnish(meshes) {
    const { room } = this.world;
    const flat = room.things.filter((/** @type {any} */ { chart }) => chart).map((/** @type {any} */ { id, chart }) => ({
      id,
      normal: new THREE.Vector3(...chart[0]).cross(new THREE.Vector3(...chart[1])).normalize(),
      point: new THREE.Vector3().fromArray(meshes[id].arrays.position),
    }));
    this.walls = flat.filter((/** @type {import("./ground.js").Wall} */ { normal }) => Math.abs(normal.z) < 0.2);
    for (const { normal, point } of this.walls) if (this.middle.clone().sub(point).dot(normal) < 0) normal.negate();
    this.stand("support", table(this.middle, this.walls), room.table ?? {}, { gloss: 1, soft: 0, clear: 0 });
    for (const its of room.things) {
      const mesh = this.stand(its.id, drawn(meshes[its.id]), its, { gloss: 0, soft: 3, clear: 5e-3 });
      for (const wall of this.walls) if (wall.id === its.id) wall.mesh = mesh;
    }
    // Once: how far the film's camera could see
    this.room.overrideMaterial = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, ...DEPTH, side: THREE.DoubleSide });
    this.renderer.setRenderTarget(this.seen);
    this.renderer.clear();
    this.renderer.render(this.room, this.eye);
    this.renderer.setRenderTarget(null);
    this.room.overrideMaterial = null;
  }

  /** What can hold a thing and stands still: of the room, and of the things. @param {Record<string, any>} meshes */
  survey(meshes) {
    const { room, things } = this.world;
    const still = things.filter((/** @type {Body} */ { role }) => role === "static").map((/** @type {Body} */ { id }) => {
      const { solid } = this.its[id];
      solid.updateMatrixWorld();
      return solid.geometry.clone().applyMatrix4(solid.matrixWorld);
    });
    const around = room.things.filter((/** @type {any} */ { solid }) => solid).map((/** @type {any} */ { id }) => ({ corners: meshes[id].arrays.position, index: meshes[id].arrays.index }));
    this.ground = new Ground([...around, ...still.map((/** @type {THREE.BufferGeometry} */ its) => ({ corners: its.getAttribute("position").array, index: /** @type {THREE.BufferAttribute} */ (its.index).array }))], this.walls);
  }

  /** @param {string} id @param {THREE.BufferGeometry} geometry @param {any} its picture and chart, or its plain colour
   * @param {{gloss: number, soft: number, clear: number}} how it mirrors; how much its light is smoothed; m, so near to it nothing shades it */
  stand(id, geometry, { picture, chart = [], plain = [0.1, 0.1, 0.1] }, how) {
    const { roughness, ior } = this.world.materials[id] ?? { roughness: 1, ior: 1 };
    const straight = this.pictures[picture] ?? null;
    const uniforms = {
      ...this.tells,
      ...Object.fromEntries(Object.entries(how).map(([name, value]) => [name, { value }])),
      roughness: { value: roughness },
      f0: { value: mirrored(ior) },
      charted: { value: Boolean(straight) },
      straight: { value: straight },
      across: { value: new THREE.Vector4(...(chart[0] ?? [])) },
      upward: { value: new THREE.Vector4(...(chart[1] ?? [])) },
      plain: { value: new THREE.Vector3(...plain) },
    };
    // Tape on a lid lies in it as often as on it: what the room is made of gives way by half a millimetre
    const surface = { uniforms, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 0, polygonOffsetUnits: 500 };
    const look = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, ...ROOM, ...surface });
    const mesh = new THREE.Mesh(geometry, look);
    this.surfaces.push({ mesh, look, change: this.shade.lit({ ...CHANGE, ...surface }) });
    this.room.add(mesh);
    return mesh;
  }

  // --- the things ---

  /** What was added is there, what is gone is not, and what was made larger is. @param {import("./model.js").Changes} changes */
  follow(changes) {
    const there = new Set([...this.world.things, ...changes.added].map(({ id }) => id));
    for (const id of Object.keys(this.its)) if (!there.has(id)) this.remove(id);
    for (const thing of bodies(this.world, { ...changes, things: {} })) if (!this.its[thing.id]) this.add(thing, null);
    for (const [id, its] of Object.entries(this.its)) {
      const { scale = 1, gone = false } = changes.things[id] ?? {};
      for (const one of [its.thing, its.casts, its.solid]) {
        one.scale.setScalar(scale);
        one.visible = !gone;
      }
      its.wide = its.reach * scale;
    }
    this.stale = true;
  }

  /** @param {string} id */
  remove(id) {
    const { thing, casts } = this.its[id];
    this.things.remove(thing);
    this.shade.casters.remove(casts);
    thing.geometry.dispose();
    delete this.its[id];
  }

  /** @param {Body} thing @param {any} mesh as `unpack` gives it; null for what somebody put in: it is drawn as the engine has it */
  add(thing, mesh) {
    const { materials } = this.world;
    const paints = mesh ? mesh.head.groups.map((/** @type {any} */ { name }) => this.paint(materials[`${thing.id}/${name}`] ?? materials[thing.id] ?? PLAIN)) : this.paint(PLAIN);
    const its = solid(thing.shapes);
    const body = new THREE.Mesh(mesh ? drawn(mesh) : its, paints);
    body.frustumCulled = false;
    const [casts, hits] = [this.shade.caster(its), new THREE.Mesh(its, HIT)];
    this.things.add(body);
    this.shade.casters.add(casts);
    const ball = new THREE.Sphere();
    body.geometry.computeBoundingBox();
    /** @type {THREE.Box3} */ (body.geometry.boundingBox).getBoundingSphere(ball);
    const reach = ball.center.length() + ball.radius;
    this.its[thing.id] = { thing: body, casts, solid: hits, reach, wide: reach };
    this.place(thing.id, [...thing.pos, ...thing.quat], 0);
  }

  /** @param {any} material */
  paint({ color, texture = null, roughness, ior }) {
    const picture = this.pictures[texture] ?? null;
    const uniforms = {
      ...this.tells,
      color: { value: new THREE.Vector3(...color) },
      painted: { value: Boolean(picture) },
      paint: { value: picture },
      roughness: { value: Math.max(roughness, 0.05) },
      f0: { value: mirrored(ior) },
      glow: { value: new THREE.Vector3(...this.world.room.glow) },
    };
    return this.shade.lit({ ...THING, uniforms, side: THREE.DoubleSide });
  }

  /** @param {string} id @param {ArrayLike<number>} poses @param {number} at where its seven numbers begin */
  place(id, poses, at) {
    const { thing, casts, solid } = this.its[id];
    const { position, quaternion } = thing;
    const off = Math.abs(poses[at] - position.x) + Math.abs(poses[at + 1] - position.y) + Math.abs(poses[at + 2] - position.z);
    const turned = Math.abs(poses[at + 4] - quaternion.x) + Math.abs(poses[at + 5] - quaternion.y) + Math.abs(poses[at + 6] - quaternion.z);
    if (off + turned < STILL) return;
    this.stale = true;
    for (const one of [thing, casts, solid]) {
      one.position.set(poses[at], poses[at + 1], poses[at + 2]);
      one.quaternion.set(poses[at + 4], poses[at + 5], poses[at + 6], poses[at + 3]);
    }
  }

  /** @param {{ids: string[], poses: ArrayLike<number>}} now position and quaternion (w, x, y, z) of every thing, one after the other */
  show({ ids, poses }) {
    ids.forEach((id, k) => this.its[id] && this.place(id, poses, 7 * k));
  }

  // --- what a pointer means; places on the stage are shares of its size, from the left and from the top ---

  /** The line of sight through a place. @param {number} x @param {number} y */
  sight(x, y) {
    const { origin, direction } = this.pointer.ray;
    origin.setFromMatrixPosition(this.eye.matrixWorld);
    direction.set(2 * x - 1, 1 - 2 * y, 0.5).applyMatrix4(this.eye.projectionMatrixInverse).applyMatrix4(this.eye.matrixWorld).sub(origin).normalize();
    return this.pointer.ray;
  }

  /** The nearest thing there, and the point on it. @param {number} x @param {number} y */
  hit(x, y) {
    this.sight(x, y);
    let nearest = /** @type {{id: string, point: THREE.Vector3, distance: number} | null} */ (null);
    for (const [id, { solid }] of Object.entries(this.its)) {
      if (!solid.visible) continue;
      solid.updateMatrixWorld();
      const [first] = this.pointer.intersectObject(solid);
      if (first && first.distance < (nearest?.distance ?? Infinity)) nearest = { id, point: first.point, distance: first.distance };
    }
    return nearest;
  }

  /** Places on the table that one sees now, from the middle of the stage outwards. */
  seenPlaces() {
    const shares = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8];
    const sights = shares.flatMap((y) => shares.map((x) => ({ x, y: 0.25 + 0.7 * y }))).map(({ x, y }) => this.sight(x, y).clone());
    const places = sights.filter(({ direction }) => direction.z < -0.05).map(({ origin, direction }) => origin.addScaledVector(direction, -origin.z / direction.z));
    return places.filter(({ x, y }) => this.ground.at(x, y) === 0 && this.ground.before(x, y, [[0, 0]])[0] === x).map(({ x, y }) => ({ x, y }));
  }

  /** The part of the stage that a thing takes up. @param {string} id */
  frame(id) {
    const { thing } = this.its[id];
    thing.updateMatrixWorld(true);
    return this.extent(/** @type {THREE.Box3} */ (thing.geometry.boundingBox), thing.matrixWorld);
  }

  /** The same of any box. @param {{min: THREE.Vector3, max: THREE.Vector3}} box @param {THREE.Matrix4} pose */
  extent({ min, max }, pose) {
    const corners = Array.from({ length: 8 }, (_, k) => {
      const corner = new THREE.Vector3(k & 1 ? max.x : min.x, k & 2 ? max.y : min.y, k & 4 ? max.z : min.z);
      return corner.applyMatrix4(pose).applyMatrix4(this.eye.matrixWorldInverse).applyMatrix4(this.eye.projectionMatrix);
    });
    const [across, down] = [corners.map(({ x }) => (x + 1) / 2), corners.map(({ y }) => (1 - y) / 2)];
    return { left: Math.min(...across), right: Math.max(...across), top: Math.min(...down), below: Math.max(...down) };
  }

  /** Whether nothing stands between the eye and something of that size on the table there. @param {{x: number, y: number}} at @param {number} wide m to
   * each side @param {number} high m */
  clear({ x, y }, wide, high) {
    const own = this.extent(new THREE.Box3(new THREE.Vector3(x - wide, y - wide, 0), new THREE.Vector3(x + wide, y + wide, high)), new THREE.Matrix4());
    const far = this.eye.position.distanceTo(new THREE.Vector3(x, y, high / 2));
    return Object.entries(this.its).every(([id, { thing }]) => {
      if (!thing.visible || this.eye.position.distanceTo(thing.position) > far) return true;
      const other = this.frame(id);
      return other.right < own.left || other.left > own.right || other.below < own.top || other.top > own.below;
    });
  }

  // --- every picture ---

  /** @param {string | null} chosen @param {string | null} pointed */
  point(chosen, pointed) {
    this.marked = { chosen: chosen ?? "", pointed: pointed ?? "" };
    this.stale = true;
  }

  /** Where the eye stands. From behind a wall is not there: it would hide everything. @param {THREE.Matrix4} pose world from eye; `film` itself is the
   * film's camera */
  look(pose) {
    this.tells.apart.value = pose === this.film ? 0 : 1;
    this.eye.matrixWorld.copy(pose);
    this.eye.matrixWorldInverse.copy(pose).invert();
    this.eye.projectionMatrix.copy(this.lens);
    this.eye.projectionMatrixInverse.copy(this.lens).invert();
    const here = new THREE.Vector3().setFromMatrixPosition(pose);
    for (const { normal, point, mesh } of this.walls) if (mesh) mesh.visible = here.clone().sub(point).dot(normal) > 0;
    this.stale = true;
  }

  /** @param {number} width css px @param {number} height @param {number} ratio device px per css px */
  resize(width, height, ratio) {
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(width, height, false);
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    this.tells.screen.value.copy(size);
    this.outline.resize(size, ratio);
    this.mirror.setSize(Math.ceil(size.x / 2), Math.ceil(size.y / 2));
    const share = Math.min(1, CHANGE_PX / size.x);
    this.change.setSize(Math.ceil(size.x * share), Math.ceil(size.y * share));
    this.stale = true;
  }

  /** Whether the graphics card still draws the last picture. Whoever waits for it never sees what was long ago: a weak one would get more and more
   * pictures to draw, and hold up the whole browser with them. */
  busy() {
    const gl = /** @type {WebGL2RenderingContext} */ (this.renderer.getContext());
    if (this.sent && gl.clientWaitSync(this.sent, 0, 0) === gl.TIMEOUT_EXPIRED) return true;
    gl.deleteSync(this.sent);
    this.sent = null;
    return false;
  }

  /** Draws when something has changed. @returns {boolean} whether it did */
  draw() {
    if (!this.stale) return false;
    this.stale = false;
    const { renderer, eye, behind, tells, its, marked } = this;
    renderer.info.reset();
    this.shade.aim(Object.values(its).filter(({ thing }) => thing.visible).map(({ thing, wide }) => ({ at: thing.position, reach: wide })));
    this.shade.draw(renderer, eye);

    behind.matrixWorld.copy(eye.matrixWorld);
    behind.matrixWorldInverse.copy(eye.matrixWorldInverse).multiply(MIRROR);
    behind.projectionMatrix.copy(eye.projectionMatrix);
    tells.mirrored.value = true;
    renderer.setRenderTarget(this.mirror);
    renderer.setClearColor(0, 0);
    renderer.clear();
    renderer.render(this.things, behind);
    tells.mirrored.value = false;

    for (const { mesh, change } of this.surfaces) mesh.material = change;
    renderer.setRenderTarget(this.change);
    renderer.setClearColor(0xffffff, 1);
    renderer.clear();
    renderer.render(this.room, eye);
    for (const { mesh, look } of this.surfaces) mesh.material = look;

    renderer.setRenderTarget(null);
    const { x, y, z } = tells.stage.value;
    renderer.setClearColor(new THREE.Color().setRGB(x, y, z, THREE.SRGBColorSpace), 1); // it is a display value, as the shaders have it
    renderer.clear();
    renderer.render(this.room, eye);
    renderer.render(this.things, eye);
    this.outline.draw(renderer, this.things, eye, its[marked.chosen]?.thing, its[marked.pointed]?.thing);
    const gl = /** @type {WebGL2RenderingContext} */ (renderer.getContext());
    gl.deleteSync(this.sent);
    this.sent = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    return true;
  }

  close() {
    this.renderer.dispose();
  }
}
