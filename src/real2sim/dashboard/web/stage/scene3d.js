// The live stage as a picture: the film's empty room, and in it the things where the physics has them, lit by the lamps of the look.

import * as THREE from "three";
import { bring } from "./bring.js";
import { small } from "./lamps.js";
import { bodies } from "./model.js";
import { unpack } from "./pack.js";
import { AROUND, CASTERS, CHANGE, DEPTH, LAMP_TEXELS, MARK, ROOM, SIDE, THING } from "./shaders.js";

const LAMPS = SIDE * SIDE;
const SHADE_PX = 256; // of one shadow map
const CHANGE_PX = 640; // width of the picture that tells how the things change the light on the room
const FLIP = new THREE.Matrix4().makeScale(1, -1, -1); // the film's cameras look along +z with y down
const MIRROR = new THREE.Matrix4().makeScale(1, 1, -1);
const HIT = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }); // never drawn
const PLAIN = { color: [0.62, 0.6, 0.55], roughness: 0.6, ior: 1.5 }; // what somebody put in: it is not from the film, and looks it
const LINE_PX = 2.5; // css px, around what is chosen

export class Scene3D {
  /** @param {HTMLCanvasElement} canvas @param {string} address where world.json lies @param {any} world @param {AbortSignal} [over] */
  static async open(canvas, address, world, over) {
    const made = new Scene3D(canvas, world);
    await made.load(address, over);
    return made;
  }

  /** @param {HTMLCanvasElement} canvas @param {any} world */
  constructor(canvas, world) {
    this.world = world;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.autoClear = false;
    this.renderer.info.autoReset = false;
    const [width, height] = world.camera.size;
    this.film = new THREE.Matrix4().fromArray(world.camera.T_world_cam.flat()).transpose().multiply(FLIP);
    this.lens = projection(world.camera.K, width, height, 0.02, 20);
    this.eye = new THREE.PerspectiveCamera();
    this.eye.matrixAutoUpdate = false;
    this.look(this.film);
    this.behind = new THREE.PerspectiveCamera(); // the eye below the table that sees what the table mirrors
    this.behind.matrixAutoUpdate = this.behind.matrixWorldAutoUpdate = false;

    this.things = new THREE.Scene();
    this.room = new THREE.Scene();
    this.casters = new THREE.Scene();
    /** @type {Record<string, {thing: THREE.Mesh, casts: THREE.Group, solid: THREE.Group, reach: number, wide: number}>} `solid` is what a pointer
     * hits, `reach` how far the thing goes from its origin, `wide` the same as large as it is now */
    this.its = {};
    this.pointer = new THREE.Raycaster();
    this.marked = { chosen: /** @type {string | null} */ (null), pointed: /** @type {string | null} */ (null) };
    this.marks = new THREE.WebGLRenderTarget(4, 4, { samples: 4 });
    this.mark = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, ...MARK, uniforms: { mark: { value: new THREE.Vector4() } }, blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false, transparent: true, side: THREE.DoubleSide });
    this.around = new THREE.Scene();
    const whole = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    const line = { marks: { value: this.marks.texture }, screen: { value: new THREE.Vector2(1, 1) }, wide: { value: 2 }, chosen: { value: token("--stage-accent") }, pointed: { value: token("--stage-ink") } };
    const over = new THREE.Mesh(whole, new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, ...AROUND, uniforms: line, transparent: true, depthTest: false, depthWrite: false }));
    over.frustumCulled = false;
    this.around.add(over);
    this.line = line;
    for (const scene of [this.things, this.room, this.casters]) scene.matrixWorldAutoUpdate = true;
  }

  /** @param {string} address @param {AbortSignal} [over] */
  async load(address, over) {
    const { room, things } = this.world;
    const fetchPicture = async (/** @type {string} */ name) => {
      const drawn = await createImageBitmap(await (await bring(`${address}/${name}`, over)).blob(), { imageOrientation: "flipY", colorSpaceConversion: "none" });
      return Object.assign(new THREE.Texture(drawn), { colorSpace: THREE.SRGBColorSpace, anisotropy: 4, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, flipY: false, needsUpdate: true });
    };
    const fetchMesh = async (/** @type {string} */ id) => unpack(await (await bring(`${address}/mesh/${id}.bin`, over)).arrayBuffer());
    const names = [...new Set(Object.values(this.world.materials).map((/** @type {any} */ its) => its.texture).filter(Boolean))];
    const flat = [{ id: "support", ...room.table }, ...room.things].filter(({ picture }) => picture);
    const [plate, straight, textures, bodies, around] = await Promise.all([
      fetchPicture(room.plate),
      Promise.all(flat.map(async ({ id, picture }) => [id, await fetchPicture(picture)])),
      Promise.all(names.map(async (name) => [name, await fetchPicture(name).catch(() => null)])),
      Promise.all(things.map((/** @type {any} */ { id }) => fetchMesh(id))),
      Promise.all(room.things.map((/** @type {any} */ { id }) => fetchMesh(id))),
    ]);
    this.textures = Object.fromEntries(textures);
    this.light(things);
    this.shared(plate);
    this.furnish(around, Object.fromEntries(straight));
    things.forEach((/** @type {any} */ thing, /** @type {number} */ k) => this.add(thing, bodies[k]));
  }

  // --- light ---

  /** @param {any[]} things */
  light(things) {
    const free = things.filter(({ role }) => role === "dynamic");
    this.middle = new THREE.Vector3(...[0, 1, 2].map((axis) => free.reduce((sum, { pos }) => sum + pos[axis] / free.length, 0)));
    this.lamps = small(this.world.lights, this.middle.toArray(), LAMPS);
    this.table = new Float32Array(4 * LAMP_TEXELS * LAMPS);
    this.lamps.forEach(({ pos, power, normal }, k) => this.table?.set([...pos, 0, ...power, 0, ...(normal ?? [0, 0, 0]), normal ? 1 : 0], 4 * LAMP_TEXELS * k));
    this.lampTable = new THREE.DataTexture(this.table, LAMP_TEXELS, LAMPS, THREE.RGBAFormat, THREE.FloatType);
    const depth = new THREE.DepthTexture(SIDE * SHADE_PX, SIDE * SHADE_PX, THREE.UnsignedIntType);
    depth.compareFunction = THREE.LessEqualCompare;
    depth.minFilter = depth.magFilter = THREE.LinearFilter;
    this.shade = new THREE.WebGLRenderTarget(SIDE * SHADE_PX, SIDE * SHADE_PX, { depthTexture: depth });
  }

  /** Every lamp looks at the things and at nothing else, so that its small map is used up. */
  aim() {
    const table = /** @type {Float32Array} */ (this.table);
    const low = new THREE.Vector3(Infinity, Infinity, Infinity);
    const high = low.clone().negate();
    const places = Object.values(this.its).filter(({ thing }) => thing.visible).map(({ thing, wide }) => ({ at: thing.position, reach: wide }));
    for (const { at, reach } of places) {
      low.min(at.clone().subScalar(reach));
      high.max(at.clone().addScalar(reach));
    }
    const middle = low.clone().add(high).multiplyScalar(0.5);
    const reach = places.reduce((most, its) => Math.max(most, its.at.distanceTo(middle) + its.reach), 0) * 1.02;
    const [ahead, right, up] = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
    /** @type {any[]} */ (this.lamps).forEach(({ pos }, k) => {
      ahead.set(middle.x - pos[0], middle.y - pos[1], middle.z - pos[2]);
      const far = ahead.length();
      ahead.divideScalar(far);
      right.set(ahead.y, -ahead.x, 0);
      if (right.lengthSq() < 1e-8) right.set(1, 0, 0);
      up.crossVectors(right.normalize(), ahead);
      const wide = far > 1.05 * reach ? reach / Math.sqrt(far * far - reach * reach) : 4;
      table.set([right.x, right.y, right.z, 1 / wide, up.x, up.y, up.z, Math.max(far - reach, 0.02), ahead.x, ahead.y, ahead.z, far + reach], 4 * (LAMP_TEXELS * k + 3));
    });
    /** @type {THREE.DataTexture} */ (this.lampTable).needsUpdate = true;
  }

  /** What several shaders are told. @param {THREE.Texture} plate */
  shared(plate) {
    const { colors, curve, size } = this.world.camera;
    this.mirror = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    this.change = new THREE.WebGLRenderTarget(4, 4, { count: 3, type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    this.seen = new THREE.WebGLRenderTarget(size[0], size[1], { depthTexture: new THREE.DepthTexture(size[0], size[1], THREE.UnsignedIntType) });
    const wide = new THREE.DataTexture(new Uint8Array(4), 1, 1);
    this.tells = {
      lamps: { value: this.lampTable },
      lampCount: { value: /** @type {any[]} */ (this.lamps).length },
      shade: { value: /** @type {any} */ (this.shade).depthTexture },
      recorded: { value: new THREE.Matrix3().fromArray(colors.length ? colors.flat() : [1, 0, 0, 0, 1, 0, 0, 0, 1]).transpose() },
      curved: { value: Boolean(curve.length) },
      curve: { value: curve.length ? encoded(curve) : wide },
      plate: { value: plate },
      mirror: { value: this.mirror.texture },
      left: { value: this.change.textures[0] },
      before: { value: this.change.textures[1] },
      after: { value: this.change.textures[2] },
      seen: { value: this.seen.depthTexture },
      screen: { value: new THREE.Vector2(1, 1) },
      film: { value: this.lens.clone().multiply(this.film.clone().invert()) },
      stage: { value: token("--stage") },
      mirrored: { value: false },
      apart: { value: 0 },
    };
  }

  // --- what there is ---

  /** The table, and what stands around it. @param {any[]} meshes @param {Record<string, THREE.Texture>} straight pictures of what is flat */
  furnish(meshes, straight) {
    const { room, materials } = this.world;
    const table = new THREE.PlaneGeometry(6, 6);
    /** @type {{mesh: THREE.Mesh, look: THREE.Material, change: THREE.Material}[]} */
    this.surfaces = [];
    const stand = (/** @type {string} */ id, /** @type {THREE.BufferGeometry} */ geometry, /** @type {{gloss: number, soft: number, clear: number}} */ how) => {
      const { roughness, ior } = materials[id] ?? { roughness: 1, ior: 1 };
      const its = id === "support" ? room.table : room.things.find((/** @type {any} */ one) => one.id === id);
      const uniforms = {
        ...this.tells,
        roughness: { value: roughness },
        f0: { value: mirrored(ior) },
        gloss: { value: how.gloss },
        soft: { value: how.soft },
        clear: { value: how.clear },
        flat_: { value: Boolean(straight[id]) },
        rest: { value: straight[id] ?? null },
        across: { value: new THREE.Vector4(...(its?.chart?.[0] ?? [])) },
        upward: { value: new THREE.Vector4(...(its?.chart?.[1] ?? [])) },
        plain: { value: new THREE.Vector3(...(its?.plain ?? [0.1, 0.1, 0.1])) },
      };
      // Tape on a lid lies in it as often as on it: what the room is made of gives way by half a millimetre
      const surface = { glslVersion: THREE.GLSL3, uniforms, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 0, polygonOffsetUnits: 500 };
      const look = new THREE.RawShaderMaterial({ ...ROOM, ...surface });
      const mesh = new THREE.Mesh(geometry, look);
      this.surfaces?.push({ mesh, look, change: new THREE.RawShaderMaterial({ ...CHANGE, ...surface }) });
      this.room.add(mesh);
    };
    stand("support", table, { gloss: 1, soft: 0, clear: 0 });
    room.things.forEach((/** @type {any} */ { id }, /** @type {number} */ k) => stand(id, shape(meshes[k]), { gloss: 0, soft: 3, clear: 5e-3 }));
    this.solids = room.things.filter((/** @type {any} */ { solid }) => solid).map((/** @type {any} */ { id }) => new THREE.Mesh(shape(meshes[room.things.findIndex((/** @type {any} */ one) => one.id === id)]), HIT));
    this.room.updateMatrixWorld(true);
    // Once: how far the film's camera could see
    const from = this.eye.clone();
    from.matrixAutoUpdate = false;
    from.matrixWorld.copy(this.film);
    from.matrixWorldAutoUpdate = false;
    from.matrixWorldInverse.copy(this.film).invert();
    from.projectionMatrix.copy(this.lens);
    this.room.overrideMaterial = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, ...DEPTH, side: THREE.DoubleSide });
    this.renderer.setRenderTarget(/** @type {any} */ (this.seen));
    this.renderer.clear();
    this.renderer.render(this.room, from);
    this.renderer.setRenderTarget(null);
    this.room.overrideMaterial = null;
  }

  /** What was added is there, what is gone is not, and what was made larger is. @param {import("./model.js").Changes} changes */
  follow(changes) {
    const own = new Set(this.world.things.map((/** @type {any} */ { id }) => id));
    const there = new Set(changes.added.map(({ id }) => id));
    for (const id of Object.keys(this.its)) if (!own.has(id) && !there.has(id)) this.remove(id);
    for (const thing of bodies(this.world, { ...changes, things: {} })) if (!this.its[thing.id]) this.add(thing, null);
    for (const [id, { thing, casts, solid, reach }] of Object.entries(this.its)) {
      const { scale = 1, gone = false } = changes.things[id] ?? {};
      for (const one of [thing, casts, solid]) {
        one.scale.setScalar(scale);
        one.visible = !gone;
      }
      this.its[id].wide = reach * scale;
    }
  }

  /** @param {string} id */
  remove(id) {
    const { thing, casts } = this.its[id];
    this.things.remove(thing);
    this.casters.remove(casts);
    thing.geometry.dispose();
    delete this.its[id];
  }

  /** @param {any} thing @param {any} mesh as `unpack` gives it; null for what somebody put in: it is drawn as the engine has it */
  add(thing, mesh) {
    const { materials } = this.world;
    const paints = mesh ? mesh.head.groups.map((/** @type {any} */ { name }) => this.paint(materials[`${thing.id}/${name}`] ?? materials[thing.id] ?? {})) : this.paint(PLAIN);
    const body = new THREE.Mesh(mesh ? shape(mesh) : solid(thing.shapes[0]), paints);
    const [casts, hits] = [new THREE.Group(), new THREE.Group()];
    for (const its of thing.shapes) {
      const geometry = solid(its);
      const many = new THREE.InstancedBufferGeometry().copy(/** @type {any} */ (geometry));
      many.instanceCount = LAMPS;
      const caster = new THREE.Mesh(many, new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, ...CASTERS, uniforms: { lamps: this.tells?.lamps }, side: THREE.BackSide }));
      const hit = new THREE.Mesh(geometry, HIT);
      for (const one of [caster, hit]) {
        one.position.fromArray(its.pos);
        one.quaternion.set(its.quat[1], its.quat[2], its.quat[3], its.quat[0]);
      }
      casts.add(caster);
      hits.add(hit);
    }
    body.traverse((one) => (one.frustumCulled = false));
    casts.traverse((one) => (one.frustumCulled = false));
    this.things.add(body);
    this.casters.add(casts);
    body.geometry.computeBoundingSphere();
    const ball = /** @type {THREE.Sphere} */ (body.geometry.boundingSphere);
    const reach = ball.center.length() + ball.radius;
    this.its[thing.id] = { thing: body, casts, solid: hits, reach, wide: reach };
    this.place(thing.id, [...thing.pos, ...thing.quat], 0);
  }

  /** @param {any} material */
  paint({ color = [0.5, 0.5, 0.5], texture = null, roughness = 0.5, ior = 1.5 }) {
    const picture = texture && this.textures?.[texture];
    return new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      ...THING,
      uniforms: {
        ...this.tells,
        color: { value: new THREE.Vector3(...color) },
        painted: { value: Boolean(picture) },
        paint: { value: picture || null },
        roughness: { value: Math.max(roughness, 0.05) },
        f0: { value: mirrored(ior) },
        glow: { value: new THREE.Vector3(...this.world.room.glow) },
        given: { value: 1 },
      },
      side: THREE.DoubleSide,
    });
  }

  // --- every picture ---

  /** @param {string} id @param {ArrayLike<number>} poses @param {number} at where its seven numbers begin */
  place(id, poses, at) {
    for (const one of [this.its[id].thing, this.its[id].casts, this.its[id].solid]) {
      one.position.set(poses[at], poses[at + 1], poses[at + 2]);
      one.quaternion.set(poses[at + 4], poses[at + 5], poses[at + 6], poses[at + 3]);
    }
  }

  /** @param {import("./live.js").Now} now */
  show({ ids, poses }) {
    ids.forEach((id, k) => this.its[id] && this.place(id, poses, 7 * k));
  }

  /** Where the eye stands. @param {THREE.Matrix4} pose world from eye */
  look(pose) {
    if (this.tells) this.tells.apart.value = pose === this.film ? 0 : 1;
    this.eye.matrix.copy(pose);
    this.eye.matrixWorld.copy(pose);
    this.eye.matrixWorldInverse.copy(pose).invert();
    this.eye.matrix.decompose(this.eye.position, this.eye.quaternion, this.eye.scale);
    this.eye.projectionMatrix.copy(this.lens);
    this.eye.projectionMatrixInverse.copy(this.lens).invert();
  }

  // --- what a pointer means; places on the stage are shares of its size, from the left and from the top ---

  /** The line of sight through a place. @param {number} x @param {number} y */
  sight(x, y) {
    this.pointer.near = 0;
    this.pointer.far = Infinity;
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
      solid.updateMatrixWorld(true);
      const [first] = this.pointer.intersectObject(solid, true);
      if (first && first.distance < (nearest?.distance ?? Infinity)) nearest = { id, point: first.point, distance: first.distance };
    }
    return nearest;
  }

  /** The height of the highest thing of the room below a place; the table is 0. @param {number} x @param {number} y */
  ground(x, y) {
    this.pointer.set(new THREE.Vector3(x, y, 10), new THREE.Vector3(0, 0, -1));
    const [first] = this.pointer.intersectObjects(this.solids ?? [], false);
    return Math.max(0, first?.point.z ?? 0);
  }

  /** The part of the stage that a thing takes up. @param {string} id */
  frame(id) {
    const { thing } = this.its[id];
    const box = /** @type {THREE.Box3} */ (thing.geometry.boundingBox ?? (thing.geometry.computeBoundingBox(), thing.geometry.boundingBox));
    thing.updateMatrixWorld(true);
    const corners = Array.from({ length: 8 }, (_, k) => new THREE.Vector3(k & 1 ? box.max.x : box.min.x, k & 2 ? box.max.y : box.min.y, k & 4 ? box.max.z : box.min.z));
    const seen = corners.map((corner) => this.onStage(corner.applyMatrix4(thing.matrixWorld)));
    return { left: Math.min(...seen.map(({ x }) => x)), right: Math.max(...seen.map(({ x }) => x)), top: Math.min(...seen.map(({ y }) => y)), below: Math.max(...seen.map(({ y }) => y)) };
  }

  /** Where a point of the world is on the stage. @param {THREE.Vector3} point */
  onStage(point) {
    const { x, y } = point.clone().applyMatrix4(this.eye.matrixWorldInverse).applyMatrix4(this.eye.projectionMatrix);
    return { x: (x + 1) / 2, y: (1 - y) / 2 };
  }

  /** @param {number} width css px @param {number} height @param {number} ratio device px per css px */
  resize(width, height, ratio) {
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(width, height, false);
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    this.tells?.screen.value.copy(size);
    this.marks.setSize(size.x, size.y);
    this.line.screen.value.copy(size);
    this.line.wide.value = LINE_PX * ratio;
    this.mirror?.setSize(Math.ceil(size.x / 2), Math.ceil(size.y / 2));
    const share = Math.min(1, CHANGE_PX / size.x);
    this.change?.setSize(Math.ceil(size.x * share), Math.ceil(size.y * share));
  }

  draw() {
    const { renderer, eye, behind, tells } = this;
    if (!tells) return;
    renderer.info.reset();
    this.aim();
    renderer.setRenderTarget(/** @type {any} */ (this.shade));
    renderer.clear();
    renderer.render(this.casters, eye);

    behind.matrixWorld.copy(eye.matrixWorld);
    behind.matrixWorldInverse.copy(eye.matrixWorld).invert().multiply(MIRROR);
    behind.projectionMatrix.copy(eye.projectionMatrix);
    tells.mirrored.value = true;
    renderer.setRenderTarget(/** @type {any} */ (this.mirror));
    renderer.setClearColor(0, 0);
    renderer.clear();
    renderer.render(this.things, behind);
    tells.mirrored.value = false;

    this.surfaces?.forEach((its) => (its.mesh.material = its.change));
    renderer.setRenderTarget(/** @type {any} */ (this.change));
    renderer.setClearColor(0xffffff, 1);
    renderer.clear();
    renderer.render(this.room, eye);
    this.surfaces?.forEach((its) => (its.mesh.material = its.look));

    renderer.setRenderTarget(null);
    renderer.setClearColor(new THREE.Color(...tells.stage.value.toArray()), 1);
    renderer.clear();
    renderer.render(this.room, eye);
    renderer.render(this.things, eye);
    this.outline();
  }

  /** A line around what is chosen and what a pointer is over. */
  outline() {
    const { renderer, eye, tells, its } = this;
    const { chosen, pointed } = this.marked;
    const both = [its[chosen ?? ""], pointed !== chosen ? its[pointed ?? ""] : undefined];
    if (!tells || !both.some(Boolean)) return;
    renderer.setRenderTarget(this.marks);
    renderer.setClearColor(0, 0);
    renderer.clear();
    const all = Object.values(its).map(({ thing }) => ({ thing, seen: thing.visible }));
    both.forEach((one, k) => {
      if (!one?.thing.visible) return;
      for (const { thing } of all) thing.visible = thing === one.thing;
      this.mark.uniforms.mark.value.set(k === 0 ? 1 : 0, k, 0, 1);
      this.things.overrideMaterial = this.mark;
      renderer.render(this.things, eye);
      for (const { thing, seen } of all) thing.visible = seen;
    });
    this.things.overrideMaterial = null;
    renderer.setRenderTarget(null);
    renderer.render(this.around, eye);
  }

  close() {
    this.renderer.dispose();
  }
}

/** A colour of the page, as numbers. @param {string} name */
function token(name) {
  const color = new THREE.Color().setStyle(getComputedStyle(document.documentElement).getPropertyValue(name).trim(), THREE.LinearSRGBColorSpace);
  return new THREE.Vector3(color.r, color.g, color.b);
}

/** How much a surface mirrors when one looks straight at it. @param {number} ior */
const mirrored = (ior) => ((ior - 1) / (ior + 1)) ** 2;

/** From the numbers of a film's camera to what the graphics card wants. @param {number[][]} K @param {number} width @param {number} height
 * @param {number} near @param {number} far */
export function projection(K, width, height, near, far) {
  // prettier-ignore
  return new THREE.Matrix4().set(
    (2 * K[0][0]) / width, 0, 1 - (2 * K[0][2]) / width, 0,
    0, (2 * K[1][1]) / height, (2 * K[1][2]) / height - 1, 0,
    0, 0, (far + near) / (near - far), (2 * far * near) / (near - far),
    0, 0, -1, 0,
  );
}

/** @param {any} mesh as `unpack` gives it */
function shape({ head, arrays }) {
  const made = new THREE.BufferGeometry();
  made.setAttribute("position", new THREE.BufferAttribute(arrays.position, 3));
  made.setAttribute("normal", new THREE.BufferAttribute(arrays.normal, 3));
  made.setAttribute("uv", new THREE.BufferAttribute(arrays.uv, 2));
  made.setIndex(new THREE.BufferAttribute(arrays.index, 1));
  head.groups.forEach((/** @type {any} */ { start, count }, /** @type {number} */ k) => made.addGroup(start, count, k));
  return made;
}

/** The body as the engine has it: a few triangles are enough for a shadow. @param {import("./model.js").Shape & {faces?: number[][]}} its */
function solid({ kind, size, vertices, faces }) {
  if (kind === "box") return new THREE.BoxGeometry(...size.map((x) => 2 * x));
  if (kind === "sphere") return new THREE.SphereGeometry(size[0], 24, 16);
  if (kind === "cylinder") return new THREE.CylinderGeometry(size[0], size[0], 2 * size[1], 32).rotateX(Math.PI / 2);
  if (kind === "capsule") return new THREE.CapsuleGeometry(size[0], 2 * size[1], 8, 24).rotateX(Math.PI / 2);
  const made = new THREE.BufferGeometry();
  made.setAttribute("position", new THREE.BufferAttribute(new Float32Array(/** @type {number[][]} */ (vertices).flat()), 3));
  made.setIndex(/** @type {number[][]} */ (faces).flat());
  return made;
}

/** The film's curve turned round: linear light -> display value. @param {number[]} curve linear light at the display levels 0 to 255 */
function encoded(curve) {
  const count = 4096;
  const made = new Float32Array(4 * count);
  for (let k = 0, level = 0; k < count; k++) {
    const light = k / (count - 1);
    while (level < 254 && curve[level + 1] < light) level++;
    made[4 * k] = Math.min(1, Math.max(0, (level + (light - curve[level]) / (curve[level + 1] - curve[level])) / 255));
  }
  const table = new THREE.DataTexture(made, count, 1, THREE.RGBAFormat, THREE.FloatType);
  table.minFilter = table.magFilter = THREE.NearestFilter;
  table.needsUpdate = true;
  return table;
}
