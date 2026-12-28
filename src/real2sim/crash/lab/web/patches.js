// The deforming mesh on the graphics card. Every vertex is the weighted sum of the few knots of its patch (patches.py); one small pass works out where the
// vertices are, a second one how the sheet lies there, and only when something has changed.

import * as THREE from "three";
import { summed } from "./pack.js";
import { CAR_FRAGMENT, CAR_VERTEX, COVER, GHOST_FRAGMENT, GLASS_FRAGMENT, NORMALS, PLACES } from "./shaders.js";

const WIDE = 1024;
const RIGID = 4;
const BENDS = 12;
export const [PANE, LEFT_OUT] = [1, 2]; // kinds of parts; all others are solid

/** How the knots of a piece go in one run: row after row, four numbers for each. `step` is m in one of the first three, `value` what one of the fourth stands
 * for. `gone`: the faces that broke away, and at which `way` of the cabin each did.
 * @typedef {{rows: Int16Array, step: number, value: number, gone: Uint32Array, way: Float32Array}} Moves */

/** @param {any} data @param {number} count of texels @param {THREE.PixelFormat} format @param {THREE.TextureDataType} type @param {any} name */
function table(data, count, format, type, name) {
  const texture = new THREE.DataTexture(data, WIDE, Math.ceil(count / WIDE), format, type);
  texture.internalFormat = name;
  texture.needsUpdate = true;
  return texture;
}

/** @param {number} count of texels @param {number} each numbers in one */
const room = (count, each) => WIDE * Math.ceil(count / WIDE) * each;

/** @param {number} count */
function target(count) {
  return new THREE.WebGLRenderTarget(WIDE, Math.ceil(count / WIDE), {
    format: THREE.RGBAIntegerFormat,
    type: THREE.IntType,
    internalFormat: "RGBA32I",
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    depthBuffer: false,
  });
}

/** @param {string} fragmentShader @param {Record<string, any>} values */
function pass(fragmentShader, values) {
  const uniforms = Object.fromEntries(Object.entries(values).map(([name, value]) => [name, { value }]));
  return new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: COVER, fragmentShader, uniforms, depthTest: false, depthWrite: false });
}

/** Some of the vertices, with the faces between them. */
export class Piece {
  /** @param {{head: any, arrays: Record<string, any>}} file @param {Moves[]} moves run by run @param {Record<string, {value: any}>} shared uniforms of all pieces
   * @param {Uint8Array} kinds of the parts */
  constructor({ head, arrays }, moves, shared, kinds) {
    const { vertices, faces, box, groups } = head;
    this.vertices = vertices;
    this.moves = moves;
    this.first = new Uint32Array(arrays.count.length + 1); // knots before those of a patch
    arrays.knots.forEach((/** @type {number} */ count, /** @type {number} */ patch) => (this.first[patch + 1] = this.first[patch] + count));
    this.count = this.first[this.first.length - 1];
    const rest = placed(summed(arrays.rest, vertices), vertices);
    const { home, rigid, bends } = this.hang(rest, box, arrays);
    this.home = home; // the knots that leave every vertex at rest
    this.now = new Float32Array(room(this.count, 4));
    this.knots = table(this.now, this.count, THREE.RGBAFormat, THREE.FloatType, "RGBA32F");
    const corners = joined(arrays.face, faces);
    this.corners = corners;
    this.starts = new Uint32Array(faces); // where the triangles of a face begin, among those of the panes or of all others
    this.kinds = new Uint8Array(faces);
    this.torn = { run: 0, count: 0 };
    this.around = table(ring(corners, vertices), vertices, THREE.RGBAIntegerFormat, THREE.UnsignedIntType, "RGBA32UI");
    this.places = target(vertices);
    this.normals = target(vertices);
    this.first_pass = pass(PLACES, { rigid, bends, knots: this.knots });
    this.second_pass = pass(NORMALS, { places: this.places.texture, around: this.around });
    const { solid, clear, ghost } = this.draw(rest, paired(arrays.open, vertices), corners, groups, box, shared, kinds);
    this.solid = solid;
    this.clear = clear; // panes
    this.ghost = ghost; // the outlines of what has been taken away
  }

  /** The weights as textures, and the knots that leave every vertex at rest. @param {Uint16Array} rest @param {number[][]} box @param {Record<string, any>} arrays */
  hang(rest, box, { count, knots, weight }) {
    const rigid = new Float32Array(room(this.vertices, 4));
    const bends = new Int8Array(room(3 * this.vertices, 4));
    const home = new Float32Array(4 * this.count);
    const size = box[1].map((high, axis) => (high - box[0][axis]) / 65535);
    let [vertex, at] = [0, 0];
    for (let patch = 0; patch < count.length; patch++) {
      const [low, high] = [[65535, 65535, 65535], [0, 0, 0]];
      for (let v = vertex; v < vertex + count[patch]; v++) for (let axis = 0; axis < 3; axis++) {
        low[axis] = Math.min(low[axis], rest[4 * v + axis]);
        high[axis] = Math.max(high[axis], rest[4 * v + axis]);
      }
      const middle = low.map((value, axis) => (value + high[axis]) / 2);
      const half = low.map((value, axis) => Math.max((high[axis] - value) / 2, 1e-3 / size[axis]));
      const first = this.first[patch];
      for (let axis = 0; axis < 3; axis++) {
        home[4 * first + axis] = box[0][axis] + middle[axis] * size[axis];
        home[4 * (first + 1 + axis) + axis] = half[axis] * size[axis];
      }
      const more = knots[patch] - RIGID;
      for (let v = vertex; v < vertex + count[patch]; v++) {
        for (let axis = 0; axis < 3; axis++) rigid[4 * v + axis] = (rest[4 * v + axis] - middle[axis]) / half[axis];
        rigid[4 * v + 3] = 16 * first + more;
        for (let k = 0; k < more; k++) bends[BENDS * v + k] = weight[at++];
      }
      vertex += count[patch];
    }
    return {
      home,
      rigid: table(rigid, this.vertices, THREE.RGBAFormat, THREE.FloatType, "RGBA32F"),
      bends: table(bends, 3 * this.vertices, THREE.RGBAFormat, THREE.ByteType, "RGBA8_SNORM"),
    };
  }

  /** @param {Uint16Array} rest @param {Uint8Array} light @param {Uint32Array} corners @param {{part: number, start: number, count: number}[]} groups @param {number[][]} box
   * @param {Record<string, {value: any}>} shared @param {Uint8Array} kinds */
  draw(rest, light, corners, groups, box, shared, kinds) {
    const part = new Uint16Array(this.vertices);
    const [solid, clear] = [[], []].map(() => /** @type {number[]} */ ([]));
    for (const { part: which, start, count } of groups) {
      const into = kinds[which] === PANE ? clear : solid;
      this.kinds.fill(kinds[which], start, start + count);
      if (kinds[which] === LEFT_OUT) continue;
      for (let face = start; face < start + count; face++) {
        const [a, b, c, d] = corners.subarray(4 * face, 4 * face + 4);
        part[a] = part[b] = part[c] = part[d] = which;
        this.starts[face] = into.length;
        into.push(a, b, c);
        if (d !== c) into.push(a, c, d);
      }
    }
    const its = { position: new THREE.BufferAttribute(rest, 4, true), part: new THREE.BufferAttribute(part, 1), open: new THREE.BufferAttribute(light, 4, true) };
    const uniforms = { ...shared, places: { value: this.places.texture }, normals: { value: this.normals.texture }, low: { value: box[0] }, high: { value: box[1] } };
    const [body, panes] = [solid, clear].map((index) => {
      const geometry = new THREE.BufferGeometry();
      for (const [name, attribute] of Object.entries(its)) geometry.setAttribute(name, attribute);
      return geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(index), 1));
    });
    const mesh = (/** @type {THREE.BufferGeometry} */ geometry, /** @type {string} */ fragmentShader, /** @type {any} */ how, /** @type {number} */ order) => {
      const material = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: CAR_VERTEX, fragmentShader, uniforms, side: THREE.DoubleSide, ...how });
      const made = new THREE.Mesh(geometry, material);
      made.frustumCulled = false;
      made.renderOrder = order;
      return made;
    };
    const over = { transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor };
    const outlines = (/** @type {THREE.BufferGeometry} */ geometry) => mesh(geometry, GHOST_FRAGMENT, { defines: { GONE: "-1.0" }, ...over, blendDst: THREE.OneFactor }, 5);
    return {
      solid: mesh(body, CAR_FRAGMENT, { defines: { GONE: "0.0" } }, 1),
      clear: mesh(panes, GLASS_FRAGMENT, { defines: { GONE: "0.0" }, ...over, blendDst: THREE.OneMinusSrcAlphaFactor }, 4),
      ghost: new THREE.Group().add(outlines(body), outlines(panes)),
    };
  }

  /** The knots as a sum of rows of the runs. @param {import("./model.js").Term[]} terms */
  mix(terms) {
    const { now, home } = this;
    const long = home.length;
    now.set(home);
    for (const { run, row, weight } of terms) {
      const { rows, step, value } = this.moves[run];
      const [way, strain, from] = [weight * step, weight * value, row * long];
      for (let i = 0; i < long; i += 4) {
        const at = from + i;
        now[i] += way * rows[at];
        now[i + 1] += way * rows[at + 1];
        now[i + 2] += way * rows[at + 2];
        now[i + 3] += strain * rows[at + 3];
      }
    }
    this.knots.needsUpdate = true;
  }

  /** Takes out the faces that this run has lost by then, and puts back all others. @param {number} run @param {number} way m */
  tear(run, way) {
    const [{ torn }, its] = [this, this.moves[run]];
    let count = 0;
    while (count < its.gone.length && its.way[count] <= way + 1e-5) count++; // stored with fewer digits
    const kept = torn.run === run ? Math.min(torn.count, count) : 0;
    for (const face of this.moves[torn.run].gone.subarray(kept, torn.count)) this.cover(face, true);
    for (const face of its.gone.subarray(kept, count)) this.cover(face, false);
    this.torn = { run, count };
  }

  /** @param {number} face @param {boolean} there without it all its corners are one */
  cover(face, there) {
    if (this.kinds[face] === LEFT_OUT) return;
    const [a, b, c, d] = this.corners.subarray(4 * face, 4 * face + 4);
    const triangles = d === c ? [a, b, c] : [a, b, c, a, c, d];
    const index = /** @type {THREE.BufferAttribute} */ ((this.kinds[face] === PANE ? this.clear : this.solid).geometry.index);
    triangles.forEach((corner, k) => (index.array[this.starts[face] + k] = there ? corner : a));
    index.addUpdateRange(this.starts[face], triangles.length);
    index.needsUpdate = true;
  }
}

/** Runs the two passes. */
export class Passes {
  /** @param {THREE.WebGLRenderer} renderer */
  constructor(renderer) {
    this.renderer = renderer;
    this.scene = new THREE.Scene();
    this.camera = new THREE.Camera();
    const cover = new THREE.BufferGeometry();
    cover.setAttribute("position", new THREE.BufferAttribute(new Float32Array(9), 3));
    this.mesh = new THREE.Mesh(cover);
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);
  }

  /** @param {Piece} piece */
  run(piece) {
    for (const [material, into] of /** @type {const} */ ([[piece.first_pass, piece.places], [piece.second_pass, piece.normals]])) {
      this.mesh.material = material;
      this.renderer.setRenderTarget(into);
      this.renderer.render(this.scene, this.camera);
    }
    this.renderer.setRenderTarget(null);
  }
}

/** Three lines of numbers as one texel each, with room for a fourth. @param {Uint16Array} lines @param {number} count */
function placed(lines, count) {
  const made = new Uint16Array(4 * count);
  for (let axis = 0; axis < 3; axis++) for (let v = 0; v < count; v++) made[4 * v + axis] = lines[axis * count + v];
  return made;
}

/** Two lines of numbers as pairs, with room for two more. @param {Uint8Array} lines @param {number} count */
function paired(lines, count) {
  const made = new Uint8Array(4 * count);
  for (let v = 0; v < count; v++) [made[4 * v], made[4 * v + 1]] = [lines[v], lines[count + v]];
  return made;
}

/** @param {Int32Array} lines first corners as steps, the others counted from the first @param {number} count */
function joined(lines, count) {
  const made = new Uint32Array(4 * count);
  let first = 0;
  for (let face = 0; face < count; face++) {
    first += lines[face];
    made[4 * face] = first;
    for (let k = 1; k < 4; k++) made[4 * face + k] = first + lines[k * count + face];
  }
  return made;
}

/** For every vertex the next and the previous corner in two of its faces that are not neighbours, if there are such. @param {Uint32Array} corners @param {number} vertices */
function ring(corners, vertices) {
  const made = new Uint32Array(room(vertices, 4));
  for (let v = 0; v < vertices; v++) made.fill(v, 4 * v, 4 * v + 4);
  const filled = new Uint8Array(vertices);
  for (let at = 0; at < corners.length; at += 4) {
    const count = corners[at + 3] === corners[at + 2] ? 3 : 4;
    for (let k = 0; k < count; k++) {
      const [v, next, last] = [corners[at + k], corners[at + ((k + 1) % count)], corners[at + ((k + count - 1) % count)]];
      const apart = filled[v] === 1 && made[4 * v] !== last && made[4 * v + 1] !== next;
      if (filled[v] === 0 || apart) {
        made[4 * v + 2 * filled[v]] = next;
        made[4 * v + 2 * filled[v] + 1] = last;
        filled[v]++;
      }
    }
  }
  return made;
}
