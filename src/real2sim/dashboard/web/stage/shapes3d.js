// Small makers for the 3D stage: geometry from a mesh or from a shape of the engine, colours of the page, the film's lens and its curve.

import * as THREE from "three";

/** @param {any} mesh as `unpack` gives it */
export function drawn({ head, arrays }) {
  const made = new THREE.BufferGeometry();
  made.setAttribute("position", new THREE.BufferAttribute(arrays.position, 3));
  made.setAttribute("normal", new THREE.BufferAttribute(arrays.normal, 3));
  made.setAttribute("uv", new THREE.BufferAttribute(arrays.uv, 2));
  made.setIndex(new THREE.BufferAttribute(arrays.index, 1));
  head.groups.forEach((/** @type {any} */ { start, count }, /** @type {number} */ k) => made.addGroup(start, count, k));
  return made;
}

const INSIDE = 5e-5; // m, from a triangle outwards: when that is still inside of another piece, nobody sees the triangle

/** A thing as the engine has it, all of its pieces in one: a few triangles. Those between two pieces are left out, or every seam would throw a
 * shadow. @param {import("./model.js").Shape[]} shapes */
export function solid(shapes) {
  const pieces = shapes.map((shape) => {
    const { pos, quat } = shape;
    const turn = new THREE.Quaternion(quat[1], quat[2], quat[3], quat[0]);
    return piece(shape).applyMatrix4(new THREE.Matrix4().compose(new THREE.Vector3(...pos), turn, new THREE.Vector3(1, 1, 1)));
  });
  const sides = shapes.length > 1 ? pieces.map(planes) : [];
  const [position, normal, index] = [[], [], []].map(() => /** @type {number[]} */ ([]));
  pieces.forEach((its, k) => {
    const first = position.length / 3;
    if (!its.getAttribute("normal")) its.computeVertexNormals();
    const corners = /** @type {THREE.BufferAttribute} */ (its.index).array;
    for (let at = 0; at < corners.length; at += 3) {
      const hidden = sides[k]?.[at / 3] && sides.some((others, i) => i !== k && within(sides[k][at / 3], others));
      if (!hidden) index.push(first + corners[at], first + corners[at + 1], first + corners[at + 2]);
    }
    for (const x of its.getAttribute("position").array) position.push(x);
    for (const x of its.getAttribute("normal").array) normal.push(x);
    its.dispose();
  });
  const made = new THREE.BufferGeometry();
  made.setAttribute("position", new THREE.BufferAttribute(new Float32Array(position), 3));
  made.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(normal), 3));
  made.setAttribute("uv", new THREE.BufferAttribute(new Float32Array((2 * position.length) / 3), 2));
  made.setIndex(index);
  return made;
}

/** Of every triangle of a convex piece: its normal outwards, how far its plane is from the origin, and its middle. @param {THREE.BufferGeometry} piece */
function planes(piece) {
  const [places, index] = [piece.getAttribute("position"), /** @type {THREE.BufferAttribute} */ (piece.index)];
  piece.computeBoundingBox();
  const centre = /** @type {THREE.Box3} */ (piece.boundingBox).getCenter(new THREE.Vector3());
  return Array.from({ length: index.count / 3 }, (_, k) => {
    const [a, b, c] = [0, 1, 2].map((i) => new THREE.Vector3().fromBufferAttribute(places, index.getX(3 * k + i)));
    const middle = a.clone().add(b).add(c).divideScalar(3);
    const normal = b.sub(a).cross(c.sub(a)).normalize();
    if (normal.dot(middle.clone().sub(centre)) < 0) normal.negate();
    return { normal, far: normal.dot(a), middle };
  });
}

/** Whether what lies right outside of a triangle is inside of another piece. @param {{normal: THREE.Vector3, middle: THREE.Vector3}} side
 * @param {{normal: THREE.Vector3, far: number}[]} others */
function within({ normal, middle }, others) {
  const place = middle.clone().addScaledVector(normal, INSIDE);
  return others.every((side) => side.normal.dot(place) <= side.far);
}

/** @param {import("./model.js").Shape} shape @returns {THREE.BufferGeometry} */
function piece({ kind, size, vertices, faces }) {
  if (kind === "box") return new THREE.BoxGeometry(2 * size[0], 2 * size[1], 2 * size[2]);
  if (kind === "sphere") return new THREE.SphereGeometry(size[0], 32, 24);
  if (kind === "cylinder") return new THREE.CylinderGeometry(size[0], size[0], 2 * size[1], 32).rotateX(Math.PI / 2);
  if (kind === "capsule") return new THREE.CapsuleGeometry(size[0], 2 * size[1], 8, 24).rotateX(Math.PI / 2);
  const made = new THREE.BufferGeometry();
  made.setAttribute("position", new THREE.BufferAttribute(new Float32Array((vertices ?? []).flat()), 3));
  made.setIndex((faces ?? []).flat());
  return made;
}

const TABLE_M = 3; // from its middle to its edge; it fades out long before

/** The level of the table, up to the walls that stand on it. @param {THREE.Vector3} middle of the things @param {{normal: THREE.Vector3, point: THREE.Vector3}[]} walls */
export function table(middle, walls) {
  let corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => new THREE.Vector2(middle.x + TABLE_M * x, middle.y + TABLE_M * y));
  for (const { normal, point } of walls) {
    const off = (/** @type {{x: number, y: number}} */ at) => (at.x - point.x) * normal.x + (at.y - point.y) * normal.y;
    const side = Math.sign(off(middle));
    corners = corners.flatMap((corner, k) => {
      const before = corners.at(k - 1) ?? corner;
      const [a, b] = [side * off(before), side * off(corner)];
      const crossing = a * b < 0 ? [before.clone().lerp(corner, a / (a - b))] : [];
      return b >= 0 ? [...crossing, corner] : crossing;
    });
  }
  return new THREE.ShapeGeometry(new THREE.Shape(corners));
}

/** A colour of the page, as display values. @param {string} name of a token */
export function token(name) {
  const { r, g, b } = new THREE.Color().setStyle(getComputedStyle(document.documentElement).getPropertyValue(name).trim(), THREE.LinearSRGBColorSpace);
  return new THREE.Vector3(r, g, b);
}

/** How much a surface mirrors when one looks straight at it. @param {number} ior */
export const mirrored = (ior) => ((ior - 1) / (ior + 1)) ** 2;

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

/** The film's curve turned round: linear light -> display value. @param {number[]} curve linear light at the display levels 0 to 255 */
export function encoded(curve) {
  const count = 4096;
  const made = new Float32Array(4 * count);
  for (let k = 0, level = 0; k < count; k++) {
    const light = k / (count - 1);
    while (level < 254 && curve[level + 1] < light) level++;
    made[4 * k] = Math.min(1, Math.max(0, (level + (light - curve[level]) / (curve[level + 1] - curve[level])) / 255));
  }
  const table = new THREE.DataTexture(made, count, 1, THREE.RGBAFormat, THREE.FloatType);
  table.needsUpdate = true;
  return table;
}
