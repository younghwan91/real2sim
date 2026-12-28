// The picture: the car as the knots have it, the obstacle, the floor, and from where one looks at them.

import * as THREE from "three";
import { Orbit } from "./orbit.js";
import { FLOOR_FRAGMENT, OBSTACLE_FRAGMENT, THING_VERTEX } from "./shaders.js";
import { LEFT_OUT, PANE, Passes, Piece } from "./patches.js";

const FOV = 30; // degrees, up and down
const RAD = Math.PI / 180;
const WHOLE = 1.3; // width over height of a picture into which all of the car fits; a narrower one is taken from farther away
const [SLOW_MS, PATIENCE, LEAST] = [30, 12, 0.75]; // so many pictures in a row that take longer: fewer pixels, but not less than this

/** @type {Record<string, import("./orbit.js").Look>} */
export const LOOKS = {
  corner: { around: -60 * RAD, up: 18 * RAD, far: 8.4, at: [-1.55, 0, 0.75] },
  side: { around: -90 * RAD, up: 4 * RAD, far: 8.6, at: [-1.75, 0, 0.85] },
  front: { around: -28 * RAD, up: 16 * RAD, far: 6.0, at: [-0.7, 0, 0.7] },
  above: { around: -90 * RAD, up: 86 * RAD, far: 8.8, at: [-1.75, 0, 0.5] },
  below: { around: -90 * RAD, up: -62 * RAD, far: 8.2, at: [-1.6, 0, 0.3] },
};

/** With what the laboratory sprayed the underside for its camera in the pit; linear. */
const SPRAY = /** @type {Record<string, [number, number, number]>} */ ({
  white: [0.5, 0.5, 0.53],
  green: [0.02, 0.11, 0.08],
  gold: [0.42, 0.27, 0.16],
  yellow: [0.36, 0.3, 0.04],
  orange: [0.62, 0.13, 0.02],
  blue: [0.015, 0.045, 0.25],
  red: [0.45, 0.015, 0.02],
});

/** What each look is made of: colour (linear), metal, rough, clear coat. */
const FINISH = /** @type {Record<string, [number, number, number, number, number, number]>} */ ({
  paint: [0.36, 0.008, 0.016, 0.0, 0.42, 1],
  glass: [0.02, 0.025, 0.03, 0.0, 0.05, 1],
  lamp: [0.62, 0.65, 0.68, 0.35, 0.18, 1],
  rubber: [0.018, 0.018, 0.019, 0.0, 0.7, 0],
  wheel: [0.16, 0.165, 0.175, 0.6, 0.38, 0],
  plastic: [0.022, 0.023, 0.025, 0.0, 0.5, 0],
  bare: [0.3, 0.31, 0.32, 0.55, 0.46, 0],
  engine: [0.2, 0.205, 0.21, 0.8, 0.4, 0],
  seat: [0.055, 0.05, 0.046, 0.0, 0.85, 0],
  trim: [0.045, 0.043, 0.042, 0.0, 0.65, 0],
});

export class Stage {
  /** @param {HTMLElement} place @param {HTMLCanvasElement} canvas @param {{name: string, look: string, depth: number, spray?: string, left_out?: true}[]} parts */
  constructor(place, canvas, parts) {
    this.place = place;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.setClearColor(0x0c0d0f, 1);
    this.passes = new Passes(this.renderer);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 60);
    this.kinds = Uint8Array.from(parts, ({ look, left_out }) => (left_out ? LEFT_OUT : look === "glass" ? PANE : 0));
    this.shared = {
      cabin: { value: new THREE.Matrix4() },
      seen: { value: new THREE.Matrix4() },
      eye: { value: new THREE.Vector3() },
      parts: { value: this.finishes(parts) },
      peel: { value: 0 },
      bent: { value: 0 },
      cut: { value: new THREE.Vector4(0, 0, 0, 1) },
      stage: { value: new THREE.Vector3(12, 13, 15).divideScalar(255) }, // --stage
      shade: { value: new THREE.Vector4(-2.1, 0, 2.1, 0.85) },
    };
    /** @type {Piece[]} */
    this.pieces = [];
    this.floor = this.thing(new THREE.PlaneGeometry(18, 18), FLOOR_FRAGMENT, { transparent: true, depthWrite: false }, 0);
    this.floor.position.set(-1.8, 0, 0);
    this.obstacle = null;
    this.orbit = new Orbit(place, LOOKS.corner, () => this.ask());
    this.film = /** @type {{K: number[][], size: number[], T_page_cam: number[][]} | null} */ (null); // the camera to look through, if not from anywhere
    this.waiting = 0;
    this.moved = false;
    this.sharp = Math.min(devicePixelRatio, 2);
    this.last = 0; // ms, the picture before
    this.slow = 0; // pictures in a row that took long
    new ResizeObserver(() => this.fit()).observe(place);
    canvas.addEventListener("webglcontextrestored", () => { // the places of the vertices are gone with the card's memory
      this.moved = true;
      this.ask();
    });
    this.fit();
  }

  /** A row of colours, one of finishes, and one of the colours seen from below. @param {{look: string, depth: number, spray?: string}[]} parts */
  finishes(parts) {
    const wide = parts.length;
    const data = new Float32Array(3 * 4 * wide);
    parts.forEach(({ look, depth, spray }, i) => {
      const [red, green, blue, metal, rough, coat] = FINISH[look];
      data.set([red, green, blue, metal], 4 * i);
      const rolls = look === "rubber" || look === "wheel"; // seen from outside, although it stays to the end
      data.set([rough, coat, Number(look === "glass"), depth + (rolls ? 0.5 : 0)], 4 * (wide + i));
      if (spray && SPRAY[spray]) data.set([...SPRAY[spray], 1], 4 * (2 * wide + i));
    });
    const texture = new THREE.DataTexture(data, wide, 3, THREE.RGBAFormat, THREE.FloatType);
    texture.needsUpdate = true;
    return texture;
  }

  /** @param {THREE.BufferGeometry} geometry @param {string} fragmentShader @param {any} how @param {number} order @param {Record<string, any>} [more] */
  thing(geometry, fragmentShader, how, order, more = {}) {
    const { seen, eye, stage, shade } = this.shared;
    const material = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: THING_VERTEX, fragmentShader, uniforms: { seen, eye, stage, shade, ...more }, ...how });
    const made = new THREE.Mesh(geometry, material);
    made.frustumCulled = false;
    made.renderOrder = order;
    this.scene.add(made);
    return made;
  }

  /** One more piece of the car. @param {{head: any, arrays: Record<string, any>}} file @param {import("./patches.js").Moves[]} moves run by run */
  add(file, moves) {
    const piece = new Piece(file, moves, this.shared, this.kinds);
    this.pieces.push(piece);
    this.scene.add(piece.solid, piece.clear, piece.ghost);
  }

  /** @param {{kind: string, size_m: number[], y: number, x: number}} its */
  stand({ kind, size_m, x, y }) {
    if (this.obstacle) {
      this.scene.remove(this.obstacle);
      this.obstacle.geometry.dispose();
    }
    const pole = kind === "pole";
    const [deep, wide, high] = /** @type {[number, number, number]} */ (pole ? [size_m[0], size_m[0], size_m[1]] : size_m);
    const geometry = pole ? new THREE.CylinderGeometry(deep / 2, deep / 2, high, 48).rotateX(Math.PI / 2) : new THREE.BoxGeometry(deep, wide, high);
    const over = { transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, depthWrite: false, side: THREE.DoubleSide };
    this.obstacle = this.thing(geometry, OBSTACLE_FRAGMENT, over, 3, { size: { value: new THREE.Vector3(deep, wide, high) } });
    this.obstacle.position.set(x + deep / 2, y, high / 2);
    this.ask();
  }

  /** @param {ArrayLike<number>} cabin three rows of four @param {number} way m, how far it has gone since the first touch: so much shorter is its shade */
  move(cabin, way) {
    const m = cabin;
    this.shared.cabin.value.set(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], 0, 0, 0, 1);
    this.shared.shade.value.set(m[3] - 2.15 - way / 2, m[7], 2.05 - way / 2, 0.82);
    this.moved = true;
    this.ask();
  }

  fit() {
    const [wide, high] = [this.place.clientWidth, this.place.clientHeight];
    if (!wide || !high) return;
    this.renderer.setPixelRatio(this.sharp);
    this.renderer.setSize(wide, high, false);
    this.camera.aspect = wide / high;
    this.ask();
  }

  /** Draw once before the next picture of the screen, however often it is asked for. */
  ask() {
    this.waiting ||= requestAnimationFrame((now) => {
      this.waiting = 0;
      this.keep_pace(now);
      this.draw();
    });
  }

  /** A weak graphics card gets fewer pixels, so that the car still follows the finger. @param {number} now ms */
  keep_pace(now) {
    const took = now - this.last;
    this.last = now;
    if (took > 250) return; // nobody asked for a while
    this.slow = took > SLOW_MS ? this.slow + 1 : 0;
    if (this.slow < PATIENCE || this.sharp <= LEAST) return;
    this.sharp = Math.max(LEAST, this.sharp * 0.75);
    this.slow = 0;
    this.fit();
  }

  draw() {
    if (this.moved) for (const piece of this.pieces) this.passes.run(piece);
    for (const { ghost } of this.pieces) ghost.visible = this.shared.peel.value > 0;
    this.moved = false;
    const { camera } = this;
    if (this.film) this.as_film(camera);
    else {
      this.orbit.place(camera, Math.max(1, WHOLE / camera.aspect));
      camera.updateProjectionMatrix();
    }
    camera.updateMatrixWorld();
    this.shared.seen.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.shared.eye.value.setFromMatrixPosition(camera.matrixWorld);
    this.renderer.render(this.scene, camera);
  }

  /** The film's picture fits into this one, and around it one sees more. @param {THREE.PerspectiveCamera} camera */
  as_film(camera) {
    const { K, size, T_page_cam: T } = /** @type {NonNullable<Stage["film"]>} */ (this.film);
    const [wide, high] = [this.place.clientWidth, this.place.clientHeight];
    const scale = Math.min(wide / size[0], high / size[1]);
    const [fx, fy] = [K[0][0] * scale, K[1][1] * scale];
    const [cx, cy] = [K[0][2] * scale + (wide - size[0] * scale) / 2, K[1][2] * scale + (high - size[1] * scale) / 2];
    const { near, far } = camera;
    camera.projectionMatrix.makePerspective((-near * cx) / fx, (near * (wide - cx)) / fx, (near * cy) / fy, (-near * (high - cy)) / fy, near, far);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    // its cameras look along +z with y down
    camera.matrixWorld.set(T[0][0], -T[0][1], -T[0][2], T[0][3], T[1][0], -T[1][1], -T[1][2], T[1][3], T[2][0], -T[2][1], -T[2][2], T[2][3], 0, 0, 0, 1);
    camera.matrixWorld.decompose(camera.position, camera.quaternion, camera.scale);
  }
}
