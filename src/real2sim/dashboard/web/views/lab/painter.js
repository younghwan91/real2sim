// Pictures of runs: the motion that the scene's own engine computed, drawn by the live stage's painter into the film's empty room.

import { bring } from "../../stage/bring.js";
import { unpack } from "../../stage/pack.js";
import { Scene3D } from "../../stage/scene3d.js";
import { t } from "../../state.js";

/** Where everything is at any moment of a run. */
export class Motion {
  /** @param {string} address of `motion.bin` @param {AbortSignal} over */
  static async of(address, over) {
    const { head, arrays } = unpack(await (await bring(address, over)).arrayBuffer());
    return new Motion(head, arrays.poses);
  }

  /** @param {{things: string[], t0: number, step: number}} head @param {Float32Array} poses seven numbers for each thing at each sample */
  constructor({ things, t0, step }, poses) {
    this.t0 = t0;
    this.step = step;
    this.poses = poses;
    this.row = 7 * things.length;
    this.count = poses.length / this.row;
    this.now = { ids: things, poses: new Float32Array(this.row) };
  }

  /** @param {number} t clip time, s; before the first and after the last sample nothing moves */
  at(t) {
    const place = Math.min(this.count - 1, Math.max(0, (t - this.t0) / this.step));
    const first = Math.min(this.count - 2, Math.floor(place));
    const share = place - first;
    const [a, b] = [first * this.row, (first + 1) * this.row];
    for (let k = 0; k < this.row; k++) this.now.poses[k] = this.poses[a + k] + share * (this.poses[b + k] - this.poses[a + k]);
    return this.now; // samples lie so close that a turn between two of them needs no more than this
  }
}

// Until the next picture, times as long as the last one took: without a graphics card the pictures are made by the processor that also has to
// compute the runs, and while it does they come first.
const BREATH = { resting: 1.5, computing: 8 };
const SWIFT_MS = 8; // a picture that takes no longer needs no pause

/** Draws one scene, as large as it is shown and as often as this computer can. */
export class Painter {
  /** @param {string} address of the scene, or of a try with things of its own @param {[number, number]} size px @param {AbortSignal} over */
  static async open(address, size, over) {
    const world = await (await bring(`${address}/world.json`, over)).json();
    // `motion.bin` has one pose for each thing, which says nothing about the shape of what bends
    if (world.things.some((/** @type {{bends: boolean}} */ { bends }) => bends)) throw Object.assign(new Error("it bends"), { say: { en: t("lab.bends"), ko: t("lab.bends") } });
    const canvas = document.createElement("canvas");
    const made = new Painter(canvas, await Scene3D.open(canvas, address, world, over));
    made.resize(size);
    return made;
  }

  /** @param {HTMLCanvasElement} canvas @param {Scene3D} scene */
  constructor(canvas, scene) {
    this.canvas = canvas;
    this.scene = scene;
    this.kept = document.createElement("canvas"); // the scene draws nothing when nothing has moved, and its own canvas does not keep a picture
    this.took = /** @type {number | null} */ (null); // ms, for one picture of this size
    this.last = 0;
  }

  /** @param {[number, number]} size px */
  resize([width, height]) {
    this.scene.resize(width, height, 1);
    Object.assign(this.kept, { width, height });
    this.took = null;
  }

  /** Whether the last picture is long enough ago. @param {boolean} computing whether runs are on their way */
  rested(computing) {
    const pause = (this.took ?? 0) <= SWIFT_MS ? 0 : /** @type {number} */ (this.took) * BREATH[computing ? "computing" : "resting"];
    return performance.now() - this.last >= pause;
  }

  /** The picture of a moment; it stays until the next one. @param {Motion} motion @param {number} t */
  draw(motion, t) {
    const begin = performance.now();
    this.scene.show(/** @type {any} */ (motion.at(t)));
    if (/** @type {any} */ (this.scene.draw()) === false) return this.kept;
    this.kept.getContext("2d")?.drawImage(this.canvas, 0, 0);
    if (this.took === null) {
      const probe = /** @type {OffscreenCanvasRenderingContext2D} */ (new OffscreenCanvas(1, 1).getContext("2d"));
      probe.drawImage(this.kept, 0, 0);
      probe.getImageData(0, 0, 1, 1); // waits until the picture is there: only so one learns how long it takes
      this.took = performance.now() - begin;
    }
    this.last = performance.now();
    return this.kept;
  }

  close() {
    this.scene.close();
  }
}
