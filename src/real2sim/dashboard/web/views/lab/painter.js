// Pictures of runs: the motion that the scene's own engine computed, drawn by the live stage's painter into the film's empty room.

import { bring } from "../../stage/bring.js";
import { unpack } from "../../stage/pack.js";
import { Scene3D } from "../../stage/scene3d.js";
import { t } from "../../state.js";
import { Motion } from "./motion.js";

/** @param {string} address of `motion.bin` @param {AbortSignal} over */
export async function motionOf(address, over) {
  const { head, arrays } = unpack(await (await bring(address, over)).arrayBuffer());
  return new Motion(head, arrays.poses);
}

// Until the next picture, times as long as the last one took: without a graphics card the pictures are made by the processor that also has to
// compute the runs, and while it does they come first.
const BREATH = { resting: 1.5, computing: 8 };
const SWIFT_MS = 8; // a picture that takes no longer needs no pause
// While a film plays there, its pictures are only so fine that one takes about this long; what stands still is always sharp.
const PLAYS_MS = 40;
const COARSEST = 0.4;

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
    this.took = /** @type {number | null} */ (null); // ms, for one picture as fine as they are now
    this.sharp = /** @type {number | null} */ (null); // ms, for one as fine as it can be
    this.size = /** @type {[number, number]} */ ([1, 1]);
    this.share = 1; // of that fineness, along each side
    this.last = 0;
  }

  /** @param {[number, number]} size px */
  resize(size) {
    this.size = size;
    this.sharp = null;
    this.fit(1);
  }

  /** @param {number} share */
  fit(share) {
    const [width, height] = this.size.map((long) => Math.round(long * share));
    this.scene.resize(width, height, 1);
    Object.assign(this.kept, { width, height });
    this.share = share;
    this.took = null;
  }

  /** Whether the last picture is drawn: more of them would pile up in the browser, and what one sees would be seconds old. */
  ready() {
    return !this.scene.busy();
  }

  /** Whether it is also long enough ago. @param {boolean} computing whether runs are on their way */
  rested(computing) {
    if (!this.ready()) return false;
    const pause = (this.took ?? 0) <= SWIFT_MS ? 0 : /** @type {number} */ (this.took) * BREATH[computing ? "computing" : "resting"];
    return performance.now() - this.last >= pause;
  }

  /** The picture of a moment; it stays until the next one. @param {Motion} motion @param {number} t @param {boolean} [plays] whether others follow at once */
  draw(motion, t, plays = false) {
    const share = plays && this.sharp !== null ? Math.min(1, Math.max(COARSEST, Math.sqrt(PLAYS_MS / this.sharp))) : 1;
    if (share !== this.share) this.fit(share);
    const begin = performance.now();
    this.scene.show(/** @type {any} */ (motion.at(t)));
    if (/** @type {any} */ (this.scene.draw()) === false) return this.kept;
    this.kept.getContext("2d")?.drawImage(this.canvas, 0, 0);
    if (this.took === null) {
      const probe = /** @type {OffscreenCanvasRenderingContext2D} */ (new OffscreenCanvas(1, 1).getContext("2d"));
      probe.drawImage(this.kept, 0, 0);
      probe.getImageData(0, 0, 1, 1); // waits until the picture is there: only so one learns how long it takes
      this.took = performance.now() - begin;
      if (this.share === 1) this.sharp = this.took;
    }
    this.last = performance.now();
    return this.kept;
  }

  close() {
    this.scene.close();
  }
}
