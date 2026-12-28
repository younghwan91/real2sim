// A course that is already computed, shown as a film: a player like the live scene's.

import { signal } from "@preact/signals";

/** @typedef {import("../ui/transport.js").Player} Player */

/** @implements {Player} */
export class Shown {
  /** @param {import("./exact.js").Course} course @param {Pick<import("../api.js").Film, "fps" | "plays">} film
   * @param {(now: {ids: string[], poses: Float32Array}) => void} show */
  constructor(course, { fps, plays }, show) {
    this.course = course;
    this.fps = fps;
    this.slower = fps / plays;
    this.show = show;
    this.seconds = course.step * (course.count - 1);
    this.at = signal(0);
    this.playing = signal(false);
    this.speed = signal(1);
    this.last = 0;
  }

  play = () => {
    if (this.at.peek() >= this.seconds) this.seek(0);
    this.playing.value = true;
  };
  pause = () => void (this.playing.value = false);

  /** @param {number} seconds */
  seek = (seconds) => {
    this.at.value = Math.min(this.seconds, Math.max(0, seconds));
    this.draw();
  };

  /** Once per turn of the browser. @param {number} at ms */
  tick(at) {
    const passed = Math.min((at - this.last) / 1000, 0.1);
    this.last = at;
    if (!this.playing.peek()) return;
    this.seek(this.at.peek() + (passed * this.speed.peek()) / this.slower);
    if (this.at.peek() >= this.seconds) this.playing.value = false;
  }

  /** Straight between two samples, which are close. */
  draw() {
    const { ids, poses, step, count } = this.course;
    const place = Math.min(count - 1.001, this.at.peek() / step);
    const [k, share, wide] = [Math.floor(place), place % 1, 7 * ids.length];
    const now = new Float32Array(wide);
    for (let i = 0; i < wide; i += 7) {
      const [a, b] = [wide * k + i, wide * (k + 1) + i];
      const same = poses[a + 3] * poses[b + 3] + poses[a + 4] * poses[b + 4] + poses[a + 5] * poses[b + 5] + poses[a + 6] * poses[b + 6] < 0 ? -1 : 1;
      let long = 0;
      for (let axis = 0; axis < 7; axis++) {
        now[i + axis] = poses[a + axis] * (1 - share) + (axis < 3 ? 1 : same) * poses[b + axis] * share;
        if (axis > 2) long += now[i + axis] ** 2;
      }
      for (let axis = 3; axis < 7; axis++) now[i + axis] /= Math.sqrt(long);
    }
    this.show({ ids, poses: now });
  }
}
