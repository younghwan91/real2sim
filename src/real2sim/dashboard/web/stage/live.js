// The live scene as the page sees it. It asks the worker for exactly the time that has passed since the last picture, and keeps what can be undone.

import { signal } from "@preact/signals";
import { NOTHING } from "./model.js";

const LONGEST = 1 / 15; // s; after a longer wait the scene goes on slower instead of jumping
const MOST_UNDONE = 50;

/** @typedef {{ids: string[], poses: Float32Array, running: boolean, stopped: boolean, asleep: boolean, t: number}} Now */
/** @typedef {import("./engine.js").Moment} Moment */
/** @typedef {import("./model.js").Changes} Changes */

export class Live {
  /** @param {string} library address of mujoco.js @param {any} world @param {any} ways @param {(now: Now) => void} shown hears every new state */
  constructor(library, world, ways, shown) {
    this.shown = shown;
    this.worker = new Worker(new URL("./physics.js", import.meta.url), { type: "module" });
    /** @type {{done: (value: any) => void, fail: (error: Error) => void}[]} */
    this.waiting = [];
    this.worker.onmessage = ({ data }) => {
      const { done, fail } = /** @type {any} */ (this.waiting.shift());
      if (data.error) return fail(new Error(data.error));
      this.hear(data.now);
      done(data.value);
    };
    this.worker.onerror = (event) => this.waiting.splice(0).forEach(({ fail }) => fail(new Error(event.message)));
    this.changes = signal(NOTHING);
    this.playing = signal(false); // the film's clock runs, and time does
    this.begun = signal(false); // the clock has been started since the first moment
    this.touched = signal(false); // it is no longer the scene of the film
    this.rate = signal(1);
    this.undoable = signal(/** @type {Moment[]} */ ([]));
    this.start = /** @type {Moment | null} */ (null); // how it was when the clock was started
    this.aim = /** @type {{id: string, pos: number[], quat: number[]} | null} */ (null); // where the hand wants what it holds
    this.t = world.t0;
    this.last = 0;
    this.busy = false;
    this.ready = this.ask("open", library, world, ways);
  }

  /** @param {Now} now */
  hear(now) {
    this.playing.value = now.running && !now.stopped;
    this.begun.value = now.running;
    this.t = now.t;
    this.shown(now);
  }

  /** @param {string} call @param {any[]} args @returns {Promise<any>} */
  ask(call, ...args) {
    return new Promise((done, fail) => {
      this.waiting.push({ done, fail });
      this.worker.postMessage({ call, args });
    });
  }

  /** Once per picture. @param {number} at time of the picture, ms */
  tick(at) {
    const passed = Math.min((at - this.last) / 1000, LONGEST);
    this.last = at;
    if (this.busy) return;
    this.busy = true;
    if (this.aim) this.ask("hold", this.aim.id, this.aim.pos, this.aim.quat);
    this.ask("advance", passed * this.rate.peek()).finally(() => (this.busy = false));
  }

  // --- time ---

  async play() {
    if (!this.begun.peek()) this.start = await this.ask("save");
    await this.ask("time", { running: true, stopped: false });
  }

  stop() {
    return this.ask("time", { stopped: true });
  }

  /** @param {number} seconds */
  async stepOn(seconds) {
    if (!this.playing.peek()) await this.play();
    await this.ask("advance", seconds);
    await this.stop();
  }

  /** To the moment before the clock was started, with everything where it was then. */
  async back() {
    if (!this.start) return;
    await this.remember();
    this.changes.value = this.start.changes;
    await this.ask("restore", this.start);
  }

  /** The scene of the film, without any change. */
  async asFilmed() {
    await this.remember();
    this.changes.value = NOTHING;
    this.start = null;
    this.touched.value = false;
    await this.ask("begin", NOTHING);
  }

  // --- changes ---

  /** Remembers how it is now, for undo. */
  async remember() {
    const moment = { ...(await this.ask("save")), touched: this.touched.peek(), start: this.start };
    this.undoable.value = [...this.undoable.peek(), moment].slice(-MOST_UNDONE);
  }

  async undo() {
    const moment = /** @type {any} */ (this.undoable.peek().at(-1));
    if (!moment) return;
    this.undoable.value = this.undoable.peek().slice(0, -1);
    this.changes.value = moment.changes;
    this.touched.value = moment.touched;
    this.start = moment.start;
    await this.ask("restore", moment);
  }

  /** @param {(before: Changes) => Changes} how @param {boolean} [remembered] whether undo comes back to before it */
  async change(how, remembered = true) {
    if (remembered) await this.remember();
    this.changes.value = how(this.changes.peek());
    this.touched.value = true;
    await this.ask("build", this.changes.peek());
  }

  /** Let go of what is held; time goes on. @param {number[]} speed m/s with which it flies on */
  letGo(speed) {
    this.aim = null;
    this.touched.value = true;
    return this.ask("release", speed);
  }

  close() {
    this.worker.terminate();
  }
}
