// The live scene as the page sees it: a player whose film is computed while one looks. It asks the worker for exactly the time that has passed
// since the last picture.

import { signal } from "@preact/signals";
import { NOTHING } from "./model.js";

const LONGEST = 1 / 15; // s; after a longer wait the scene goes on slower instead of jumping
const EVEN = [1 / 60, 1 / 120, 1 / 90, 1 / 75, 1 / 144]; // s; a wait near one of these is one of these: the browser's clock trembles, screens do not

/** @typedef {{ids: string[], poses: Float32Array, begun: boolean, plays: boolean, over: boolean, moves: boolean, seconds: number, touched: boolean, changes: Changes, undoable: number}} Now */
/** @typedef {import("./model.js").Changes} Changes */
/** @typedef {import("../ui/transport.js").Player} Player */

/** @implements {Player} */
export class Live {
  /** @param {string} library address of mujoco.js @param {any} world @param {any} ways @param {Pick<import("../api.js").Film, "fps" | "plays">} film
   * @param {(now: Now) => void} shown hears every new state */
  constructor(library, world, ways, { fps, plays }, shown) {
    this.shown = shown;
    this.seconds = world.seconds;
    this.fps = fps;
    this.slower = fps / plays;
    this.at = signal(0);
    this.playing = signal(false);
    this.speed = signal(1);
    this.begun = signal(false); // the clock has been started
    this.touched = signal(false); // it is no longer the scene of the film
    this.changes = signal(NOTHING);
    this.undoable = signal(0);
    this.rested = signal(0); // how often everything has come to rest
    this.aim = /** @type {{id: string, pos: number[], quat: number[]} | null} */ (null); // where the hand wants what it holds
    this.moves = false; // whether there is anything to compute
    this.over = false; // the clock has run and everything has come to rest
    this.now = /** @type {Now | null} */ (null);
    this.last = 0;
    this.busy = false;
    this.wanted = /** @type {Changes | null} */ (null); // the newest changes, until the engine has them
    this.changing = /** @type {Promise<void> | null} */ (null);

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
    this.ready = this.ask("open", library, world, ways);
  }

  /** @param {Now} now */
  hear(now) {
    this.now = now;
    this.at.value = Math.min(this.seconds, now.seconds);
    if (this.moves && !now.moves) this.rested.value++;
    this.moves = now.moves;
    this.over = now.over;
    this.playing.value = now.plays;
    this.begun.value = now.begun;
    this.touched.value = now.touched;
    this.undoable.value = now.undoable;
    if (!this.wanted && JSON.stringify(now.changes) !== JSON.stringify(this.changes.peek())) this.changes.value = now.changes;
    this.shown(now);
  }

  /** @param {string} call @param {any[]} args @returns {Promise<any>} */
  ask(call, ...args) {
    return new Promise((done, fail) => {
      this.waiting.push({ done, fail });
      this.worker.postMessage({ call, args });
    });
  }

  /** Once per picture. What was filmed in slow motion goes on in slow motion, but as fast as the hand while that holds something.
   * @param {number} at time of the picture, ms */
  tick(at) {
    const passed = (at - this.last) / 1000;
    this.last = at;
    if (this.busy || !(this.moves || this.aim)) return;
    this.busy = true;
    if (this.aim) this.ask("hold", this.aim.id, this.aim.pos, this.aim.quat);
    this.ask("advance", (Math.min(even(passed), LONGEST) * this.speed.peek()) / (this.aim ? 1 : this.slower)).finally(() => (this.busy = false));
  }

  /** At the end it begins anew, as a film does. */
  play = () => {
    if (this.over) this.seek(0);
    this.ask("play");
  };
  pause = () => void this.ask("pause");
  /** @param {number} seconds */
  seek = (seconds) => void this.ask("seek", seconds);

  /** @param {(before: Changes) => Changes} how @param {boolean} [remembered] whether undo comes back to before it */
  change(how, remembered = true) {
    if (remembered && this.wanted) this.ask("change", this.wanted);
    if (remembered) this.ask("remember");
    this.changes.value = this.wanted = how(this.changes.peek());
    this.changing ??= this.settle();
    return this.changing;
  }

  /** Until the engine has the newest changes. While one slides there are more of them than models can be made: those between are left out. */
  async settle() {
    for (let sent = null; sent !== this.wanted; ) {
      sent = this.wanted;
      await this.ask("change", sent);
    }
    this.wanted = this.changing = null;
  }

  /** The scene of the film, without any change. */
  asFilmed() {
    this.ask("remember");
    return this.ask("begin", NOTHING);
  }

  undo = () => this.ask("undo");

  /** Let go of what is held; time goes on. @param {number[]} speed m/s with which it flies on */
  letGo(speed) {
    this.aim = null;
    return this.ask("release", speed);
  }

  close() {
    this.worker.terminate();
  }
}

/** @param {number} seconds */
const even = (seconds) => EVEN.find((one) => Math.abs(seconds / one - 1) < 0.08) ?? seconds;
