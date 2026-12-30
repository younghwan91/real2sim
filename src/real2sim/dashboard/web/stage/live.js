// The live scene as the page sees it: a player whose film is computed while one looks. It asks the worker for exactly the time that has passed
// since the last picture.

import { signal } from "@preact/signals";
import { NOTHING } from "./model.js";

const LONGEST = 1 / 15; // s; after a longer wait the scene goes on slower instead of jumping
const EVEN = [1 / 60, 1 / 120, 1 / 90, 1 / 75, 1 / 144]; // s; a wait near one of these is one of these: the browser's clock trembles, screens do not

/** @typedef {{ids: string[], poses: Float32Array, begun: boolean, plays: boolean, over: boolean, moves: boolean, held: string | null, seconds: number, touched: boolean, changes: Changes, undoable: number}} Now */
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
    this.later = signal(/** @type {Changes | null} */ (null)); // what was changed after the time that one has gone back to
    this.acts = 0; // how often somebody has changed something
    this.places = /** @type {(changes: Changes) => Record<string, number[][]>} */ (() => ({})); // for `Engine.change`
    this.aim = /** @type {{id: string, pos: number[], quat: number[]} | null} */ (null); // where the hand wants what it holds
    this.moves = false; // whether there is anything to compute
    this.over = false; // nothing more comes from here on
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

  /** At the end it begins anew, as a film does, with all that was changed on the way: what somebody has just put in does not go again. */
  play = async () => {
    if (this.over) {
      const changed = this.changes.peek();
      await this.seek(0);
      if (this.later.peek()) await this.change(() => changed);
    }
    this.ask("play");
  };
  /** After the thumb has been let go: the end stays the end. */
  goOn = () => void this.ask("play");
  pause = () => void this.ask("pause");
  /** Before a change it is not there, and on the way back to it it comes again; who plays from there goes on without it. @param {number} seconds */
  seek = async (seconds) => {
    const [acts, changed] = [this.acts, this.later.peek() ?? this.changes.peek()];
    await this.ask("seek", seconds);
    if (acts === this.acts) this.later.value = JSON.stringify(changed) === JSON.stringify(this.now?.changes) ? null : changed;
  };

  /** What comes now is no longer before anything. */
  act() {
    this.acts++;
    this.later.value = null;
  }

  /** @param {(before: Changes) => Changes} how @param {boolean} [remembered] whether undo comes back to before it */
  change(how, remembered = true) {
    this.act();
    if (remembered && this.wanted) this.ask("change", this.wanted, this.places(this.wanted));
    if (remembered) this.ask("remember");
    this.changes.value = this.wanted = how(this.changes.peek());
    this.changing ??= this.settle();
    return this.changing;
  }

  /** Until the engine has the newest changes. While one slides there are more of them than models can be made: those between are left out. */
  async settle() {
    for (let sent = null; sent !== this.wanted; ) {
      sent = this.wanted;
      await this.ask("change", sent, this.places(/** @type {Changes} */ (sent)));
    }
    this.wanted = this.changing = null;
  }

  /** The scene of the film, without any change. */
  asFilmed() {
    this.act();
    this.ask("remember");
    return this.ask("begin", NOTHING);
  }

  undo = () => {
    this.act();
    return this.ask("undo");
  };

  /** Let go of what is held; time goes on. What was taken and let go between two pictures was held all the same.
   * @param {number[]} speed m/s with which it flies on */
  letGo(speed) {
    const { aim } = this;
    this.aim = null;
    if (aim && this.now?.held !== aim.id) {
      this.ask("hold", aim.id, aim.pos, aim.quat);
      this.ask("advance", LONGEST); // so long the hand needs to bring it there
    }
    return this.ask("release", speed);
  }

  close() {
    this.worker.terminate();
  }
}

/** @param {number} seconds */
const even = (seconds) => EVEN.find((one) => Math.abs(seconds / one - 1) < 0.08) ?? seconds;
