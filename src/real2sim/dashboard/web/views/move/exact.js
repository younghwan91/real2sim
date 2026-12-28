// The same start once more by the scene's own engine, and then both one after the other: first what the browser computed, then that.

import { effect, signal } from "@preact/signals";
import { html } from "htm/preact";
import { get, send, Trouble } from "../../api.js";
import { bring } from "../../stage/bring.js";
import { Shown } from "../../stage/course.js";
import { apart, asked, taken } from "../../stage/exact.js";
import { unpack } from "../../stage/pack.js";
import { say, t } from "../../state.js";
import { amount, Button, Spend } from "../../ui/parts.js";
import { both, open, pace, which } from "./open.js";

const SHORTEST_S = 3; // a thing that is let go at the end of the film still has to come to rest
const AGAIN_MS = 400;
const ALIKE_M = 1e-4; // nobody sees less
const USUAL_S = 3; // for one run, until it was measured

/** @typedef {import("../../api.js").Say} Say */
const asking = signal(/** @type {{id: string | null} | null} */ (null));
const trouble = signal(/** @type {Say | null} */ (null));

/** @param {import("../../api.js").Scene} scene */
async function compute(scene) {
  const its = open.peek();
  if (!its) return;
  const { live, picture } = its;
  trouble.value = null;
  asking.value = { id: null };
  try {
    const start = await live.ask("start");
    const world = picture.world;
    const seconds = Math.max(SHORTEST_S, world.t0 + world.seconds - start.at);
    const { id } = await send("tries", { scene: scene.id, changes: asked(start, world, seconds) });
    asking.value = { id };
    const done = await until(id);
    if (!done || open.peek() !== its) return;
    const { head, arrays } = unpack(await (await bring(`api/tries/${id}/motion.bin`)).arrayBuffer());
    const exact = { ids: head.things, poses: arrays.poses, step: head.step, count: arrays.poses.length / 7 / head.things.length };
    const same = await live.ask("course", taken(done.changes, start, world), head.step, exact.count);
    show(its, same, exact, scene.film);
  } catch (error) {
    if (!(error instanceof Trouble)) console.warn(error);
    trouble.value = error instanceof Trouble ? error.say : { en: t("move.exact_failed"), ko: t("move.exact_failed") };
  } finally {
    asking.value = null;
  }
}

/** Waits for the end of a try; nothing when somebody stopped it. @param {string} id */
async function until(id) {
  while (asking.peek()?.id === id) {
    const its = await get(`tries/${id}`);
    if (its.state === "done") return its;
    if (its.state === "failed") throw new Trouble(500, "failed", its.why);
    if (its.state === "stopped") return null;
    await new Promise((done) => setTimeout(done, AGAIN_MS));
  }
  return null;
}

/** First the live course, then the exact one. @param {import("./open.js").Open} its @param {import("../../stage/exact.js").Course} live
 * @param {import("../../stage/exact.js").Course} exact @param {import("../../api.js").Film} film */
function show({ live: scene, picture, grab }, live, exact, film) {
  const shown = (/** @type {import("../../stage/exact.js").Course} */ course) => new Shown(course, film, (now) => picture.show(now));
  const its = { live: shown(live), exact: shown(exact), far: apart(live, exact)[0]?.far ?? 0 };
  scene.pause();
  grab.rest(true);
  which.value = "live";
  both.value = its;
  its.live.seek(0);
  its.live.play();
  const next = effect(() => {
    if (its.live.playing.value || its.live.at.value < its.live.seconds) return;
    queueMicrotask(() => {
      next();
      if (both.peek() === its && which.peek() === "live") turn("exact");
    });
  });
}

/** @param {"live" | "exact"} to the same start by the other one */
export function turn(to) {
  const its = both.peek();
  if (!its) return;
  its[which.peek()].pause();
  which.value = to;
  its[to].seek(0);
  its[to].play();
}

/** Back to the scene that one can take hold of, as it was. */
export function leave() {
  const { live, picture, grab } = /** @type {import("./open.js").Open} */ (open.peek());
  both.value = null;
  grab.rest(false);
  if (live.now) picture.show(live.now);
}

/** The button, and what came of it. @param {{scene: import("../../api.js").Scene}} props */
export function Exact({ scene }) {
  if (both.value) {
    const { far } = both.value;
    return html`
      <div class="move-exact">
        <p>${far < ALIKE_M ? t("move.exact_alike") : t("move.exact_apart", { far: amount(far, "m") })}</p>
        <${Button} icon="move" onPress=${leave}>${t("move.go_on")}<//>
      </div>
    `;
  }
  if (asking.value) {
    const { id } = asking.value;
    const stop = () => {
      asking.value = null;
      if (id) send(`tries/${id}/stop`).catch(() => {}); // it has ended meanwhile
    };
    return html`
      <div class="move-exact" role="status">
        <${Button} kind="main" busy>${t("move.exact_going")}<//>
        <${Button} kind="quiet" icon="close" onPress=${stop}>${t("common.cancel")}<//>
      </div>
    `;
  }
  return html`
    <div class="move-exact">
      <${Spend} say=${t("move.exact")} usd=${0} minutes=${(pace.value ?? USUAL_S) / 60} onStart=${() => compute(scene)} />
      <p class="move-note">${t("move.exact_what")}</p>
      ${trouble.value && html`<p class="move-trouble" role="alert">${say(trouble.value)}</p>`}
    </div>
  `;
}
