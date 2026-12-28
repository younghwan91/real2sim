// The scene live: take a thing, move it, let go, and physics goes on from there. The picture is stage/scene3d.js, the physics stage/live.js,
// the hand stage/grab.js.

import { signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { say, t } from "../state.js";
import { bring } from "../stage/bring.js";
import { Grab } from "../stage/grab.js";
import { Live } from "../stage/live.js";
import { Orbit } from "../stage/orbit.js";
import { Scene3D } from "../stage/scene3d.js";
import { Button, Lost, Panel, Segmented, Waiting } from "../ui/parts.js";

const LIBRARY = import.meta.resolve("@mujoco/mujoco");
const SPEEDS = [
  { value: 1, say: "1\u00d7" },
  { value: 0.25, say: "\u00bc\u00d7" },
];

/** @typedef {{scene: import("../api.js").Scene}} Props */
/** @typedef {{live: Live, picture: Scene3D, grab: Grab, orbit: Orbit}} Open */

/** What Stage, Under and Beside share: the scene that is open. */
const open = signal(/** @type {Open | null} */ (null));
const away = signal(false); // whether one looks from elsewhere than the film's camera

/** Fills the stage. @param {Props} props */
export function Stage({ scene }) {
  const stage = useRef(/** @type {any} */ (null));
  const [trouble, setTrouble] = useState(/** @type {any} */ (null));
  useEffect(() => {
    const over = new AbortController();
    begin(stage.current, `/api/scenes/${scene.id}`, over.signal).catch((error) => {
      console.error(error);
      setTrouble(error);
    });
    return () => {
      over.abort();
      open.value = null;
    };
  }, [scene.id]);
  const { grab, orbit } = open.value ?? {};
  const over = grab?.pointed.value;
  const look = grab?.held.value ? "held" : over && grab?.free(over) ? "free" : "";
  /** @param {KeyboardEvent} event */
  const key = (event) => {
    if (grab?.key(event)) event.preventDefault();
  };
  return html`
    <div ref=${stage} class="move-stage ${look}" tabindex="0" role="group" aria-label=${t("move.stage")} onKeyDown=${key}><canvas></canvas></div>
    ${trouble ? html`<${Nothing3D} />` : !open.value && html`<${Waiting} what=${t("move.opening")} />`}
    <span class="stage-tag">${t("stage.live")}</span>
    ${away.value && html`<div class="move-back"><${Button} kind="film" icon="film" onPress=${() => orbit?.back()}>${t("move.film_view")}<//></div>`}
  `;
}

const Nothing3D = () => html`<${Lost} trouble=${{ say: { en: t("move.no_3d"), ko: t("move.no_3d") } }} />`;

/** @param {HTMLElement} stage @param {string} address @param {AbortSignal} over */
async function begin(stage, address, over) {
  const read = async (/** @type {string} */ name) => (await bring(`${address}/${name}`, over)).json();
  const [world, ways] = await Promise.all([read("world.json"), read("model/drivers.json")]);
  const canvas = /** @type {HTMLCanvasElement} */ (stage.querySelector("canvas"));
  const picture = await Scene3D.open(canvas, address, world, over);
  const live = new Live(LIBRARY, world, ways, (now) => picture.show(now));
  const closed = () => {
    live.close();
    picture.close();
  };
  if (over.aborted) return closed();
  over.addEventListener("abort", closed);
  await live.ready;
  const orbit = new Orbit(picture.film, picture.middle, (pose) => {
    picture.look(pose);
    away.value = !orbit.atHome;
  });
  const fit = () => picture.resize(stage.clientWidth, stage.clientHeight, Math.min(devicePixelRatio, 2));
  const watch = new ResizeObserver(fit);
  watch.observe(stage);
  over.addEventListener("abort", () => watch.disconnect());
  fit();
  away.value = false;
  open.value = { live, picture, orbit, grab: new Grab(stage, picture, live, orbit) };
  const frame = (/** @type {number} */ at) => {
    if (over.aborted) return;
    live.tick(at);
    picture.draw();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

/** Right below the stage. @param {Props} props */
export function Under({ scene }) {
  const { live } = open.value ?? {};
  const off = !live;
  const plays = Boolean(live?.playing.value);
  return html`
    <div class="move-under">
      <${Button} kind="play" icon=${plays ? "pause" : "play"} label=${t(plays ? "ui.pause" : "ui.play")} off=${off} onPress=${() => (plays ? live?.stop() : live?.play())} />
      <${Button} kind="quiet" icon="next" label=${t("ui.step_on")} off=${off} onPress=${() => live?.stepOn(1 / scene.film.fps)} />
      <${Segmented} label=${t("ui.speed")} options=${SPEEDS} value=${live?.rate.value ?? 1} onChange=${(/** @type {number} */ to) => live && (live.rate.value = to)} />
      <${Button} icon="start" off=${off || !live?.begun.value} onPress=${() => live?.back()}>${t("move.start")}<//>
      <${Button} icon="undo" off=${off || !live?.undoable.value.length} onPress=${() => live?.undo()}>${t("move.undo")}<//>
      ${live?.touched.value && html`<${Button} kind="quiet" onPress=${() => live.asFilmed()}>${t("move.as_filmed")}<//>`}
    </div>
    <p class="move-hint">${t(open.value?.grab.held.value ? "move.holding" : "move.hint")}</p>
  `;
}

/** Next to the stage. @param {Props} props */
export function Beside({ scene }) {
  const { grab } = open.value ?? {};
  const chosen = scene.things.find(({ id }) => id === grab?.chosen.value);
  if (chosen) return html`<${Panel} title=${say(chosen.label)} onClose=${() => grab && (grab.chosen.value = null)}><//>`;
  return html`
    <${Panel} title=${t("move.things")}>
      <div class="move-things">
        ${scene.things.map(({ id, label }) => html`<${Button} key=${id} kind="quiet" onPress=${() => grab && (grab.chosen.value = id)}>${say(label)}<//>`)}
      </div>
    <//>
  `;
}
