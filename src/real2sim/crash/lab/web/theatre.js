// The stage: the car, what is known about it, and from where one looks.

import { effect } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef } from "preact/hooks";
import { begin, show } from "./data.js";
import { Film } from "./film.js";
import { Numbers } from "./numbers.js";
import { Segmented } from "./parts.js";
import { LOOKS } from "./stage.js";
import { about, at, bent, come, crash, cut, language, open, peel, setting, t, trouble, view } from "./state.js";

const TURN = 0.12; // rad for a press of a key
const PLACES = ["corner", "side", "front", "above", "below"];

export function Theatre() {
  const place = useRef(/** @type {any} */ (null));
  useEffect(() => {
    begin(place.current, place.current.querySelector("canvas")).catch((error) => {
      console.error(error);
      trouble.value = String(error.message).includes("WebGL") ? "no_3d" : "lost";
    });
    const watched = [effect(show), effect(dress), effect(stand), effect(look)];
    return () => watched.forEach((end) => end());
  }, []);
  /** @param {KeyboardEvent} event */
  const key = (event) => {
    const act = ACTS[event.key];
    if (!act || !open.value || event.target !== event.currentTarget) return;
    event.preventDefault();
    act(open.value.orbit);
    view.value = "";
  };
  const film = about.value?.film;
  const places = [...PLACES, ...(film ? ["film"] : [])].map((name) => ({ value: name, say: t(name) }));
  const beside = view.value === "film" && film;
  return html`
    <div class=${`stage lab-stage${beside ? " beside" : ""}`}>
      ${beside && html`<${Film} film=${film} />`}
      <div ref=${place} class="lab-car" tabindex="0" role="group" aria-label=${t("stage")} onKeyDown=${key}><canvas></canvas></div>
      <${Numbers} />
      ${bent.value && html`<${Scale} />`}
      ${trouble.value ? html`<p class="lab-wait" role="alert">${t(trouble.value)}</p>` : come.value < 1 && html`<p class="lab-wait" role="status">${t(come.value ? "loading_more" : "loading")} <progress max="1" value=${come.value}></progress></p>`}
      <div class="lab-views"><${Segmented} label=${t("views")} options=${places} value=${view.value} onChange=${(/** @type {string} */ to) => (view.value = to)} /></div>
    </div>
  `;
}

const ACTS = /** @type {Record<string, (orbit: import("./orbit.js").Orbit) => void>} */ ({
  ArrowLeft: (orbit) => orbit.turn(TURN, 0),
  ArrowRight: (orbit) => orbit.turn(-TURN, 0),
  ArrowUp: (orbit) => orbit.turn(0, TURN),
  ArrowDown: (orbit) => orbit.turn(0, -TURN),
  "+": (orbit) => orbit.zoom(0.9),
  "-": (orbit) => orbit.zoom(1.1),
});

/** How much of the car is there, and in which colours. */
function dress() {
  const stage = open.value;
  if (!stage) return;
  stage.shared.peel.value = peel.value;
  stage.shared.bent.value = Number(bent.value);
  if (cut.value === null) stage.shared.cut.value.set(0, 0, 0, 1);
  else stage.shared.cut.value.set(0, -1, 0, -cut.value);
  stage.ask();
}

const BLOCK_M = 1.8; // width of a block that only a part of the front hits
const POLE_M = 1.8; // height

function stand() {
  const [stage, now] = [open.value, setting.value];
  if (!stage) return;
  const { pole, car } = about.value;
  const { front, left, right } = car;
  if (now.obstacle === "pole") stage.stand({ kind: "pole", size_m: [pole.size_m, POLE_M], x: front, y: pole.y });
  else if (now.overlap >= 1) stage.stand({ kind: "wall", size_m: [0.5, 3.6, 1.5], x: front, y: 0 });
  else stage.stand({ kind: "block", size_m: [0.5, BLOCK_M, 1.5], x: front, y: left - now.overlap * (left - right) + BLOCK_M / 2 });
}

function look() {
  const stage = open.value;
  if (!stage) return;
  stage.orbit.taken = () => (view.value = "");
  stage.film = view.value === "film" ? about.value.film : null;
  const to = LOOKS[view.value];
  if (to) stage.orbit.go(to, matchMedia("(prefers-reduced-motion: reduce)").matches);
  else stage.ask();
}

const STEPS = [0, 5, 20, 40]; // percent
function Scale() {
  return html`
    <figure class="lab-scale">
      <figcaption>${t("scale")} <small>${t("scale_exact")}</small></figcaption>
      <div class="lab-ramp"></div>
      <ol>${STEPS.map((percent, i) => html`<li key=${percent}>${t(`scale_${i}`)}<small>${percent}%</small></li>`)}</ol>
    </figure>
  `;
}
