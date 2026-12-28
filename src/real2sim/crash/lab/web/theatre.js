// The stage: the car, what is known about it, and from where one looks.

import { effect } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef } from "preact/hooks";
import { begin, show } from "./data.js";
import { Film } from "./film.js";
import { Numbers } from "./numbers.js";
import { Segmented } from "./parts.js";
import { LOOKS } from "./stage.js";
import { about, bent, come, crash, cut, from_left, known, open, peel, setting, t, told, trouble, view } from "./state.js";

const TURN = 0.12; // rad for a press of a key
const PLACES = ["corner", "side", "front", "above", "below"];
const FILMS = ["film", "film_below"];
/** The film through whose camera one looks, if one does. */
const filmed = () => (FILMS.includes(view.value) && about.value?.[view.value]) || null;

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
  const places = [...PLACES, ...FILMS.filter((name) => about.value?.[name])].map((name) => ({ value: name, say: t(name) }));
  const beside = filmed();
  return html`
    <div class=${`stage lab-stage${beside ? " beside" : ""}${known() === "unknown" ? " unknown" : ""}`}>
      <div ref=${place} class="lab-car" tabindex="0" role="group" aria-label=${t("stage")} onKeyDown=${key}><canvas></canvas></div>
      ${beside && html`<${Film} key=${view.value} film=${beside} />`}
      <${Numbers} />
      ${bent.value && html`<${Scale} />`}
      <${Sentence} />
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

/** The obstacle as the engine has it; the wall as it stands in the film. */
function stand() {
  const [stage, { obstacle, overlap }] = [open.value, setting.value];
  if (!stage) return;
  const { car, sizes, film } = about.value;
  /** Where the car's foremost points touch something as wide as this, which stands `deep(off its middle)` nearer. @param {number} y @param {number} half @param {(off: number) => number} deep */
  const touch = (y, half, deep) => Math.max(...car.nose.filter((/** @type {number[]} */ [across]) => Math.abs(across - y) < half).map((/** @type {number[]} */ [across, x]) => x + deep(across - y)));
  if (obstacle === "pole") {
    const [y, radius] = [overlap * car.left, sizes.pole[0] / 2];
    stage.stand({ kind: "pole", size_m: sizes.pole, x: touch(y, radius, (off) => Math.sqrt(radius ** 2 - off ** 2)) - radius, y });
  } else if (overlap >= 1) stage.stand({ kind: "wall", x: car.nose_x, ...(film?.wall ?? { size_m: sizes.wall, y: 0 }) });
  else {
    const y = car.left - overlap * (car.left - car.right) + sizes.block[1] / 2;
    stage.stand({ kind: "block", size_m: sizes.block, x: touch(y, sizes.block[1] / 2, () => 0), y });
  }
}

function look() {
  const stage = open.value;
  if (!stage) return;
  stage.orbit.taken = () => (view.value = "");
  stage.film = filmed();
  const to = LOOKS[view.value];
  if (to) stage.orbit.go(from_left.value ? { ...to, around: -to.around } : to, matchMedia("(prefers-reduced-motion: reduce)").matches);
  else stage.ask();
}

/** What comes of a change, said as a film says it: below the picture, until the car drives off again. */
function Sentence() {
  const now = crash.value;
  if (!told.value || !now) return html`<p class="lab-said" role="status"></p>`;
  const { speed_mps, overlap, obstacle } = now.setting;
  const speed = t("speed_unit", { n: Math.round(speed_mps * 3.6) });
  const how = obstacle === "pole" ? t("into_pole", { speed }) : overlap < 1 ? t("into_block", { speed, share: Math.round(overlap * 100) }) : t("into_wall", { speed });
  if (known() === "unknown") return html`<p class="lab-said" role="status">${how} ${t("said_unknown")}</p>`;
  const { pushed, feet } = now.numbers();
  const [cm, left, all] = [pushed, feet, now.value("feet", 0)].map((m) => Math.round(m * 100));
  return html`<p class="lab-said" role="status">${how} ${t("said_pushed", { cm })} ${left < all ? t("said_feet", { left, all }) : t("said_feet_whole")}</p>`;
}

const STEPS = [0, 1, 5, 25]; // percent, at the quarters of the ramp, see `glow` in shaders.js
function Scale() {
  return html`
    <figure class="lab-scale">
      <figcaption>${t("scale")} <small>${t("scale_exact")}</small></figcaption>
      <div class="lab-ramp"></div>
      <ol>${STEPS.map((percent, i) => html`<li key=${percent}>${t(`scale_${i}`)}<small>${percent}%</small></li>`)}</ol>
    </figure>
  `;
}
