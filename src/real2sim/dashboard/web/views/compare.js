// The film and its simulation at the same moment: laid over each other with a line that one drags, side by side, or their difference. Beside
// it how close the two are, and the way to "Which one is real?".

import { effect, signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useMemo, useState } from "preact/hooks";
import { Both, newView } from "../stage/both.js";
import { onClock, onFilm } from "../stage/moments.js";
import { noPlayer } from "../stage/player.js";
import { keep, query, say, t } from "../state.js";
import { amount, Button, Segmented, Transport } from "../ui/parts.js";
import { Quiz } from "./quiz.js";

/** @typedef {{scene: import("../api.js").Scene}} Props */
/** @typedef {import("../stage/both.js").Look} Look */
/** @typedef {import("../stage/both.js").FilmPlayer} FilmPlayer */

const LOOKS = /** @type {const} */ ([
  { value: "over", word: "compare.over", icon: "wipe" },
  { value: "beside", word: "compare.beside", icon: "beside" },
  { value: "difference", word: "compare.difference", icon: "difference" },
]);
const SETTLED_MS = 400;

// What the stage and the controls share. How one looks at a film stays when one comes back to it.
const view = newView("over");
const player = signal(/** @type {FilmPlayer | null} */ (null));
let lined = ""; // the scene whose line it is

/** Fills the stage. @param {Props} props */
export function Stage({ scene }) {
  if (lined !== scene.id) view.line.value = scene.film.middle; // where things move, so that both sides have something to show
  lined = scene.id;
  return html`<${Both} film=${scene.film} view=${view} sides=${[scene.drawn ? "drawn" : "real", "simulated"]} onPlayer=${begin} />`;
}

/** The address may name a picture, and then the film stands there; else it plays. @param {FilmPlayer | null} its */
function begin(its) {
  player.value = its;
  if (!its) return;
  const asked = query.peek();
  view.look.value = LOOKS.find(({ value }) => value === asked.get("look"))?.value ?? view.look.peek();
  if (asked.has("t")) its.seek(Number(asked.get("t")) || 0);
  else if (!matchMedia("(prefers-reduced-motion: reduce)").matches) its.play();
}

/** Right below the stage. @param {Props} props */
export function Under({ scene }) {
  const { film } = scene;
  const moments = useMemo(() => onFilm(scene), [scene]);
  const none = useMemo(() => noPlayer(film), [film]);
  useAddress(player.value);
  return html`
    <${Transport} player=${player.value ?? none} moments=${moments}>
      <${Segmented} label=${t("compare.look")} value=${view.look.value} onChange=${(/** @type {Look} */ to) => (view.look.value = to)}
        options=${LOOKS.map(({ value, word, icon }) => ({ value, icon, say: t(word) }))} />
    <//>
  `;
}

/** The address names how one looks and, while the film stands still, its picture: a reload and a copied link show the same.
 * @param {FilmPlayer | null} its */
function useAddress(its) {
  useEffect(() => {
    if (!its) return;
    let later = 0;
    const heard = effect(() => {
      const now = { t: its.playing.value ? null : its.at.value.toFixed(3), look: view.look.value === "over" ? null : view.look.value };
      clearTimeout(later);
      later = setTimeout(keep, SETTLED_MS, now);
    });
    return () => {
      heard();
      clearTimeout(later);
    };
  }, [its]);
}

/** Next to the stage. @param {Props} props */
export function Beside({ scene }) {
  const [asked, ask] = useState(false);
  const open = () => {
    player.peek()?.pause();
    ask(true);
  };
  /** @param {number} seconds in the clip */
  const show = (seconds) => {
    ask(false);
    player.peek()?.seek(seconds - scene.film.t0);
  };
  return html`
    ${!scene.drawn && html`
      <section class="compare-ask">
        <h2>${t("quiz.ask")}</h2>
        <p>${t("quiz.invite")}</p>
        <${Button} kind="main" onPress=${open}>${t("quiz.start")}<//>
      </section>
      ${asked && html`<${Quiz} scene=${scene} onClose=${() => ask(false)} onShow=${show} />`}
    `}
    ${scene.facts.length > 0 && html`<${Facts} facts=${scene.facts.map(clocked(scene.film))} drift=${scene.drift} guessed=${scene.guessed} />`}
  `;
}

const FINEST_M = 1e-5;
const TELLS_M = 1e-3; // a difference that is worth a word
/** Two digits and no length below a hundredth of a millimetre, for nothing here is measured more finely; a count stays as it is.
 * @param {number} value @param {string} unit */
const about = (value, unit) => amount(unit ? Number((unit === "m" && Math.abs(value) < FINEST_M ? 0 : value).toPrecision(2)) : value, unit);

/** @param {import("../api.js").Film} film @returns {(fact: import("../api.js").Fact) => import("../api.js").Fact} */
const clocked = (film) => (fact) => ({ ...fact, value: onClock(fact.value, fact.unit, film), real: onClock(fact.real, fact.unit, film) });

/** What a value stands beside: the same in the video, or for a distance the thickness of something in the picture.
 * @param {import("../api.js").Fact} fact @param {boolean} sized whether to say how thick that is */
function beside({ value, real, unit, yardstick }, sized) {
  if (real !== null) return t("compare.in_video", { value: about(real, unit) });
  if (!yardstick || value < FINEST_M) return "";
  const thing = say(yardstick.say);
  const what = sized ? t("compare.sized", { what: thing, size: about(yardstick.value, unit) }) : thing;
  const parts = yardstick.value / value;
  return parts > 1.5 ? t("compare.part", { n: Math.round(parts), what }) : t("compare.times", { n: Number((1 / parts).toPrecision(2)), what });
}

/** How close the two are. What was measured the same way stands together, and how is said once; and why it is not what somebody may have read here
 * before. `guessed`: nobody has measured a thing. @param {{facts: import("../api.js").Fact[], drift: number | null, guessed: boolean}} props */
function Facts({ facts, drift, guessed }) {
  const first = facts.find((fact) => fact.yardstick); // there it says how large the thing is
  const ways = [...new Set(facts.map((fact) => fact.measured_by.en))];
  return html`
    <section class="compare-facts">
      <h2>${t("compare.how_close")}</h2>
      ${ways.map((way) => {
        const its = facts.filter((fact) => fact.measured_by.en === way);
        return html`
          <dl key=${way}>
            ${its.map((fact) => html`
              <div key=${fact.id}>
                <dt>${say(fact.say)}</dt>
                <dd><b>${about(fact.value, fact.unit)}</b>${[beside(fact, fact === first)].filter(Boolean).map((text) => ` · ${text}`)}</dd>
              </div>
            `)}
          </dl>
          <small>${say(its[0].measured_by)}</small>
        `;
      })}
      ${guessed && html`<small>${t("compare.guessed")}</small>`}
      ${drift !== null && drift > TELLS_M && html`<small>${t("compare.anew", { far: about(drift, "m") })}</small>`}
    </section>
  `;
}
