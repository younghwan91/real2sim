// What was checked about a film, each in a few words, and the part of a long one that is used.

import { html } from "htm/preact";
import { useState } from "preact/hooks";
import { say, t } from "../../state.js";
import { Button, Icon, Slider } from "../../ui/parts.js";
import { Ways } from "./questions.js";

/** @typedef {import("./draft.js").Draft} Draft */

const SIGNS = /** @type {const} */ ({ good: "check", doubt: "alert", bad: "alert" });
const LEAST_S = 2;

/** All checks, each with its answer as soon as there is one, and what stands in the way that has to do with the video as a whole.
 * @param {{its: Draft, tell: import("./draft.js").Tell, onDone?: () => void}} props */
export function FilmChecks({ its, tell, onDone }) {
  const ways = its.obstacles.filter((one) => one.ask === "video");
  const looking = its.state === "looking";
  const now = its.checks.findIndex((check) => check.state === "waiting"); // of those that are still to come only the first is being made
  return html`
    <section class="make-open make-checks" tabindex="-1" data-open aria-label=${t("common.video")}>
      <h2>${t("common.video")}</h2>
      <ul aria-live="polite">
        ${its.checks.map((check, i) => html`
          <li key=${check.id} class=${check.state}>
            ${check.state !== "waiting" ? html`<${Icon} name=${SIGNS[check.state]} />` : looking && i === now ? html`<span class="spin"></span>` : html`<i></i>`}
            <span>${check.more ? say(check.more) : say(check.say)}${check.notes.map((note) => html`<small>${say(note)}</small>`)}</span>
          </li>
        `)}
      </ul>
      <${Ways} ways=${ways} />
      ${its.film.strip && !looking && html`<${Part} film=${its.film} tell=${tell} />`}
      ${onDone && html`<div class="acts"><${Button} kind="main" off=${ways.length > 0} onPress=${onDone}>${t("make.next")}<//><${Button} kind="quiet" to="/new">${t("make.another_video")}<//></div>`}
    </section>
  `;
}

/** Which part of a long film is used. The program has chosen the one in which most happens. @param {{film: Draft["film"], tell: import("./draft.js").Tell}} props */
function Part({ film, tell }) {
  const [from, to] = film.part ?? [0, film.seconds];
  const [part, setPart] = useState({ from, to });
  const changed = part.from !== from || part.to !== to;
  const { seconds } = film;
  return html`
    <div class="make-part">
      <div class="make-strip" style=${`--from: ${part.from / seconds}; --to: ${part.to / seconds}`}><img src=${film.strip} alt=${t("make.strip")} /></div>
      <${Slider} label=${t("make.from")} value=${part.from} low=${0} high=${seconds - LEAST_S} step=${0.1} unit="s"
        onInput=${(/** @type {number} */ value) => setPart({ from: value, to: Math.max(part.to, value + LEAST_S) })} />
      <${Slider} label=${t("make.to")} value=${part.to} low=${LEAST_S} high=${seconds} step=${0.1} unit="s"
        onInput=${(/** @type {number} */ value) => setPart({ from: Math.min(part.from, value - LEAST_S), to: value })} />
      ${changed && html`<p><small>${t("make.part_again")}</small></p><${Button} onPress=${() => tell({ part: [part.from, part.to] })}>${t("make.use_part")}<//>`}
    </div>
  `;
}
