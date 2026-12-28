// What happens in a try and when, beside the video and the scene as it was, or beside the other try on the stage. It opens when somebody asks for it.

import { html } from "htm/preact";
import { useRef } from "preact/hooks";
import { say, t, useAnswer } from "../../state.js";
import { amount, Icon } from "../../ui/parts.js";
import { exactly } from "../../ui/timeline.js";
import { apart } from "./chart.js";
import { filmed } from "./film.js";
import { about, isBefore, other } from "./runs.js";
import { called } from "./stage.js";

/** @typedef {import("./runs.js").Fact} Fact */

const TELLS_M = 1e-3; // a difference that is worth a word

/** @param {{id: string}} props of a try that is done */
export function Facts({ id }) {
  const beside = other.value;
  const [one, two] = [useAnswer(`tries/${id}`).value, useAnswer(`tries/${beside ?? id}`).value];
  const last = useRef(/** @type {any} */ (null)); // stays until another one is whole
  if (one && two) last.current = { id, beside, facts: one.facts, others: two.facts };
  return html`
    <details class="lab-fold">
      <summary>${t("lab.times")}<${Icon} name="down" /></summary>
      ${last.current && html`<${Table} ...${last.current} />`}
      <${Doubts} />
    </details>
  `;
}

/** @param {{id: string, beside: string | null, facts: Fact[], others: Fact[]}} props */
function Table({ id, beside, facts, others }) {
  const its = /** @type {import("./runs.js").About} */ (about.value);
  const film = its.measured_from === "video";
  const rows = [...facts, ...(beside ? others.filter((one) => !facts.some((fact) => fact.id === one.id)) : [])];
  const at = (/** @type {Fact[]} */ list, /** @type {Fact} */ row) => list.find((fact) => fact.id === row.id)?.value ?? null;
  /** @typedef {{say: string, of: (row: Fact) => number | null}} Column */
  const [mine, theirs, real, before] = /** @type {Column[]} */ ([
    { say: called(id), of: (row) => at(facts, row) },
    { say: called(beside), of: (row) => at(others, row) },
    { say: t("common.video"), of: (row) => row.real },
    { say: t("lab.before"), of: (row) => row.original },
  ]);
  const columns = [mine, ...(beside ? [theirs] : []), ...(film ? [real] : []), ...(beside || isBefore(id) ? [] : [before])];
  return html`
    <table class="lab-facts">
      <thead><tr><th scope="col">${t("lab.happens")}</th>${columns.map((column) => html`<th key=${column.say} scope="col">${column.say}</th>`)}</tr></thead>
      <tbody>
        ${rows.map((row) => html`
          <tr key=${row.id} title=${say(row.measured_by)}>
            <th scope="row">${say(row.say)}</th>
            ${columns.map((column) => html`<td key=${column.say}>${written(column.of(row), row.unit)}</td>`)}
          </tr>
        `)}
      </tbody>
    </table>
  `;
}

/** @param {number | null} value @param {string} unit */
const written = (value, unit) =>
  value === null ? "\u2013" : unit === "s" ? t("unit.s", { n: exactly(value, filmed.value?.film.fps ?? 0) }) : amount(value, unit);

/** What else may be the reason for a small difference. */
function Doubts() {
  const { drift, engine_changed, price } = /** @type {import("./runs.js").About} */ (about.value);
  const said = [
    drift !== null && drift > TELLS_M && t("lab.drift", { far: apart(drift) }),
    engine_changed && t("lab.engine_changed"),
    price && t("lab.starts_unknown"),
  ].filter(Boolean);
  return said.map((text) => html`<p key=${text}><small>${text}</small></p>`);
}
