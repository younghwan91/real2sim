// What shall we change? One number, a range around the one the scene has, how many runs, and how long that takes on this very computer.

import { signal } from "@preact/signals";
import { html } from "htm/preact";
import { useState } from "preact/hooks";
import { keep, say, t } from "../../state.js";
import { Button, Chips, Lost, Menu, Note, Panel, Slider, Spend, Waiting } from "../../ui/parts.js";
import { apart } from "./chart.js";
import { about, start, trouble } from "./runs.js";
import { Span } from "./span.js";
import { exact, Unfolds, written } from "./values.js";

const RUNS = { least: 3, most: 24, usual: 8 };
const TELLS_M = 1e-3; // a difference that is worth a word

/** What was asked for last: it is still there when one comes back from the answer. `which` and `ends` by kind and by name. */
const asked = signal({
  kind: /** @type {string | null} */ (null),
  which: /** @type {Record<string, string>} */ ({}),
  ends: /** @type {Record<string, [number, number]>} */ ({}),
  count: RUNS.usual,
});
const change = (/** @type {Partial<typeof asked.value>} */ some) => (asked.value = { ...asked.value, ...some });

/** Next to the stage as long as no range is open. */
export function Ask() {
  const its = about.value;
  if (!its) return trouble.value ? html`<${Lost} trouble=${trouble.value} />` : html`<${Waiting} what=${t("lab.reading")} />`;
  return html`
    <${Panel} title=${t("lab.what")}>
      ${its.here ? html`<${Question} its=${its} />` : html`<${Elsewhere} its=${its} />`}
      <${KeptOnes} kept=${its.kept} />
      ${its.drift !== null && its.drift > TELLS_M && html`<p class="lab-quiet"><small>${t("lab.drift", { far: apart(its.drift) })}</small></p>`}
    <//>
  `;
}

/** @param {{its: import("./runs.js").About}} props */
function Question({ its }) {
  const [refused, setRefused] = useState(/** @type {import("../../api.js").Trouble | null} */ (null));
  const { kind: wanted, which, ends, count } = asked.value;
  const kinds = [...new Map(its.knobs.map((knob) => [knob.kind, knob])).values()];
  const kind = kinds.find((one) => one.kind === wanted)?.kind ?? kinds[0].kind;
  const same = its.knobs.filter((knob) => knob.kind === kind);
  const knob = same.find(({ name }) => name === which[kind]) ?? same.find(({ tells }) => tells) ?? same[0];
  const [low, high] = ends[knob.name] ?? [knob.low, knob.high];
  const seconds = its.pace === null ? null : Math.ceil((count + 1) / its.at_once) * its.pace; // one more for the scene as it was
  const go = () => {
    setRefused(null);
    start(knob, low, high, count).catch(setRefused);
  };
  return html`
    <div class="lab-kinds">
      <${Chips} label=${t("lab.what")} value=${kind} onChange=${(/** @type {string} */ to) => change({ kind: to })}
        options=${kinds.map((one) => ({ value: one.kind, say: say(one.say), exact: exact(one.kind) }))} />
    </div>
    ${same.length > 1 && html`
      <div class="lab-which">
        <${Menu} items=${same.map((one) => ({ say: say(/** @type {any} */ (one.of)), checked: one === knob, onPress: () => change({ which: { ...which, [kind]: one.name } }) }))}>
          <${Unfolds}>${say(/** @type {any} */ (knob.of))}<//>
        <//>
      </div>
    `}
    <${Known} knob=${knob} />
    <${Span} knob=${knob} low=${low} high=${high} onChange=${(/** @type {number} */ from, /** @type {number} */ to) => change({ ends: { ...ends, [knob.name]: [from, to] } })} />
    <${Slider} label=${t("lab.how_many")} value=${count} low=${RUNS.least} high=${RUNS.most} step=${1} onInput=${(/** @type {number} */ to) => change({ count: to })} />
    ${seconds === null
      ? html`<div class="acts"><${Button} kind="main" busy=${true}>${t("lab.start")}<//><p class="lab-quiet" role="status">${t("lab.measuring")}</p></div>`
      : html`<${Spend} say=${t("lab.start")} usd=${0} minutes=${seconds / 60} onStart=${go} />`}
    ${refused && html`<${Note} kind="bad">${say(refused.say)}<//>`}
  `;
}

/** What is known about the number before anybody changes it. @param {{knob: import("./runs.js").Knob}} props */
function Known({ knob }) {
  const value = written(knob, knob.value);
  const [low, high] = (knob.band ?? []).map((end) => written(knob, end));
  const said =
    knob.provenance === "truth" ? t("lab.true_value", { value })
    : knob.tells && knob.band ? t("lab.fitted", { value, low, high })
    : knob.tells === false ? t("lab.guessed", { value })
    : t("lab.now", { value });
  return html`<p class="lab-quiet">${said}</p>`;
}

/** The scene's own engine does not run here. @param {{its: import("./runs.js").About}} props */
function Elsewhere({ its }) {
  const minutes = Math.max(1, Math.round(its.made.seconds / 60));
  return html`<p>${t("lab.elsewhere", { engine: its.engine.name, time: t("unit.min", { n: minutes }), usd: t("unit.usd", { n: its.made.usd.toFixed(2) }) })}</p>`;
}

/** What somebody gave a name to find it again. @param {{kept: import("./runs.js").Kept[]}} props */
function KeptOnes({ kept }) {
  if (!kept.length) return null;
  const open = (/** @type {import("./runs.js").Kept} */ one) => keep(one.kind === "sweep" ? { range: one.id, run: null } : { run: one.id });
  return html`
    <section class="lab-kept">
      <h3>${t("lab.kept")}</h3>
      <ul>
        ${kept.map((one) => html`
          <li key=${one.id}><button type="button" onClick=${() => open(one)}><b>${one.name}</b><small>${one.say.map(say).join(", ")}</small></button></li>
        `)}
      </ul>
    </section>
  `;
}

