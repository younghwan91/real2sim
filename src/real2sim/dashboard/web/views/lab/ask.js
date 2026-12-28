// What shall we change? One number, a range around the one the scene has, how many runs, how long that takes, and what it costs when a computer is
// rented for it.

import { signal } from "@preact/signals";
import { html } from "htm/preact";
import { useState } from "preact/hooks";
import { keep, say, t } from "../../state.js";
import { Chips, Lost, Menu, Note, Panel, Slider, Waiting } from "../../ui/parts.js";
import { about, start, trouble } from "./runs.js";
import { Span } from "./span.js";
import { Start } from "./start.js";
import { Unfolds, written } from "./values.js";

/** @typedef {import("./runs.js").Knob} Knob */

const RUNS = { least: 3, most: 24, usual: 8 };

/** What was asked for last: it is still there when one comes back from the answer. `whose` is a kind of things, `which` a number of theirs. */
const asked = signal({
  kind: /** @type {string | null} */ (null),
  whose: /** @type {string | null} */ (null),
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
      <${Question} its=${its} />
      <${KeptOnes} kept=${its.kept} />
    <//>
  `;
}

/** @param {{its: import("./runs.js").About}} props */
function Question({ its }) {
  const [refused, setRefused] = useState(/** @type {import("../../api.js").Trouble | null} */ (null));
  const { kind: wanted, ends, count } = asked.value;
  const kinds = [...new Map(its.knobs.map((knob) => [knob.kind, knob])).values()];
  const kind = kinds.find((one) => one.kind === wanted)?.kind ?? kinds[0].kind;
  const same = its.knobs.filter((one) => one.kind === kind);
  const knob = chosen(same);
  const [low, high] = ends[knob.name] ?? [knob.low, knob.high];
  const go = (/** @type {number | null} */ most) => {
    setRefused(null);
    start(knob, low, high, count, most).catch(setRefused);
  };
  return html`
    <${Chips} label=${t("lab.what")} value=${kind} onChange=${(/** @type {string} */ to) => change({ kind: to })}
      options=${kinds.map((one) => ({ value: one.kind, say: say(one.say) }))} />
    <${Which} same=${same} knob=${knob} />
    <${Known} knob=${knob} />
    <${Span} knob=${knob} low=${low} high=${high} onChange=${(/** @type {number} */ from, /** @type {number} */ to) => change({ ends: { ...ends, [knob.name]: [from, to] } })} />
    ${low >= high && html`<${Note} kind="warn">${t("lab.upside_down")}<//>`}
    <${Slider} label=${t("lab.how_many")} value=${count} low=${RUNS.least} high=${RUNS.most} step=${1} onInput=${(/** @type {number} */ to) => change({ count: to })} />
    ${its.price && html`<p class="lab-quiet">${t("lab.rented", { engine: its.engine.name })}</p>`}
    <${Start} say=${t("lab.start")} count=${count} off=${low >= high} onStart=${go} />
    ${sessionStorage.getItem(`move api/scenes/${its.scene}`) && html`<p class="lab-quiet">${t("lab.as_in_video")}</p>`}
    ${refused && html`<${Note} kind="bad">${say(refused.say)}<//>`}
  `;
}

/** The kinds of things that have such a number. @param {Knob[]} same @returns {{id: string, say: import("../../api.js").Say}[]} */
const owners = (same) => [...new Map(same.flatMap(({ under }) => under).map((one) => [one.id, one])).values()];

/** Whose numbers are shown: of the things that somebody has chosen, else of those whose number comes first. @param {Knob[]} same */
const owner = (same) => owners(same).find(({ id }) => id === asked.value.whose)?.id ?? same[0].under[0]?.id ?? "";

/** @param {Knob[]} same @param {string} id */
const theirs = (same, id) => same.filter(({ under }) => !id || under.some((one) => one.id === id));

/** @param {Knob[]} same of one kind @returns {Knob} */
function chosen(same) {
  const id = owner(same);
  const its = theirs(same, id);
  return its.find(({ name }) => name === asked.value.which[`${same[0].kind} ${id}`]) ?? its[0];
}

/** First whose number it is, then which of theirs: on the table, or against another; of all of them, or of one. A scene with one kind of things
 * needs no first question. @param {{same: Knob[], knob: Knob}} props */
function Which({ same, knob }) {
  const [all, id] = [owners(same), owner(same)];
  const its = theirs(same, id);
  const several = all.length > 1;
  /** @param {Knob} one */
  const called = (one) => say(/** @type {any} */ ((several && one.under.find((under) => under.id === id)?.one) || one.of));
  if (!several && its.length < 2) return null;
  return html`
    <div class="lab-which">
      ${several && html`
        <${Menu} items=${all.map((one) => ({ say: say(one.say), checked: one.id === id, onPress: () => change({ whose: one.id }) }))}>
          <${Unfolds}>${say(/** @type {any} */ (all.find((one) => one.id === id)).say)}<//>
        <//>
      `}
      ${its.length > 1 && html`
        <${Menu} items=${its.map((one) => ({
          say: one.met ? called(one) : t("lab.never_meets", { where: called(one) }),
          checked: one === knob,
          onPress: () => change({ which: { ...asked.value.which, [`${knob.kind} ${id}`]: one.name } }),
        }))}>
          <${Unfolds}>${called(knob)}<//>
        <//>
      `}
    </div>
  `;
}

/** What is known about the number before anybody changes it. @param {{knob: Knob}} props */
function Known({ knob }) {
  const value = written(knob, knob.value);
  const [low, high] = (knob.band ?? []).map((end) => written(knob, end));
  const said =
    !knob.met ? t("lab.changes_nothing", { value })
    : knob.provenance === "truth" ? t("lab.true_value", { value })
    : knob.tells && knob.band ? t("lab.fitted", { value, low, high })
    : knob.tells === false ? t("lab.guessed", { value })
    : t("lab.now", { value });
  return html`<p class="lab-quiet">${said}</p>`;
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

