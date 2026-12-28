// What came out of a range: first what happened in the run on the stage, then which value is nearest to the video, or why nobody can say, with the
// chart.

import { html } from "htm/preact";
import { useState } from "preact/hooks";
import { say, t } from "../../state.js";
import { Button, Dialog, Lost, Menu, Note, Panel, Segmented, timeLeft, toast, Waiting } from "../../ui/parts.js";
import { apart, Chart } from "./chart.js";
import { Facts } from "./facts.js";
import { fetchFile, makeFilm, making, stopFilm } from "./film.js";
import { about, call, choose, leave, measure, range, runs, shown, start, stop, trouble } from "./runs.js";
import { Start } from "./start.js";
import { Strip } from "./strip.js";
import { named, written } from "./values.js";

/** @typedef {import("./runs.js").Range} Range */
/** @typedef {import("./runs.js").Nearest} Nearest */

/** Next to the stage while a range is open. */
export function Found() {
  const its = range.value;
  // Both are asked for at once, and which answer comes first is luck
  if (!its || !about.value) return trouble.value ? html`<${Lost} trouble=${trouble.value} />` : html`<${Waiting} what=${t("lab.reading")} />`;
  const film = about.value.measured_from !== "original";
  const near = its.state === "running" ? null : its.nearest[measure.value];
  const run = runs.value.find(({ id }) => id === shown.value);
  return html`
    <${Panel} title=${named(its.vary)} onClose=${leave}>
      <div class="lab-verdict" role="status">
        ${its.state === "running" ? html`<${Progress} its=${its} />` : html`<${Happened} its=${its} run=${run} film=${film} />`}
      </div>
      ${its.state !== "running" && its.strikes !== null && html`<h3>${near ? answer(its, near, film) : t("lab.no_answer")}</h3>`}
      <div class="lab-figure">
        <div class="lab-figure-top">
          <span>${t(film ? "lab.far_from_film" : "lab.far_from_scene")}</span>
          <${Segmented} label=${t("lab.when")} value=${measure.value} onChange=${(/** @type {any} */ to) => (measure.value = to)}
            options=${[{ value: "way", say: t("lab.way") }, { value: "rest", say: t("lab.rest") }]} />
        </div>
        <${Chart} its=${its} which=${measure.value} runs=${runs.value} shown=${shown.value} onChoose=${choose} />
        <${Strip} phone=${true} />
      </div>
      ${near && its.strikes !== null && html`<p class="lab-quiet">${meaning(its, near, film)}</p>`}
      ${its.state === "stopped" && html`<${Note}>${t("lab.stopped", { n: missing(its) })}<//>`}
      ${run?.state === "failed" && html`<${Note} kind="warn">${written(its.vary, run.value)}: ${run.why && say(run.why)}<//>`}
      ${run?.state === "done" && html`<${Facts} id=${run.id} />`}
      <${Acts} its=${its} near=${near} />
    <//>
  `;
}

/** @param {Range} its */
const missing = (its) => its.tries.filter(({ state }) => state === "stopped").length;

/** What became of the run on the stage, in a sentence or two. Where nothing becomes of any of them, that is the answer.
 * @param {{its: Range, run: import("./runs.js").Run | undefined, film: boolean}} props */
function Happened({ its, run, film }) {
  if (its.state === "done" && its.strikes === null) {
    const [low, high] = [its.tries[0], its.tries[its.tries.length - 1]].map(({ value }) => written(its.vary, value));
    return html`<p><b>${t("lab.no_difference", { what: say(its.vary.say) })}</b></p><p>${t("lab.all_the_same", { low, high })} ${film && t("lab.so_nobody_knows")}</p>`;
  }
  if (!run?.tells) return null;
  const own = run.id === its.own.id;
  const [far, before] = [run.far?.[measure.value], its.own.far?.[measure.value]];
  return html`
    <p><b>${t("lab.with_value", { value: written(its.vary, run.value) })} ${own ? t("lab.is_the_scene") : told(run.tells)}</b></p>
    ${typeof far === "number" && html`<p>${t(FAR[film ? "film" : "scene"][measure.value], { far: apart(far) })} ${!own && film && typeof before === "number" && t("lab.before_that", { far: apart(before) })}</p>`}
  `;
}

/** @param {import("./runs.js").Say[]} tells what happens otherwise than in the scene as it was */
export const told = (tells) => (tells.length ? tells.map(say).join(" ") : t("lab.same_happens"));

/** @param {{its: Range}} props */
function Progress({ its }) {
  const done = its.tries.filter(({ state }) => state === "done" || state === "failed").length;
  return html`
    <p><b>${t("lab.going", { done, all: its.tries.length })}</b></p>
    <p>${its.left_s ? timeLeft(its.left_s) : t("lab.measuring")}${about.value?.price && ` \u00b7 ${t("lab.goes_on")}`}</p>
    <progress value=${done} max=${its.tries.length} aria-label=${t("lab.progress")}></progress>
  `;
}

/** In one line. @param {Range} its @param {Nearest} near @param {boolean} film */
function answer(its, { kind, values, in_a_row }, film) {
  const [low, ...more] = [...new Set(values.map((value) => written(its.vary, value)))];
  if (kind === "flat") return t(film ? "lab.flat" : "lab.flat_scene");
  if (kind === "differs") return t("lab.differs", { value: low });
  if (!more.length) return t("lab.nearest", { value: low });
  return in_a_row ? t("lab.alike", { low, high: more[more.length - 1] }) : t("lab.alike_apart", { values: [low, ...more].join(", ") });
}

const FAR = { film: { way: "lab.far_way", rest: "lab.far_rest", flat: "lab.flat_more" }, scene: { way: "lab.far_way_scene", rest: "lab.far_rest_scene", flat: "lab.flat_more_scene" } };

/** How far the run of the answer is, and what else one should know of it. @param {Range} its @param {Nearest} near @param {boolean} film */
function meaning(its, { kind, values, far, edge, most }, film) {
  const [low, high] = [values[0], values[values.length - 1]].map((value) => written(its.vary, value));
  const own = values.includes(its.own.value);
  return [
    t(FAR[film ? "film" : "scene"][kind === "flat" ? kind : measure.value], { low, high, far: apart(far) }),
    most && t("lab.most", { thing: say(most.of), far: apart(most.far) }),
    own && kind === "nearest" && t("lab.is_own"),
    own && kind === "alike" && t("lab.own_among", { value: written(its.vary, its.own.value) }),
    edge && t(edge === "low" ? "lab.edge_low" : "lab.edge_high", { value: edge === "low" ? low : high }),
    film && its.luck_to_come && t("lab.luck_to_come"),
  ].filter(Boolean).join(" ");
}

/** What one can do next with a range. @param {{its: Range, near: Nearest | null}} props */
function Acts({ its, near }) {
  const [table, setTable] = useState(false);
  if (its.state === "running") return html`<div class="acts"><${Button} icon="stop" onPress=${stop}>${t("common.stop")}<//></div>`;
  const stopped = its.state === "stopped";
  const [first, last] = [its.tries[0].value, its.tries[its.tries.length - 1].value];
  const next = stopped ? { say: t("lab.go_on"), low: first, high: last, count: missing(its) } : near && closer(its, near);
  const go = (/** @type {number | null} */ most) => next && start(its.vary, next.low, next.high, its.tries.length, most).catch((error) => toast(say(error.say)));
  return html`
    ${next && html`<${Start} say=${next.say} count=${next.count ?? its.tries.length} onStart=${go} />`}
    <div class="acts">
      <${Keep} name=${its.name} proposal=${named(its.vary)} />
      <${Take} more=${[
        { say: t("lab.as_numbers"), onPress: () => fetchFile(`api/tries/sweep/${its.id}/numbers.csv`) },
        { say: t("lab.as_table"), onPress: () => setTable(true) },
      ]} />
      <${Button} kind="quiet" onPress=${leave}>${t("lab.other_thing")}<//>
    </div>
    ${table && html`<${Twin} its=${its} onClose=${() => setTable(false)} />`}
  `;
}

/** The range that tells more: beyond the end at which the best lies, else between the neighbours of the best.
 * @param {Range} its @param {Nearest} near @returns {{say: string, low: number, high: number, count?: number} | null} */
function closer(its, near) {
  const { factors, least, most } = its.vary;
  const values = runs.value.filter(({ far }) => far).map(({ value }) => value);
  const [low, high] = [values[0], values[values.length - 1]];
  /** @param {string} word @param {number} from @param {number} to */
  const said = (word, from, to) => ({ say: t(word, { low: written(its.vary, from), high: written(its.vary, to) }), low: from, high: to });
  if (near.kind === "flat" || near.kind === "differs") return null;
  if (near.edge) {
    const [from, to] = near.edge === "low" ? [factors ? low / (high / low) : low - (high - low), near.values[near.values.length - 1]] : [near.values[0], factors ? high * (high / low) : high + (high - low)];
    return said("lab.further", Math.max(least, Number(from.toPrecision(2))), Math.min(most, Number(to.toPrecision(2))));
  }
  const [first, last] = [values.indexOf(near.values[0]), values.indexOf(near.values[near.values.length - 1])];
  return said("lab.closer", values[first - 1] ?? low, values[last + 1] ?? high);
}

/** Gives what is shown a name, so that one finds it again. @param {{name: string | null, proposal: string}} props */
export function Keep({ name, proposal }) {
  const [asks, setAsks] = useState(false);
  return html`
    <${Button} icon=${name ? "check" : undefined} onPress=${() => setAsks(true)}>${name ?? t("lab.keep")}<//>
    ${asks && html`<${Name} name=${name} proposal=${proposal} onClose=${() => setAsks(false)} />`}
  `;
}

/** The run on the stage as files. @param {{more?: {say: string, onPress: () => void}[]}} props */
export function Take({ more = [] }) {
  return html`
    <${Menu} icon="download" label=${t("lab.take")} items=${[
      { say: t("lab.as_film"), onPress: makeFilm },
      { say: t("lab.as_scene"), onPress: () => fetchFile(`api/tries/${shown.value}/scene.zip`) },
      ...more,
    ]} />
    ${making.value !== null && html`
      <div class="lab-making" role="status">
        <span>${t("lab.making", { n: Math.round(100 * making.value.done) })}${making.value.left_s !== null && `, ${timeLeft(making.value.left_s)}`}</span>
        <progress value=${making.value.done} max="1" aria-label=${t("lab.as_film")}></progress>
        <${Button} kind="quiet" icon="close" label=${t("common.cancel")} onPress=${stopFilm} />
      </div>
    `}
  `;
}

/** @param {{name: string | null, proposal: string, onClose: () => void}} props */
function Name({ name, proposal, onClose }) {
  const [text, setText] = useState(name ?? proposal);
  const keep = (/** @type {string | null} */ to) => {
    onClose();
    call(to).then(() => toast(to ? t("lab.kept_as", { name: to }) : t("lab.not_kept")), (error) => toast(say(error.say)));
  };
  const submit = (/** @type {Event} */ event) => {
    event.preventDefault();
    if (text.trim()) keep(text.trim());
  };
  return html`
    <${Dialog} title=${t("lab.name_it")} onClose=${onClose} actions=${html`
      ${name && html`<${Button} kind="quiet" onPress=${() => keep(null)}>${t("lab.forget")}<//>`}
      <${Button} kind="main" off=${!text.trim()} onPress=${() => keep(text.trim())}>${t("lab.keep")}<//>
    `}>
      <form onSubmit=${submit}><input class="lab-name" type="text" maxlength="80" aria-label=${t("lab.name")} value=${text} onInput=${(/** @type {any} */ event) => setText(event.target.value)} /></form>
    <//>
  `;
}

/** The chart once more, as a table. @param {{its: Range, onClose: () => void}} props */
function Twin({ its, onClose }) {
  const write = (/** @type {number | null | undefined} */ far) => (far === null || far === undefined ? "\u2013" : apart(far));
  return html`
    <${Dialog} title=${named(its.vary)} onClose=${onClose}>
      <table class="lab-facts">
        <thead><tr><th scope="col">${say(its.vary.say)}</th><th scope="col">${t("lab.way")}</th><th scope="col">${t("lab.rest")}</th></tr></thead>
        <tbody>
          ${runs.value.map((run) => html`
            <tr key=${run.id}><th scope="row">${run.id === its.own.id ? t("lab.own", { value: written(its.vary, run.value) }) : written(its.vary, run.value)}</th>
              <td>${write(run.far?.way)}</td><td>${write(run.far?.rest)}</td></tr>
          `)}
        </tbody>
      </table>
    <//>
  `;
}
