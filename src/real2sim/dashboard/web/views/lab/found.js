// What came out of a range: which value is nearest to the video, or why nobody can say; the chart; what happens in the run on the stage.

import { html } from "htm/preact";
import { useState } from "preact/hooks";
import { say, t, useAnswer } from "../../state.js";
import { amount, Button, Dialog, Lost, Menu, Note, Panel, Segmented, timeLeft, toast, Waiting } from "../../ui/parts.js";
import { apart, Chart } from "./chart.js";
import { about, call, choose, leave, measure, range, runs, shown, start, stop, trouble } from "./runs.js";
import { Strip } from "./strip.js";
import { named, written } from "./values.js";

/** @typedef {import("./runs.js").Range} Range */

/** Next to the stage while a range is open. */
export function Found() {
  const its = range.value;
  if (!its) return trouble.value ? html`<${Lost} trouble=${trouble.value} />` : html`<${Waiting} what=${t("lab.reading")} />`;
  const film = about.value?.measures[0].from !== "original";
  return html`
    <${Panel} title=${named(its.vary)} onClose=${leave}>
      <${Verdict} its=${its} film=${film} />
      <div class="lab-figure">
        <div class="lab-figure-top">
          <span>${t(film ? "lab.far_from_film" : "lab.far_from_scene")}</span>
          <${Segmented} label=${t("lab.when")} value=${measure.value} onChange=${(/** @type {any} */ to) => (measure.value = to)}
            options=${[{ value: "way", say: t("lab.way") }, { value: "rest", say: t("lab.rest") }]} />
        </div>
        <${Chart} its=${its} which=${measure.value} runs=${runs.value} shown=${shown.value} onChoose=${choose} />
        <${Strip} phone=${true} />
      </div>
      <${Facts} its=${its} film=${film} />
      <${Acts} its=${its} />
    <//>
  `;
}

/** The answer in one sentence, and what stands behind it in a second one. @param {{its: Range, film: boolean}} props */
function Verdict({ its, film }) {
  const near = its.nearest[measure.value];
  const write = (/** @type {number} */ value) => written(its.vary, value);
  if (its.state === "running") {
    const done = its.tries.filter(({ state }) => state === "done" || state === "failed").length;
    return html`
      <div class="lab-verdict" role="status">
        <p><b>${t("lab.going", { done, all: its.tries.length })}</b></p>
        <p>${its.left_s ? timeLeft(its.left_s) : t("lab.measuring")}</p>
        <progress value=${done} max=${its.tries.length} aria-label=${t("lab.progress")}></progress>
      </div>
    `;
  }
  if (!near) return html`<div class="lab-verdict" role="status"><p><b>${t("lab.no_answer")}</b></p></div>`;
  const [low, high] = [near.values[0], near.values[near.values.length - 1]];
  const ends = { low: write(low), high: write(high) };
  const own = near.values.includes(its.own.value);
  const title =
    near.kind === "flat" ? t(film ? "lab.flat" : "lab.flat_scene")
    : near.kind === "alike" ? t("lab.alike", ends)
    : t(film ? "lab.nearest" : "lab.nearest_scene", { value: ends.low });
  const more = [
    near.kind === "flat" ? t("lab.flat_more", { ...ends, far: apart(near.far) }) : t(measure.value === "way" ? "lab.far_way" : "lab.far_rest", { far: apart(near.far) }),
    own && near.kind === "nearest" && t("lab.is_own"),
    own && near.kind === "alike" && t("lab.own_among", { value: write(its.own.value) }),
    near.edge && t(near.edge === "low" ? "lab.edge_low" : "lab.edge_high", { value: near.edge === "low" ? ends.low : ends.high }),
    !its.luck && film && t("lab.luck_to_come"),
  ];
  return html`
    <div class="lab-verdict" role="status">
      <p><b>${title}</b></p>
      <p>${more.filter(Boolean).join(" ")}</p>
      ${its.state === "stopped" && html`<${Note}>${t("lab.stopped", { n: its.tries.filter(({ state }) => state === "stopped").length })}<//>`}
    </div>
  `;
}

/** What happens in the run on the stage, in the video, and in the scene as it was. @param {{its: Range, film: boolean}} props */
function Facts({ its, film }) {
  const run = runs.value.find(({ id }) => id === shown.value);
  if (!run) return null;
  if (run.state === "failed") return html`<${Note} kind="warn">${written(its.vary, run.value)}: ${run.why && say(run.why)}<//>`;
  return run.state === "done" ? html`<${Table} key=${run.id} its=${its} run=${run} film=${film} />` : null;
}

/** @param {{its: Range, run: import("./runs.js").Run, film: boolean}} props */
function Table({ its, run, film }) {
  const { value } = useAnswer(`tries/${run.id}`);
  const own = run.id === its.own.id;
  const written_ = (/** @type {number | null} */ one, /** @type {string} */ unit) => (one === null ? "\u2013" : unit === "s" ? t("unit.s", { n: one.toFixed(2) }) : amount(one, unit));
  if (!value) return html`<div class="lab-facts"></div>`;
  return html`
    <table class="lab-facts">
      <thead><tr>
        <th scope="col">${t("lab.happens")}</th>
        <th scope="col">${written(its.vary, run.value)}</th>
        ${film && html`<th scope="col">${t("common.video")}</th>`}
        ${!own && html`<th scope="col">${t("lab.before")}</th>`}
      </tr></thead>
      <tbody>
        ${value.facts.map((/** @type {any} */ fact) => html`
          <tr key=${fact.id} title=${say(fact.measured_by)}>
            <th scope="row">${say(fact.say)}</th>
            <td>${written_(fact.value, fact.unit)}</td>
            ${film && html`<td>${written_(fact.real, fact.unit)}</td>`}
            ${!own && html`<td>${written_(fact.original, fact.unit)}</td>`}
          </tr>
        `)}
      </tbody>
    </table>
  `;
}

/** What one can do next. @param {{its: Range}} props */
function Acts({ its }) {
  const [asks, setAsks] = useState(/** @type {"name" | "table" | null} */ (null));
  const near = its.nearest[measure.value];
  const again = (/** @type {number} */ low, /** @type {number} */ high) => start(its.vary, low, high, its.tries.length);
  if (its.state === "running") return html`<div class="acts"><${Button} icon="stop" onPress=${stop}>${t("common.stop")}<//></div>`;
  const next = near && closer(its, near);
  return html`
    <div class="acts">
      ${its.state === "stopped" && html`<${Button} kind="main" onPress=${() => again(its.tries[0].value, its.tries[its.tries.length - 1].value)}>${t("lab.go_on")}<//>`}
      ${next && html`<${Button} kind=${its.state === "stopped" ? "plain" : "main"} onPress=${() => again(next.low, next.high)}>${t(next.say)}<//>`}
      <${Button} icon=${its.name ? "check" : undefined} onPress=${() => setAsks("name")}>${its.name ?? t("lab.keep")}<//>
      <${Menu} icon="download" label=${t("lab.take")} items=${[
        { say: t("lab.as_numbers"), onPress: () => fetchFile(`/api/tries/sweep/${its.id}/numbers.csv`) },
        { say: t("lab.as_scene"), onPress: () => fetchFile(`/api/tries/${shown.value}/scene.zip`) },
        { say: t("lab.as_table"), onPress: () => setAsks("table") },
      ]} />
      <${Button} kind="quiet" onPress=${leave}>${t("lab.other_thing")}<//>
    </div>
    ${asks === "name" && html`<${Name} its=${its} onClose=${() => setAsks(null)} />`}
    ${asks === "table" && html`<${Twin} its=${its} onClose=${() => setAsks(null)} />`}
  `;
}

/** The range that tells more: beyond the end at which the best lies, else between the neighbours of the best.
 * @param {Range} its @param {import("./runs.js").Nearest} near @returns {{say: string, low: number, high: number} | null} */
function closer(its, near) {
  const { factors, least, most } = its.vary;
  const values = runs.value.filter(({ far }) => far).map(({ value }) => value);
  const [low, high] = [values[0], values[values.length - 1]];
  if (near.kind === "flat") return null;
  if (near.edge) {
    const [from, to] = near.edge === "low" ? [factors ? low / (high / low) : low - (high - low), near.values[near.values.length - 1]] : [near.values[0], factors ? high * (high / low) : high + (high - low)];
    return { say: "lab.further", low: Math.max(least, Number(from.toPrecision(2))), high: Math.min(most, Number(to.toPrecision(2))) };
  }
  const [first, last] = [values.indexOf(near.values[0]), values.indexOf(near.values[near.values.length - 1])];
  return { say: "lab.closer", low: values[first - 1] ?? low, high: values[last + 1] ?? high };
}

/** @param {string} address */
function fetchFile(address) {
  const link = Object.assign(document.createElement("a"), { href: address, download: "" });
  link.click();
}

/** @param {{its: Range, onClose: () => void}} props */
function Name({ its, onClose }) {
  const [text, setText] = useState(its.name ?? named(its.vary));
  const keep = (/** @type {string | null} */ name) => {
    onClose();
    call(name).then(() => toast(name ? t("lab.kept_as", { name }) : t("lab.not_kept")), (error) => toast(say(error.say)));
  };
  const submit = (/** @type {Event} */ event) => {
    event.preventDefault();
    if (text.trim()) keep(text.trim());
  };
  return html`
    <${Dialog} title=${t("lab.name_it")} onClose=${onClose} actions=${html`
      ${its.name && html`<${Button} kind="quiet" onPress=${() => keep(null)}>${t("lab.forget")}<//>`}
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
