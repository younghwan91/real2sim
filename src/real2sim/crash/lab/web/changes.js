// What one can change: the crash itself, and how much of the car one sees.

import { html } from "htm/preact";
import { useEffect, useState } from "preact/hooks";
import { Button, Icon, Segmented, Slider } from "./parts.js";
import { SAME } from "./model.js";
import { about, bent, crash, cut, go, home, like_film, peel, set, setting, small, t, tested, tests, view } from "./state.js";

const NEAR = { speed_mps: 0.17, overlap: 0.012, thickness: 0.012 }; // a slider holds on to a computed crash and to a real one when it comes so near
const AROUND = { low: 30 / 3.6, high: 80 / 3.6 }; // m/s, what the slider shows when there is only one speed
const NOTHING_LEFT = 0.88; // m to the side: there is no car any more

const kmh = (/** @type {number} */ mps) => mps * 3.6;

export function Changes() {
  const its = small.value;
  if (!its) return null;
  const now = setting.value;
  const kin = its.family(now);
  const reach = (/** @type {"speed_mps" | "overlap" | "thickness"} */ name) => {
    const all = (kin.length ? kin : its.runs.map((run) => ({ run }))).map(({ run }) => run.setting[name]);
    return { low: Math.min(...all), high: Math.max(...all) };
  };
  const [speeds, overlap, steel] = [reach("speed_mps"), reach("overlap"), reach("thickness")];
  const alone = speeds.high - speeds.low < SAME * its.reach.speed_mps; // one computed speed says nothing of another
  const speed = alone ? AROUND : speeds;
  /** @param {"speed_mps" | "overlap" | "thickness"} name @param {number} to */
  const slide = (name, to) => {
    const marks = [...kin.map(({ run }) => run.setting), ...tests().filter((test) => (test.obstacle === "pole") === pole)].map((one) => one[name]);
    const mark = marks.reduce((best, one) => (Math.abs(one - to) < Math.abs(best - to) ? one : best), Infinity);
    const nearer = Math.abs(mark - to) < Math.abs(mark - now[name]); // on the way out it lets go at once
    set({ [name]: nearer && Math.abs(mark - to) < NEAR[name] ? mark : to });
  };
  const pole = now.obstacle === "pole";
  /** @param {string} obstacle */
  const against = (obstacle) => {
    const kin = its.family({ ...now, obstacle }).map(({ run }) => run.setting);
    const straight = kin.filter((one) => !one.askew);
    const all = straight.length ? straight : kin;
    const speeds = all.map((one) => one.speed_mps);
    const speed_mps = Math.min(Math.max(...speeds), Math.max(Math.min(...speeds), now.speed_mps));
    const near = all.reduce((best, one) => (Math.abs(one.speed_mps - speed_mps) < Math.abs(best.speed_mps - speed_mps) ? one : best));
    set({ obstacle, speed_mps, overlap: obstacle === "pole" ? near.overlap : 1, thickness: 1, askew: near.askew });
  };
  const aside = Math.round(now.overlap * about.value.car.left * 100);
  return html`
    <section class="panel">
      <header><h2>${t("change")}</h2>${!like_film() && html`<${Button} kind="quiet" icon="undo" onPress=${() => go(home.value)}>${t("like_film")}<//>`}</header>
      <${Slider} label=${t("speed")} value=${kmh(now.speed_mps)} low=${kmh(speed.low)} high=${kmh(speed.high)} step=${0.1} says=${t("speed_unit", { n: Math.round(kmh(now.speed_mps)) })}
        onInput=${(/** @type {number} */ to) => slide("speed_mps", to / 3.6)} under=${html`<${Known} along="speed_mps" ...${speed} />`} off=${alone} />
      ${alone && kin.length > 0 && html`<p class="note">${t("only_one", { speed: t("speed_unit", { n: Math.round(kmh(speeds.low)) }) })}</p>`}
      ${its.runs.some(({ setting }) => setting.obstacle === "pole") && html`
        <${Segmented} label=${t("obstacle")} options=${[{ value: "wall", say: t("wall") }, { value: "pole", say: t("pole") }]} value=${now.obstacle} onChange=${against} />`}
      ${overlap.high > overlap.low && html`
        <${Slider} label=${t(pole ? "place" : "overlap")} value=${now.overlap * 100} low=${overlap.low * 100} high=${overlap.high * 100} step=${1}
          says=${!pole ? `${Math.round(now.overlap * 100)}%` : aside ? t("place_aside", { n: aside }) : t("place_middle")}
          onInput=${(/** @type {number} */ to) => slide("overlap", to / 100)} under=${html`<${Known} along="overlap" ...${overlap} />`} />`}
      ${steel.high > steel.low && html`
        <${Slider} label=${t("thickness")} value=${now.thickness * 100} low=${steel.low * 100} high=${steel.high * 100} step=${1} says=${now.thickness === 1 ? t("thickness_same") : `${Math.round(now.thickness * 100)}%`}
          onInput=${(/** @type {number} */ to) => slide("thickness", to / 100)} under=${html`<${Known} along="thickness" ...${steel} />`} />
        ${!about.value.made_up && html`<p class="note">${t("thickness_rough")}</p>`}`}
      ${about.value.other && html`<a class="note" href=${about.value.other}>${t(about.value.made_up ? "to_computed" : "to_made_up")}</a>`}
    </section>
    <${Tests} />
    <section class="panel">
      <h2>${t("inside")}</h2>
      <${Slider} label=${t("peel")} value=${peel.value} low=${0} high=${3} step=${0.02} says=${t(`peel_${Math.round(peel.value)}`)} onInput=${(/** @type {number} */ to) => (peel.value = to)} />
      <${Slider} label=${t("cut")} value=${cut.value === null ? -NOTHING_LEFT : cut.value} low=${-NOTHING_LEFT} high=${0.8} step=${0.01} says=${cut.value === null ? t("cut_none") : t("cut_at", { n: Math.round((cut.value + NOTHING_LEFT) * 100) })}
        onInput=${(/** @type {number} */ to) => (cut.value = to <= -NOTHING_LEFT + 0.015 ? null : to)} />
      <${Segmented} label=${t("colour")} options=${[{ value: false, say: t("painted") }, { value: true, say: t("bent") }]} value=${bent.value} onChange=${(/** @type {boolean} */ to) => (bent.value = to)} />
    </section>
  `;
}

const PARTS = 32;
const REST_MS = 80; // a strip is a crash for each of its parts, too much for every step of another slider

/** What is known along a slider: a mark for every computed crash, less colour the less sure the page is, and a flag where a real car was crashed.
 * @param {{along: "speed_mps" | "overlap" | "thickness", low: number, high: number}} props */
function Known({ along, low, high }) {
  const [its, now] = [/** @type {import("./model.js").Small} */ (small.value), setting.value];
  const family = its.family(now);
  const strip = () => Array.from({ length: PARTS + 1 }, (_, i) => its.at({ ...now, [along]: low + ((high - low) * i) / PARTS }).sure(about.value.unknown));
  const [sure, found] = useState(strip);
  useEffect(() => {
    const waiting = setTimeout(() => found(strip()), REST_MS);
    return () => clearTimeout(waiting);
  }, [JSON.stringify({ ...now, [along]: 0 }), low, high]);
  const colors = sure.map((share, i) => `color-mix(in oklab, var(--accent) ${Math.ceil(100 * share)}%, var(--rim)) ${(100 * i) / PARTS}%`);
  const at = (/** @type {number} */ value) => `--at: ${(value - low) / (high - low)}`;
  const flags = along === "speed_mps" ? tests().filter((test) => test.obstacle === now.obstacle && test.speed_mps >= low && test.speed_mps <= high) : [];
  return html`
    <div class="known" style=${`background: linear-gradient(90deg, ${colors.join(", ")})`} aria-hidden="true">
      ${family.map(({ run, i }) => html`<i key=${i} style=${at(run.setting[along])}></i>`)}
      ${flags.map((test) => html`<b key=${test.id} style=${at(test.speed_mps)}><${Icon} name="film" /></b>`)}
    </div>
  `;
}

/** The real crashes of this car, with a picture of the film or a lock: a press sets the page to one of them. */
function Tests() {
  const [all, film] = [tests(), about.value.film];
  if (!all.length) return null;
  const here = tested();
  return html`
    <section class="panel">
      <h2>${t("real_ones")}</h2>
      <div class="tests">
        ${all.map((test) => {
          const filmed = film && test.id === film.test;
          const { speed_mps, obstacle, sealed } = test;
          const press = () => {
            go(test);
            if (filmed) view.value = "film";
          };
          return html`
            <button key=${test.id} type="button" aria-pressed=${here === test} onClick=${press}>
              <span class="test-picture" style=${filmed ? `background-image: url(data/${film.still})` : ""}><${Icon} name=${filmed ? "play" : sealed ? "lock" : "film"} /></span>
              <span>${t("speed_unit", { n: Math.round(kmh(speed_mps)) })}, ${t(obstacle)}</span>
              <small>${filmed ? t("see_film") : sealed && t("is_sealed")}</small>
            </button>
          `;
        })}
      </div>
      ${here?.measured && crash.value?.computed && html`<${Against} ...${here.measured} />`}
    </section>
  `;
}

const CLOSE = 3; // percent
const APART_CM = 2; // by which two fronts spring back differently
/** The computed crash beside what was measured on the real car, by the same definitions: [computed, real] in m. And what one is to think of it.
 * @param {{shorter: number[], way: number[], source: string}} props */
function Against({ shorter, way, source }) {
  const less = Math.round(100 * (1 - way[0] / way[1]));
  const [ours, real] = way.map((far, i) => Math.round(100 * (far - shorter[i]))); // cm, that the front stands out again after the cabin has stopped
  const row = (/** @type {string} */ say, /** @type {number[]} */ both) => html`<tr><th scope="row">${t(say)}</th>${both.map((m, i) => html`<td key=${i}>${Math.round(100 * m)} cm</td>`)}</tr>`;
  return html`
    <table class="against">
      <thead><tr><td></td><th scope="col">${t("computed")}</th><th scope="col">${t("in_the_test")}</th></tr></thead>
      <tbody>${row("got_shorter", shorter)}${row("cabin_went", way)}</tbody>
    </table>
    <p>
      ${t(Math.abs(less) < CLOSE ? "gives_alike" : less > 0 ? "too_stiff" : "too_soft", { n: Math.abs(less) })}
      ${Math.abs(ours - real) >= APART_CM && ` ${t("springs_back", { ours, real })}`}
    </p>
    <details class="note"><summary>${t("source")}</summary>${source}</details>
  `;
}
