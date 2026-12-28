// What one can change: the crash itself, and how much of the car one sees.

import { html } from "htm/preact";
import { Button, Segmented, Slider } from "./parts.js";
import { about, bent, cut, home, like_film, peel, set, setting, small, t, tests, view } from "./state.js";

const NOTHING_LEFT = 0.88; // m to the side: there is no car any more

const kmh = (/** @type {number} */ mps) => mps * 3.6;

export function Changes() {
  const its = small.value;
  if (!its) return null;
  const now = setting.value;
  const reach = (/** @type {"speed_mps" | "overlap" | "thickness"} */ name) => {
    const all = its.family(now).map(({ run }) => run.setting[name]);
    return { low: Math.min(...all), high: Math.max(...all) };
  };
  const [speed, overlap, steel] = [reach("speed_mps"), reach("overlap"), reach("thickness")];
  const poles = its.runs.some(({ setting }) => setting.obstacle === "pole");
  return html`
    <section class="panel">
      <header><h2>${t("change")}</h2>${!like_film() && html`<${Button} kind="quiet" icon="undo" onPress=${() => set(home.value)}>${t("like_film")}<//>`}</header>
      <${Slider} label=${t("speed")} value=${kmh(now.speed_mps)} low=${kmh(speed.low)} high=${kmh(speed.high)} step=${0.1} says=${t("speed_unit", { n: Math.round(kmh(now.speed_mps)) })}
        onInput=${(/** @type {number} */ to) => set({ speed_mps: to / 3.6 })} under=${html`<${Known} along="speed_mps" ...${speed} />`} />
      ${poles && html`<${Segmented} label=${t("obstacle")} options=${[{ value: "wall", say: t("wall") }, { value: "pole", say: t("pole") }]} value=${now.obstacle} onChange=${(/** @type {string} */ to) => set({ obstacle: to, overlap: 1, thickness: 1, kg: home.value.kg })} />`}
      ${now.obstacle === "wall" && overlap.high > overlap.low && html`
        <${Slider} label=${t("overlap")} value=${now.overlap * 100} low=${overlap.low * 100} high=${overlap.high * 100} step=${1} says=${`${Math.round(now.overlap * 100)}%`}
          onInput=${(/** @type {number} */ to) => set({ overlap: to > 99.5 ? 1 : to / 100 })} under=${html`<${Known} along="overlap" ...${overlap} />`} />`}
      ${steel.high > steel.low && html`
        <${Slider} label=${t("thickness")} value=${now.thickness * 100} low=${steel.low * 100} high=${steel.high * 100} step=${1} says=${Math.abs(now.thickness - 1) < 0.005 ? t("thickness_same") : `${Math.round(now.thickness * 100)}%`}
          onInput=${(/** @type {number} */ to) => set({ thickness: Math.abs(to - 100) < 1.5 ? 1 : to / 100 })} under=${html`<${Known} along="thickness" ...${steel} />`} />`}
      <${Tests} />
    </section>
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
/** What is known along a slider: a mark for every computed crash, less colour the farther away the next one is, and a flag where a real car was crashed.
 * @param {{along: "speed_mps" | "overlap" | "thickness", low: number, high: number}} props */
function Known({ along, low, high }) {
  const [its, now] = [/** @type {import("./model.js").Small} */ (small.value), setting.value];
  const family = its.family(now);
  const colors = Array.from({ length: PARTS + 1 }, (_, i) => {
    const { far } = its.weights(family, { ...now, [along]: low + ((high - low) * i) / PARTS });
    const sure = Math.round(100 * Math.max(0, 1 - far / about.value.unknown));
    return `color-mix(in oklab, var(--accent) ${sure}%, var(--rim)) ${(100 * i) / PARTS}%`;
  });
  const at = (/** @type {number} */ value) => `--at: ${(value - low) / (high - low)}`;
  const flags = along === "speed_mps" ? tests().filter((test) => test.obstacle === now.obstacle && test.speed_mps >= low && test.speed_mps <= high) : [];
  return html`
    <div class="known" style=${`background: linear-gradient(90deg, ${colors.join(", ")})`} aria-hidden="true">
      ${family.map(({ run, i }) => html`<i key=${i} style=${at(run.setting[along])}></i>`)}
      ${flags.map((test) => html`<b key=${test.id} style=${at(test.speed_mps)}></b>`)}
    </div>
  `;
}

/** The real crashes of this car: a press sets the page to one of them. */
function Tests() {
  const all = tests();
  if (!all.length) return null;
  const film = about.value.film;
  return html`
    <div class="lab-tests">
      <h3>${t("check")}</h3>
      ${all.map((test) => html`
        <${Button} key=${test.id} icon=${film && test.id === film.test ? "film" : "flag"} onPress=${() => {
          set({ speed_mps: test.speed_mps, overlap: test.overlap, obstacle: test.obstacle, thickness: 1, kg: test.kg });
          if (film && test.id === film.test) view.value = "film";
        }}>${t("speed_unit", { n: Math.round(kmh(test.speed_mps)) })}, ${t(test.obstacle)}<//>
      `)}
    </div>
  `;
}
