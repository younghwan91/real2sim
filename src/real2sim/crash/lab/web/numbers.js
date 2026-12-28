// What people ask about a crash, in four numbers on the stage. Each one says how well it is known.

import { html } from "htm/preact";
import { about, at, crash, DEGREE, known, playing, t, tested } from "./state.js";

const GRAVITY = 9.81;
const cm = (/** @type {number} */ m) => Math.round(m * 100);

export function Numbers() {
  const now = crash.value;
  if (!now) return null;
  const [most, its] = [now.hardest(), now.numbers()];
  const test = tested();
  const numbers = [
    { say: "pushed", value: its.pushed * 100, unit: "cm", name: "pushed", scale: 100, go: now.rests },
    { say: "hardest", value: its.hardest / GRAVITY, unit: "g", name: "hardest", scale: 1 / GRAVITY, go: most.t },
    { say: "feet", value: its.feet * 100, unit: "cm", name: "feet", scale: 100, go: now.rests, more: t("feet_of", { n: cm(now.value("feet", 0)) }) },
    its.speed === undefined
      ? { say: "stands_after", value: now.stopped * 1000, unit: "ms", name: "stopped", scale: 1000, go: now.stopped }
      : { say: "goes_on", value: its.speed * 3.6, unit: "km/h", name: "speed", scale: 3.6, go: now.stopped },
  ];
  const how = known();
  const wide = numbers.map((one) => (how === "computed" ? off(one.name, one.scale, 0) : how === "between" ? off(one.name, one.scale, now.far) : ""));
  const more = how === "between" && !wide.some(Boolean) ? "unchecked" : how === "computed" && wide.some(Boolean) && "otherwise";
  return html`
    <div class="lab-numbers">
      <p class=${`lab-sure ${how}`}><b>${t(how)}</b> <small>${t(`${how}_more`)}${more && ` ${t(more)}`}</small></p>
      <dl>
        ${numbers.map((one, i) => html`
          <div key=${one.say}>
            <dt>${t(one.say)}</dt>
            <dd>
              <button type="button" title=${t("go_there")} onClick=${() => go(one.go)}>
                ${how === "unknown" ? html`<b>?</b>` : html`<b>${Math.round(one.value)}</b> ${one.unit}`}
                ${wide[i] && html`<small>${wide[i]}</small>`}
              </button>
              ${one.more && how !== "unknown" && html`<small class="lab-more">${one.more}</small>`}
            </dd>
          </div>
        `)}
      </dl>
      ${now.setting.askew !== 0 && html`<p class="lab-sealed">${t("askew", { n: Math.round(Math.abs(now.setting.askew) / DEGREE) })}</p>`}
      ${test?.sealed && html`<p class="lab-sealed">${t("sealed")}</p>`}
    </div>
  `;
}

/** @param {number} t s */
function go(t) {
  playing.value = false;
  at.value = t;
}

/** How far a number may be off, from runs that were left out; nothing where nobody has asked. @param {string} name @param {number} scale @param {number} far */
function off(name, scale, far) {
  const [beside, grows] = about.value.off[name] ?? [0, null];
  if (far && grows === null) return "";
  const m = Math.hypot(beside, (grows ?? 0) * far);
  return m * scale >= 0.05 ? `\u00b1\u00a0${Math.max(1, Math.round(m * scale))}` : "";
}
