// What the page is set to: the crash, the moment, the look at it, the language and the theme. The address keeps what somebody may want to send on.

import { batch, computed, effect, signal } from "@preact/signals";
import en from "./words/en.js";
import ko from "./words/ko.js";

export const BEFORE_S = 0.02; // the car is seen coming, as in the film
export const SLOWER = [40, 200, 10];
export const DEGREE = Math.PI / 180;
const ALIKE = { speed_mps: 0.05, overlap: 0.005, thickness: 0.005, askew: 0.01 }; // an address and a list of tests round so much
const HAIR = 1e-6;

const asked = new URLSearchParams(location.search);
/** @param {string} name @param {number} low @param {number} high @param {number} other */
const number = (name, low, high, other) => {
  const value = Number(asked.get(name) ?? NaN);
  return Number.isFinite(value) ? Math.min(high, Math.max(low, value)) : other;
};

/** The crash with which the page opens, the one of the film. @type {import("@preact/signals").Signal<import("./model.js").Setting>} */
export const home = signal({ speed_mps: 56.3 / 3.6, overlap: 1, obstacle: "wall", thickness: 1, kg: 1270.6, askew: 0 });
export const setting = signal(home.peek());

/** What the page opens with, and what the address says otherwise. @param {any} its `lab.json`; its first run is that of the film */
export function start(its) {
  const obstacle = asked.get("obstacle") === "pole" ? "pole" : "wall";
  const first = its.runs.map(plain).find((/** @type {import("./model.js").Setting} */ run) => run.obstacle === obstacle) ?? home.value;
  batch(() => {
    about.value = its;
    home.value = plain(its.runs[0]);
    setting.value = meant({
      ...first,
      obstacle,
      speed_mps: number("speed", 10, 100, first.speed_mps * 3.6) / 3.6,
      overlap: number("overlap", 0, 100, first.overlap * 100) / 100,
      thickness: number("steel", 50, 200, first.thickness * 100) / 100,
      askew: number("askew", -45, 45, first.askew / DEGREE) * DEGREE,
    });
  });
}
export const at = signal(-BEFORE_S); // s since the first touch
export const playing = signal(false);
export const slower = signal(SLOWER[0]);
export const peel = signal(number("peel", 0, 3, 0));
export const cut = signal(/** @type {number | null} */ (asked.has("cut") ? number("cut", -90, 90, 0) / 100 : null)); // m to the car's left
export const bent = signal(asked.get("colour") === "bent");
export const view = signal(asked.get("view") ?? "corner");

/** What `lab.json` says. @type {import("@preact/signals").Signal<any>} */
export const about = signal(null);
/** @type {import("@preact/signals").Signal<import("./model.js").Small | null>} */
export const small = signal(null);
export const crash = computed(() => small.value?.at(setting.value) ?? null);
/** @type {import("@preact/signals").Signal<import("./stage.js").Stage | null>} */
export const open = signal(null);
export const come = signal(0); // share of the car that is here
export const told = signal(false); // somebody has changed the crash: a sentence says what comes of it
export const trouble = signal(/** @type {"" | "no_3d" | "lost"} */ (""));

/** @param {import("./model.js").Setting} a @param {import("./model.js").Setting} b @param {number} [share] of what they may differ */
function alike(a, b, share = 1) {
  const names = /** @type {(keyof typeof ALIKE)[]} */ (Object.keys(ALIKE));
  return (a.obstacle === "pole") === (b.obstacle === "pole") && names.every((name) => Math.abs(a[name] - b[name]) < share * ALIKE[name]);
}

/** Of a run or a real test only what the page can be set to. @param {import("./model.js").Setting} its @returns {import("./model.js").Setting} */
const plain = ({ speed_mps, overlap, obstacle, thickness, kg, askew }) => ({ speed_mps, overlap, obstacle: obstacle === "pole" ? "pole" : "wall", thickness, kg, askew });
/** The computed crash at a setting, or else the real one; without `share` also when the setting is rounded.
 * @param {import("./model.js").Setting} at @param {number} [share] */
const crashed = (at, share) => {
  const one = [...about.value.runs, ...tests()].find((its) => alike(its, at, share));
  return one && plain(one);
};
const meant = (/** @type {import("./model.js").Setting} */ at) => crashed(at) ?? at;
/** Only the car's left side is hit: one looks from there. */
export const from_left = computed(() => (setting.value.obstacle === "pole" ? setting.value.overlap > 0.05 : setting.value.overlap < 0.97));
export const like_film = () => alike(setting.value, home.value);

/** How we know what is shown. @returns {"computed" | "between" | "unknown" | "made_up"} */
export function known() {
  const now = crash.value;
  if (!now || now.beyond || now.blind || now.far > about.value.unknown) return "unknown";
  if (about.value.made_up) return "made_up";
  return now.computed ? "computed" : "between";
}

/** Crashes of a real car of this kind. `measured` is empty as long as nobody here has looked.
 * @returns {(import("./model.js").Setting & {id: string, sealed: boolean, measured: {shorter: number[], way: number[], source: string} | null})[]} */
export const tests = () => about.value?.tests ?? [];
/** The one at this setting, if there is one. */
export const tested = () => tests().find((test) => alike(test, setting.value));
/** To one of the crashes that somebody has computed or made in earnest. @param {import("./model.js").Setting} at */
export const go = (at) => set(meant(plain(at)));

/** Another crash. The car weighs as much as that of the film, and in a computed or a real crash what it weighed there.
 * @param {Partial<import("./model.js").Setting>} change */
export function set(change) {
  const next = { ...setting.value, kg: home.value.kg, ...change };
  setting.value = crashed(next, HAIR) ?? next;
  told.value = true;
  const stopped = crash.value?.stopped ?? 0;
  // A car that has not touched yet looks the same at every speed: show what the change does
  if (!playing.peek() && (at.peek() < 0.004 || at.peek() > stopped - 0.004)) at.value = stopped;
}

/** Safari allows a hundred changes of the address in half a minute, and a slider makes more. */
const REST_MS = 300;
let waiting = 0;
effect(() => {
  if (!about.value) return;
  const { speed_mps, overlap, obstacle, thickness, askew } = setting.value;
  const said = new URLSearchParams();
  if (!like_film()) said.set("speed", String(Math.round(speed_mps * 36) / 10));
  if (overlap !== home.value.overlap) said.set("overlap", String(Math.round(overlap * 100)));
  if (obstacle !== "wall") said.set("obstacle", obstacle), said.set("askew", String(Math.round(askew / DEGREE)));
  if (thickness !== 1) said.set("steel", String(Math.round(thickness * 100)));
  if (peel.value) said.set("peel", String(Math.round(peel.value * 100) / 100));
  if (cut.value !== null) said.set("cut", String(Math.round(cut.value * 100)));
  if (bent.value) said.set("colour", "bent");
  if (view.value && view.value !== "corner") said.set("view", view.value);
  clearTimeout(waiting);
  waiting = setTimeout(() => history.replaceState(null, "", said.size ? `?${said}` : location.pathname), REST_MS);
});

// --- language and theme: what the person chose last, else what the browser prefers ---

/** @type {import("@preact/signals").Signal<"en" | "ko">} */
export const language = signal(/** @type {any} */ (localStorage.getItem("language")) ?? (navigator.language.startsWith("ko") ? "ko" : "en"));
/** @type {import("@preact/signals").Signal<"light" | "dark" | "auto">} */
export const theme = signal(/** @type {any} */ (localStorage.getItem("theme")) ?? "auto");
effect(() => {
  document.documentElement.lang = language.value;
  localStorage.setItem("language", language.value);
});
effect(() => {
  document.documentElement.style.colorScheme = theme.value === "auto" ? "light dark" : theme.value;
  localStorage.setItem("theme", theme.value);
});

/** The page's words, with `{name}` filled in from `values`. @param {string} key @param {Record<string, string | number>} [values] */
export function t(key, values = {}) {
  const text = /** @type {Record<string, string>} */ (language.value === "ko" ? ko : en)[key];
  if (text === undefined) throw new Error(`no word for ${key}`);
  return text.replace(/\{(\w+)\}/g, (_, name) => String(values[name]));
}
