// What the page is set to: the crash, the moment, the look at it, the language and the theme. The address keeps what somebody may want to send on.

import { computed, effect, signal } from "@preact/signals";
import en from "./words/en.js";
import ko from "./words/ko.js";

export const BEFORE_S = 0.02; // the car is seen coming, as in the film
export const SLOWER = [40, 200, 10];
const ALIKE = { speed_mps: 0.15, overlap: 0.01, thickness: 0.01, kg: 5 }; // settings that differ by less are one crash

const asked = new URLSearchParams(location.search);
/** @param {string} name @param {number} low @param {number} high @param {number} other */
const number = (name, low, high, other) => {
  const value = Number(asked.get(name) ?? NaN);
  return Number.isFinite(value) ? Math.min(high, Math.max(low, value)) : other;
};

/** The crash with which the page opens, the one of the film. @type {import("@preact/signals").Signal<import("./model.js").Setting>} */
export const home = signal({ speed_mps: 56.3 / 3.6, overlap: 1, obstacle: "wall", thickness: 1, kg: 1270.6 });
export const setting = signal(home.peek());

/** What the page opens with, and what the address says otherwise. @param {import("./model.js").Setting} first */
export function start(first) {
  home.value = first;
  setting.value = {
    ...first,
    speed_mps: number("speed", 10, 100, first.speed_mps * 3.6) / 3.6,
    overlap: number("overlap", 0, 100, first.overlap * 100) / 100,
    obstacle: asked.get("obstacle") === "pole" ? "pole" : "wall",
    thickness: number("steel", 50, 200, 100) / 100,
  };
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
export const trouble = signal(/** @type {"" | "no_3d" | "lost"} */ (""));

/** @param {import("./model.js").Setting} a @param {import("./model.js").Setting} b */
function alike(a, b) {
  const pole = a.obstacle === "pole";
  if (pole !== (b.obstacle === "pole")) return false;
  const names = /** @type {(keyof typeof ALIKE)[]} */ (Object.keys(ALIKE));
  return names.every((name) => (pole && name === "overlap") || Math.abs(a[name] - b[name]) < ALIKE[name]);
}
export const like_film = () => alike(setting.value, home.value);

/** How we know what is shown. @returns {"computed" | "between" | "unknown" | "made_up"} */
export function known() {
  const now = crash.value;
  if (!now || now.beyond || now.far > about.value.unknown) return "unknown";
  if (about.value.made_up) return "made_up";
  return now.computed ? "computed" : "between";
}

/** Crashes of a real car of this kind. `measured` is empty as long as nobody here has looked.
 * @returns {(import("./model.js").Setting & {id: string, sealed: boolean, measured: Record<string, number> | null})[]} */
export const tests = () => about.value?.tests ?? [];
/** The one at this setting, if there is one. */
export const tested = () => tests().find((test) => alike(test, setting.value));

/** @param {Partial<import("./model.js").Setting>} change */
export function set(change) {
  setting.value = { ...setting.value, ...change };
  // A car that has not touched yet looks the same at every speed: show what the change does
  if (!playing.peek() && (at.peek() < 0.004 || at.peek() > (crash.value?.stopped ?? 0) - 0.004)) at.value = crash.value?.stopped ?? at.peek();
}

effect(() => {
  if (!about.value) return;
  const { speed_mps, overlap, obstacle, thickness } = setting.value;
  const said = new URLSearchParams();
  if (!like_film()) said.set("speed", String(Math.round(speed_mps * 36) / 10));
  if (overlap < 1) said.set("overlap", String(Math.round(overlap * 100)));
  if (obstacle !== "wall") said.set("obstacle", obstacle);
  if (thickness !== 1) said.set("steel", String(Math.round(thickness * 100)));
  if (peel.value) said.set("peel", String(Math.round(peel.value * 100) / 100));
  if (cut.value !== null) said.set("cut", String(Math.round(cut.value * 100)));
  if (bent.value) said.set("colour", "bent");
  if (view.value && view.value !== "corner") said.set("view", view.value);
  history.replaceState(null, "", said.size ? `?${said}` : location.pathname);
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
