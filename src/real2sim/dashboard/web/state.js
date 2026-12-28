// What the whole page shares: where one is, the language, the theme, and what the server answered.

import { effect, signal } from "@preact/signals";
import { useEffect, useState } from "preact/hooks";
import { get, Trouble } from "./api.js";
import en from "./words/en.js";
import ko from "./words/ko.js";

// --- where one is: the address says it, so reload, Back and a copied link lead to the same place ---

/** @typedef {{view: "home"} | {view: "scene", id: string, tab: Tab} | {view: "make", id: string | null} | {view: "job", id: string} | {view: "nowhere"}} Place */
/** @typedef {"compare" | "move" | "lab"} Tab */
export const TABS = /** @type {Tab[]} */ (["compare", "move", "lab"]);

/** @param {string} path @returns {Place} */
export function read(path) {
  const [view, id, tab] = path.split("/").slice(1).map(decodeURIComponent);
  if (!view) return { view: "home" };
  if (view === "scene" && id) return { view, id, tab: TABS.find((one) => one === tab) ?? "compare" };
  if (view === "new") return { view: "make", id: id || null };
  if (view === "job" && id) return { view, id };
  return { view: "nowhere" };
}

export const place = signal(read(location.pathname));
/** What a view keeps in the address, such as `?t=1.25`. */
export const query = signal(new URLSearchParams(location.search));

/** Go to an address of the page. `replace` leaves no step for Back. @param {string} to @param {{replace?: boolean}} [how] */
export function go(to, { replace = false } = {}) {
  history[replace ? "replaceState" : "pushState"](null, "", to);
  arrive();
}

/** Keep something in the address without a step for Back; null takes it out. @param {Record<string, string | number | null>} values */
export function keep(values) {
  const now = new URLSearchParams(location.search);
  for (const [name, value] of Object.entries(values)) value === null ? now.delete(name) : now.set(name, String(value));
  go(`${location.pathname}${now.size ? `?${now}` : ""}`, { replace: true });
}

function arrive() {
  if (JSON.stringify(read(location.pathname)) !== JSON.stringify(place.peek())) place.value = read(location.pathname);
  query.value = new URLSearchParams(location.search);
}
addEventListener("popstate", arrive);

// --- language and theme: what the person chose last, else what the browser prefers ---

/** @typedef {"en" | "ko"} Language */
/** @type {import("@preact/signals").Signal<Language>} */
export const language = signal(/** @type {Language} */ (localStorage.getItem("language")) ?? (navigator.language.startsWith("ko") ? "ko" : "en"));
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

/** What the server says in both languages, in the one that is chosen. @param {import("./api.js").Say} both */
export const say = (both) => both[language.value];

/** The page's own words: `t("scene.move")`, with `{name}` filled in from `values`. @param {string} key @param {Record<string, string | number>} [values] */
export function t(key, values = {}) {
  const [part, word] = key.split(".");
  const text = /** @type {Record<string, Record<string, string>>} */ (language.value === "ko" ? ko : en)[part]?.[word];
  if (text === undefined) throw new Error(`no word for ${key}`);
  return text.replace(/\{(\w+)\}/g, (_, name) => String(values[name]));
}

// --- what the server answered ---

const AGAIN_MS = 10_000;

/** The answer to `GET /api/<path>`. While there is trouble it is asked again every 10 s; an older answer stays meanwhile.
 * @template T @param {string} path @returns {{value: T | null, trouble: Trouble | null}} */
export function useAnswer(path) {
  const [answer, setAnswer] = useState(/** @type {{path: string, value: any, trouble: Trouble | null}} */ ({ path, value: null, trouble: null }));
  useEffect(() => {
    let over = false;
    let waiting = 0;
    const ask = () =>
      get(path).then(
        (value) => over || setAnswer({ path, value, trouble: null }),
        (trouble) => {
          if (over) return;
          setAnswer((before) => ({ path, value: before.path === path ? before.value : null, trouble }));
          if (trouble.status === 0 || trouble.status >= 502) waiting = setTimeout(ask, AGAIN_MS);
        },
      );
    ask();
    return () => {
      over = true;
      clearTimeout(waiting);
    };
  }, [path]);
  return answer.path === path ? answer : { value: null, trouble: null };
}
