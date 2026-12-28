// What the whole page shares: where one is, the language, the theme, and what the server answered.

import { effect, signal } from "@preact/signals";
import { useEffect, useRef, useState } from "preact/hooks";
import { get, Trouble } from "./api.js";
import en from "./words/en.js";
import ko from "./words/ko.js";

// --- where one is: the address says it, so reload, Back and a copied link lead to the same place ---

/** @typedef {{view: "home"} | {view: "scene", id: string, tab: Tab} | {view: "make", id: string | null} | {view: "job", id: string} | {view: "nowhere"}} Place */
/** @typedef {"compare" | "move" | "lab"} Tab */
const TABS = /** @type {Tab[]} */ (["compare", "move", "lab"]);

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

/** The address as the page last set it. */
let address = location.href;

/** Go to an address of the page. `replace` leaves no step for Back. What lies over the view is closed. @param {string} to @param {{replace?: boolean}} [how] */
export function go(to, { replace = false } = {}) {
  const over = layers.splice(0);
  over.forEach((layer) => layer.close());
  history[replace || over.length ? "replaceState" : "pushState"](null, "", to);
  arrive();
}

/** Keep something in the address without a step for Back; null takes it out. @param {Record<string, string | number | null>} values */
export function keep(values) {
  const now = new URL(location.href);
  for (const [name, value] of Object.entries(values)) value === null ? now.searchParams.delete(name) : now.searchParams.set(name, String(value));
  history.replaceState(history.state, "", now);
  arrive();
}

function arrive() {
  address = location.href;
  if (JSON.stringify(read(location.pathname)) !== JSON.stringify(place.peek())) place.value = read(location.pathname);
  if (location.search !== `?${query.peek()}`) query.value = new URLSearchParams(location.search);
}

// --- what lies over the view, such as a menu or a dialog: each one is a step for Back, which closes the top one and nothing else ---

/** @type {{number: number, close: () => void}[]} the open ones, the top one last */
const layers = [];
const top = () => layers.at(-1)?.number ?? 0;
let leaving = false;

/** While `shown`, Back calls `close` and the view stays; closed in another way, the layer takes its step for Back along.
 * @param {boolean} shown @param {() => void} close */
export function useLayer(shown, close) {
  const latest = useRef(close);
  latest.current = close;
  useEffect(() => {
    if (!shown) return;
    const layer = { number: top() + 1, close: () => latest.current() };
    layers.push(layer);
    history.pushState({ layer: layer.number }, "");
    return () => {
      if (!layers.includes(layer)) return;
      layers.splice(layers.indexOf(layer), 1);
      leaving = history.state?.layer === layer.number;
      if (leaving) history.back();
    };
  }, [shown]);
}

addEventListener("popstate", () => {
  const number = history.state?.layer ?? 0;
  if (number > top()) return history.back(); // the step of a layer that is no longer there
  const over = layers.filter((layer) => layer.number > number);
  layers.length -= over.length;
  over.reverse().forEach((layer) => layer.close());
  if (leaving || over.length) history.replaceState(history.state, "", address);
  leaving = false;
  arrive();
});
if (history.state?.layer) history.back(); // loaded anew while a layer was open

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
