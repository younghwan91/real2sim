// What the whole page shares: where one is, the language, the theme, and what the server answered.

import { effect, signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { get, Trouble } from "./api.js";
import en from "./words/en.js";
import { fill } from "./words/fill.js";
import ko from "./words/ko.js";

// --- where one is: the address says it, so reload, Back and a copied link lead to the same place ---

/** All of the page lies below it. It holds the key of this start of the server: after another start a page that is still open goes along, as soon as
 * somebody has opened the new address beside it. */
const BASE = new URL(document.baseURI).pathname;
localStorage.setItem("base", BASE);
addEventListener("storage", ({ key, newValue }) => {
  if (key === "base" && newValue && newValue !== BASE) location.replace(newValue + location.href.slice(document.baseURI.length));
});
/** The whole address of a place that begins with a slash. @param {string} to */
export const at = (to) => BASE + to.slice(1);
const within = () => location.pathname.slice(BASE.length - 1);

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

export const place = signal(read(within()));
/** What a view keeps in the address, such as `?t=1.25`. */
export const query = signal(new URLSearchParams(location.search));

/** The address as the page last set it. */
let address = location.href;

/** Go to an address of the page. `replace` leaves no step for Back. What lies over the view is closed. @param {string} to @param {{replace?: boolean}} [how] */
export function go(to, { replace = false } = {}) {
  const over = layers.splice(0);
  over.forEach((layer) => layer.close());
  leftAt.set(location.pathname, scrollY);
  history[replace || over.length ? "replaceState" : "pushState"](null, "", at(to));
  arrive(0);
}

/** @type {Map<string, number>} how far down the page somebody was when they left an address */
const leftAt = new Map();
/** Another value whenever somebody has come to another view, with the place on the page: its top, and after Back where they were. The tabs of a
 * scene are one view. */
export const arrived = signal({ times: 0, to: 0 });
history.scrollRestoration = "manual"; // the browser would do it before the view has anything to show

/** Keep something in the address without a step for Back; null takes it out. @param {Record<string, string | number | null>} values */
export function keep(values) {
  const now = new URL(location.href);
  for (const [name, value] of Object.entries(values)) value === null ? now.searchParams.delete(name) : now.searchParams.set(name, String(value));
  history.replaceState(history.state, "", now);
  arrive(scrollY);
}

/** @param {number} to where on the page */
function arrive(to) {
  const [before, now] = [place.peek(), read(within())];
  address = location.href;
  if (JSON.stringify(now) !== JSON.stringify(before)) place.value = now;
  if (location.search !== `?${query.peek()}`) query.value = new URLSearchParams(location.search);
  if (JSON.stringify({ ...now, tab: null }) !== JSON.stringify({ ...before, tab: null })) arrived.value = { times: arrived.value.times + 1, to };
}

// --- what lies over the view, such as a menu or a dialog: each one is a step for Back, which closes the top one and nothing else ---

/** @type {{number: number, close: () => void}[]} the open ones, the top one last */
const layers = [];
const top = () => layers.at(-1)?.number ?? 0;
let leaving = false;

/** While `shown`, Back calls `close` and the view stays; closed in another way, the layer takes its step for Back along. Whoever sees a layer can
 * already go back from it. @param {boolean} shown @param {() => void} close */
export function useLayer(shown, close) {
  const latest = useRef(close);
  latest.current = close;
  useLayoutEffect(() => {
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
  else leftAt.set(new URL(address).pathname, scrollY);
  leaving = false;
  arrive(leftAt.get(location.pathname) ?? 0);
});
if (history.state?.layer) history.back(); // loaded anew while a layer was open

// --- the top row: what one sees, beside the way home ---

/** @typedef {{to: string, say: string, here: boolean, off?: boolean}[]} Places links to the views of one thing, or to the steps of one act */
const NOTHING = { name: "", label: "", places: /** @type {Places} */ ([]) };
export const head = signal(NOTHING);

/** As long as the view is there, its name stands in the top row and on the window, and beside it the places it has. A name that is not known yet
 * is empty; nothing moves when it comes. @param {string} name @param {string} [label] what the places are @param {Places} [places] */
export function useHead(name, label = "", places = NOTHING.places) {
  useLayoutEffect(() => {
    head.value = { name, label, places };
    document.title = name ? `${name} · real2sim` : "real2sim";
  }, [name, label, JSON.stringify(places)]);
  useLayoutEffect(
    () => () => {
      head.value = NOTHING;
      document.title = "real2sim";
    },
    [],
  );
}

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

/** Words that also stand in the middle of a sentence, where they begin one. @param {string} words */
export const capital = (words) => words.charAt(0).toUpperCase() + words.slice(1);

/** The page's own words: `t("scene.move")`, with `{name}` filled in from `values`. @param {string} key @param {Record<string, string | number>} [values] */
export function t(key, values = {}) {
  const [part, word] = key.split(".");
  const text = /** @type {Record<string, Record<string, string>>} */ (language.value === "ko" ? ko : en)[part]?.[word];
  if (text === undefined) throw new Error(`no word for ${key}`);
  return fill(text, values);
}

// --- what the server answered ---

const AGAIN_S = 10;
/** @type {Map<string, any>} by its path, the last answer: so a view that somebody comes back to is there at once */
const answers = new Map();

/** The answer to `GET /api/<path>`. While the server is silent it is asked again every 10 s, and an older answer stays. `again` says after how many
 * seconds to ask anew although all is well, null: never. Nobody asks for a page that is hidden; it asks at once when it is looked at again.
 * @template T @param {string} path @param {(value: T) => number | null} [again]
 * @returns {{value: T | null, trouble: Trouble | null, ask: () => void}} */
export function useAnswer(path, again = () => null) {
  const [answer, setAnswer] = useState(/** @type {{path: string, value: any, trouble: Trouble | null}} */ (known(path)));
  const asking = useRef(() => {});
  useEffect(() => {
    let last = 0;
    let waiting = 0;
    let wanted = true;
    const ask = async () => {
      clearTimeout(waiting);
      const mine = ++last;
      const next = await get(path).then(
        (value) => ({ value, trouble: null }),
        (trouble) => ({ value: null, trouble }),
      );
      if (mine !== last) return; // asked anew meanwhile, or nobody wants it any more
      if (next.value) answers.set(path, next.value);
      const now = { ...known(path), trouble: next.trouble };
      setAnswer((before) => (JSON.stringify(before) === JSON.stringify(now) ? before : now));
      const seconds = next.trouble ? (silent(next.trouble) ? AGAIN_S : null) : again(next.value);
      wanted = seconds !== null;
      if (wanted && !document.hidden) waiting = setTimeout(ask, 1000 * Number(seconds));
    };
    const look = () => {
      clearTimeout(waiting);
      if (wanted && !document.hidden) ask();
    };
    asking.current = ask;
    ask();
    document.addEventListener("visibilitychange", look);
    return () => {
      last = -1;
      clearTimeout(waiting);
      document.removeEventListener("visibilitychange", look);
    };
  }, [path]);
  return { ...(answer.path === path ? answer : known(path)), ask: () => asking.current() };
}

/** @param {string} path */
const known = (path) => ({ path, value: answers.get(path) ?? null, trouble: null });

/** No answer came, which may be otherwise in a moment. What the server refuses it refuses again. @param {Trouble} trouble */
const silent = (trouble) => trouble.status === 0 || trouble.status >= 502;
