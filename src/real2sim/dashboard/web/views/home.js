// The first page: a place for a video, what is being made, and the scenes. One film plays at a time, the one that somebody looks at.

import { signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useId, useRef, useState } from "preact/hooks";
import { go, say, t, useAnswer } from "../state.js";
import { handed } from "../ui/drop.js";
import { Button, Dialog, Drop, Halves, Icon, Link, Lost, timeLeft, Waiting } from "../ui/parts.js";

/** @typedef {import("../api.js").Card} Card */

const WATCH_S = 3;
const looked = signal(/** @type {string | null} */ (null));
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** @param {File} video */
const begin = (video) => {
  handed.value = video;
  go("/new");
};

export function Home() {
  const { value: cards, trouble, ask } = useAnswer("scenes", (/** @type {Card[]} */ all) => (all.some((card) => card.state === "running") ? WATCH_S : null));
  const begun = useAnswer("drafts", (/** @type {{drafts: Draft[]}} */ its) => (its.drafts.some((one) => one.state === "looking") ? WATCH_S : null));
  const [all, showAll] = useState(false);
  const there = cards && (begun.value || begun.trouble) ? cards : null; // together, so that nothing moves when the second one comes
  const ours = there?.some((card) => card.known);
  const known = (there ?? []).filter((card) => all || card.known || !ours).sort(byInterest);
  const trials = ours ? there?.filter((card) => !card.known).length : 0;
  const films = known.filter((card) => card.state !== "failed");
  const list = useLooking(films);
  return html`
    <h1>${t("home.title")}</h1>
    <div class="home-drop">
      <${Drop} onVideo=${begin}><${Button} kind="quiet" icon="right" to="/new">${t("home.which")}<//><//>
    </div>
    ${there && html`<${Begun} drafts=${begun.value?.drafts ?? []} failed=${known.filter((card) => card.state === "failed")} />`}
    <ul class="home-cards" ref=${list}>
      ${films.map((card) => html`<li key=${card.id} data-id=${card.id}><${card.state === "ready" ? Ready : Running} card=${card} /></li>`)}
      ${trouble ? html`<li class="home-word"><${Lost} trouble=${trouble} again=${ask} /></li>` : !there && html`<li class="home-word"><${Waiting} what=${t("common.loading")} /></li>`}
    </ul>
    ${there && html`
      <p class="home-more"><${More} n=${trials} all=${all} onPress=${() => showAll(!all)} /></p>
      <${Foot} />
    `}
  `;
}

const MOST_BEGUN = 3;
const BEGUN = { looking: "common.looking", open: "home.open", ready: "home.ready" };
/** @typedef {{id: string, title: import("../api.js").Say, state: keyof typeof BEGUN, made: string, picture: string | null}} Draft */

/** What somebody has begun and is not there yet: videos with questions left, and scenes that could not be made. Each leads back to where they were.
 * @param {{drafts: Draft[], failed: Card[]}} props */
function Begun({ drafts, failed }) {
  const [all, showAll] = useState(false);
  const begun = [
    ...drafts.map((one) => ({ ...one, to: `/new/${one.id}`, word: t(BEGUN[one.state]) })),
    ...failed.map((card) => ({ ...card, picture: null, to: `/job/${card.job}`, word: t("home.failed") })),
  ].sort((a, b) => b.made.localeCompare(a.made));
  const shown = all ? begun : begun.slice(0, MOST_BEGUN);
  if (!begun.length) return null;
  return html`
    <section class="home-begun">
      <h2>${t("home.go_on")}</h2>
      ${shown.map(({ to, title, state, picture, word }) => html`
        <${Link} key=${to} to=${to} class="home-draft">
          ${picture ? html`<img src=${picture} alt="" />` : html`<${Icon} name=${state === "failed" ? "alert" : "film"} />`}
          <span><strong>${say(title)}</strong><small>${word}</small></span>
        <//>
      `)}
      <${More} n=${begun.length - MOST_BEGUN} all=${all} onPress=${() => showAll(!all)} />
    </section>
  `;
}

/** At the end of a list: unfolds the `n` that are left out, and folds them again. @param {{n: number, all: boolean, onPress: () => void}} props */
const More = ({ n, all, onPress }) =>
  n > 0 ? html`<${Button} kind="quiet" icon=${all ? "up" : "down"} onPress=${onPress}>${all ? t("home.fewer") : t("home.more", { n })}<//>` : null;

const ORDER = { running: 0, ready: 1, failed: 2 };

/** What is being made comes first, then recordings, then what we drew ourselves; the newest first. What is unfolded comes after all of them, so
 * that they stay in their places. @param {Card} a @param {Card} b */
const byInterest = (a, b) =>
  Number(b.known) - Number(a.known) || ORDER[a.state] - ORDER[b.state] || Number(a.drawn) - Number(b.drawn) || b.made.localeCompare(a.made);

/** Finds out what somebody looks at: what the pointer or the focus is on, on a touch screen what is in the middle of the window.
 * Until then it is the first scene. @param {Card[]} cards */
function useLooking(cards) {
  const list = useRef(/** @type {any} */ (null));
  const ids = cards.filter((card) => card.state === "ready").map((card) => card.id);
  useEffect(() => {
    if (!calm.matches && !ids.includes(looked.peek() ?? "")) looked.value = ids[0] ?? null;
    const items = /** @type {HTMLElement[]} */ ([...list.current.querySelectorAll("[data-id]")]);
    /** @param {any} event */
    const look = (event) => (looked.value = event.currentTarget.dataset.id);
    for (const item of items) {
      item.addEventListener("focusin", look);
      if (matchMedia("(hover: hover)").matches) item.addEventListener("pointerenter", look);
    }
    const middle = new IntersectionObserver(
      (seen) => seen.forEach(({ isIntersecting, target }) => isIntersecting && (looked.value = /** @type {HTMLElement} */ (target).dataset.id ?? null)),
      { rootMargin: "-50% 0px -49% 0px" },
    );
    if (matchMedia("(hover: none)").matches && !calm.matches) items.forEach((item) => middle.observe(item));
    return () => middle.disconnect();
  }, [ids.join()]);
  return list;
}

/** A finished scene. @param {{card: Card}} props */
function Ready({ card }) {
  const name = useId();
  return html`
    <${Link} to=${`/scene/${card.id}/compare`} class="home-card" aria-labelledby=${name}>
      <div class="stage home-film"><${Halves} film=${card.preview} still=${card.still} drawn=${card.drawn} plays=${looked.value === card.id} /></div>
      <strong id=${name}>${say(card.title)}</strong>
    <//>
  `;
}

/** One that is being made: what is done now and how long it will take. @param {{card: Card}} props */
function Running({ card }) {
  const { progress } = card;
  return html`
    <${Link} to=${`/job/${card.job}`} class="home-card">
      <div class="stage home-film home-making">
        ${card.still && html`<img src=${card.still} alt="" />`}
        <p>
          <strong>${progress ? say(progress.say) : t("home.starting")}</strong>
          ${progress?.seconds_left != null && html`<span>${timeLeft(progress.seconds_left)}</span>`}
          <progress aria-label=${t("home.progress")} max="1" value=${progress?.share ?? 0}></progress>
        </p>
      </div>
      <strong>${say(card.title)}</strong>
    <//>
  `;
}

/** Whose work this is: the project's own, and that of the libraries it stands on. */
function Foot() {
  const { value: here } = useAnswer("here");
  const [opened, open] = useState(false);
  return html`
    <footer class="home-foot">
      ${here && html`<span lang="en">real2sim ${here.version}, MIT</span>`}
      <${Button} kind="quiet" onPress=${() => open(true)}>${t("home.libraries")}<//>
      ${opened && html`<${Libraries} onClose=${() => open(false)} />`}
    </footer>
  `;
}

/** @param {{onClose: () => void}} props */
function Libraries({ onClose }) {
  const { value: all, trouble, ask } = useAnswer("libraries");
  return html`
    <${Dialog} title=${t("home.libraries")} onClose=${onClose}>
      ${trouble && html`<${Lost} trouble=${trouble} again=${ask} />`}
      <ul class="home-libraries">
        ${all?.map((/** @type {{name: string, version: string, licence: string, text: string}} */ one) => html`
          <li key=${one.name}><span>${one.name} <small>${one.version}</small></span><${Button} kind="quiet" href=${one.text} target="_blank">${one.licence}<//></li>
        `)}
      </ul>
    <//>
  `;
}
