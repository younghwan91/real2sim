// The first page: a place for a video, what is being made, and the scenes. One film plays at a time, the one that somebody looks at.

import { signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useId, useRef, useState } from "preact/hooks";
import { go, say, t, useAnswer } from "../state.js";
import { handed } from "../ui/drop.js";
import { Button, Drop, Halves, Icon, Link, Lost, timeLeft, Waiting } from "../ui/parts.js";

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
  const [all, showAll] = useState(false);
  const ours = cards?.some((card) => card.known);
  const known = (cards ?? []).filter((card) => all || card.known || !ours).sort(byInterest);
  const films = known.filter((card) => card.state !== "failed");
  const list = useLooking(films);
  return html`
    <h1>${t("home.title")}</h1>
    <div class="home-drop"><${Drop} onVideo=${begin} /></div>
    <${Begun} failed=${known.filter((card) => card.state === "failed")} />
    <ul class="home-cards" ref=${list}>
      ${films.map((card) => html`<li key=${card.id} data-id=${card.id}><${card.state === "ready" ? Ready : Running} card=${card} /></li>`)}
      ${trouble ? html`<li class="home-word"><${Lost} trouble=${trouble} again=${ask} /></li>` : !cards && html`<li class="home-word"><${Waiting} what=${t("common.loading")} /></li>`}
    </ul>
    <p class="home-more"><${More} n=${(cards?.length ?? 0) - known.length} onPress=${() => showAll(true)} /></p>
  `;
}

const MOST_BEGUN = 3;
const LOOKING_S = 3;
const BEGUN = { looking: "common.looking", open: "home.open", ready: "home.ready" };
/** @typedef {{id: string, title: import("../api.js").Say, state: keyof typeof BEGUN, made: string, picture: string | null}} Draft */

/** What somebody has begun and is not there yet: videos with questions left, and scenes that could not be made. Each leads back to where they were.
 * @param {{failed: Card[]}} props */
function Begun({ failed }) {
  const { value } = useAnswer("drafts", (/** @type {{drafts: Draft[]}} */ its) => (its.drafts.some((one) => one.state === "looking") ? LOOKING_S : null));
  const [all, showAll] = useState(false);
  const drafts = /** @type {Draft[]} */ (value?.drafts ?? []);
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
      <${More} n=${begun.length - shown.length} onPress=${() => showAll(true)} />
    </section>
  `;
}

/** @param {{n: number, onPress: () => void}} props */
const More = ({ n, onPress }) => (n > 0 ? html`<${Button} kind="quiet" icon="down" onPress=${onPress}>${t("home.more", { n })}<//>` : null);

const ORDER = { running: 0, ready: 1, failed: 2 };

/** What is being made comes first, then recordings, then what we drew ourselves; the newest first. @param {Card} a @param {Card} b */
const byInterest = (a, b) => ORDER[a.state] - ORDER[b.state] || Number(a.drawn) - Number(b.drawn) || b.made.localeCompare(a.made);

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
