// A video that came in: whether it can be used, one question after the other beside it, and at the end what it costs and the button that makes it.
//
// The address says which question is open, `?ask=size.purple`, so a reload and a copied link lead to the same one.

import { html } from "htm/preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { send } from "../../api.js";
import { go, keep, query, say, t, useAnswer } from "../../state.js";
import { Button, Icon, Lost, Note, Spend, Waiting } from "../../ui/parts.js";
import { dollars } from "../../ui/spend.js";
import { NoAccount, useAccount } from "./account.js";
import { FilmChecks } from "./film.js";
import { useSteps } from "./head.js";
import { Picture } from "./picture.js";
import { QUESTIONS, stageFor } from "./questions.js";

/** @typedef {import("../../api.js").Say} Say */
/** @typedef {import("../../api.js").Trouble} Trouble */
/** @typedef {{id: string, role: string, frame: number, box: number[], outline: [number, number][][], pieces: string[], many_colours: boolean, cut_off: boolean,
 *   comes_later: boolean, like: string | null, say: Say, called: Say, picture: string}} Thing */
/** @typedef {{id: string, frame: number, box: number[], outline: [number, number][][], small: boolean, picture: string}} Piece */
/** @typedef {{id: string, answered: boolean, said: Say, things?: string[], answer?: any, names?: any[], sizes?: any[], lengths?: Length[], shape?: string, quiet?: boolean, tells?: boolean, below?: Record<string, string[]>,
 *   free?: boolean, by_hand?: boolean, usual?: {size_m: number[], like: Say | null}}} Question */
/** @typedef {{id: string, say: Say, m: number[]}} Length something that is as large everywhere: both sides of a sheet of paper, or one length */
/** `final`: only another video helps. @typedef {{code: string, say: Say, next: Say, ask: string, things: string[], final: boolean}} Obstacle */
/** @typedef {{seconds: number, fps: number, size: [number, number], count: number, part: [number, number] | null, strip: string | null, first: string | null, film: string | null}} FilmFacts */
/** @typedef {{id: string, state: "good" | "doubt" | "bad" | "waiting", say: Say, more: Say | null, notes: Say[]}} Check */
/** @typedef {{id: string, title: Say, state: "looking" | "refused" | "open" | "ready", example: boolean, job: string | null, film: FilmFacts, checks: Check[],
 *   refused: {code: string, say: Say, next: Say, detail: string, may_go_on: boolean, final?: boolean} | null, things: Thing[], aside: Piece[], questions: Question[], open: string | null,
 *   obstacles: Obstacle[], better: Obstacle[], price: {usd: number, at_most_usd: number, minutes: number, kept: number, first: {usd: number, minutes: number}}, ground: {wall: [number, number][] | null}, when: {still: number | null, rest: number | null, start: number | null}, several: boolean}} Draft
 * `better` stands in the way of nothing */
/** @typedef {(answer: Record<string, any>) => Promise<Draft | null>} Tell */

const LOOK_S = 0.4;
const MAKE = "make"; // the place behind the last question
const VIDEO = "video"; // and the one before the first

/** @param {{id: string}} props */
export function DraftView({ id }) {
  const { value, trouble, ask } = useAnswer(`drafts/${id}`, (/** @type {Draft} */ its) => (its.state === "looking" || (its.state !== "refused" && !its.film.film) ? LOOK_S : null));
  const [told, setTold] = useState(/** @type {Draft | null} */ (null));
  const [wrong, setWrong] = useState(/** @type {Trouble | null} */ (null));
  const its = /** @type {Draft | null} */ (told ?? value);
  // The example knows its answers and costs nothing, so it runs to its end by itself; not for somebody who comes back to one of its questions.
  const runs = Boolean(its?.example && its.state === "ready" && !its.job && !wrong && !query.value.get("ask"));
  useEffect(() => {
    if (runs) send("jobs", { draft: id, at_most_usd: 0 }).then((run) => go(`/job/${run.id}`, { replace: true }), setWrong);
  }, [runs]);
  const at = its && its.questions.length > 0 ? asked(its, query.value.get("ask")) : VIDEO;
  const to = (/** @type {string} */ step) => `/new/${id}?ask=${step}`;
  useSteps({
    name: its ? say(its.title) : t("make.title"),
    here: at === MAKE ? "make" : at === VIDEO ? "video" : "things",
    to: its?.questions.length ? { video: to(VIDEO), things: to("things"), make: its.open ? undefined : to(MAKE) } : {},
  });

  /** @type {Tell} */
  const tell = (answer) =>
    send(`drafts/${id}`, answer, "PUT").then(
      (next) => {
        setWrong(null);
        setTold(next.state === "looking" ? null : next);
        if (next.state === "looking") ask();
        return next;
      },
      (what) => {
        setWrong(what);
        return null;
      },
    );

  if (trouble && its?.state !== "open" && its?.state !== "ready") return html`<${Lost} trouble=${trouble} again=${ask} />`; // what is still looked at would seem to be so for ever
  if (!its) return html`<${Waiting} what=${t("common.loading")} />`;
  const shape = its.film.size ? `--film: ${its.film.size[0] / its.film.size[1]}` : `--film: ${16 / 9}`;
  return html`<div class="scene" style=${shape}>${its.questions.length === 0 || runs ? html`<${Arriving} its=${its} tell=${tell} />` : html`<${Asking} its=${its} at=${at} tell=${tell} wrong=${wrong} />`}</div>`;
}

/** The question that the address names, by its kind or in full; else the first open one, else the end. @param {Draft} its @param {string | null} wanted */
function asked(its, wanted) {
  if (wanted === VIDEO || (wanted === MAKE && !its.open)) return wanted;
  const named = its.questions.find((one) => one.id === wanted) ?? its.questions.find((one) => one.id.startsWith(`${wanted}.`));
  return named?.id ?? its.open ?? MAKE;
}

/** The video is looked at, or cannot be used. @param {{its: Draft, tell: Tell}} props */
function Arriving({ its, tell }) {
  const { film, refused } = its;
  return html`
    <div class="stage make-stage">
      ${refused && its.things.length > 0
        ? html`<${Meant} its=${its} />`
        : refused && film.film
        ? html`<${Played} its=${its} />`
        : film.first && film.size
          ? html`<${Picture} src=${film.first} size=${film.size} says=${t("make.first_picture")} />`
          : !refused && html`<${Waiting} what=${t(its.example ? "make.drawing" : "common.looking")} />`}
    </div>
    <aside class="scene-beside make-beside">
      <${FilmChecks} its=${its} tell=${tell} />
      ${refused && html`
        <${Note} kind="bad">
          <p><strong>${say(refused.say)}</strong></p>
          <p>${say(refused.next)}</p>
        <//>
        <div class="acts">
          <${Button} kind="main" to="/new">${t("make.another_video")}<//>
          ${refused.may_go_on && html`<${Button} onPress=${() => tell({ go_on: true })}>${t(refused.final ? "make.not_right" : "make.film_is_right")}<//>`}
        </div>
        ${refused.detail && html`<details class="make-exact"><summary>${t("make.exactly")}</summary><p lang="en">${refused.detail}</p></details>`}
      `}
    </aside>
  `;
}

/** The things because of which it cannot be used, in the picture that shows them. @param {{its: Draft}} props */
function Meant({ its }) {
  const { frame } = its.things[0];
  const marks = its.things.filter((thing) => thing.frame === frame);
  return html`<${Picture} src=${its.film.first?.replace("frame-0", `frame-${frame}`)} size=${its.film.size} says=${t("make.first_picture")} marks=${marks} />`;
}

/** The video itself, to see what was said about it. @param {{its: Draft}} props */
const Played = ({ its }) => html`<video class="make-played" src=${its.film.film} poster=${its.film.first} controls muted loop playsinline preload="metadata" aria-label=${t("common.video")}></video>`;

/** One question at a time, the video beside it. @param {{its: Draft, at: string, tell: Tell, wrong: Trouble | null}} props */
function Asking({ its, at, tell, wrong }) {
  const [kept, keepMode] = useState({ of: at, mode: /** @type {any} */ (null) });
  const mode = kept.of === at ? kept.mode : null; // what the open question does on the stage: things chosen, a box or a line being drawn
  const here = useRef(at);
  here.current = at;
  /** It goes with its question, and one that has been left has no say any more. @param {any} mode */
  const setMode = (mode) => here.current === at && keepMode({ of: at, mode });
  const list = useRef(/** @type {any} */ (null));
  const question = its.questions.find((one) => one.id === at) ?? null;

  /** @param {string} to */
  const goTo = (to) => keep({ ask: to });
  /** The next open question behind this one, else the first open one, else the end. An answer that stands in the way keeps its question open, and
   * where only another video helps nobody is asked anything else. @param {Draft} now */
  const onward = (now) => {
    if (now.open === at) return open(list.current); // it says why
    const from = now.questions.findIndex((one) => one.id === at);
    const next = isOver(now) ? null : now.questions.slice(from + 1).find((one) => !one.answered);
    goTo(next?.id ?? now.open ?? MAKE);
  };
  const first = useRef(true);
  const drawing = Boolean(mode?.drawing);
  useLayoutEffect(() => {
    if (!first.current) open(list.current); // with the first picture: later it would take the focus from a field that somebody types in already
    first.current = false;
  }, [at, drawing]);

  const Open = question && kindOf(question).View;
  return html`
    <div class="stage make-stage">${at === VIDEO && its.film.film ? html`<${Played} its=${its} />` : stageFor(its, question, mode, setMode)}</div>
    <aside class="scene-beside make-beside" ref=${list}>
      ${at === VIDEO ? html`<${FilmChecks} its=${its} tell=${tell} onDone=${() => goTo(its.open ?? MAKE)} />` : html`<${Answered} said=${its.checks[0].more} title=${t("common.video")} icon="down" onOpen=${() => goTo(VIDEO)} />`}
      <ol class="make-questions">
        ${its.questions.filter((one) => one.id === at || (one.answered ? !one.quiet : !isOver(its) || one.id === its.open)).map((one) => html`
          <li key=${one.id}>
            ${one.id === at
              ? html`<section class="make-open" tabindex="-1" data-open aria-label=${kindOf(one).title(one)}>
                  <${Open} key=${at} its=${its} question=${one} tell=${tell} onward=${onward} mode=${mode} setMode=${setMode} />
                  ${wrong && html`<${Note} kind="bad">${say(wrong.say)}<//>`}
                </section>`
              : one.answered
                ? html`<${Answered} said=${one.said} title=${kindOf(one).title(one)} icon="pencil" onOpen=${() => goTo(one.id)}><${OfWhat} its=${its} question=${one} /><//>`
                : html`<button type="button" class="make-settled to-come" onClick=${() => goTo(one.id)}><${OfWhat} its=${its} question=${one} /><span>${kindOf(one).title(one)}</span></button>`}
          </li>
        `)}
      </ol>
      ${at === MAKE && html`<${MakeIt} its=${its} goTo=${goTo} wrong=${wrong} />`}
    </aside>
  `;
}

/** The open question gets the focus and comes into the window, on a phone right under the picture. @param {any} list */
function open(list) {
  const card = list.querySelector("[data-open]");
  card?.focus({ preventScroll: true });
  card?.scrollIntoView({ block: matchMedia("(width < 900px)").matches ? "start" : "nearest" });
}

/** Whether something is in the way that only another video helps against. @param {Draft} its */
const isOver = (its) => its.obstacles.some((one) => one.final);

/** @param {Question} question */
const kindOf = (question) => QUESTIONS[question.id.split(".")[0]];

/** What was said in one line, and the way to say it otherwise. @param {{said: Say | null, title: string, icon: "pencil" | "down", onOpen: () => void, children?: any}} props */
function Answered({ said, title, icon, onOpen, children }) {
  const line = said ? say(said) : "";
  return html`<button type="button" class="make-settled" aria-label=${`${title} ${line}`} title=${title} onClick=${onOpen}>${children}<strong>${line}</strong><${Icon} name=${icon} /></button>`;
}

/** Of several kinds of things the one that a line is about. @param {{its: Draft, question: Question}} props */
function OfWhat({ its, question }) {
  const kinds = new Set(its.things.map((thing) => thing.like).filter(Boolean));
  const thing = kinds.size > 1 && its.things.find(({ id }) => id === question.things?.[0]);
  return thing && html`<img src=${thing.picture} alt="" />`;
}

/** The last step: what is missing, what it costs, and the button. @param {{its: Draft, goTo: (question: string) => void, wrong: Trouble | null}} props */
function MakeIt({ its, goTo, wrong }) {
  const account = useAccount();
  const [trouble, setTrouble] = useState(/** @type {Trouble | null} */ (null));
  const [busy, setBusy] = useState(false);
  const { price, obstacles } = its;
  const refused = trouble ?? wrong;
  const missing = its.questions.filter((one) => !one.answered);
  const poor = price.usd > 0 && !obstacles.length && account === false; // nobody opens an account for a scene that cannot be made
  const start = () => {
    setBusy(true);
    send("jobs", { draft: its.id, at_most_usd: price.at_most_usd }).then(
      ({ id }) => go(`/job/${id}`),
      (what) => {
        setBusy(false);
        setTrouble(what);
      },
    );
  };
  return html`
    <section class="make-open" tabindex="-1" data-open aria-label=${t("make.make_it")}>
      <h2>${t("make.make_it")}</h2>
      ${obstacles.map((one) => html`
        <${Note} key=${one.code} kind="bad">
          <p><strong>${say(one.say)}</strong></p>
          <p>${say(one.next)}</p>
          <${Button} kind="quiet" icon="pencil" onPress=${() => goTo(one.ask)}>${t("make.change")}<//>
        <//>
      `)}
      ${!obstacles.length && its.better.map((one) => html`
        <${Note} key=${one.code}>
          <p>${say(one.say)}</p>
          <p>${say(one.next)}</p>
          <${Button} kind="quiet" icon="pencil" onPress=${() => goTo(one.ask)}>${t(one.ask === "ruler" ? "make.point_at_it" : "make.change")}<//>
        <//>
      `)}
      ${missing.length > 0 && html`<p>${t("make.missing", { what: missing.map((one) => kindOf(one).title(one)).join(", ") })}</p>`}
      ${!obstacles.length && !missing.length && html`<p>${t(its.example ? "make.example_free" : "make.what_happens")} ${!its.example && account && t("make.on_account")}</p>`}
      ${poor && html`<${NoAccount} />`}
      ${!obstacles.length && html`
        <${Spend} say=${t("make.start")} usd=${price.usd} most=${price.at_most_usd} minutes=${price.minutes} busy=${busy} off=${its.state !== "ready" || poor} onStart=${start} />
        ${price.usd > 0 && html`<p><small>${price.kept ? t("make.goes_on") : `${t("make.stops_early")} ${t("make.first_time", { usd: dollars(price.first.usd), n: price.first.minutes })}`}</small></p>`}
      `}
      ${refused && html`<${Note} kind="bad">${say(refused.say)}<//>`}
    </section>
  `;
}
