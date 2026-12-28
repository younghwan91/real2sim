// A video that came in: whether it can be used, one question after the other beside it, and at the end what it costs and the button that makes it.
//
// The address says which question is open, `?ask=size.purple`, so a reload and a copied link lead to the same one.

import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { send } from "../../api.js";
import { go, keep, query, say, t, useAnswer } from "../../state.js";
import { Button, Icon, Lost, Note, Spend, Waiting } from "../../ui/parts.js";
import { FilmChecks } from "./film.js";
import { useSteps } from "./head.js";
import { Picture } from "./picture.js";
import { QUESTIONS, stageFor } from "./questions.js";

/** @typedef {import("../../api.js").Say} Say */
/** @typedef {import("../../api.js").Trouble} Trouble */
/** @typedef {{id: string, role: string, frame: number, box: number[], outline: [number, number][][], pieces: string[], many_colours: boolean, cut_off: boolean,
 *   comes_later: boolean, say: Say, called: Say, picture: string}} Thing */
/** @typedef {{id: string, frame: number, box: number[], outline: [number, number][][], small: boolean, picture: string}} Piece */
/** @typedef {{id: string, answered: boolean, said: Say, things?: string[], answer?: any, names?: any[], sizes?: any[]}} Question */
/** @typedef {{code: string, say: Say, next: Say, ask: string, things: string[]}} Obstacle */
/** @typedef {{seconds: number, fps: number, size: [number, number], count: number, part: [number, number] | null, strip: string | null, first: string | null, film: string | null}} FilmFacts */
/** @typedef {{id: string, state: "good" | "doubt" | "bad" | "waiting", say: Say, more: Say | null, notes: Say[]}} Check */
/** @typedef {{id: string, title: Say, state: "looking" | "refused" | "open" | "ready", example: boolean, job: string | null, film: FilmFacts, checks: Check[],
 *   refused: {code: string, say: Say, next: Say, detail: string, may_go_on: boolean} | null, things: Thing[], aside: Piece[], questions: Question[], open: string | null,
 *   obstacles: Obstacle[], price: {usd: number, at_most_usd: number, minutes: number}, ground: {wall: [number, number][] | null}, when: {still: number | null, rest: number | null},
 *   line: {from: [number, number], to: [number, number], length_m: number} | null}} Draft */
/** @typedef {(answer: Record<string, any>) => Promise<Draft | null>} Tell */

const LOOK_S = 0.4;
const MAKE = "make"; // the place behind the last question
const VIDEO = "video"; // and the one before the first

/** @param {{id: string}} props */
export function DraftView({ id }) {
  const { value, trouble, ask } = useAnswer(`drafts/${id}`, (its) => (its.state === "looking" ? LOOK_S : null));
  const [told, setTold] = useState(/** @type {Draft | null} */ (null));
  const [wrong, setWrong] = useState(/** @type {Trouble | null} */ (null));
  const its = /** @type {Draft | null} */ (told ?? value);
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

  if (!its) return trouble ? html`<${Lost} trouble=${trouble} again=${ask} />` : html`<${Waiting} what=${t("common.loading")} />`;
  const shape = its.film.size ? `--film: ${its.film.size[0] / its.film.size[1]}` : `--film: ${16 / 9}`;
  return html`<div class="scene" style=${shape}>${its.questions.length === 0 ? html`<${Arriving} its=${its} tell=${tell} />` : html`<${Asking} its=${its} at=${at} tell=${tell} wrong=${wrong} />`}</div>`;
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
      ${film.first && film.size ? html`<${Picture} src=${film.first} size=${film.size} says=${t("make.first_picture")} />` : !refused && html`<${Waiting} what=${t(its.example ? "make.drawing" : "common.looking")} />`}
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
          ${refused.may_go_on && html`<${Button} onPress=${() => tell({ go_on: true })}>${t("make.film_is_right")}<//>`}
        </div>
        ${refused.detail && html`<details class="make-exact"><summary>${t("make.exactly")}</summary><p lang="en">${refused.detail}</p></details>`}
      `}
    </aside>
  `;
}

/** One question at a time, the video beside it. @param {{its: Draft, at: string, tell: Tell, wrong: Trouble | null}} props */
function Asking({ its, at, tell, wrong }) {
  const [mode, setMode] = useState(/** @type {any} */ (null)); // what the open question does on the stage: things chosen, a box or a line being drawn
  const list = useRef(/** @type {any} */ (null));
  const question = its.questions.find((one) => one.id === at) ?? null;

  /** @param {string} to */
  const goTo = (to) => keep({ ask: to });
  /** The next open question behind this one, else the first open one, else the end. @param {Draft} now */
  const onward = (now) => {
    const from = now.questions.findIndex((one) => one.id === at);
    const next = now.questions.slice(from + 1).find((one) => !one.answered) ?? now.questions.find((one) => !one.answered);
    goTo(next?.id ?? MAKE);
  };
  const first = useRef(true);
  useEffect(() => {
    if (!first.current) list.current.querySelector("[data-open]")?.focus();
    first.current = false;
    return () => setMode(null);
  }, [at]);

  const Open = question && kindOf(question).View;
  return html`
    <div class="stage make-stage">${stageFor(its, question, mode, setMode)}</div>
    <aside class="scene-beside make-beside" ref=${list}>
      ${at === VIDEO ? html`<${FilmChecks} its=${its} tell=${tell} onDone=${() => goTo(its.open ?? MAKE)} />` : html`<${Answered} said=${its.checks[0].more} title=${t("common.video")} icon="down" onOpen=${() => goTo(VIDEO)} />`}
      <ol class="make-questions">
        ${its.questions.map((one) => html`
          <li key=${one.id}>
            ${one.id === at
              ? html`<section class="make-open" tabindex="-1" data-open aria-label=${kindOf(one).title(one)}>
                  <${Open} key=${at} its=${its} question=${one} tell=${tell} onward=${onward} mode=${mode} setMode=${setMode} />
                  <${InTheWay} its=${its} question=${one} />
                  ${wrong && html`<${Note} kind="bad">${say(wrong.say)}<//>`}
                </section>`
              : one.answered
                ? html`<${Answered} said=${one.said} title=${kindOf(one).title(one)} icon="pencil" onOpen=${() => goTo(one.id)} />`
                : html`<button type="button" class="make-settled to-come" onClick=${() => goTo(one.id)}><span>${kindOf(one).title(one)}</span></button>`}
          </li>
        `)}
      </ol>
      ${at === MAKE && html`<${MakeIt} its=${its} goTo=${goTo} />`}
    </aside>
  `;
}

/** @param {Question} question */
const kindOf = (question) => QUESTIONS[question.id.split(".")[0]];

/** What was said in one line, and the way to say it otherwise. @param {{said: Say | null, title: string, icon: "pencil" | "down", onOpen: () => void}} props */
function Answered({ said, title, icon, onOpen }) {
  const line = said ? say(said) : "";
  return html`<button type="button" class="make-settled" aria-label=${`${title} ${line}`} title=${title} onClick=${onOpen}><strong>${line}</strong><${Icon} name=${icon} /></button>`;
}

/** What a chain cannot take, said at the answer that can change it. @param {{its: Draft, question: Question}} props */
function InTheWay({ its, question }) {
  const [kind] = question.id.split(".");
  const ways = its.obstacles.filter((one) => one.ask === kind && (!question.things || !one.things.length || one.things.some((id) => question.things?.includes(id))));
  return ways.map((one) => html`<${Note} key=${one.code} kind="warn"><p><strong>${say(one.say)}</strong></p><p>${say(one.next)}</p><//>`);
}

/** The last step: what is missing, what it costs, and the button. @param {{its: Draft, goTo: (question: string) => void}} props */
function MakeIt({ its, goTo }) {
  const { value: here } = useAnswer("here", (now) => (now.account ? null : 3));
  const [trouble, setTrouble] = useState(/** @type {Trouble | null} */ (null));
  const [busy, setBusy] = useState(false);
  const { price, obstacles } = its;
  const missing = its.questions.filter((one) => !one.answered);
  const poor = price.usd > 0 && here && !here.account;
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
      ${missing.length > 0 && html`<p>${t("make.missing", { what: missing.map((one) => kindOf(one).title(one)).join(", ") })}</p>`}
      ${!obstacles.length && !missing.length && html`<p>${t(its.example ? "make.example_free" : "make.what_happens")}</p>`}
      ${poor && html`<${NoAccount} />`}
      <${Spend} say=${t("make.start")} usd=${price.usd} most=${price.at_most_usd} minutes=${price.minutes} busy=${busy} off=${its.state !== "ready" || poor} onStart=${start} />
      ${price.usd > 0 && html`<p><small>${t("make.stops_early")}</small></p>`}
      ${trouble && html`<${Note} kind="bad">${say(trouble.say)}<//>`}
    </section>
  `;
}

/** What is missing on this computer. The page notices by itself when it is there. */
function NoAccount() {
  return html`
    <${Note} kind="warn">
      <p><strong>${t("make.no_account")}</strong></p>
      <p>${t("make.account_why")}</p>
      <ol class="make-how">
        <li><a href="https://modal.com/signup" target="_blank" rel="noreferrer">${t("make.account_open")}</a></li>
        <li>${t("make.account_command")} <code lang="en">uv run modal setup</code></li>
      </ol>
    <//>
  `;
}
