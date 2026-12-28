// "Which one is real?": ten pairs of a scene in turn, stills and short pieces, and one press for each. The server deals them under numbers and
// tells the truth with the last answer; until then this page does not know it either. Then every pair can be looked at again with its names.

import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { file, send, Trouble } from "../api.js";
import { Both, newView } from "../stage/both.js";
import { WHOLE } from "../stage/pair.js";
import { t } from "../state.js";
import { Button, Dialog, Icon, Lost, said, Waiting } from "../ui/parts.js";

/** @typedef {"first" | "second"} Half of the picture: the upper or the lower one, which the stage may show beside each other */
/** @typedef {{kind: "still" | "piece", fps: number, frames: number}} Pair */
/** @typedef {{said: Half, real: Half, t: number}} Answer */

const HALVES = /** @type {const} */ (["first", "second"]);
const KEYS = /** @type {Record<string, 0 | 1>} */ ({ ArrowLeft: 0, ArrowUp: 0, ArrowRight: 1, ArrowDown: 1 });
const view = newView("beside");

/** @param {{scene: import("../api.js").Scene, onClose: () => void, onShow: (t: number) => void}} props `onShow` goes to that moment in Compare */
export function Quiz({ scene, onClose, onShow }) {
  const [turn, setTurn] = useState(0);
  const [round, setRound] = useState(/** @type {{id: string, pairs: Pair[]} | null} */ (null));
  const [pictures, setPictures] = useState(/** @type {string[]} */ ([]));
  const [answers, setAnswers] = useState(/** @type {Answer[] | null} */ (null));
  const [now, setNow] = useState(0);
  const [trouble, setTrouble] = useState(/** @type {Trouble | null} */ (null));
  const sending = useRef(false);
  const again = () => setTurn(turn + 1);

  useEffect(() => {
    let over = false;
    const made = /** @type {string[]} */ ([]);
    const deal = async () => {
      const dealt = await send("quiz", { scene: scene.id });
      if (over) return;
      setRound(dealt);
      for (const number of dealt.pairs.keys()) {
        const picture = await file(`quiz/${dealt.id}/${number}`);
        if (over) return;
        made.push(URL.createObjectURL(picture));
        setPictures([...made]);
      }
    };
    deal().catch((error) => over || setTrouble(error));
    return () => {
      over = true;
      made.forEach((address) => URL.revokeObjectURL(address));
      setRound(null);
      setPictures([]);
      setAnswers(null);
      setNow(0);
      setTrouble(null);
    };
  }, [turn]);

  /** @param {number} number */
  const goTo = (number) => {
    view.eye.value = WHOLE;
    setNow(number);
  };
  /** @param {Half} real */
  const answer = async (real) => {
    if (!round || !pictures[now] || sending.current) return;
    sending.current = true;
    try {
      const told = await send(`quiz/${round.id}/${now}`, { real });
      if (told.answers) {
        setAnswers(told.answers);
        goTo(Math.max(0, told.answers.findIndex((/** @type {Answer} */ one) => !right(one)))); // the first that was wrong
        said(score(told.answers));
      } else {
        goTo(now + 1);
        said(t("quiz.number", { n: now + 2 }));
      }
    } catch (error) {
      setTrouble(/** @type {Trouble} */ (error));
    }
    sending.current = false;
  };
  useEffect(() => {
    /** @param {KeyboardEvent} event */
    const press = (event) => {
      const which = KEYS[event.key];
      if (which === undefined || event.defaultPrevented) return;
      if (!answers) answer(HALVES[which]);
      else goTo((now + (which ? 1 : -1) + answers.length) % answers.length);
    };
    addEventListener("keydown", press);
    return () => removeEventListener("keydown", press);
  });

  const pair = round?.pairs[now];
  const picture = pictures[now];
  const truth = answers?.[now];
  return html`
    <${Dialog} full title=${answers ? score(answers) : t("quiz.ask")} onClose=${onClose}
      actions=${answers ? html`<${After} onShow=${() => onShow(/** @type {Answer} */ (truth).t)} onAgain=${again} />` : html`<${Choice} ready=${Boolean(picture)} onChoose=${answer} />`}>
      <div class="compare-quiz">
        <${Marks} count=${round?.pairs.length ?? 0} now=${now} answers=${answers} goTo=${goTo} />
        <div class="stage">
          ${trouble
            ? html`<${Lost} trouble=${trouble} again=${again} />`
            : pair && picture
              ? html`<${Both} key=${picture} film=${shown(pair, picture, scene.film.size)} view=${view} sides=${truth && names(truth)} onPlayer=${(/** @type {any} */ its) => its?.play()} />`
              : html`<${Waiting} what=${t("quiz.loading")} />`}
        </div>
      </div>
    <//>
  `;
}

/** @param {Answer} answer */
const right = (answer) => answer.said === answer.real;
/** @param {Answer[]} answers */
const score = (answers) => t("quiz.score", { n: answers.filter(right).length });
/** @param {Answer} truth @returns {[import("../stage/both.js").Side, import("../stage/both.js").Side]} */
const names = (truth) => (truth.real === "first" ? ["real", "simulated"] : ["simulated", "real"]);
/** @param {Pair} pair @param {string} address @param {[number, number]} size @returns {import("../stage/both.js").Pictures} */
const shown = ({ kind, fps, frames }, address, size) => ({ [kind === "still" ? "first" : "both"]: address, fps, frames, size });

/** One button for each picture, below it. @param {{ready: boolean, onChoose: (real: Half) => void}} props */
function Choice({ ready, onChoose }) {
  const [width, height] = view.room.value;
  const below = height > width;
  return html`
    <div class="compare-choice">
      <${Button} icon=${below ? undefined : "left"} off=${!ready} autofocus onPress=${() => onChoose("first")}>${below ? t("quiz.upper") : t("quiz.left")}<//>
      <${Button} icon=${below ? undefined : "right"} off=${!ready} onPress=${() => onChoose("second")}>${below ? t("quiz.lower") : t("quiz.right")}<//>
    </div>
  `;
}

/** @param {{onShow: () => void, onAgain: () => void}} props */
const After = ({ onShow, onAgain }) => html`
  <${Button} onPress=${onShow}>${t("quiz.show")}<//>
  <${Button} kind="main" autofocus onPress=${onAgain}>${t("quiz.again")}<//>
`;

/** How far one is; afterwards which answers were right, and the way to each pair.
 * @param {{count: number, now: number, answers: Answer[] | null, goTo: (number: number) => void}} props */
function Marks({ count, now, answers, goTo }) {
  if (!answers) {
    return html`
      <div class="compare-steps">
        <span>${t("quiz.number", { n: now + 1 })}</span>
        <progress max=${count || 1} value=${now} aria-label=${t("quiz.ask")}></progress>
      </div>
    `;
  }
  return html`
    <ol class="compare-marks" aria-label=${t("quiz.pairs")}>
      ${answers.map((answer, number) => html`
        <li key=${number}>
          <button type="button" class=${right(answer) ? "right" : "wrong"} aria-current=${number === now ? "true" : undefined}
            aria-label=${right(answer) ? t("quiz.was_right", { n: number + 1 }) : t("quiz.was_wrong", { n: number + 1 })} onClick=${() => goTo(number)}>
            <${Icon} name=${right(answer) ? "check" : "close"} />
          </button>
        </li>
      `)}
    </ol>
  `;
}
