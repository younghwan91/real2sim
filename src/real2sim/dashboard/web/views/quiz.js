// "Which one is real?": ten pairs of a scene in turn, stills and short pieces, and one press for each, on the picture or on the answer below it.
// The server deals them under numbers and tells the truth with the last answer; until then this page does not know it either. Then every
// pair can be looked at again with its names.

import { html } from "htm/preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { file, send, Trouble } from "../api.js";
import { Both, newView } from "../stage/both.js";
import { snug, WHOLE } from "../stage/pair.js";
import { t } from "../state.js";
import { Button, Dialog, Lost, said, Waiting } from "../ui/parts.js";

/** @typedef {"first" | "second"} Half of the picture: the upper or the lower one, which the stage may show beside each other */
/** @typedef {{kind: "still" | "piece", fps: number, plays: number, frames: number}} Pair */
/** @typedef {{said: Half, real: Half, t: number}} Answer */

const HALVES = /** @type {const} */ (["first", "second"]);
const KEYS = /** @type {Record<string, 0 | 1>} */ ({ ArrowLeft: 0, ArrowUp: 0, ArrowRight: 1, ArrowDown: 1 });
const view = newView("beside");

/** @param {{scene: import("../api.js").Scene, onClose: () => void, onShow: (t: number) => void}} props `onShow` goes to that moment in Compare */
export function Quiz({ scene, onClose, onShow }) {
  const { size } = scene.film;
  const [turn, setTurn] = useState(0);
  const { round, pictures, trouble } = useRound(scene.id, turn);
  const [unheard, setUnheard] = useState(/** @type {Trouble | null} */ (null)); // what became of an answer that did not get through
  const [answers, setAnswers] = useState(/** @type {Answer[] | null} */ (null));
  const [now, setNow] = useState(0);
  const sending = useRef(false);
  const table = useRef(/** @type {any} */ (null));
  const [width, height] = useRoom(table, size);

  const deal = () => {
    setAnswers(null);
    setUnheard(null);
    goTo(0);
    setTurn(turn + 1);
  };
  /** @param {number} number */
  const goTo = (number) => {
    view.eye.value = WHOLE;
    setNow(number);
  };
  /** @param {0 | 1} side */
  const answer = async (side) => {
    if (!round || !pictures[now] || answers || sending.current) return;
    sending.current = true;
    try {
      const told = await send(`quiz/${round.id}/${now}`, { real: HALVES[side] });
      if (told.answers) {
        setAnswers(told.answers);
        goTo(Math.max(0, told.answers.findIndex((/** @type {Answer} */ one) => !right(one)))); // the first that was wrong
        said(score(told.answers));
      } else {
        goTo(now + 1);
        said(t("quiz.number", { n: now + 2 }));
      }
    } catch (error) {
      setUnheard(/** @type {Trouble} */ (error));
    }
    sending.current = false;
  };
  const latest = useRef(/** @type {(side: 0 | 1) => void} */ (answer));
  latest.current = answers ? (side) => goTo((now + (side ? 1 : -1) + answers.length) % answers.length) : answer;
  useEffect(() => {
    /** @param {KeyboardEvent} event */
    const press = (event) => {
      const side = KEYS[event.key];
      if (side !== undefined && !event.defaultPrevented) latest.current(side);
    };
    addEventListener("keydown", press);
    return () => removeEventListener("keydown", press);
  }, []);

  const pair = round?.pairs[now];
  const picture = pictures[now];
  const truth = answers?.[now];
  return html`
    <${Dialog} full title=${answers ? score(answers) : t("quiz.ask")} onClose=${onClose}>
      <div class="compare-quiz">
        ${answers ? html`<${Marks} answers=${answers} now=${now} goTo=${goTo} />` : html`<${Steps} now=${now} count=${round?.pairs.length ?? 10} />`}
        <div class="compare-table" ref=${table}>
          <div class="stage" style=${`width: ${width}px; height: ${height}px`}>
            ${trouble || unheard
              ? html`<${Lost} trouble=${trouble ?? unheard} again=${trouble || unheard?.code === "no_such_round" ? deal : () => setUnheard(null)} />`
              : pair && picture
                ? html`<${Both} key=${picture} film=${shown(pair, picture, size)} view=${view} sides=${truth && names(truth)} onPick=${answers ? undefined : answer} onPlayer=${(/** @type {any} */ its) => its?.play()} />`
                : html`<${Waiting} what=${t("quiz.loading")} />`}
          </div>
          <div class="compare-choice" style=${`width: ${width}px`}>
            ${truth
              ? html`<${Button} onPress=${() => onShow(truth.t)}>${t("quiz.show")}<//><${Button} kind="main" autofocus onPress=${deal}>${t("quiz.again")}<//>`
              : html`<${Choice} below=${height > width} ready=${Boolean(picture)} onChoose=${answer} />`}
          </div>
        </div>
      </div>
    <//>
  `;
}

/** A round from the server: its pairs, and an address for each picture that is here already; they come one after another while one looks at the
 * first. @param {string} scene @param {number} turn another one deals anew */
function useRound(scene, turn) {
  const [round, setRound] = useState(/** @type {{id: string, pairs: Pair[]} | null} */ (null));
  const [pictures, setPictures] = useState(/** @type {string[]} */ ([]));
  const [trouble, setTrouble] = useState(/** @type {Trouble | null} */ (null));
  useEffect(() => {
    let over = false;
    const made = /** @type {string[]} */ ([]);
    const bring = async () => {
      const dealt = await send("quiz", { scene });
      if (over) return;
      setRound(dealt);
      for (const number of dealt.pairs.keys()) {
        const picture = await file(`quiz/${dealt.id}/${number}`);
        if (over) return;
        made.push(URL.createObjectURL(picture));
        setPictures([...made]);
      }
    };
    bring().catch((error) => over || setTrouble(error));
    return () => {
      over = true;
      made.forEach((address) => URL.revokeObjectURL(address));
      setRound(null);
      setPictures([]);
      setTrouble(null);
    };
  }, [scene, turn]);
  return { round, pictures, trouble };
}

/** How large the stage is: as large as the table lets the two pictures be, with the answers right below them.
 * @param {{current: any}} table @param {[number, number]} size of one side @returns {[number, number]} */
function useRoom(table, size) {
  const [room, setRoom] = useState(/** @type {[number, number]} */ ([0, 0]));
  useLayoutEffect(() => {
    const [stage, choice] = table.current.children;
    const seen = new ResizeObserver(() => {
      const between = choice.offsetTop - stage.offsetTop - stage.offsetHeight;
      setRoom([table.current.clientWidth, table.current.clientHeight - choice.offsetHeight - between]);
    });
    [table.current, choice].forEach((one) => seen.observe(one));
    return () => seen.disconnect();
  }, []);
  return room[1] > 0 ? snug(room, size) : [0, 0];
}

/** @param {Answer} answer */
const right = (answer) => answer.said === answer.real;
/** @param {Answer[]} answers */
const score = (answers) => t("quiz.score", { n: answers.filter(right).length });
/** @param {Answer} truth @returns {[import("../stage/both.js").Side, import("../stage/both.js").Side]} */
const names = (truth) => (truth.real === "first" ? ["real", "simulated"] : ["simulated", "real"]);
/** @param {Pair} pair @param {string} address @param {[number, number]} size @returns {import("../stage/both.js").Pictures} */
const shown = ({ kind, ...film }, address, size) => ({ [kind === "still" ? "first" : "both"]: address, ...film, size });

/** The two answers in words. @param {{below: boolean, ready: boolean, onChoose: (side: 0 | 1) => void}} props `below`: the pictures lie below each other */
const Choice = ({ below, ready, onChoose }) => html`
  <${Button} icon=${below ? undefined : "left"} off=${!ready} autofocus onPress=${() => onChoose(0)}>${below ? t("quiz.upper") : t("quiz.left")}<//>
  <${Button} icon=${below ? undefined : "right"} off=${!ready} onPress=${() => onChoose(1)}>${below ? t("quiz.lower") : t("quiz.right")}<//>
`;

/** @param {{now: number, count: number}} props */
const Steps = ({ now, count }) => html`
  <div class="compare-steps">
    <span>${t("quiz.number", { n: now + 1 })}</span>
    <progress max=${count} value=${now} aria-label=${t("quiz.ask")}></progress>
    <small>${now > 0 && `${t("quiz.noted", { n: now })} `}${t("quiz.at_end")}</small>
  </div>
`;

/** The ten pairs once more: which answers were right, and the way to each. @param {{answers: Answer[], now: number, goTo: (number: number) => void}} props */
const Marks = ({ answers, now, goTo }) => html`
  <div class="compare-marks">
    <span id="compare-again">${t("quiz.pairs")}</span>
    <ol aria-labelledby="compare-again">
      ${answers.map((answer, number) => html`
        <li key=${number}>
          <button type="button" class=${right(answer) ? "right" : "wrong"} aria-current=${number === now ? "true" : undefined}
            aria-label=${right(answer) ? t("quiz.was_right", { n: number + 1 }) : t("quiz.was_wrong", { n: number + 1 })} onClick=${() => goTo(number)}>
            ${number + 1}
          </button>
        </li>
      `)}
    </ol>
  </div>
`;
