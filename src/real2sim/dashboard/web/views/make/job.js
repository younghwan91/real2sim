// While a scene is made: the newest picture on the stage, the steps in plain words beside it, how long it still takes and what it has cost. Whoever leaves
// finds it again as it is then.

import { html } from "htm/preact";
import { useEffect, useState } from "preact/hooks";
import { listen, send } from "../../api.js";
import { capital, go, say, t, useAnswer } from "../../state.js";
import { Button, Dialog, Halves, Icon, Lost, Note, timeLeft, Waiting } from "../../ui/parts.js";
import { dollars } from "../../ui/spend.js";
import { useSteps } from "./head.js";

/** @typedef {import("../../api.js").Say} Say */
/** @typedef {import("../../api.js").Trouble} Trouble */
/** @typedef {{step: string, state: "waiting" | "running" | "done" | "kept" | "refused" | "failed" | "skipped" | "stopped", say: Say, now: Say, seconds: number, usd: number,
 *   picture: boolean, expected_s: number}} Step */
/** @typedef {{state: "running" | "stopping" | "done" | "refused" | "failed" | "stopped", usd: number, seconds: number, left_s: number | null, scene: string | null, draft: string | null, size: [number, number] | null,
 *   trouble: {code: string, step: string | null, say: Say, next: Say, ask: string | null, detail: string} | null, steps: Step[]}} Told */

const WIDE = 16 / 9;
const HICCUP_MS = 5000; // the browser asks again after three seconds
const SIGNS = /** @type {Record<string, import("../../ui/icon.js").IconName>} */ ({ done: "check", kept: "check", refused: "alert", failed: "alert" });

/** @param {{id: string}} props */
export function JobView({ id }) {
  const [its, setIts] = useState(/** @type {Told | null} */ (null));
  const [silent, setSilent] = useState(false);
  const [looked, setLooked] = useState(/** @type {string | null} */ (null)); // the step whose picture somebody has asked for
  const { value: about, trouble } = useAnswer(`jobs/${id}`);
  useEffect(() => {
    if (!about) return;
    let wait = 0;
    const end = listen(`jobs/${id}/events`, setIts, (is) => {
      clearTimeout(wait);
      if (is) wait = setTimeout(setSilent, HICCUP_MS, true);
      else setSilent(false);
    });
    return () => {
      clearTimeout(wait);
      end();
    };
  }, [Boolean(about)]);
  const draft = about?.draft;
  useSteps({ name: about ? say(about.title) : t("make.title"), here: "make", to: draft ? { video: `/new/${draft}?ask=video`, things: `/new/${draft}?ask=things` } : {} });
  if (!its) return html`${trouble ? html`<${Lost} trouble=${trouble} />` : html`<${Waiting} what=${t("make.asking_run")} />`}`;

  const pictured = its.steps.filter((step) => step.picture);
  const shown = pictured.find((step) => step.step === looked) ?? pictured.at(-1);
  const [now] = its.steps.filter((step) => step.state === "running").sort((a, b) => b.expected_s - a.expected_s); // of several the one that takes longest
  const steps = html`
    <ol class="make-run">
      ${its.steps.map((step) => html`<li key=${step.step} class=${step.state}><${Row} step=${step} here=${shown?.step === step.step && !its.scene} onLook=${() => setLooked(step.step)} /></li>`)}
    </ol>
  `;
  return html`
    <div class="scene" style=${`--film: ${its.size ? its.size[0] / its.size[1] : WIDE}`}>
      <div class="stage make-stage">
        ${its.scene
          ? html`<${Finished} scene=${its.scene} />`
          : html`<${Newest} picture=${
              shown
                ? { src: `api/jobs/${id}/${shown.step}.jpg`, says: say(shown.say), named: true }
                : its.draft
                  ? { src: `api/drafts/${its.draft}/frame-0.jpg`, says: t("make.first_picture"), named: false }
                  : null
            } />`}
      </div>
      <aside class="scene-beside make-beside">
        ${(its.state === "running" || its.state === "stopping") && html`<${Going} id=${id} its=${its} now=${now} silent=${silent} />`}
        ${its.state === "done" && html`
          <section class="make-open"><h2>${t("make.finished")}</h2><p>${its.usd > 0 ? t("make.took", { time: timeLeft(its.seconds), usd: dollars(its.usd) }) : t("make.took_free", { time: timeLeft(its.seconds) })}</p>
            <div class="acts"><${Button} kind="main" to=${`/scene/${its.scene}/compare`}>${t("make.look_at_it")}<//></div>
          </section>
        `}
        ${its.trouble && html`<${Ended} its=${its} />`}
        ${its.state === "done" ? html`<details class="make-exact"><summary>${t("make.steps")}</summary>${steps}</details>` : steps}
      </aside>
    </div>
  `;
}

/** The picture of a step. It is drawn when it is first asked for, so until it is here the one before stays. @param {{picture: {src: string, says: string, named: boolean} | null}} props */
function Newest({ picture }) {
  const [seen, setSeen] = useState(/** @type {typeof picture} */ (null));
  useEffect(() => {
    if (!picture) return;
    const next = new Image();
    next.onload = () => setSeen(picture);
    next.src = picture.src;
    return () => void (next.onload = null);
  }, [picture?.src]);
  if (!seen) return html`<${Waiting} what=${t("make.first_step")} />`;
  return html`<img src=${seen.src} alt=${seen.says} />${seen.named && html`<span class="stage-tag">${seen.says}</span>`}`;
}

/** The finished scene, real on one side of the line and simulated on the other. @param {{scene: string}} props */
function Finished({ scene }) {
  const { value } = useAnswer(`scenes/${scene}`);
  return value && html`<div class="make-picture"><${Halves} film=${value.preview} still=${value.still} drawn=${value.drawn} /></div>`;
}

/** What happens now, how long it takes, what it has cost, and the way to stop it. @param {{id: string, its: Told, now: Step | undefined, silent: boolean}} props */
function Going({ id, its, now, silent }) {
  const [asked, ask] = useState(false);
  const [sent, setSent] = useState(false);
  const [trouble, setTrouble] = useState(/** @type {Trouble | null} */ (null));
  const left = its.left_s ?? 0;
  const stop = () => {
    ask(false);
    setTrouble(null);
    setSent(true);
    send(`jobs/${id}/stop`).catch((what) => {
      setSent(false);
      setTrouble(what);
    });
  };
  if (sent || its.state === "stopping")
    return html`<section class="make-open"><h2>${t("make.stopping")}</h2><p>${t("make.stopping_how")}</p></section>`;
  return html`
    <section class="make-open">
      <h2>${left ? capital(t("make.still", { time: timeLeft(left) })) : t("home.starting")}</h2>
      <progress aria-label=${t("home.progress")} max="1" value=${its.seconds / Math.max(its.seconds + left, 1)}></progress>
      ${now && html`<p>${say(now.now)}</p>`}
      ${silent && html`<${Note} kind="warn">${t("make.silent")}<//>`}
      <p><small>${its.usd > 0 ? t("make.spent", { usd: dollars(its.usd) }) : ""} ${t("make.leave")}</small></p>
      ${trouble && html`<${Note} kind="bad"><p><strong>${t("make.not_stopped")}</strong></p><p>${say(trouble.say)}</p><//>`}
      <div class="acts"><${Button} icon="stop" onPress=${() => ask(true)}>${t("common.stop")}<//></div>
      ${asked && html`
        <${Dialog} title=${t("make.stop_title")} onClose=${() => ask(false)}
          actions=${html`<${Button} onPress=${() => ask(false)}>${t("make.go_on")}<//><${Button} kind="main" onPress=${stop}>${t("common.stop")}<//>`}>
          <p>${t("make.stop_what")}</p>
        <//>
      `}
    </section>
  `;
}

/** It ended without a scene: why, and the way back to the answer that can change it, or on from where it stopped. @param {{its: Told}} props */
function Ended({ its }) {
  const { trouble, draft } = its;
  if (!trouble) return null;
  const film = trouble.ask === "video";
  return html`
    <${Note} kind="bad">
      <p><strong>${say(trouble.say)}</strong></p>
      <p>${say(trouble.next)}</p>
    <//>
    <div class="acts">
      ${draft && trouble.ask && !film && html`<${Button} kind="main" to=${`/new/${draft}?ask=${trouble.ask}`}>${t("make.to_answer")}<//>`}
      ${draft && !trouble.ask && html`<${Button} kind="main" onPress=${() => go(`/new/${draft}?ask=make`)}>${t("make.go_on")}<//>`}
      ${film && html`<${Button} kind="main" to="/new">${t("make.another_video")}<//>`}
      ${draft && film && html`<${Button} to=${`/new/${draft}`}>${t("make.answers")}<//>`}
    </div>
    ${trouble.detail && html`<details class="make-exact"><summary>${t("make.exactly")}</summary><p lang="en">${trouble.detail}</p></details>`}
  `;
}

/** One step. With a picture it can be pressed. @param {{step: Step, here: boolean, onLook: () => void}} props */
function Row({ step, here, onLook }) {
  const sign = step.state === "running" ? html`<span class="spin"></span>` : SIGNS[step.state] ? html`<${Icon} name=${SIGNS[step.state]} />` : html`<i></i>`;
  const time = step.state === "done" ? timeOf(step.seconds) : step.state === "kept" ? t("make.kept") : "";
  const inside = html`${sign}<span>${say(step.say)}</span><small>${time}</small>`;
  return step.picture
    ? html`<button type="button" aria-pressed=${here} onClick=${onLook}>${inside}</button>`
    : html`<div>${inside}</div>`;
}

/** @param {number} seconds */
const timeOf = (seconds) => (seconds < 60 ? t("unit.s", { n: Math.max(1, Math.round(seconds)) }) : t("unit.min", { n: Math.round(seconds / 60) }));
