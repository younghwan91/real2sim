// The first step: a video comes in, or the drawn example. Beside it what works today, said before anybody films, and the films that somebody has begun.

import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { send, upload } from "../../api.js";
import { go, say, t, useAnswer } from "../../state.js";
import { handed } from "../../ui/drop.js";
import { Button, Dialog, Drop, Icon, Link, Lost } from "../../ui/parts.js";
import { useSteps } from "./head.js";

/** @typedef {import("../../api.js").Say} Say */
/** @typedef {import("../../api.js").Trouble} Trouble */
/** @typedef {{id: string, title: Say, state: string, made: string, picture: string | null, why?: Say, job?: string, ended?: string}} Begun `why` it cannot be used; `job`: a run
 * of it that came to nothing, and how it `ended` */

const isPhone = matchMedia("(pointer: coarse)");

export function Begin() {
  const { value, ask } = useAnswer("drafts");
  const [sent, setSent] = useState(/** @type {number | null} */ (null));
  const [trouble, setTrouble] = useState(/** @type {Trouble | null} */ (null));
  useSteps({ name: t("make.title"), here: "video" });

  const here = useRef(true); // whoever has gone elsewhere meanwhile finds the video in the list
  useEffect(() => () => void (here.current = false), []);
  /** @param {Promise<{id: string}>} coming */
  const open = (coming) => {
    setTrouble(null);
    setSent(0);
    coming.then(
      ({ id }) => here.current && go(`/new/${id}`, { replace: true }),
      (what) => {
        setTrouble(what);
        setSent(null);
      },
    );
  };
  /** @param {File} file */
  const give = (file) => open(upload(`drafts?name=${encodeURIComponent(file.name)}`, file, setSent));
  useEffect(() => {
    const file = handed.value;
    handed.value = null;
    if (file) give(file);
  }, []);

  return html`
    <div class="make-begin">
      <div class="make-give">
        ${sent === null
          ? html`<${Drop} onVideo=${give} />`
          : html`<div class="stage make-sending"><p role="status">${t("make.sending")}</p><progress aria-label=${t("make.sending")} max="1" value=${sent}></progress></div>`}
        ${trouble && html`<${Lost} trouble=${trouble} />`}
        <div class="acts">
          ${isPhone.matches && html`
            <label class="button plain"><${Icon} name="film" /><span>${t("make.film_now")}</span>
              <input type="file" accept="video/*" capture="environment" class="unseen" onChange=${(/** @type {any} */ event) => event.currentTarget.files[0] && give(event.currentTarget.files[0])} />
            </label>
          `}
          <${Button} kind=${isPhone.matches ? "quiet" : "plain"} busy=${sent !== null} onPress=${() => open(send("drafts/example"))}>${t("make.example")}<//>
          <small>${t("make.example_is")}</small>
        </div>
      </div>
      <section class="make-rules">
        <h2>${t("make.works")}</h2>
        <${Sketch} />
        <ul>${value?.takes.map((/** @type {Say} */ rule) => html`<li><${Icon} name="check" />${say(rule)}</li>`)}</ul>
        <p><small>${t("make.stays")}</small></p>
      </section>
    </div>
    ${value?.drafts.length > 0 && html`<${Films} title=${t("make.begun")} films=${value.drafts} ask=${ask} />`}
    ${value?.refused.length > 0 && html`<${Films} title=${t("make.useless")} films=${value.refused} ask=${ask} />`}
  `;
}

/** What to film: a phone on a stand looks at blocks in a row, and a stick on a turntable is about to touch the first of them. */
function Sketch() {
  return html`
    <svg class="make-sketch" viewBox="0 0 320 132" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M8 104h304" />
      <path d="M36 52 24 104M36 52l12 52M36 52v52" />
      <rect x="28" y="22" width="16" height="32" rx="3" /><circle cx="40" cy="30" r="1.5" />
      <path d="m52 30 26-10M52 46l26 14" stroke-dasharray="2 5" />
      ${[96, 118, 140, 162, 184].map((x) => html`<rect class="thing" key=${x} x=${x} y="64" width="11" height="40" rx="2" />`)}
      <path d="M222 88v10c0 6 18 11 40 11s40-5 40-11V88" />
      <ellipse cx="262" cy="88" rx="40" ry="11" />
      <path class="thing" d="m203 76 62 13" stroke-width="4" />
      <path d="M286 66c-6-8-20-12-34-9m0 0 7-5m-7 5 5 7" />
    </svg>
  `;
}

/** Videos that are here already, each with the way to it and the way to be rid of its copy. @param {{title: string, films: Begun[], ask: () => void}} props */
function Films({ title, films, ask }) {
  const [asked, setAsked] = useState(/** @type {Begun | null} */ (null));
  const forget = async () => {
    await send(`drafts/${asked?.id}`, {}, "DELETE");
    setAsked(null);
    ask();
  };
  return html`
    <section class="make-begun">
      <h2>${title}</h2>
      <ul>
        ${films.map((film) => html`
          <li key=${film.id}>
            <${Link} to=${film.ended && film.ended !== "stopped" ? `/job/${film.job}` : `/new/${film.id}`}>
              <span class="stage">${film.picture && html`<img src=${film.picture} alt="" />`}</span>
              <span><strong>${say(film.title)}</strong>${film.why && html`<small>${say(film.why)}</small>`}</span>
            <//>
            <${Button} kind="quiet" icon="remove" label=${t("make.forget", { name: say(film.title) })} onPress=${() => setAsked(film)} />
          </li>
        `)}
      </ul>
      ${asked && html`
        <${Dialog} title=${t("make.forget_title", { name: say(asked.title) })} onClose=${() => setAsked(null)}
          actions=${html`<${Button} onPress=${() => setAsked(null)}>${t("common.cancel")}<//><${Button} kind="main" onPress=${forget}>${t("make.forget_yes")}<//>`}>
          <p>${t("make.forget_what")}</p>
        <//>
      `}
    </section>
  `;
}
