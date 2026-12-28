import { html } from "htm/preact";
import { useEffect } from "preact/hooks";
import { t } from "../../state.js";

/** @typedef {"video" | "things" | "make"} Place */

/** What the film is called, and where one is, in three words. @param {{name: string, here?: Place}} props */
export function Head({ name, here }) {
  const steps = /** @type {[Place, string][]} */ ([["video", t("make.the_video")], ["things", t("make.the_things")], ["make", t("make.make_it")]]);
  useEffect(() => {
    document.title = `${name} · real2sim`;
  }, [name]);
  return html`
    <h1>${name}</h1>
    ${here && html`<ol class="make-steps">${steps.map(([step, word]) => html`<li key=${step} aria-current=${step === here ? "step" : undefined}>${word}</li>`)}</ol>`}
  `;
}
