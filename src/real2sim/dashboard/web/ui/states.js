import { html } from "htm/preact";
import { useEffect, useState } from "preact/hooks";
import { say, t } from "../state.js";
import { Button } from "./button.js";
import { Icon } from "./icon.js";

const PATIENCE_MS = 400;

/** A sentence that stands out where it belongs: "warn" wants care, "bad" is wrong, "plain" only has to be read. `children` is what to do about it.
 * @param {{kind?: "plain" | "warn" | "bad", children: any}} props */
export function Note({ kind = "plain", children }) {
  return html`<div class=${`note ${kind}`}>${kind !== "plain" && html`<${Icon} name="alert" />`}<div>${children}</div></div>`;
}

/** Where there is nothing to show: one sentence, and below it what to do next. @param {{title: string, children?: any}} props */
export function Nothing({ title, children }) {
  return html`<div class="nothing"><p>${title}</p>${children}</div>`;
}

/** What went wrong, in the server's words, and what happens next: `again` asks once more; the page also does so by itself when the server is silent.
 * @param {{trouble: import("../api.js").Trouble, again?: () => void}} props */
export function Lost({ trouble, again }) {
  return html`
    <div class="nothing" role="alert">
      <p class="bad">${say(trouble.say)}</p>
      ${again && html`<${Button} icon="turn" onPress=${again}>${t("common.again")}<//>`}
    </div>
  `;
}

/** Something is on its way. What comes at once is not announced. @param {{what: string}} props */
export function Waiting({ what }) {
  const [shown, show] = useState(false);
  useEffect(() => {
    const later = setTimeout(show, PATIENCE_MS, true);
    return () => clearTimeout(later);
  }, []);
  return html`<div class="nothing" role="status">${shown && html`<p><span class="spin"></span>${what}</p>`}</div>`;
}
