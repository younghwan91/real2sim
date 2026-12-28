// The button that starts tries. On this computer they cost nothing; on a rented one the price is said first, and somebody has to agree to it.

import { html } from "htm/preact";
import { t } from "../../state.js";
import { Button, Spend } from "../../ui/parts.js";
import { NoAccount, useAccount } from "../make/account.js";
import { about } from "./runs.js";

/** @typedef {(most: number | null) => void} Go `most`: the sum in USD that somebody has agreed to; null: it costs nothing */

/** @param {{say: string, count: number, off?: boolean, onStart: Go}} props */
export function Start({ say, count, off = false, onStart }) {
  const { price, pace, at_once } = /** @type {import("./runs.js").About} */ (about.value);
  if (price) return html`<${Rented} say=${say} count=${count} price=${price} off=${off} onStart=${onStart} />`;
  if (pace === null) return html`<div class="acts"><${Button} kind="main" busy=${true}>${say}<//><p class="lab-quiet" role="status">${t("lab.measuring")}</p></div>`;
  const seconds = Math.ceil((count + 1) / at_once) * pace; // one more for the scene as it was
  return html`<${Spend} say=${say} usd=${0} minutes=${seconds / 60} off=${off} onStart=${() => onStart(null)} />`;
}

/** Each try has a computer of its own, so many take no longer than one. @param {{say: string, count: number, price: import("./runs.js").Price, off: boolean, onStart: Go}} props */
function Rented({ say, count, price, off, onStart }) {
  const account = useAccount();
  const most = Math.ceil(100 * count * price.at_most_usd) / 100;
  return html`
    ${account === false && html`<${NoAccount} />`}
    <${Spend} say=${say} usd=${count * price.usd} most=${most} minutes=${price.minutes} off=${off || !account} onStart=${() => onStart(most)} />
  `;
}
