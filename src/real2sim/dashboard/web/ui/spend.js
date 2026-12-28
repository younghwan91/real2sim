import { html } from "htm/preact";
import { useLayoutEffect, useRef, useState } from "preact/hooks";
import { t } from "../state.js";
import { Button } from "./button.js";

const TWICE_MS = 700;

/** How long something still takes. @param {number} seconds */
export const timeLeft = (seconds) =>
  seconds < 60 ? t("unit.about_s", { n: Math.max(1, Math.round(seconds)) }) : t("unit.about_min", { n: Math.round(seconds / 60) });

/** @param {number} usd */
export const dollars = (usd) => t("unit.usd", { n: usd < 0.01 ? "0.01" : usd.toFixed(2) });

/** The act that may cost money. Its price stands beside it; the first press asks, only a second one on another button spends. What costs nothing
 * starts at once. `minutes` is how long it takes, `most` the sum at which it is stopped.
 * @param {{say: string, usd: number, minutes: number, most?: number, busy?: boolean, off?: boolean, onStart: () => void}} props */
export function Spend({ say, usd, minutes, most, busy = false, off = false, onStart }) {
  const [asked, setAsked] = useState(0);
  const yes = useRef(/** @type {any} */ (null));
  const time = timeLeft(minutes * 60);
  useLayoutEffect(() => {
    if (asked) yes.current?.querySelector("button").focus();
  }, [asked]);
  const start = () => {
    if (Date.now() - asked < TWICE_MS) return; // the second half of a double press
    setAsked(0);
    onStart();
  };
  /** The second half of a double press falls beside the buttons and would take the focus away. @param {MouseEvent} event */
  const beside = (event) => Date.now() - asked < TWICE_MS && event.preventDefault();
  if (asked)
    return html`
      <div ref=${yes} class="spend asked" role="group" aria-label=${t("spend.question", { usd: dollars(usd) })} onMouseDown=${beside}>
        <p><strong>${t("spend.question", { usd: dollars(usd) })}</strong> ${most !== undefined && t("spend.most", { usd: dollars(most) })}</p>
        <div class="acts">
          <${Button} onPress=${() => setAsked(0)}>${t("common.cancel")}<//>
          <${Button} kind="main" onPress=${start}>${t("spend.yes", { usd: dollars(usd) })}<//>
        </div>
      </div>
    `;
  return html`
    <div class="spend">
      <${Button} kind="main" busy=${busy} off=${off} onPress=${() => (usd > 0 ? setAsked(Date.now()) : onStart())}>${say}<//>
      <p>${usd > 0 ? t("spend.price", { usd: dollars(usd), time }) : t("spend.free", { time })}</p>
    </div>
  `;
}
