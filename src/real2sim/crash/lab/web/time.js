// The line of time, and above it how hard the cabin is braked.

import { html } from "htm/preact";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { Button } from "./parts.js";
import { at, BEFORE_S, crash, known, playing, SLOWER, slower, t, told } from "./state.js";

const GRAVITY = 9.81;
const AFTER_S = 0.05; // the car springs back and comes to rest
const MOST = 60 * GRAVITY; // the height of the picture
const WIDE = 240;
const HIGH = 44;
const GAP_PX = 12;

const over = () => (crash.value ? Math.min(crash.value.stopped + AFTER_S, crash.value.seconds) : 0.12);

export function Time() {
  useEffect(run, []);
  const now = known() === "unknown" ? null : crash.value;
  const [begins, ends] = [-BEFORE_S, over()];
  const says = t("moment", { n: String(Math.round(at.value * 1000)).replace("-", "\u2212") });
  const moments = now ? [{ t: 0, say: "touches" }, { t: now.hardest().t, say: "hardest_moment" }, { t: now.stopped, say: "stands" }] : [];
  const seek = (/** @type {number} */ to) => {
    playing.value = false;
    at.value = to;
  };
  const press = () => {
    told.value = false;
    if (!playing.value && at.value >= ends - 1e-4) at.value = begins;
    playing.value = !playing.value;
  };
  const next = () => (slower.value = SLOWER[(SLOWER.indexOf(slower.value) + 1) % SLOWER.length]);
  return html`
    <section class="lab-time">
      <${Button} kind="play" icon=${playing.value ? "pause" : "play"} label=${t(playing.value ? "pause" : "play")} onPress=${press} />
      <div class="lab-line">
        ${now && html`<${Pulse} now=${now} begins=${begins} ends=${ends} />`}
        <input type="range" aria-label=${t("time")} aria-valuetext=${says} min=${begins} max=${ends} step="0.0005" value=${at.value} onInput=${(/** @type {any} */ event) => seek(Number(event.currentTarget.value))} />
        <${Names} moments=${moments} share=${(/** @type {number} */ when) => (when - begins) / (ends - begins)} onSeek=${seek} />
      </div>
      <div class="lab-clock"><output>${says}</output><${Button} kind="quiet" onPress=${next}>${t("slower", { n: slower.value })}<//></div>
    </section>
  `;
}

/** Plays: once per picture of the screen. */
function run() {
  let [last, turn] = [performance.now(), 0];
  const step = (/** @type {number} */ now) => {
    const passed = Math.min((now - last) / 1000, 0.1);
    last = now;
    if (playing.peek()) {
      const [next, ends] = [at.peek() + passed / slower.peek(), over()];
      at.value = Math.min(next, ends);
      if (next >= ends) playing.value = false;
    }
    turn = requestAnimationFrame(step);
  };
  turn = requestAnimationFrame(step);
  return () => cancelAnimationFrame(turn);
}

/** @param {{now: import("./model.js").Crash, begins: number, ends: number}} props */
function Pulse({ now, begins, ends }) {
  const points = useMemo(() => Array.from({ length: WIDE + 1 }, (_, i) => {
    const when = begins + ((ends - begins) * i) / WIDE;
    const share = when < 0 ? 0 : Math.min(1, Math.max(0, now.value("decel", when)) / MOST);
    return `${i},${(HIGH * (1 - share)).toFixed(2)}`;
  }).join("L"), [now, begins, ends]);
  return html`
    <svg class="lab-pulse" viewBox=${`0 0 ${WIDE} ${HIGH}`} preserveAspectRatio="none" aria-hidden="true">
      <path class="fill" d=${`M0,${HIGH}L${points}L${WIDE},${HIGH}Z`} /><path class="line" d=${`M${points}`} />
    </svg>
  `;
}

/** The moments that matter, each below its place, moved apart where they would lie on one another.
 * @param {{moments: {t: number, say: string}[], share: (when: number) => number, onSeek: (when: number) => void}} props */
function Names({ moments, share, onSeek }) {
  const row = useRef(/** @type {any} */ (null));
  const [lefts, setLefts] = useState(/** @type {number[]} */ ([]));
  const words = moments.map((one) => t(one.say)).join();
  const places = moments.map((one) => share(one.t));
  useLayoutEffect(() => {
    const measure = () => {
      const [wide, sizes] = [row.current.offsetWidth, [...row.current.querySelectorAll("button")].map((one) => one.offsetWidth)];
      let edge = wide + GAP_PX;
      const made = places.map((place, i) => Math.max(0, place * wide - sizes[i] / 2));
      for (let i = made.length - 1; i >= 0; i--) {
        made[i] = Math.min(made[i], edge - GAP_PX - sizes[i]);
        edge = made[i];
      }
      for (let i = 1; i < made.length; i++) made[i] = Math.max(made[i], made[i - 1] + sizes[i - 1] + GAP_PX);
      setLefts(made);
    };
    const watch = new ResizeObserver(measure);
    watch.observe(row.current);
    measure();
    return () => watch.disconnect();
  }, [words, places.map((place) => place.toFixed(3)).join()]);
  return html`<ol ref=${row}>${moments.map((one, i) => html`<li key=${one.say} style=${`left: ${lefts[i] ?? 0}px`}><button type="button" onClick=${() => onSeek(one.t)}>${t(one.say)}</button></li>`)}</ol>`;
}
