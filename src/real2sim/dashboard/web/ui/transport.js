import { html } from "htm/preact";
import { useLayoutEffect, useRef } from "preact/hooks";
import { t } from "../state.js";
import { Button } from "./button.js";
import { Segmented } from "./choice.js";
import { exactly, Timeline } from "./timeline.js";

/** What can be played: a film, a live simulation, a try. Times are in seconds of what happens; `slower`: so many times longer one looks at them at
 * speed 1.
 * @typedef {{at: import("@preact/signals").Signal<number>, playing: import("@preact/signals").Signal<boolean>, speed: import("@preact/signals").Signal<number>,
 *   slower: number, seconds: number, fps: number, play: () => void, pause: () => void, seek: (t: number) => void, goOn?: () => void}} Player */

const ROOM_PX = 8; // between the row with Play and a sheet
const TAKES_SPACE = "button, summary, textarea, dialog, input:not([type=range])";
const SPEEDS = /** @type {[number, string][]} */ ([[1, "1\u00d7"], [0.5, "\u00bd\u00d7"], [0.25, "\u00bc\u00d7"]]);

/** Play, picture by picture, the line of time and how fast: the same below every stage. What only one view needs goes in as children, and its `undo`
 * apart from them. @param {{player: Player, moments?: import("../api.js").Moment[], note?: string, undo?: any, children?: any}} props */
export function Transport({ player, moments, note, undo, children }) {
  const { at, playing, speed, slower, seconds, fps, play, pause, seek } = player;
  const speeds = SPEEDS.map(([value, say]) => ({ value, say: slower > 1 ? t("ui.slower", { n: Math.round(slower / value) }) : say }));
  /** @param {number} pictures */
  const step = (pictures) => {
    pause();
    seek(Math.min(seconds, Math.max(0, (Math.round(at.peek() * fps) + pictures) / fps)));
  };
  const hold = holding(player);
  useLayoutEffect(() => {
    /** The space bar plays and stops, as everywhere, unless what has the focus takes it for itself. @param {KeyboardEvent} event */
    const key = (event) => {
      if (event.key !== " " || event.repeat || event.defaultPrevented || /** @type {Element} */ (event.target).closest(TAKES_SPACE)) return;
      event.preventDefault(); // the page would scroll
      if (playing.peek()) pause();
      else play();
    };
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, [player]);
  const row = useRef(/** @type {any} */ (null));
  useLayoutEffect(() => {
    /** How far down the page the row with Play ends: a sheet leaves it in sight. */
    const measure = () => {
      const { bottom } = row.current.querySelector(".play").getBoundingClientRect();
      document.documentElement.style.setProperty("--controls", `${Math.ceil(bottom + scrollY + ROOM_PX)}px`);
    };
    const watch = new ResizeObserver(measure);
    watch.observe(row.current);
    return () => {
      watch.disconnect();
      document.documentElement.style.removeProperty("--controls");
    };
  }, []);
  /** On a phone there is room for one button: it goes from one speed to the next. */
  const next = () => (speed.value = SPEEDS[(SPEEDS.findIndex(([value]) => value === speed.peek()) + 1) % SPEEDS.length][0]);
  return html`
    <div ref=${row} class=${`transport${slower > 1 ? " slowed" : ""}`}>
      <${Button} kind="play" icon=${playing.value ? "pause" : "play"} label=${t(playing.value ? "ui.pause" : "ui.play")} onPress=${playing.value ? pause : play} />
      <${Timeline} at=${at} seconds=${seconds} fps=${fps} moments=${moments} note=${note} onSeek=${seek} onHold=${hold} />
      <${Clock} at=${at} seconds=${seconds} fps=${fps} />
      <div class="transport-more">
        <div class="transport-speeds"><${Segmented} label=${t("ui.speed")} options=${speeds} value=${speed.value} onChange=${(/** @type {number} */ to) => (speed.value = to)} /></div>
        <div class="transport-speed"><${Button} kind="quiet" onPress=${next} aria-description=${t("ui.speed")}>${speeds.find(({ value }) => value === speed.value)?.say}<//></div>
        <div class="transport-steps">
          <${Button} kind="quiet" icon="back" label=${t("ui.step_back")} onPress=${() => step(-1)} />
          <${Button} kind="quiet" icon="next" label=${t("ui.step_on")} onPress=${() => step(1)} />
        </div>
        ${undo && html`<div class="transport-undo">${undo}</div>`}
        ${children && html`<div class="transport-own">${children}</div>`}
      </div>
    </div>
  `;
}

/** While the thumb is held the film stands still; let go, it goes on if it was playing. @param {Player} player */
function holding({ playing, play, pause, goOn = play }) {
  let was = false;
  return (/** @type {boolean} */ held) => {
    if (held) {
      was = playing.peek();
      pause();
    } else if (was) goOn();
  };
}

/** @param {{at: Player["at"], seconds: number, fps: number}} props */
function Clock({ at, seconds, fps }) {
  return html`<span class="clock"><span><b>${exactly(at.value, fps)}</b><span class="clock-end"> / ${exactly(seconds, fps)}</span>${t("unit.s", { n: "" })}</span></span>`;
}
