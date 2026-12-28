import { html } from "htm/preact";
import { useLayoutEffect } from "preact/hooks";
import { t } from "../state.js";
import { Button } from "./button.js";
import { Segmented } from "./choice.js";
import { Timeline } from "./timeline.js";

/** What can be played: a film, a live simulation, a try. Times are in seconds.
 * @typedef {{at: import("@preact/signals").Signal<number>, playing: import("@preact/signals").Signal<boolean>, speed: import("@preact/signals").Signal<number>,
 *   seconds: number, fps: number, play: () => void, pause: () => void, seek: (t: number) => void}} Player */

const TAKES_SPACE = "button, summary, textarea, dialog, input:not([type=range])";
const SPEEDS = [
  { value: 1, say: "1\u00d7" },
  { value: 0.5, say: "\u00bd\u00d7" },
  { value: 0.25, say: "\u00bc\u00d7" },
];

/** Play, picture by picture, the line of time and how fast: the same below every stage. What only one view needs goes in as children.
 * @param {{player: Player, moments?: import("../api.js").Moment[], note?: string, children?: any}} props */
export function Transport({ player, moments, note, children }) {
  const { at, playing, speed, seconds, fps, play, pause, seek } = player;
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
  /** On a phone there is room for one button: it goes from one speed to the next. */
  const slower = () => (speed.value = SPEEDS[(SPEEDS.findIndex(({ value }) => value === speed.peek()) + 1) % SPEEDS.length].value);
  return html`
    <div class="transport">
      <${Button} kind="play" icon=${playing.value ? "pause" : "play"} label=${t(playing.value ? "ui.pause" : "ui.play")} onPress=${playing.value ? pause : play} />
      <${Timeline} at=${at} seconds=${seconds} fps=${fps} moments=${moments} note=${note} onSeek=${seek} onHold=${hold} />
      <${Clock} at=${at} seconds=${seconds} />
      <div class="transport-more">
        <div class="transport-speeds"><${Segmented} label=${t("ui.speed")} options=${SPEEDS} value=${speed.value} onChange=${(/** @type {number} */ to) => (speed.value = to)} /></div>
        <div class="transport-speed"><${Button} kind="quiet" onPress=${slower} aria-description=${t("ui.speed")}>${SPEEDS.find(({ value }) => value === speed.value)?.say}<//></div>
        <div class="transport-steps">
          <${Button} kind="quiet" icon="back" label=${t("ui.step_back")} onPress=${() => step(-1)} />
          <${Button} kind="quiet" icon="next" label=${t("ui.step_on")} onPress=${() => step(1)} />
        </div>
        ${children && html`<div class="transport-own">${children}</div>`}
      </div>
    </div>
  `;
}

/** While the thumb is held the film stands still; let go, it goes on if it was playing. @param {Player} player */
function holding({ playing, play, pause }) {
  let was = false;
  return (/** @type {boolean} */ held) => {
    if (held) {
      was = playing.peek();
      pause();
    } else if (was) play();
  };
}

/** @param {{at: Player["at"], seconds: number}} props */
function Clock({ at, seconds }) {
  return html`<span class="clock"><b>${at.value.toFixed(2)}</b> / ${t("unit.s", { n: seconds.toFixed(2) })}</span>`;
}
