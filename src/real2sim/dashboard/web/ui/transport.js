import { html } from "htm/preact";
import { t } from "../state.js";
import { Button } from "./button.js";
import { Segmented } from "./choice.js";
import { Timeline } from "./timeline.js";

/** What can be played: a film, a live simulation, a try. Times are in seconds.
 * @typedef {{at: import("@preact/signals").Signal<number>, playing: import("@preact/signals").Signal<boolean>, speed: import("@preact/signals").Signal<number>,
 *   seconds: number, fps: number, play: () => void, pause: () => void, seek: (t: number) => void}} Player */

const SPEEDS = [1, 0.5, 0.25];
const SAID = { 1: "1\u00d7", 0.5: "\u00bd\u00d7", 0.25: "\u00bc\u00d7" };

/** Play, picture by picture, the line of time and how fast: the same below every stage. What only one view needs goes in as children.
 * @param {{player: Player, moments?: import("../api.js").Moment[], children?: any}} props */
export function Transport({ player, moments, children }) {
  const { at, playing, speed, seconds, fps, play, pause, seek } = player;
  /** @param {number} pictures */
  const step = (pictures) => {
    pause();
    seek(Math.min(seconds, Math.max(0, (Math.round(at.peek() * fps) + pictures) / fps)));
  };
  const hold = holding(player);
  return html`
    <div class="transport">
      <${Button} kind="play" icon=${playing.value ? "pause" : "play"} label=${t(playing.value ? "ui.pause" : "ui.play")} onPress=${playing.value ? pause : play} />
      <${Timeline} at=${at} seconds=${seconds} fps=${fps} moments=${moments} onSeek=${seek} onHold=${hold} />
      <${Clock} at=${at} seconds=${seconds} />
      <div class="transport-more">
        <${Segmented} label=${t("ui.speed")} value=${speed.value} onChange=${(/** @type {number} */ to) => (speed.value = to)}
          options=${SPEEDS.map((value) => ({ value, say: SAID[value] }))} />
        <span class="steps">
          <${Button} kind="quiet" icon="back" label=${t("ui.step_back")} onPress=${() => step(-1)} />
          <${Button} kind="quiet" icon="next" label=${t("ui.step_on")} onPress=${() => step(1)} />
        </span>
        ${children}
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
