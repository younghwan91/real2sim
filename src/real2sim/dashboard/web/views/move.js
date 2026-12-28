// The scene live: take a thing, move it, let go, and physics goes on from there. The picture is stage/scene3d.js, the physics stage/live.js.

import { signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef } from "preact/hooks";
import { t } from "../state.js";
import { Live } from "../stage/live.js";
import { Scene3D } from "../stage/scene3d.js";
import { Button } from "../ui/parts.js";

const LIBRARY = import.meta.resolve("@mujoco/mujoco");

/** @typedef {{scene: import("../api.js").Scene}} Props */

/** What Stage, Under and Beside share: the scene that is open. @type {import("@preact/signals").Signal<{live: Live, picture: Scene3D} | null>} */
const open = signal(null);

/** Fills the stage. @param {Props} props */
export function Stage({ scene }) {
  const canvas = useRef(/** @type {any} */ (null));
  useEffect(() => {
    const over = { value: false };
    begin(canvas.current, `/api/scenes/${scene.id}`, over);
    return () => {
      over.value = true;
      open.peek()?.live.close();
      open.peek()?.picture.close();
      open.value = null;
    };
  }, [scene.id]);
  return html`<canvas ref=${canvas} class="move-canvas"></canvas><span class="stage-tag">${t("move.preview")}</span>`;
}

/** @param {HTMLCanvasElement} canvas @param {string} address @param {{value: boolean}} over */
async function begin(canvas, address, over) {
  const read = async (/** @type {string} */ name) => (await fetch(`${address}/${name}`)).json();
  const [world, ways] = await Promise.all([read("world.json"), read("model/drivers.json")]);
  const picture = await Scene3D.open(canvas, address, world);
  const live = new Live(LIBRARY, world, ways, (now) => picture.show(now));
  await live.ready;
  if (over.value) return live.close();
  open.value = { live, picture };
  const box = /** @type {HTMLElement} */ (canvas.parentElement);
  const fit = () => picture.resize(box.clientWidth, box.clientHeight, Math.min(devicePixelRatio, 2));
  const watch = new ResizeObserver(fit);
  watch.observe(box);
  const frame = (/** @type {number} */ at) => {
    if (over.value) return watch.disconnect();
    live.tick(at);
    picture.draw();
    requestAnimationFrame(frame);
  };
  fit();
  requestAnimationFrame(frame);
}

/** Right below the stage. @param {Props} props */
export function Under({ scene }) {
  const live = open.value?.live;
  const now = live?.now.value;
  const plays = now?.running && !now.stopped;
  return html`
    <div class="acts">
      <${Button} kind="play" icon=${plays ? "pause" : "play"} label=${t(plays ? "ui.pause" : "ui.play")} off=${!live}
        onPress=${() => live?.ask("time", plays ? { stopped: true } : { running: true, stopped: false })} />
      <${Button} icon="start" off=${!live} onPress=${() => live?.ask("begin", live.changes.peek())}>${t("move.start")}<//>
    </div>
  `;
}

/** Next to the stage. @param {Props} props */
export function Beside({ scene }) {
  return null;
}
