// The scene live: take a thing, move it, let go, and physics goes on from there. What is open stands in move/open.js.

import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { added } from "../stage/model.js";
import { say, t } from "../state.js";
import { Button, Icon, Menu, Nothing, Panel, Segmented, Tag, Transport, Waiting } from "../ui/parts.js";
import { Exact, turn } from "./move/exact.js";
import { Numbers } from "./move/numbers.js";
import { away, begin, both, open, which } from "./move/open.js";

/** @typedef {{scene: import("../api.js").Scene}} Props */

/** Fills the stage. @param {Props} props */
export function Stage({ scene }) {
  const [trouble, setTrouble] = useState("");
  const stage = useRef(/** @type {any} */ (null));
  const grips = useRef(/** @type {any} */ (null));
  useEffect(() => {
    const over = new AbortController();
    if (scene.kind === "soft") setTrouble(t("move.bends"));
    else
      begin(stage.current, grips.current, `api/scenes/${scene.id}`, scene.film, over.signal).catch((error) => {
        if (over.signal.aborted) return;
        console.warn(error);
        setTrouble(error.say ? say(error.say) : t("move.no_3d"));
      });
    return () => {
      over.abort();
      open.value = null;
    };
  }, [scene.id]);
  const { grab, orbit } = open.value ?? {};
  const [chosen, pointed, held] = [grab?.chosen.value, grab?.pointed.value, grab?.held.value];
  const look = held ? "held" : pointed && grab?.free(pointed) ? "free" : grab ? "ready" : "";
  /** @param {KeyboardEvent} event */
  const key = (event) => {
    if (grab?.key(event)) event.preventDefault();
  };
  return html`
    <div ref=${stage} class="move-stage ${look}" tabindex="0" role="group" aria-label=${t("move.stage")} onKeyDown=${key}><canvas></canvas></div>
    <div ref=${grips} class="move-grips" hidden=${!chosen || !grab?.free(chosen) || held === "table"} onKeyDown=${key}>
      <button type="button" class="move-grip" aria-label=${t("move.lift")} title=${t("move.lift")} aria-keyshortcuts="PageUp PageDown" ...${grab?.handle("upright")}><${Icon} name="lift" /></button>
      <button type="button" class="move-grip" aria-label=${t("move.turn")} title=${t("move.turn")} aria-keyshortcuts="Q E" ...${grab?.handle("turn")}><${Icon} name="turn" /></button>
    </div>
    ${trouble ? html`<${Nothing} title=${trouble} />` : !open.value && html`<${Waiting} what=${t("move.opening")} />`}
    ${!trouble && html`<${Tag} is=${both.value && which.value === "exact" ? "exact" : scene.kind === "soft" ? "live" : "here"} />`}
    ${held && html`<span class="stage-tag move-held">${t(matchMedia("(pointer: coarse)").matches ? "move.holding_finger" : "move.holding")}</span>`}
    ${away.value && html`<div class="move-back"><${Button} kind="film" icon="film" onPress=${() => orbit?.back()}>${t("move.film_view")}<//></div>`}
  `;
}

/** Right below the stage. @param {Props} props */
export function Under({ scene }) {
  const { live, grab } = open.value ?? {};
  if (!live || !grab) return null;
  if (both.value) return html`<${Twice} />`;
  /** @param {"box" | "ball" | "plank"} kind */
  const add = (kind) => {
    const { picture } = /** @type {import("./move/open.js").Open} */ (open.peek());
    const taken = Object.values(picture.its).filter(({ thing }) => thing.visible).map(({ thing, wide }) => ({ x: thing.position.x, y: thing.position.y, wide }));
    const thing = added(kind, picture.world, live.changes.peek(), taken, picture.seenPlaces());
    live.change((before) => ({ ...before, added: [...before.added, thing] })).then(() => (grab.chosen.value = thing.id));
  };
  const things = [
    { say: t("common.box"), onPress: () => add("box") },
    { say: t("common.ball"), onPress: () => add("ball") },
    { say: t("move.plank"), onPress: () => add("plank") },
  ];
  return html`
    <${Transport} player=${live} moments=${live.touched.value ? [] : scene.moments} note=${t("move.changed")}>
      <${Button} icon="undo" label=${t("move.undo")} off=${!live.undoable.value} onPress=${live.undo} />
      ${live.touched.value && html`<${Button} kind="quiet" icon="film" onPress=${() => live.asFilmed()}>${t("move.as_filmed")}<//>`}
    <//>
    <div class="move-foot">
      <p>${hint(scene)}</p>
      <${Menu} icon="plus" items=${things}>${t("move.add")}<//>
    </div>
  `;
}

/** The two courses from one start, one after the other or whichever one asks for. */
function Twice() {
  const its = /** @type {import("./move/open.js").Both} */ (both.value);
  const options = [
    { value: "live", say: t("move.here") },
    { value: "exact", say: t("move.engine") },
  ];
  return html`
    <${Transport} key=${which.value} player=${its[which.value]} note=${t("move.same_start")}>
      <${Segmented} label=${t("move.whose")} options=${options} value=${which.value} onChange=${turn} />
    <//>
  `;
}

/** One sentence about what one can do now. @param {import("../api.js").Scene} scene */
function hint(scene) {
  const { grab, live } = /** @type {import("./move/open.js").Open} */ (open.value);
  const finger = matchMedia("(pointer: coarse)").matches;
  if (grab.chosen.value && grab.free(grab.chosen.value)) return t(finger ? "move.chosen_finger" : "move.chosen");
  const driver = scene.things.find(({ role }) => role === "driver");
  if (live.touched.value && !live.begun.value && !grab.held.value && driver) return t("move.play_starts", { thing: say(driver.label) });
  return t(finger ? "move.hint_finger" : "move.hint");
}

/** Next to the stage. @param {Props} props */
export function Beside({ scene }) {
  const { grab, live } = open.value ?? {};
  if (!grab || !live) return null;
  const all = [...scene.things.map(({ id, label }) => ({ id, name: capital(say(label)) })), ...live.changes.value.added.map(({ id }) => ({ id, name: called(id) }))];
  const here = all.filter(({ id }) => !live.changes.value.things[id]?.gone);
  const chosen = here.find(({ id }) => id === grab.chosen.value);
  // On a phone the numbers lie over what is below the stage, so only a press brings them, not a pull
  if (chosen && !both.value && (grab.asked.value || !matchMedia("(width < 900px)").matches)) {
    return html`<${Numbers} key=${chosen.id} scene=${scene} id=${chosen.id} name=${chosen.name}><${Exact} scene=${scene} /><//>`;
  }
  if (both.value) return html`<${Panel} title=${t("move.twice")}><${Exact} scene=${scene} /><//>`;
  return html`
    <${Panel} title=${t("move.things")}>
      <ul class="move-things">
        ${here.map(({ id, name }) => html`<li key=${id}><${Button} kind="quiet" onPress=${() => grab.choose(id)}>${name}<//></li>`)}
      </ul>
      <p class="move-note">${t("move.same")}</p>
      <${Exact} scene=${scene} />
    <//>
  `;
}

/** @param {string} name */
const capital = (name) => name.charAt(0).toUpperCase() + name.slice(1);

/** What somebody put in is called by its kind and a number: ball_2. @param {string} id */
function called(id) {
  const [kind, number] = id.split("_");
  const name = { box: t("common.box"), ball: t("common.ball"), plank: t("move.plank") }[kind] ?? id;
  return number === "1" ? name : `${name} ${number}`;
}

