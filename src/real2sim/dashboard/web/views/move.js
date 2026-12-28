// The scene live: take a thing, move it, let go, and physics goes on from there. What is open stands in move/open.js.

import { html } from "htm/preact";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { added } from "../stage/model.js";
import { onLine } from "../stage/moments.js";
import { capital, say, t } from "../state.js";
import { amount, Button, Icon, Menu, Nothing, Panel, Segmented, Tag, Things, Transport, Waiting } from "../ui/parts.js";
import { Exact, turn } from "./move/exact.js";
import { Numbers } from "./move/numbers.js";
import { away, begin, both, compare, drift, open, which } from "./move/open.js";

const TELLS_M = 1e-3; // a difference that is worth a word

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
    if (scene.kind !== "soft") compare(scene.id, over.signal).catch(console.warn); // without it nothing but a note is missing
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
    <div ref=${grips} class=${!chosen || !grab?.free(chosen) || held === "table" ? "move-grips idle" : "move-grips"} onKeyDown=${key}>
      <button type="button" class="move-grip" aria-label=${t("move.lift")} title=${t("move.lift")} aria-keyshortcuts="PageUp PageDown" ...${grab?.handle("upright")}><${Icon} name="lift" /></button>
      <button type="button" class="move-grip" aria-label=${t("move.turn")} title=${t("move.turn")} aria-keyshortcuts="Q E" ...${grab?.handle("turn")}><${Icon} name="turn" /></button>
    </div>
    ${trouble ? html`<${Nothing} title=${trouble} />` : !open.value && html`<${Waiting} what=${t("move.opening")} />`}
    ${!trouble && html`<${Tag} is=${both.value && which.value === "exact" ? "exact" : scene.kind === "soft" ? "live" : "here"} />`}
    ${grab && !both.value && html`<${Hint} scene=${scene} held=${Boolean(held)} />`}
    ${away.value && html`<div class="move-back"><${Button} kind="film" icon="film" onPress=${() => orbit?.back()}>${t("move.film_view")}<//></div>`}
  `;
}

/** Right below the stage. @param {Props} props */
export function Under({ scene }) {
  const { live, grab, picture } = open.value ?? {};
  const moments = useMemo(() => (picture ? onLine(scene.moments, picture.world.t0, picture.world.seconds) : []), [scene, picture]);
  if (!live || !grab || !picture) return null;
  if (both.value) return html`<${Twice} />`;
  /** @param {import("../stage/model.js").New} kind */
  const add = (kind) => {
    const taken = Object.values(picture.its).filter(({ thing }) => thing.visible).map(({ thing, wide }) => ({ x: thing.position.x, y: thing.position.y, wide }));
    const thing = added(kind, picture.world, live.changes.peek(), taken, picture.seenPlaces(), (at, wide, high) => picture.clear(at, wide, high));
    live.change((before) => ({ ...before, added: [...before.added, thing] })).then(() => (grab.chosen.value = thing.id));
  };
  const things = [
    { say: t("common.box"), onPress: () => add("box") },
    { say: t("common.ball"), onPress: () => add("ball") },
    { say: t("common.can"), onPress: () => add("can") },
    { say: t("move.plank"), onPress: () => add("plank") },
  ];
  const later = live.later.value;
  return html`
    <${Transport} player=${live} moments=${moments} note=${later ? t("move.later") : live.touched.value ? t("move.changed") : ""}
      undo=${html`<${Button} icon="undo" label=${t("move.undo")} off=${!live.undoable.value} onPress=${live.undo} />`}>
      ${later && html`<${Button} kind="quiet" onPress=${() => live.change(() => later)}>${t("move.from_here")}<//>`}
      ${live.touched.value && html`<${Button} kind="quiet" icon="film" onPress=${() => live.asFilmed()}>${t("move.as_filmed")}<//>`}
      <div class="move-add"><${Menu} icon="plus" items=${things}>${t("move.add")}<//></div>
    <//>
    <p class="move-foot">${hint(scene) ?? chosen() ?? first()}</p>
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

/** On the stage, below left: what letting go does, and before that what one can do here. On a phone only the first: there is no room for more.
 * @param {{scene: import("../api.js").Scene, held: boolean}} props */
function Hint({ scene, held }) {
  const said = held ? t(finger() ? "move.holding_finger" : "move.holding") : hint(scene);
  return said && html`<span class="stage-tag move-hint ${held ? "held" : ""}">${said}</span>`;
}

const finger = () => matchMedia("(pointer: coarse)").matches;
const first = () => t(finger() ? "move.hint_finger" : "move.hint");

/** What one can do now, as long as somebody may not know it. @param {import("../api.js").Scene} scene */
function hint(scene) {
  const { grab, live } = /** @type {import("./move/open.js").Open} */ (open.value);
  if (!live.touched.value && !grab.chosen.value) return first();
  const driver = scene.things.find(({ role }) => role === "driver");
  return live.touched.value && !live.begun.value && driver ? t("move.play_starts", { thing: say(driver.label) }) : null;
}

/** What one can do with the thing that is chosen. */
function chosen() {
  const { grab } = /** @type {import("./move/open.js").Open} */ (open.value);
  return grab.chosen.value && grab.free(grab.chosen.value) ? t(finger() ? "move.chosen_finger" : "move.chosen") : null;
}

/** Next to the stage. @param {Props} props */
export function Beside({ scene }) {
  const { grab, live } = open.value ?? {};
  if (!grab || !live) return null;
  // Of one kind is what touches alike and is called alike: a plank is no block, though it is made of the same wood
  const surface = Object.fromEntries(grab.picture.world.things.map((/** @type {import("../stage/model.js").Body} */ thing) => [thing.id, thing.surface]));
  const own = scene.things.map(({ id, label }) => ({ id, name: capital(say(label)), kind: `${surface[id]} ${say(label).split(" ").at(-1)}` }));
  const all = [...own, ...live.changes.value.added.map(({ id }) => ({ id, name: called(id), kind: id.split("_")[0] }))];
  const here = all.filter(({ id }) => !live.changes.value.things[id]?.gone);
  /** @param {string} id */
  const choose = (id) => {
    grab.choose(id);
    if (matchMedia("(width < 900px)").matches) scrollTo({ top: 0, behavior: "smooth" }); // on a phone the list is far below the stage
  };
  const chosen = here.find(({ id }) => id === grab.chosen.value);
  // On a phone the numbers lie over what is below the stage, so only a press brings them, not a pull
  if (chosen && !both.value && (grab.asked.value || !matchMedia("(width < 900px)").matches)) {
    return html`<${Numbers} key=${chosen.id} scene=${scene} id=${chosen.id} name=${chosen.name}><${Exact} scene=${scene} /><//>`;
  }
  if (both.value) return html`<${Panel} title=${t("move.twice")}><${Exact} scene=${scene} /><//>`;
  return html`
    <${Panel} title=${t("move.things")}>
      <${Things} things=${here} onChoose=${choose} />
      <p class="move-note">${t("move.same")}</p>
      ${drift.value !== null && drift.value > TELLS_M && html`<p class="move-note">${t("lab.drift", { far: amount(drift.value, "m") })}</p>`}
      <${Exact} scene=${scene} />
    <//>
  `;
}

/** What somebody put in is called by its kind and a number: ball_2. @param {string} id */
function called(id) {
  const [kind, number] = id.split("_");
  const name = { box: t("common.box"), ball: t("common.ball"), plank: t("move.plank"), can: t("common.can") }[kind] ?? id;
  return number === "1" ? name : `${name} ${number}`;
}

