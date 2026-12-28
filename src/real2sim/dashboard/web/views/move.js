// The scene live: take a thing, move it, let go, and physics goes on from there. The picture is stage/scene3d.js, the physics stage/live.js,
// the hand stage/grab.js.

import { effect, signal } from "@preact/signals";
import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { bring } from "../stage/bring.js";
import { Grab } from "../stage/grab.js";
import { Live } from "../stage/live.js";
import { added } from "../stage/model.js";
import { Orbit } from "../stage/orbit.js";
import { Scene3D } from "../stage/scene3d.js";
import { say, t } from "../state.js";
import { Button, Icon, Menu, Nothing, Panel, Slider, Tag, toast, Transport, Waiting } from "../ui/parts.js";

const LIBRARY = import.meta.resolve("@mujoco/mujoco");
const SIZES = { low: 0.5, high: 2 }; // times the size in the film
const LEANS = 0.35; // sine of the angle from which on a thing can be stood up again
const GAP = 0.02; // shares of the stage between a thing and its handles

/** @typedef {{scene: import("../api.js").Scene}} Props */
/** @typedef {import("../stage/model.js").Changes} Changes */
/** @typedef {{live: Live, picture: Scene3D, grab: Grab, orbit: Orbit}} Open */

/** What Stage, Under and Beside share: the scene that is open. */
const open = signal(/** @type {Open | null} */ (null));
const away = signal(false); // whether one looks from elsewhere than the film's camera
const lies = signal(false); // whether what is chosen fell over

/** @param {Changes} before @param {string} id @param {import("../stage/model.js").Change} its */
const withThing = (before, id, its) => ({ ...before, things: { ...before.things, [id]: { ...before.things[id], ...its } } });

/** Fills the stage. @param {Props} props */
export function Stage({ scene }) {
  const [trouble, setTrouble] = useState("");
  const stage = useRef(/** @type {any} */ (null));
  const grips = useRef(/** @type {any} */ (null));
  useEffect(() => {
    const over = new AbortController();
    if (scene.kind === "soft") setTrouble(t("move.bends"));
    else
      begin(stage.current, grips.current, `/api/scenes/${scene.id}`, scene.film.fps, over.signal).catch((error) => {
        if (over.signal.aborted) return;
        console.warn(error);
        setTrouble(t("move.no_3d"));
      });
    return () => {
      over.abort();
      open.value = null;
    };
  }, [scene.id]);
  const { grab, orbit } = open.value ?? {};
  const [chosen, pointed, held] = [grab?.chosen.value, grab?.pointed.value, grab?.held.value];
  const look = held ? "held" : pointed && grab?.free(pointed) ? "free" : "";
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
    ${!trouble && (scene.kind === "soft" ? html`<${Tag} is="live" />` : html`<span class="stage-tag">${t("move.live")}</span>`)}
    ${away.value && html`<div class="move-back"><${Button} kind="film" icon="film" onPress=${() => orbit?.back()}>${t("move.film_view")}<//></div>`}
  `;
}

/** @param {HTMLElement} stage @param {HTMLElement} grips @param {string} address @param {number} fps @param {AbortSignal} over */
async function begin(stage, grips, address, fps, over) {
  const read = async (/** @type {string} */ name) => (await bring(`${address}/${name}`, over)).json();
  const [world, ways] = await Promise.all([read("world.json"), read("model/drivers.json")]);
  const picture = await Scene3D.open(/** @type {HTMLCanvasElement} */ (stage.querySelector("canvas")), address, world, over);
  const live = new Live(LIBRARY, world, ways, fps, (now) => picture.show(now));
  const ends = [() => live.close(), () => picture.close()];
  const close = () => ends.forEach((end) => end());
  if (over.aborted) return close();
  over.addEventListener("abort", close);
  await live.ready;

  away.value = lies.value = false;
  const orbit = new Orbit(picture.film, picture.middle, (pose) => {
    picture.look(pose);
    away.value = !orbit.atHome;
  });
  const grab = new Grab(stage, picture, live, orbit);
  const fit = () => picture.resize(stage.clientWidth, stage.clientHeight, Math.min(devicePixelRatio, 2));
  const watch = new ResizeObserver(fit);
  watch.observe(stage);
  fit();
  ends.push(() => watch.disconnect());
  ends.push(effect(() => picture.follow(live.changes.value)));
  ends.push(effect(() => void (picture.marked = { chosen: grab.chosen.value, pointed: grab.pointed.value })));
  open.value = { live, picture, orbit, grab };

  const frame = (/** @type {number} */ at) => {
    if (over.aborted) return;
    live.tick(at);
    picture.draw();
    const chosen = grab.chosen.peek();
    if (chosen && picture.its[chosen]) {
      lies.value = !grab.carried && grab.leans(chosen) > LEANS;
      place(grips, picture.frame(chosen));
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

/** The handles stand above a thing and to its right, on the stage. @param {HTMLElement} grips @param {{left: number, right: number, top: number, below: number}} frame */
function place(grips, { left, right, top, below }) {
  const [lift, turn] = /** @type {HTMLElement[]} */ ([...grips.children]);
  const { clientWidth: width, clientHeight: height } = grips;
  /** @param {HTMLElement} grip @param {number} x @param {number} y */
  const put = (grip, x, y) => {
    const { offsetWidth, offsetHeight } = grip;
    const [most, lowest] = [width - offsetWidth, height - offsetHeight];
    grip.style.translate = `${Math.round(Math.min(most, Math.max(0, x)))}px ${Math.round(Math.min(lowest, Math.max(0, y)))}px`;
  };
  put(lift, ((left + right) / 2) * width - lift.offsetWidth / 2, (top - GAP) * height - lift.offsetHeight);
  put(turn, (right + GAP) * width, ((top + below) / 2) * height - turn.offsetHeight / 2);
}

/** Right below the stage. @param {Props} props */
export function Under({ scene }) {
  const { live, grab } = open.value ?? {};
  if (!live || !grab) return null;
  /** @param {"box" | "ball" | "plank"} kind */
  const add = (kind) => {
    const thing = added(kind, open.peek()?.picture.world, live.changes.peek(), places());
    live.change((before) => ({ ...before, added: [...before.added, thing] })).then(() => (grab.chosen.value = thing.id));
  };
  const things = [
    { say: t("common.box"), onPress: () => add("box") },
    { say: t("common.ball"), onPress: () => add("ball") },
    { say: t("move.plank"), onPress: () => add("plank") },
  ];
  return html`
    <${Transport} player=${live} moments=${live.touched.value ? [] : scene.moments}>
      <${Menu} icon="plus" items=${things}>${t("move.add")}<//>
      <${Button} icon="undo" off=${!live.undoable.value} onPress=${live.undo}>${t("move.undo")}<//>
      ${live.touched.value && html`<${Button} kind="quiet" icon="film" onPress=${() => live.asFilmed()}>${t("move.as_filmed")}<//>`}
    <//>
    <p class="move-hint">${hint(scene)}</p>
  `;
}

/** Where everything is now. */
function places() {
  return Object.values(open.peek()?.picture.its ?? {}).filter(({ thing }) => thing.visible).map(({ thing, wide }) => ({ x: thing.position.x, y: thing.position.y, wide }));
}

/** One sentence about what one can do now. @param {import("../api.js").Scene} scene */
function hint(scene) {
  const { grab, live } = /** @type {Open} */ (open.value);
  const finger = matchMedia("(pointer: coarse)").matches;
  if (grab.held.value) return t(finger ? "move.holding_finger" : "move.holding");
  if (grab.chosen.value && grab.free(grab.chosen.value)) return t(finger ? "move.chosen_finger" : "move.chosen");
  const driver = scene.things.find(({ role }) => role === "driver");
  if (live.touched.value && !live.begun.value && driver) return t("move.play_starts", { thing: say(driver.label) });
  return t(finger ? "move.hint_finger" : "move.hint");
}

/** Next to the stage. @param {Props} props */
export function Beside({ scene }) {
  const { grab, live } = open.value ?? {};
  if (!grab || !live) return null;
  const all = [...scene.things.map(({ id, label }) => ({ id, name: say(label) })), ...live.changes.value.added.map(({ id }) => ({ id, name: called(id) }))];
  const here = all.filter(({ id }) => !live.changes.value.things[id]?.gone);
  const chosen = here.find(({ id }) => id === grab.chosen.value);
  if (chosen) return html`<${Numbers} key=${chosen.id} scene=${scene} id=${chosen.id} name=${chosen.name} />`;
  return html`
    <${Panel} title=${t("move.things")}>
      <ul class="move-things">
        ${here.map(({ id, name }) => html`<li key=${id}><${Button} kind="quiet" onPress=${() => (grab.chosen.value = id)}>${name}<//></li>`)}
      </ul>
      <p class="move-hint">${t("move.same")}</p>
    <//>
  `;
}

/** What somebody put in is called by its kind and a number: ball_2. @param {string} id */
function called(id) {
  const [kind, number] = id.split("_");
  const name = { box: t("common.box"), ball: t("common.ball"), plank: t("move.plank") }[kind] ?? id;
  return number === "1" ? name : `${name} ${number}`;
}

/** The numbers of one thing, in words and on sliders. @param {Props & {id: string, name: string}} props */
function Numbers({ scene, id, name }) {
  const { grab, live, picture } = /** @type {Open} */ (open.value);
  const sliding = useRef(false);
  const changes = live.changes.value;
  const close = () => (grab.chosen.value = null);
  const body = grab.body(id);
  if (!body) return null;
  if (body.role !== "dynamic") return html`<${Panel} title=${name} onClose=${close}><p>${t("move.driven")}</p><//>`;
  /** All that happens while one slides is one step for undo. @param {(before: Changes) => Changes} how @param {boolean} ends */
  const change = (how, ends) => {
    live.change(how, !sliding.current);
    sliding.current = !ends;
  };
  const film = scene.things.find((thing) => thing.id === id);
  const own = picture.world.things.find((/** @type {any} */ thing) => thing.id === id) ?? body;
  const scale = changes.things[id]?.scale ?? 1;
  const weight = scene.numbers.find((number) => number.name === `/things/${id}:mass_kg`);
  const table = scene.numbers.filter((number) => number.name.startsWith("/pairs/") && names(number.name).join() === [body.surface, "support"].sort().join());
  return html`
    <${Panel} title=${name} onClose=${close}>
      <${Slider} label=${t("move.weight")} unit="kg" log value=${body.mass} was=${own.mass * scale ** 3} low=${own.mass / 10} high=${own.mass * 10}
        source=${weight && t(film ? "move.weight_guessed" : "move.own_choice")}
        onInput=${(/** @type {number} */ to) => change((before) => withThing(before, id, { mass_kg: to }), false)}
        onChange=${(/** @type {number} */ to) => change((before) => withThing(before, id, { mass_kg: to }), true)} />
      ${table.map((number) => html`<${Pair} key=${number.name} number=${number} change=${change} />`)}
      <${Slider} label=${t("move.size")} unit="×" log value=${scale} was=${1} low=${SIZES.low} high=${SIZES.high}
        onInput=${(/** @type {number} */ to) => change((before) => withThing(before, id, { scale: to, mass_kg: undefined }), false)}
        onChange=${(/** @type {number} */ to) => change((before) => withThing(before, id, { scale: to, mass_kg: undefined }), true)} />
      <div class="acts">
        ${lies.value && html`<${Button} icon="lift" onPress=${() => grab.stand(id)}>${t("move.stand")}<//>`}
        <${Button} icon="remove" onPress=${() => gone(id, name)}>${t("move.take_away")}<//>
      </div>
    <//>
  `;
}

/** @param {string} name of a parameter of two surfaces */
const names = (name) => name.replace(/^\/pairs\//, "").replace(/:.*$/, "").split("__");

/** A number that belongs to two kinds of things, not to one alone. @param {{number: import("../api.js").Quantity, change: (how: (before: Changes) => Changes, ends: boolean) => void}} props */
function Pair({ number, change }) {
  const { live } = /** @type {Open} */ (open.value);
  const value = live.changes.value.numbers[number.name] ?? number.value;
  const log = number.kind === "friction";
  const share = log ? Math.log(value / number.low) / Math.log(number.high / number.low) : (value - number.low) / (number.high - number.low);
  const word = share < 1 / 3 ? say(number.ends[0]) : share > 2 / 3 ? say(number.ends[1]) : t("move.between");
  /** @param {number} to */
  const set = (to) => (/** @type {Changes} */ before) => ({ ...before, numbers: { ...before.numbers, [number.name]: to } });
  return html`
    <${Slider} label=${say(number.say)} exact=${number.of && say(number.of)} log=${log} value=${value} was=${number.value} low=${number.low} high=${number.high} word=${word}
      source=${number.provenance === "truth" ? t("move.known") : number.tells ? t("move.fitted") : t("move.guessed")}
      onInput=${(/** @type {number} */ to) => change(set(to), false)} onChange=${(/** @type {number} */ to) => change(set(to), true)} />
  `;
}

/** @param {string} id @param {string} name */
function gone(id, name) {
  const { live, grab } = /** @type {Open} */ (open.peek());
  grab.chosen.value = null;
  live.change((before) => withThing(before, id, { gone: true }));
  toast(t("move.taken_away", { thing: name }), { say: t("move.undo"), onPress: live.undo });
}
