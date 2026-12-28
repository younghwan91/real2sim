// The numbers of one thing, in words and on sliders, and where each of them is from.

import { html } from "htm/preact";
import { useRef } from "preact/hooks";
import { say, t } from "../../state.js";
import { Button, Panel, Slider, toast } from "../../ui/parts.js";
import { lies, open, withThing } from "./open.js";

const SIZES = { low: 0.5, high: 2 }; // times the size in the film

/** @typedef {import("./open.js").Changes} Changes */
/** @typedef {import("./open.js").Open} Open */

/** `children` stand at the foot. @param {{scene: import("../../api.js").Scene, id: string, name: string, children?: any}} props */
export function Numbers({ scene, id, name, children }) {
  const { grab, live, picture } = /** @type {Open} */ (open.value);
  const sliding = useRef(false);
  const changes = live.changes.value;
  const close = () => grab.choose(null);
  const body = grab.body(id);
  if (!body) return null;
  if (body.role !== "dynamic") return html`<${Panel} title=${name} onClose=${close}><p>${t(body.role === "driver" ? "move.driven" : "move.still")}</p>${children}<//>`;
  /** All that happens while one slides is one step for undo. @param {(before: Changes) => Changes} how @param {boolean} ends */
  const change = (how, ends) => {
    live.change(how, !sliding.current);
    sliding.current = !ends;
  };
  const standUp = async () => {
    if (!(await grab.stand(id))) toast(t("move.no_room"));
  };
  const film = scene.things.find((thing) => thing.id === id);
  const own = picture.world.things.find((/** @type {any} */ thing) => thing.id === id) ?? body;
  const scale = changes.things[id]?.scale ?? 1;
  const weight = scene.numbers.find((number) => number.name === `/things/${id}:mass_kg`);
  const table = scene.numbers.filter((number) => number.name.startsWith("/pairs/") && names(number.name).join() === [body.surface, "support"].sort().join());
  return html`
    <${Panel} title=${name} onClose=${close}>
      <${Slider} label=${t("move.weight")} unit="kg" log value=${body.mass} was=${own.mass * scale ** 3} low=${own.mass / 10} high=${own.mass * 10}
        source=${film ? from(weight) : Source(t("move.alike"), t("move.alike_more"))}
        onInput=${(/** @type {number} */ to) => change((before) => withThing(before, id, { mass_kg: to }), false)}
        onChange=${(/** @type {number} */ to) => change((before) => withThing(before, id, { mass_kg: to }), true)} />
      ${table.map((number) => html`<${Pair} key=${number.name} number=${number} change=${change} />`)}
      <${Slider} label=${t("move.size")} unit="times" log value=${scale} was=${1} low=${SIZES.low} high=${SIZES.high}
        onInput=${(/** @type {number} */ to) => change((before) => withThing(before, id, { scale: to, mass_kg: undefined }), false)}
        onChange=${(/** @type {number} */ to) => change((before) => withThing(before, id, { scale: to, mass_kg: undefined }), true)} />
      <div class="acts">
        ${lies.value && html`<${Button} icon="lift" onPress=${standUp}>${t("move.stand")}<//>`}
        <${Button} icon="remove" onPress=${() => gone(id, name)}>${t("move.take_away")}<//>
      </div>
      <p class="move-note">${t("move.whole_kind")}</p>
      ${children}
    <//>
  `;
}

/** Where a number is from, in a word or two; the whole sentence for whoever asks. @param {import("../../api.js").Quantity | undefined} number */
function from(number) {
  if (number?.provenance === "truth") return Source(t("move.known"), t("move.known_more"));
  if (number?.provenance === "measured") return Source(t("move.measured"), t("move.measured_more"));
  return number?.tells ? Source(t("move.fitted"), t("move.fitted_more")) : Source(t("move.guessed"), t("move.guessed_more"));
}

/** @param {string} short @param {string} long */
const Source = (short, long) => html`<span title=${long}>${short}<span class="unseen">. ${long}</span></span>`;

/** @param {string} name of a parameter of two surfaces */
const names = (name) => name.replace(/^\/pairs\//, "").replace(/:.*$/, "").split("__");

/** A number that belongs to two kinds of things, not to one alone. @param {{number: import("../../api.js").Quantity, change: (how: (before: Changes) => Changes, ends: boolean) => void}} props */
function Pair({ number, change }) {
  const { live } = /** @type {Open} */ (open.value);
  const value = live.changes.value.numbers[number.name] ?? number.value;
  const log = number.factors;
  const share = log ? Math.log(value / number.low) / Math.log(number.high / number.low) : (value - number.low) / (number.high - number.low);
  const word = share < 1 / 3 ? say(number.ends[0]) : share > 2 / 3 ? say(number.ends[1]) : t("move.between");
  /** @param {number} to */
  const set = (to) => (/** @type {Changes} */ before) => ({ ...before, numbers: { ...before.numbers, [number.name]: to } });
  return html`
    <${Slider} label=${say(number.say)} exact=${number.of && say(number.of)} unit=${number.unit} log=${log} value=${value} was=${number.value} low=${number.low} high=${number.high} word=${word} ends=${number.ends.map(say)}
      source=${from(number)}
      onInput=${(/** @type {number} */ to) => change(set(to), false)} onChange=${(/** @type {number} */ to) => change(set(to), true)} />
  `;
}

/** @param {string} id @param {string} name */
function gone(id, name) {
  const { live, grab } = /** @type {Open} */ (open.peek());
  grab.choose(null);
  live.change((before) => withThing(before, id, { gone: true }));
  toast(t("move.taken_away", { thing: name }), { say: t("move.undo"), onPress: live.undo });
}
