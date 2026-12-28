import { html } from "htm/preact";
import { Button } from "./button.js";

/** @typedef {{id: string, name: string, kind: string}} Thing `kind` is the same for things that behave alike, such as their `surface` */

/** Many things to choose from. Those of one kind stand together under what their names have in common, and each says only what is its own: under
 * "wooden block" purple, blue, green. What is the only one of its kind comes last, by its whole name.
 * @param {{things: Thing[], onChoose: (id: string) => void}} props */
export function Things({ things, onChoose }) {
  return html`
    <ul class="things">
      ${sorted(things).map(({ common, members }) => html`
        <li key=${members[0].id}>
          ${common && html`<h3>${common} <small>${members.length}</small></h3>`}
          <div class="chips">
            ${members.map(({ id, name, own }) => html`<${Button} key=${id} label=${name} onPress=${() => onChoose(id)}>${own}<//>`)}
          </div>
        </li>
      `)}
    </ul>
  `;
}

/** @param {Thing[]} things @returns {{common: string, members: (Thing & {own: string})[]}[]} */
export function sorted(things) {
  const kinds = [...Map.groupBy(things, ({ kind }) => kind).values()];
  const several = kinds.filter((alike) => alike.length > 1);
  const single = kinds.filter((alike) => alike.length === 1).flat();
  return [...several.map((alike) => shared(alike)), ...(single.length ? [{ common: "", members: single.map((one) => ({ ...one, own: one.name })) }] : [])];
}

/** The last words that all names have in common, and what is left of each: at least one word. @param {Thing[]} alike */
function shared(alike) {
  const names = alike.map(({ name }) => name.split(" "));
  const most = Math.min(...names.map((words) => words.length)) - 1;
  let count = 0;
  while (count < most && names.every((words) => words.at(-1 - count) === names[0].at(-1 - count))) count++;
  const end = names[0].length - count;
  return { common: names[0].slice(end).join(" "), members: alike.map((one, i) => ({ ...one, own: names[i].slice(0, names[i].length - count).join(" ") })) };
}
