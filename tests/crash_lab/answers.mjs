// What the page's own small model says, for test_crash_lab_page.py: node answers.mjs <web> <data> <settings as JSON>

import { readFile } from "node:fs/promises";

const [web, data, asked] = process.argv.slice(2);
const { read, summed } = await import(`${web}/pack.js`);
const { Run, Small } = await import(`${web}/model.js`);
const lab = JSON.parse(await readFile(`${data}/lab.json`, "utf8"));
const file = async (/** @type {string} */ name) => read(new Blob([await readFile(`${data}/${name}`)]).stream());

const { arrays } = await file("runs.bin");
const own = (/** @type {string} */ run) => Object.fromEntries(Object.entries(arrays).filter(([key]) => key.startsWith(`${run}/`)).map(([key, values]) => [key.slice(run.length + 1), values]));
const small = new Small(lab.runs.map((/** @type {any} */ run) => new Run(run, own(run.name), lab.curves_hz)), lab.reach);
const answers = JSON.parse(asked).map((/** @type {any} */ setting) => {
  const crash = small.at(setting);
  const times = [0, 0.01, 0.03, crash.stopped, crash.stopped + 0.02, crash.rests];
  return {
    top: crash.top,
    stopped: crash.stopped,
    far: crash.far,
    beyond: crash.beyond,
    computed: crash.computed?.name ?? null,
    blind: crash.blind,
    split: crash.split,
    numbers: crash.numbers(),
    terms: times.map((t) => Object.fromEntries(crash.terms(t).map(({ run, row, weight }) => [`${run},${row}`, weight]))),
    decel: times.map((t) => crash.value("decel", t)),
    cabin: times.map((t) => [...crash.cabin(t)]),
  };
});

const { head, arrays: mesh } = await file(lab.pieces[0].file);
const { arrays: moves } = await file(`run-${lab.runs[0].name}-${lab.pieces[0].name}.bin`);
const rest = summed(mesh.rest, head.vertices);
const knots = summed(moves.knots, lab.runs[0].rows);
/** Where the corners of a face are at rest, m; its first corner is told as steps, the others are counted from it. @param {number} face */
function corners(face) {
  const [low, high] = head.box;
  const first = mesh.face.subarray(0, face + 1).reduce((sum, step) => sum + step, 0);
  return [0, 1, 2, 3].map((k) => first + (k ? mesh.face[k * head.faces + face] : 0)).map((v) => low.map((from, axis) => from + (rest[axis * head.vertices + v] / 65535) * (high[axis] - from)));
}
const gone = { corners: [...moves.gone].map(corners), ways: [...moves.gone_way] };
console.log(JSON.stringify({ answers, gone, rest: [...rest.slice(0, 5)], knots: [...knots.slice(0, 2 * lab.runs[0].rows)], vertices: head.vertices, faces: head.faces }));
