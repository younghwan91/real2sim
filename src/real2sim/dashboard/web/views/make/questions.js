// The questions about a film, one component each. Every one comes with its guess filled in, shows on the stage what it is about, and gives its answer to
// the server when somebody goes on. How they are called and what was said in one line stands beside them.

import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { say, t, useAnswer } from "../../state.js";
import { Button, Chips, Icon, Note, NumberField, Segmented, TextField, Timeline, toast } from "../../ui/parts.js";
import { signal } from "@preact/signals";
import { Picture } from "./picture.js";

/** @typedef {import("./draft.js").Draft} Draft */
/** @typedef {import("./draft.js").Question} Question */
/** @typedef {import("./draft.js").Thing} Thing */
/** @typedef {import("./picture.js").Drawing} Drawing */
/** @typedef {{id: string, role?: string, pieces?: string[], box?: number[]}} Entry one of the list of things, as the server takes it */
/** @typedef {{its: Draft, question: Question, tell: import("./draft.js").Tell, onward: (now: Draft) => void, mode: any, setMode: (mode: any) => void}} Props */

const CM = 100;
const LONGEST_CM = 300;
const FIRST_CHIPS = 6;
const FEW = 3;
const MANY = 12;

/** What the page can offer, the same for every film. */
const useOffers = () => useAnswer("drafts").value?.offers;

/** @param {{off?: boolean, onNext: () => void, say?: string}} props */
const Next = ({ off = false, onNext, say: word }) => html`<${Button} kind="main" off=${off} onPress=${onNext}>${word ?? t("make.next")}<//>`;

/** The first few of many choices, with the chosen one, until somebody asks for the others.
 * @param {{label: string, options: {id: string, say: import("../../api.js").Say}[], value: string, onChange: (value: string) => void}} props */
function Few({ label, options, value, onChange }) {
  const [all, showAll] = useState(false);
  const shown = options.filter((one, i) => all || i < FEW || one.id === value);
  return html`
    <div class="make-few">
      <${Chips} label=${label} value=${value} onChange=${onChange} options=${shown.map((one) => ({ value: one.id, say: say(one.say) }))} />
      ${!all && html`<${Button} kind="quiet" icon="down" onPress=${() => showAll(true)}>${t("make.more")}<//>`}
    </div>
  `;
}

/** What is asked, how to answer it, and what stands in the way with the answer so far. @param {{its: Draft, question?: Question, ask: string, children?: any}} props */
function Head({ its, question, ask, children }) {
  const [kind] = question?.id.split(".") ?? [];
  const ways = its.obstacles.filter((one) => one.ask === kind && (!question?.things || !one.things.length || one.things.some((id) => question.things?.includes(id))));
  return html`
    <h2>${ask}</h2>
    ${children && html`<p>${children}</p>`}
    ${ways.map((one) => html`<${Note} key=${one.code} kind="warn"><p><strong>${say(one.say)}</strong></p><p>${say(one.next)}</p><//>`)}
  `;
}

/** Many things are easier to go through by their kinds. @param {Thing[]} things */
const alikeTogether = (things) => (things.length > MANY ? [...Map.groupBy(things, (thing) => thing.like).values()].flat() : things);

/** Of a name that also stands in the middle of a sentence. @param {string} name */
const capital = (name) => name.charAt(0).toUpperCase() + name.slice(1);

/** @param {Draft} its @param {string[]} ids */
const thingsOf = (its, ids) => its.things.filter((thing) => ids.includes(thing.id));

/** @param {{things: Thing[]}} props */
const Cuts = ({ things }) => html`<div class="make-cuts">${things.map((thing) => html`<img key=${thing.id} src=${thing.picture} alt=${say(thing.called)} />`)}</div>`;

// --- which of these are things? --------------------------------------------------------------------

/** Tap what is wrong, then say what is wrong with it. @param {Props} props */
function Things({ its, question, tell, onward, mode, setMode }) {
  const chosen = mode?.chosen ?? [];
  const drawing = /** @type {Drawing | undefined} */ (mode?.drawing);
  const picked = thingsOf(its, chosen);
  const list = its.things.map(({ id, pieces, box, role }) => /** @type {Entry} */ (pieces.length ? { id, pieces, role } : { id, box, role }));
  /** @param {string[]} [now] */
  const choose = (now = []) => setMode({ chosen: now });
  /** @param {Entry[]} next @param {string} [done] what a strip at the foot says, with the way back */
  const change = async (next, done) => {
    if (await tell({ things: { list: next } })) {
      choose();
      if (done) toast(done, { say: t("move.undo"), onPress: () => tell({ things: { list } }) });
    }
  };
  const takeAway = () => change(list.filter(({ id }) => !chosen.includes(id)), t("make.taken_away"));
  const join = () => {
    const [first, ...others] = list.filter(({ id }) => chosen.includes(id));
    const one = { id: first.id, role: first.role, pieces: [first, ...others].flatMap((entry) => entry.pieces ?? []) };
    change(list.flatMap((entry) => (entry.id === first.id ? [one] : chosen.includes(entry.id) ? [] : [entry])), t("make.joined"));
  };
  /** @param {string} role */
  const act = (role) => tell({ things: { list: list.map((entry) => (chosen.includes(entry.id) ? { ...entry, role } : entry)) } });
  const begin = () => {
    const [width, height] = its.film.size;
    setMode({ drawing: { kind: "box", from: [Math.round(width * 0.4), Math.round(height * 0.35)], to: [Math.round(width * 0.6), Math.round(height * 0.65)] } });
  };
  const add = async () => {
    if (!drawing) return;
    const number = 1 + Math.max(0, ...its.things.map(({ id }) => Number(id.match(/^own_(\d+)$/)?.[1] ?? 0)));
    if (await tell({ things: { list: [...list, { id: `own_${number}`, box: [...drawing.from, ...drawing.to] }] } })) choose([`own_${number}`]);
  };
  /** @param {string} id */
  const toggle = (id) => choose(chosen.includes(id) ? chosen.filter((/** @type {string} */ other) => other !== id) : [...chosen, id]);

  if (drawing)
    return html`
      <${Head} its=${its} ask=${t("make.draw_box")}>${t("make.draw_box_how")}<//>
      <div class="acts"><${Button} onPress=${() => choose()}>${t("common.cancel")}<//><${Button} kind="main" onPress=${add}>${t("make.box_done")}<//></div>
    `;
  const mixed = its.things.filter((thing) => thing.many_colours);
  const cut = its.things.filter((thing) => thing.cut_off);
  return html`
    <${Head} its=${its} question=${question} ask=${its.things.length ? t("make.are_these") : t("make.none_found")}>${its.things.length ? t("make.are_these_how") : t("make.none_found_how")}<//>
    ${its.example && html`<${Note}>${t("make.example_answers")}<//>`}
    <div class=${its.things.length > MANY ? "make-things many" : "make-things"}>
      ${alikeTogether(its.things).map((thing) => html`
        <button type="button" key=${thing.id} aria-pressed=${chosen.includes(thing.id)} onClick=${() => toggle(thing.id)}>
          <img src=${thing.picture} alt="" /><span>${thing.role === "driver" ? t("make.moves_itself") : say(thing.called)}</span>
        </button>
      `)}
      <button type="button" class="make-add" onClick=${begin}><${Icon} name="plus" /><span>${t("make.add")}</span></button>
    </div>
    ${chosen.length > 0 && html`
      <div class="make-chosen">
        ${picked.length === 1 && html`
          <h3>${t("make.what_does_it")}</h3>
          <${Chips} label=${t("make.what_does_it")} value=${picked[0].role} onChange=${act} options=${[
            { value: "dynamic", say: t("make.is_pushed") }, { value: "driver", say: t("make.pushes") }, { value: "static", say: t("make.stands") },
          ]} />
        `}
        <div class="acts">
          ${chosen.length > 1 && picked.every((thing) => thing.pieces.length) && html`<${Button} onPress=${join}>${t("make.one_thing")}<//>`}
          <${Button} icon="remove" onPress=${takeAway}>${t("make.no_thing")}<//>
        </div>
      </div>
    `}
    ${mixed.length > 0 && html`<${Note} kind="warn">${t("make.many_colours")}<//>`}
    ${cut.length > 0 && html`<${Note} kind="warn">${t("make.cut_off")}<//>`}
    ${its.aside.length > 0 && html`
      <div class="make-aside">
        <p>${t("make.left_out")}</p>
        <div class="make-things small">
          ${its.aside.map((piece) => html`
            <button type="button" key=${piece.id} aria-label=${t("make.bring_back")} title=${t("make.bring_back")} onClick=${() => change([...list, { id: piece.id }])}><img src=${piece.picture} alt="" /></button>
          `)}
        </div>
      </div>
    `}
    ${its.things.length > 0 && !chosen.length && html`
      <div class="acts"><${Next} say=${t("make.yes_these", { n: its.things.length })} onNext=${async () => { const now = await tell({ things: { right: true } }); if (now) onward(now); }} /></div>
    `}
  `;
}

// --- what is this? ---------------------------------------------------------------------------------

/** @param {Props} props */
function What({ its, question, tell, onward }) {
  const offers = useOffers();
  const [answer, setAnswer] = useState(question.answer);
  const its_things = thingsOf(its, question.things ?? []);
  const names = question.names ?? [];
  const known = names.find((name) => name.name.en === answer.name);
  const [own, setOwn] = useState(question.answered && !known);
  const itself = !own && offers && !offers.materials.some((/** @type {any} */ one) => one.id === answer.material); // a tennis ball is made of tennis ball
  const next = async () => {
    const now = await tell({ what: { of: question.things?.[0], ...answer } });
    if (now) onward(now);
  };
  const split = () => tell({ like: Object.fromEntries(its_things.map(({ id }) => [id, id])) });
  /** @param {string} name */
  const pick = (name) => {
    const one = names.find((other) => other.name.en === name);
    setOwn(!one);
    setAnswer(one ? { name, material: one.material, shape: one.shape } : { ...answer, name: "" });
  };
  return html`
    <${Head} its=${its} question=${question} ask=${QUESTIONS.what.title(question)} />
    <${Cuts} things=${its_things} />
    ${its_things.length > 1 && html`<p class="make-alike"><span>${t("make.alike", { n: its_things.length })}</span><${Button} kind="quiet" onPress=${split}>${t("make.not_alike")}<//></p>`}
    <${Chips} label=${QUESTIONS.what.title(question)} value=${own ? OTHER : answer.name} onChange=${pick}
      options=${[...names.filter((name, i) => i < FIRST_CHIPS || name === known).map((name) => ({ value: name.name.en, say: capital(say(name.name)) })), { value: OTHER, say: t("make.something_else") }]} />
    ${own && html`
      <${TextField} label=${t("make.its_name")} value=${answer.name} most=${40} suggest=${offers?.names.map((/** @type {any} */ name) => say(name.name))}
        onChange=${(/** @type {string} */ name) => setAnswer({ ...answer, name })} />
      <h3>${t("make.shape")}</h3>
      <${Chips} label=${t("make.shape")} value=${answer.shape} onChange=${(/** @type {string} */ shape) => setAnswer({ ...answer, shape })} options=${[
        { value: "box", say: t("common.box") }, { value: "sphere", say: t("common.ball") }, { value: "cylinder", say: t("common.can") },
      ]} />
    `}
    ${!itself && html`
      <h3>${t("make.made_of")}</h3>
      <${Few} label=${t("make.made_of")} value=${answer.material} options=${offers?.materials ?? []} onChange=${(/** @type {string} */ material) => setAnswer({ ...answer, material })} />
    `}
    <div class="acts"><${Next} off=${!answer.name} onNext=${next} /></div>
  `;
}
const OTHER = "*";

// --- how large is it? ------------------------------------------------------------------------------

/** @param {Props} props */
function Size({ its, question, tell, onward, mode, setMode }) {
  const offers = useOffers();
  const shape = its.questions.find((one) => one.id === question.id.replace("size.", "what."))?.answer.shape ?? "box";
  const words = EDGES[shape];
  const [edges, setEdges] = useState(() => sorted(question.answer?.size_m ?? words.map(() => null)));
  const drawing = /** @type {Drawing | undefined} */ (mode?.drawing);
  const [length, setLength] = useState(/** @type {number | null} */ (its.line?.length_m ?? null));
  const [lit, light] = useState(-1); // the edge whose field has the focus
  const whole = edges.length === words.length && edges.every((edge) => edge !== null);
  useEffect(() => {
    if (question.answer) setEdges(sorted(question.answer.size_m)); // the line has given a first size
  }, [JSON.stringify(question.answer)]);
  const next = async () => {
    const now = await tell({ size: { of: question.things?.[0], size_m: edges.toReversed() } });
    if (now) onward(now);
  };
  const begin = () => {
    const [width, height] = its.film.size;
    const line = its.line ?? { from: [Math.round(width * 0.35), Math.round(height * 0.8)], to: [Math.round(width * 0.65), Math.round(height * 0.8)] };
    setMode({ drawing: { kind: "line", from: line.from, to: line.to } });
  };
  const measure = async () => {
    if (drawing && length && (await tell({ line: { from: drawing.from, to: drawing.to, length_m: length } }))) setMode(null);
  };
  if (drawing)
    return html`
      <${Head} its=${its} ask=${t("make.draw_line")}>${t("make.draw_line_how")}<//>
      <${Chips} label=${t("make.how_long")} value=${length} onChange=${setLength}
        options=${(offers?.lengths ?? []).map((/** @type {any} */ one) => ({ value: one.length_m, say: say(one.say) }))} />
      <p class="make-edge"><span>${t("make.how_long")}</span><${NumberField} label=${t("make.how_long")} value=${length && length * CM} low=${0.1} high=${LONGEST_CM} unit="cm" by=${0.1} onChange=${(/** @type {number} */ cm) => setLength(cm / CM)} /></p>
      <div class="acts"><${Button} onPress=${() => setMode(null)}>${t("common.cancel")}<//><${Button} kind="main" off=${!length} onPress=${measure}>${t("make.line_done")}<//></div>
    `;
  return html`
    <${Head} its=${its} question=${question} ask=${QUESTIONS.size.title(question)}>${!its.example && t("make.size_how")}<//>
    <${Edges} shape=${shape} lit=${lit} />
    ${words.map((word, i) => html`
      <p class="make-edge" key=${word} onFocusCapture=${() => light(i)} onBlurCapture=${() => light(-1)}>
        <span>${t(word)}</span>
        <${NumberField} label=${t(word)} value=${edges[i] && edges[i] * CM} low=${0.1} high=${LONGEST_CM} unit="cm" by=${0.1}
          onChange=${(/** @type {number} */ cm) => setEdges(edges.map((edge, k) => (k === i ? Number((cm / CM).toPrecision(4)) : edge)))} />
      </p>
    `)}
    ${question.answer?.by === "known" && html`<p><small>${t("make.size_known")}</small></p>`}
    ${question.answer?.by === "same" && html`<p><small>${t("make.size_same")}</small></p>`}
    ${question.answer?.by === "example" && html`<p><small>${t("make.size_example")}</small></p>`}
    ${question.answer?.by === "line" && html`<${Note} kind="warn">${t("make.size_guessed")}<//>`}
    ${(question.sizes?.length ?? 0) > 0 && html`
      <h3>${t("make.as_large_as")}</h3>
      <${Chips} label=${t("make.as_large_as")} value=${JSON.stringify(edges.toReversed())} onChange=${(/** @type {string} */ size) => setEdges(sorted(JSON.parse(size)))}
        options=${question.sizes?.slice(0, 4).map((one) => ({ value: JSON.stringify(sorted(one.size_m).toReversed()), say: say(one.name) }))} />
    `}
    <div class="acts">
      <${Next} off=${!whole} onNext=${next} />
      <${Button} kind="quiet" icon="ruler" onPress=${begin}>${t("make.no_ruler")}<//>
    </div>
  `;
}

/** Which edge is meant, drawn on a box, a can or a ball, in the order of the fields. @param {{shape: string, lit: number}} props */
function Edges({ shape, lit }) {
  const { body, edges } = DRAWN[shape];
  return html`
    <svg class="make-edges" viewBox="0 0 120 92" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
      <path d=${body} />
      ${edges.map((edge, i) => html`<path key=${edge} class=${i === lit ? "lit" : ""} d=${edge} />`)}
    </svg>
  `;
}
const DRAWN = /** @type {Record<string, {body: string, edges: string[]}>} */ ({
  box: { body: "M44 24v58l13 6V30zM57 30l22-9v58l-22 9M44 24l22-9 13 6", edges: ["M57 30v58", "M57 88l22-9", "M44 82l13 6"] },
  cylinder: { body: "M36 18c0 11 48 11 48 0s-48-11-48 0v56c0 11 48 11 48 0V18", edges: ["M84 18v56", "M36 18h48"] },
  sphere: { body: "M60 12a34 34 0 1 0 0 68 34 34 0 0 0 0-68", edges: ["M26 46h68"] },
});
const EDGES = /** @type {Record<string, string[]>} */ ({ box: ["make.long_edge", "make.middle_edge", "make.short_edge"], cylinder: ["make.length", "make.across"], sphere: ["make.across"] });

/** The longest first, as they are asked. @param {any[]} edges */
const sorted = (edges) => (edges.includes(null) ? edges : [...edges].sort((a, b) => b - a));

// --- what sets it going, what it stands on, when ----------------------------------------------------

/** @param {Props} props */
function Starter({ its, question, tell, onward }) {
  const offers = useOffers();
  const [answer, setAnswer] = useState(question.answer);
  const next = async () => {
    const now = await tell({ starter: answer });
    if (now) onward(now);
  };
  return html`
    <${Head} its=${its} question=${question} ask=${t("make.what_pushes")} />
    <${Cuts} things=${its.things.filter((thing) => thing.role === "driver")} />
    <${Chips} label=${t("make.what_pushes")} value=${answer.kind} onChange=${(/** @type {string} */ kind) => setAnswer({ ...answer, kind })}
      options=${(offers?.starters ?? []).map((/** @type {any} */ one) => ({ value: one.id, say: say(one.say) }))} />
    <h3>${t("make.made_of")}</h3>
    <${Few} label=${t("make.made_of")} value=${answer.material} options=${offers?.materials ?? []} onChange=${(/** @type {string} */ material) => setAnswer({ ...answer, material })} />
    <div class="acts"><${Next} onNext=${next} /></div>
  `;
}

/** @param {Props} props */
function Ground({ its, question, tell, onward }) {
  const offers = useOffers();
  const [answer, setAnswer] = useState(question.answer);
  const next = async () => {
    const now = await tell({ ground: answer });
    if (now) onward(now);
  };
  return html`
    <${Head} its=${its} question=${question} ask=${t("make.stand_on")} />
    <${Few} label=${t("make.stand_on")} value=${answer.material} options=${offers?.grounds ?? []} onChange=${(/** @type {string} */ material) => setAnswer({ ...answer, material })} />
    ${its.ground.wall && html`
      <h3>${t("make.wall")}</h3>
      <${Segmented} label=${t("make.wall")} value=${answer.wall} onChange=${(/** @type {boolean} */ wall) => setAnswer({ ...answer, wall })}
        options=${[{ value: true, say: t("make.wall_yes") }, { value: false, say: t("make.wall_no") }]} />
    `}
    <div class="acts"><${Next} onNext=${next} /></div>
  `;
}

const clock = signal(0); // seconds of the used part, while somebody looks for a moment

/** Two moments, found on the film itself. @param {Props} props */
function When({ its, question, tell, onward }) {
  const { fps, count } = its.film;
  const [marks, setMarks] = useState(its.when);
  const now = Math.round(clock.value * fps);
  const right = marks.still !== null && marks.rest !== null && marks.still < marks.rest;
  const next = async () => {
    const after = await tell({ when: marks });
    if (after) onward(after);
  };
  const seconds = (/** @type {number | null} */ frame) => (frame === null ? "" : t("unit.s", { n: (frame / fps).toFixed(1) }));
  return html`
    <${Head} its=${its} question=${question} ask=${t("make.when")}>${t("make.when_how")}<//>
    <${Timeline} at=${clock} seconds=${(count - 1) / fps} fps=${fps} onSeek=${(/** @type {number} */ to) => (clock.value = to)} />
    <p class="make-edge"><span>${t("make.when_begins")}</span><b>${seconds(marks.still)}</b><${Button} onPress=${() => setMarks({ ...marks, still: Math.max(now, 1) })}>${t("make.here")}<//></p>
    <p class="make-edge"><span>${t("make.when_rests")}</span><b>${seconds(marks.rest)}</b><${Button} onPress=${() => setMarks({ ...marks, rest: now })}>${t("make.here")}<//></p>
    <div class="acts"><${Next} off=${!right} onNext=${next} /></div>
  `;
}

/** The used part, standing at `clock`. @param {{its: Draft}} props */
function Moment({ its }) {
  const film = useRef(/** @type {any} */ (null));
  useEffect(() => {
    const seek = () => film.current && (film.current.currentTime = clock.peek());
    return clock.subscribe(seek);
  }, []);
  return html`
    <div class="make-picture"><video ref=${film} src=${its.film.film} muted playsinline preload="auto" aria-label=${t("make.first_picture")}></video></div>
  `;
}

// --- all of them -----------------------------------------------------------------------------------

/** By the first part of a question's id: the component, and what it asks. @type {Record<string, {View: any, title: (question: Question) => string}>} */
export const QUESTIONS = {
  things: { View: Things, title: () => t("make.the_things") },
  what: { View: What, title: (question) => t((question.things?.length ?? 1) > 1 ? "make.what_are" : "make.what_is") },
  size: { View: Size, title: (question) => t((question.things?.length ?? 1) > 1 ? "make.how_large_one" : "make.how_large") },
  starter: { View: Starter, title: () => t("make.what_pushes") },
  ground: { View: Ground, title: () => t("make.stand_on") },
  when: { View: When, title: () => t("make.when") },
};

/** The picture that shows most of these things, and which of all things it shows where they were found. What stands still at first is in its place until
 * the first thing is hit; a thing that moves is outlined only where it was found. @param {Draft} its @param {Thing[]} things */
function pictureOf(its, things) {
  const still = its.when.still ?? 1;
  const seen = (/** @type {Thing} */ thing, /** @type {number} */ frame) => thing.frame === frame || (thing.frame === 0 && thing.role !== "driver" && frame < still);
  const many = (/** @type {number} */ frame) => things.filter((thing) => seen(thing, frame)).length;
  const frame = things.map((thing) => thing.frame).reduce((best, one) => (many(one) > many(best) ? one : best), 0);
  return { frame, shows: (/** @type {Thing} */ thing) => things.length > 0 && seen(thing, frame) };
}

/** What the stage shows while a question is open. @param {Draft} its @param {Question | null} question @param {any} mode @param {(mode: any) => void} setMode */
export function stageFor(its, question, mode, setMode) {
  const kind = question?.id.split(".")[0];
  if (kind === "when" && its.film.film) return html`<${Moment} its=${its} />`;
  const chosen = /** @type {string[]} */ (mode?.chosen ?? []);
  const about = kind === "starter" ? its.things.filter((thing) => thing.role === "driver") : question?.things ? thingsOf(its, question.things) : its.things;
  const { frame, shows } = pictureOf(its, kind === "ground" || !question || mode?.drawing ? [] : chosen.length === 1 ? thingsOf(its, chosen) : about);
  const marks = about.filter(shows);
  const aside = kind === "things" ? its.aside.filter((piece) => piece.frame === 0 && frame < (its.when.still ?? 1)).map((piece) => ({ ...piece, aside: true })) : [];
  /** @param {string} id */
  const press = (id) => {
    if (its.things.some((thing) => thing.id === id)) setMode({ chosen: chosen.includes(id) ? chosen.filter((other) => other !== id) : [...chosen, id] });
  };
  return html`
    <${Picture} src=${its.film.first?.replace("frame-0", `frame-${frame}`)} size=${its.film.size} says=${t("make.first_picture")}
      marks=${mode?.drawing ? [] : [...marks, ...aside]} chosen=${chosen} onPress=${kind === "things" ? press : undefined} wall=${kind === "ground" ? its.ground.wall : null}
      drawing=${mode?.drawing} onDraw=${(/** @type {Drawing} */ drawing) => setMode({ ...mode, drawing })} />
  `;
}
