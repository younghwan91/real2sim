// The questions about a film, one component each. Every one comes with its guess filled in, shows on the stage what it is about, and gives its answer to
// the server when somebody goes on. How they are called and what was said in one line stands beside them. What a question sets by itself when it is
// opened it sets before the first picture: later it would undo what somebody has already typed or chosen.

import { html } from "htm/preact";
import { useLayoutEffect, useState } from "preact/hooks";
import { capital, keep, say, t, useAnswer } from "../../state.js";
import { Button, Chips, Icon, Note, NumberField, Segmented, TextField, Timeline, toast } from "../../ui/parts.js";
import { clock, Picture } from "./picture.js";

/** @typedef {import("./draft.js").Draft} Draft */
/** @typedef {import("./draft.js").Question} Question */
/** @typedef {import("./draft.js").Thing} Thing */
/** @typedef {import("./picture.js").Drawing} Drawing */
/** @typedef {{id: string, role?: string, pieces?: string[], box?: number[], frame?: number}} Entry one of the list of things, as the server takes it */
/** @typedef {{its: Draft, question: Question, tell: import("./draft.js").Tell, onward: (now: Draft) => void, mode: any, setMode: (mode: any) => void}} Props */

const CM = 100;
const LONGEST_CM = 300;
const G = 1000;
const HEAVIEST_G = 50000;
const FIRST_CHIPS = 6;
const FEW = 3;
const MANY = 12;

/** What the page can offer, the same for every film. */
const useOffers = () => useAnswer("drafts").value?.offers;

/** @param {{off?: boolean, onNext: (event: MouseEvent) => void, say?: string}} props */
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
  return html`
    <h2>${ask}</h2>
    ${children && html`<p>${children}</p>`}
    <${Ways} ways=${question ? waysOf(its, question) : []} />
  `;
}

/** What stands in the way of a scene and can be changed here. @param {Draft} its @param {Question} question */
function waysOf(its, question) {
  const [kind] = question.id.split(".");
  return its.obstacles.filter((one) => one.ask === kind && (!question.things || !one.things.length || one.things.some((id) => question.things?.includes(id))));
}

/** It comes when an answer was given, so it is read out as well. @param {{ways: import("./draft.js").Obstacle[]}} props */
export const Ways = ({ ways }) => html`
  <div class="make-ways" aria-live="polite">
    ${ways.map((one) => html`
      <${Note} key=${one.code} kind="warn">
        <p><strong>${say(one.say)}</strong></p>
        <p>${say(one.next)}</p>
        ${one.final && html`<${Button} kind="quiet" icon="film" to="/new">${t("make.another_video")}<//>`}
      <//>
    `)}
  </div>
`;

/** Many things are easier to go through by their kinds. @param {Thing[]} things */
const alikeTogether = (things) => (things.length > MANY ? [...Map.groupBy(things, (thing) => thing.like).values()].flat() : things);

/** @param {Draft} its @param {string[]} ids */
const thingsOf = (its, ids) => its.things.filter((thing) => ids.includes(thing.id));

/** Places in the picture that are given as shares of it. @param {[number, number]} size @param {[number, number][]} shares @returns {[number, number][]} */
const inShares = ([width, height], shares) => shares.map(([x, y]) => [Math.round(width * x), Math.round(height * y)]);

/** @param {{things: Thing[]}} props */
const Cuts = ({ things }) => html`<div class="make-cuts">${things.map((thing) => html`<img key=${thing.id} src=${thing.picture} alt=${say(thing.called)} />`)}</div>`;

// --- which of these are things? --------------------------------------------------------------------

/** Tap what is wrong, then say what is wrong with it. @param {Props} props */
function Things({ its, question, tell, onward, mode, setMode }) {
  const chosen = mode?.chosen ?? [];
  const drawing = /** @type {Drawing | undefined} */ (mode?.drawing);
  const picked = thingsOf(its, chosen);
  const list = its.things.map(({ id, pieces, box, frame, role }) => /** @type {Entry} */ (pieces.length ? { id, pieces, role } : { id, box, frame, role }));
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
    clock.value = 0;
    setMode({ drawing: { kind: "box", px: inShares([width, height], [[0.4, 0.35], [0.6, 0.65]]) } });
  };
  const add = async () => {
    if (!drawing) return;
    const number = 1 + Math.max(0, ...its.things.map(({ id }) => Number(id.match(/^own_(\d+)$/)?.[1] ?? 0)));
    const one = { id: `own_${number}`, box: drawing.px.flat(), frame: mode?.later ? Math.round(clock.value * its.film.fps) : 0 };
    if (await tell({ things: { list: [...list, one] } })) choose([one.id]);
  };
  /** @param {string} id */
  const toggle = (id) => choose(chosen.includes(id) ? chosen.filter((/** @type {string} */ other) => other !== id) : [...chosen, id]);

  useLayoutEffect(() => {
    if (!its.things.length) begin(); // there is nothing else to do
  }, []);

  if (drawing)
    return html`
      <${Head} its=${its} ask=${t("make.draw_box")}>${t(mode.later ? "make.find_picture" : "make.draw_box_how")}<//>
      ${mode.later && html`<${Timeline} at=${clock} seconds=${(its.film.count - 1) / its.film.fps} fps=${its.film.fps} onSeek=${(/** @type {number} */ to) => (clock.value = to)} />`}
      ${its.several && its.film.film && !mode.later && html`<${Button} kind="quiet" onPress=${() => setMode({ ...mode, later: true })}>${t("make.not_here")}<//>`}
      <div class="acts"><${Button} onPress=${() => choose()}>${t("common.cancel")}<//><${Button} kind="main" onPress=${add}>${t("make.box_done")}<//></div>
    `;
  const mixed = its.things.filter((thing) => thing.many_colours);
  const cut = its.things.filter((thing) => thing.cut_off);
  return html`
    <${Head} its=${its} question=${question} ask=${its.things.length ? t("make.are_these") : t("make.none_found")}>${its.things.length ? t("make.are_these_how") : t("make.none_found_how")} ${its.several && t("make.add_still")}<//>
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
      <div class="acts"><${Next} off=${waysOf(its, question).length > 0} say=${t("make.yes_these", { n: its.things.length })} onNext=${async () => { const now = await tell({ things: { right: true } }); if (now) onward(now); }} /></div>
    `}
  `;
}

// --- does something of known size lie there? -------------------------------------------------------

/** What is as large everywhere tells how large the others are. A sheet of paper does it best, and the program often sees it by itself. @param {Props} props */
function Ruler({ its, question, tell, onward, mode, setMode }) {
  const lengths = question.lengths ?? [];
  const given = question.answer;
  const [of, choose] = useState(/** @type {string} */ (!given ? lengths[0].id : given.px.length ? (given.of ?? OTHER) : NONE));
  const [length, setLength] = useState(/** @type {number | null} */ (given?.m && !given.of ? given.m[0] : null));
  const [unclear, setUnclear] = useState(given?.by === "hand" && given.px.length === 4);
  const known = lengths.find((one) => one.id === of);
  const points = of === NONE ? 0 : known?.m.length === 2 ? 4 : 2;
  const drawing = /** @type {Drawing | undefined} */ (mode?.drawing);
  useLayoutEffect(() => {
    const px = given?.px.length === points ? given.px : inShares(its.film.size, FIRST_PLACE[points] ?? []);
    setMode(points ? { drawing: { kind: points === 4 ? "sheet" : "line", px } } : null);
  }, [points]);
  const next = async () => {
    if (points && !drawing) return; // not on the stage yet
    const now = await tell({ ruler: drawing ? { of: known?.id, length_m: length, px: drawing.px } : { px: [] } });
    const by = now?.questions.find((one) => one.id === "ruler")?.answer?.by;
    if (its.several && points === 4 && by === "hand" && !unclear) setUnclear(true); // the edges were looked for in vain: that is said first
    else if (now) onward(now);
  };
  const seen = given?.by === "seen"; // by the program, and somebody has to say whether it is one
  const offered = lengths.filter((one) => !seen || one.m.length === 2).map((one) => ({ value: one.id, say: say(one.say) }));
  return html`
    <${Head} its=${its} question=${question} ask=${QUESTIONS.ruler.title(question)}>${t(seen ? "make.is_sheet_how" : its.several ? "make.ruler_how" : "make.ruler_guess")}<//>
    <${Chips} label=${QUESTIONS.ruler.title(question)} value=${of} onChange=${choose}
      options=${[...offered, ...(seen ? [] : [{ value: OTHER, say: t("make.something_else") }]), { value: NONE, say: t(seen ? "make.no" : "make.none_there") }]} />
    ${of === OTHER && html`
      <p class="make-edge"><span>${t("make.how_long")}</span><${NumberField} label=${t("make.how_long")} value=${length && length * CM} low=${0.1} high=${LONGEST_CM} unit="cm" by=${0.1} onChange=${(/** @type {number} */ cm) => setLength(cm / CM)} /></p>
    `}
    ${points > 0 && html`<p>${seen ? t("make.sheet_seen") : `${t(points === 4 ? "make.sheet_how" : "make.line_how")} ${t(its.several ? "make.lies_on_table" : "make.as_far")}`}</p>`}
    ${unclear && html`<${Note} kind="warn">${t("make.edges_unclear")}<//>`}
    <div class="acts"><${Next} off=${of === OTHER && !length} onNext=${next} /></div>
  `;
}
const NONE = "-";
/** Where the points are before anybody has moved them, as shares of the picture, by how many there are. @type {Record<number, [number, number][]>} */
const FIRST_PLACE = { 2: [[0.35, 0.8], [0.65, 0.8]], 4: [[0.38, 0.6], [0.62, 0.6], [0.7, 0.85], [0.3, 0.85]] };

// --- what is this? ---------------------------------------------------------------------------------

/** @param {Props} props */
function What({ its, question, tell, onward }) {
  const offers = useOffers();
  const [answer, setAnswer] = useState(question.answer);
  const its_things = thingsOf(its, question.things ?? []);
  const names = question.names ?? [];
  /** The common thing that is called so, in either language. @param {string} name */
  const called = (name) => offers?.names.find((/** @type {any} */ one) => [one.name.en, one.name.ko].some((word) => word.toLowerCase() === name.trim().toLowerCase()));
  const known = called(answer.name);
  const [own, setOwn] = useState(question.answered && !names.some((name) => name.name.en === answer.name));
  const inside = its.several && CLOSED.includes(answer.shape) && (known ? known.hollow === null : own);
  const unweighed = its.several && (answer.hollow || answer.shape === "cup") && !known?.mass_kg && known?.hollow !== true; // a tennis ball weighs what its material says
  const itself = !own && offers && !offers.materials.some((/** @type {any} */ one) => one.id === answer.material); // a tennis ball is made of tennis ball
  const next = async () => {
    const now = await tell({ what: { of: question.things?.[0], ...answer } });
    if (now) onward(now);
  };
  const split = () => tell({ like: Object.fromEntries(its_things.map(({ id }) => [id, id])) });
  /** A common thing brings its material and its shape along. @param {string} name */
  const typed = (name) => {
    const common = called(name);
    setAnswer(common ? asAnswer(name, common) : { ...answer, name });
  };
  /** @param {string} name */
  const pick = (name) => {
    const one = names.find((other) => other.name.en === name);
    setOwn(!one);
    setAnswer(one ? asAnswer(name, one) : { ...answer, name: "", hollow: false });
  };
  return html`
    <${Head} its=${its} question=${question} ask=${QUESTIONS.what.title(question)} />
    <${Cuts} things=${its_things} />
    ${its_things.length > 1 && html`<p class="make-alike"><span>${t("make.alike", { n: its_things.length })}</span><${Button} kind="quiet" onPress=${split}>${t("make.not_alike")}<//></p>`}
    <${Chips} label=${QUESTIONS.what.title(question)} value=${own ? OTHER : answer.name} onChange=${pick}
      options=${[...names.filter((name, i) => i < FIRST_CHIPS || name.name.en === answer.name).map((name) => ({ value: name.name.en, say: capital(say(name.name)) })), { value: OTHER, say: t("make.something_else") }]} />
    ${own && html`
      <${TextField} label=${t("make.its_name")} value=${answer.name} most=${40} suggest=${offers?.names.map((/** @type {any} */ name) => say(name.name))}
        onChange=${typed} />
      ${!known && html`
        <h3>${t("make.shape")}</h3>
        <${Chips} label=${t("make.shape")} value=${answer.shape} onChange=${(/** @type {string} */ shape) => setAnswer({ ...answer, shape })}
          options=${(offers?.shapes ?? []).map((/** @type {any} */ one) => ({ value: one.id, say: say(one.say) }))} />
      `}
    `}
    ${!itself && html`
      <h3>${t("make.made_of")}</h3>
      <${Few} label=${t("make.made_of")} value=${answer.material} options=${offers?.materials ?? []} onChange=${(/** @type {string} */ material) => setAnswer({ ...answer, material })} />
    `}
    ${inside && html`
      <h3>${t("make.inside")}</h3>
      <${Chips} label=${t("make.inside")} value=${answer.hollow} onChange=${(/** @type {boolean} */ hollow) => setAnswer({ ...answer, hollow })}
        options=${[{ value: false, say: t("make.solid") }, { value: true, say: t("make.hollow") }]} />
    `}
    ${unweighed && html`
      <p class="make-edge"><span>${t("make.weighs")}</span>
        <${NumberField} label=${t("make.weighs")} value=${answer.mass_kg ? answer.mass_kg * G : null} low=${0.1} high=${HEAVIEST_G} unit="g" by=${1} onChange=${(/** @type {number} */ g) => setAnswer({ ...answer, mass_kg: g / G })} /></p>
      <p><small>${t("make.weighs_how")}</small></p>
    `}
    <div class="acts">
      <${Next} off=${!answer.name || (inside && answer.hollow === null)} onNext=${next} />
      ${its.several && question.answered && html`<${Button} kind="quiet" onPress=${() => keep({ ask: question.id.replace("what.", "size.") })}>${t("make.say_size")}<//>`}
    </div>
  `;
}
const OTHER = "*";
const CLOSED = ["box", "sphere", "cylinder"]; // what may be hollow
/** @param {string} name @param {any} common */
const asAnswer = (name, { material, shape, hollow }) => ({ name, material, shape, hollow });

// --- how large is it? ------------------------------------------------------------------------------

/** @param {Props} props */
function Size({ its, question, tell, onward }) {
  const shape = question.shape ?? "box";
  const pushes = its.things.some((thing) => thing.id === question.things?.[0] && thing.role === "driver");
  const words = EDGES[shape];
  const usual = question.usual ? asAsked(shape, question.usual.size_m) : null;
  const inVain = its.questions.some((one) => one.id === "ruler" && one.answer?.px.length === 0); // somebody has looked for something of known size
  const [guessing, guess] = useState(question.answer ? question.answer.by === "usual" : inVain && !question.answered);
  const [edges, setEdges] = useState(/** @returns {(number | null)[]} */ () =>
    question.answer ? asAsked(shape, question.answer.size_m) : ((guessing && usual) || words.map(() => null)));
  /** Somebody says it. @param {(number | null)[]} size */
  const give = (size) => {
    guess(false);
    setEdges(size);
  };
  const [lit, light] = useState(-1); // the edge whose field has the focus
  const whole = edges.length === words.length && edges.every((edge) => edge !== null);
  const begun = edges.some((edge) => edge !== null);
  useLayoutEffect(() => {
    if (question.answer) setEdges(asAsked(shape, question.answer.size_m)); // the line has given a first size
  }, [JSON.stringify(question.answer)]);
  const measured = question.answered && !question.answer; // by the run
  /** @param {any} event */
  const next = async ({ currentTarget }) => {
    if (begun && !whole) return currentTarget.closest("section").querySelectorAll(".make-edge input")[edges.indexOf(null)].focus(); // half a size is none
    const size = guessing ? { usual: true } : { size_m: asGiven(shape, edges) };
    const now = whole ? await tell({ size: { of: question.things?.[0], ...size } }) : its;
    if (now) onward(now);
  };
  return html`
    <${Head} its=${its} question=${question} ask=${QUESTIONS.size.title(question)}>${measured ? t("make.size_measured") : pushes ? t("make.size_pusher") : !its.example && t("make.size_how")}<//>
    <${Edges} shape=${shape} lit=${lit} />
    ${words.map((word, i) => html`
      <p class="make-edge" key=${word} onFocusCapture=${() => light(i)} onBlurCapture=${() => light(-1)}>
        <span>${t(word)}</span>
        <${NumberField} label=${t(word)} value=${edges[i] && edges[i] * CM} low=${0.1} high=${LONGEST_CM} unit="cm" by=${0.1}
          onChange=${(/** @type {number} */ cm) => give(edges.map((edge, k) => (k === i ? Number((cm / CM).toPrecision(4)) : edge)))} />
      </p>
    `)}
    ${question.answer?.by === "known" && html`<p><small>${t("make.size_known")}</small></p>`}
    ${question.answer?.by === "same" && html`<p><small>${t("make.size_same")}</small></p>`}
    ${question.answer?.by === "example" && html`<p><small>${t("make.size_example")}</small></p>`}
    ${question.answer?.by === "line" && html`<${Note} kind="warn">${t("make.size_guessed")}<//>`}
    ${guessing && html`
      <${Note}>
        <p>${question.usual?.like ? t("make.size_like", { name: say(question.usual.like) }) : t("make.size_usual")}</p>
        <p>${t("make.size_wrong")}</p>
      <//>
    `}
    ${(question.sizes?.length ?? 0) > 0 && html`
      <h3>${t("make.as_large_as")}</h3>
      <${Chips} label=${t("make.as_large_as")} value=${JSON.stringify(edges)} onChange=${(/** @type {string} */ size) => give(JSON.parse(size))}
        options=${question.sizes?.slice(0, 4).map((one) => ({ value: JSON.stringify(asAsked(shape, one.size_m)), say: say(one.name) }))} />
    `}
    ${its.several && !question.answered && !pushes && html`<${Others} its=${its} question=${question} />`}
    <div class="acts">
      <${Next} off=${!begun && !measured} onNext=${next} />
      ${usual && !guessing && !question.answer && !measured && html`<${Button} kind="quiet" onPress=${() => (setEdges(usual), guess(true))}>${t("make.no_ruler")}<//>`}
      ${guessing && html`<${Button} kind="quiet" icon="ruler" onPress=${() => keep({ ask: "ruler" })}>${t("make.has_ruler")}<//>`}
    </div>
  `;
}

/** One known size is enough, and somebody may know another one better. @param {{its: Draft, question: Question}} props */
function Others({ its, question }) {
  const others = its.questions.filter((one) => one.quiet && one.tells);
  if (!others.length) return null;
  return html`
    <h3>${t("make.or_another")}</h3>
    <div class="make-things small">
      ${others.map((one) => {
        const [thing] = thingsOf(its, one.things ?? []);
        return html`<button type="button" key=${one.id} aria-label=${say(thing.say)} title=${say(thing.say)} onClick=${() => keep({ ask: one.id })}><img src=${thing.picture} alt="" /></button>`;
      })}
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
  cup: { body: "M34 16c0 9 52 9 52 0s-52-9-52 0l9 60c0 7 34 7 34 0l9-60", edges: ["M34 16h52", "M43 76h34", "M60 23v58"] },
});
const EDGES = /** @type {Record<string, string[]>} */ ({
  box: ["make.long_edge", "make.middle_edge", "make.short_edge"],
  cylinder: ["make.length", "make.across"],
  sphere: ["make.across"],
  cup: ["make.across_top", "make.across_bottom", "make.height"],
});

/** The numbers of a size in the order in which they are asked: of a box the longest first, of a can its length before its diameter. @param {string} shape
 * @param {number[]} size */
const asAsked = (shape, size) => (shape === "box" ? [...size].sort((a, b) => b - a) : shape === "cylinder" ? size.toReversed() : size);
/** And back. @param {string} shape @param {(number | null)[]} edges */
const asGiven = (shape, edges) => (shape === "box" || shape === "cylinder" ? edges.toReversed() : edges);

// --- what stands on what ---------------------------------------------------------------------------

/** One camera cannot always tell whether something stands on another thing or behind it. @param {Props} props */
function On({ its, question, tell, onward }) {
  const [answer, setAnswer] = useState(question.answer);
  const next = async () => {
    const now = await tell({ on: answer });
    if (now) onward(now);
  };
  const named = (/** @type {string} */ id) => say(its.things.find((thing) => thing.id === id)?.say ?? { en: id, ko: id });
  return html`
    <${Head} its=${its} question=${question} ask=${t("make.stands_on")} />
    ${thingsOf(its, Object.keys(question.below ?? {})).map((thing) => html`
      <div class="make-on" key=${thing.id}>
        <img src=${thing.picture} alt=${named(thing.id)} />
        <${Chips} label=${named(thing.id)} value=${answer[thing.id] ?? TABLE} onChange=${(/** @type {string} */ other) => setAnswer({ ...answer, [thing.id]: other === TABLE ? null : other })}
          options=${[{ value: TABLE, say: t("make.on_table") }, ...(question.below?.[thing.id] ?? []).map((other) => ({ value: other, say: t("make.on_thing", { thing: named(other) }) }))]} />
      </div>
    `)}
    <div class="acts"><${Next} onNext=${next} /></div>
  `;
}
const TABLE = "*";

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
    ${its.several && html`
      <h3>${t("make.shape_pusher")}</h3>
      <${Chips} label=${t("make.shape_pusher")} value=${answer.shape} onChange=${(/** @type {string} */ shape) => setAnswer({ ...answer, shape })}
        options=${(offers?.shapes ?? []).filter((/** @type {any} */ one) => PUSHERS.includes(one.id)).map((/** @type {any} */ one) => ({ value: one.id, say: say(one.say) }))} />
    `}
    <h3>${t("make.made_of")}</h3>
    <${Few} label=${t("make.made_of")} value=${answer.material} options=${offers?.materials ?? []} onChange=${(/** @type {string} */ material) => setAnswer({ ...answer, material })} />
    <div class="acts"><${Next} onNext=${next} /></div>
  `;
}

const PUSHERS = ["box", "cylinder", "sphere"];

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
        options=${[{ value: true, say: t("make.yes") }, { value: false, say: t("make.no") }]} />
    `}
    ${its.several && html`
      <h3>${t("make.falls")}</h3>
      ${question.answer.falls === null && html`<p>${t("make.gone")}</p>`}
      <${Segmented} label=${t("make.falls")} value=${answer.falls} onChange=${(/** @type {boolean} */ falls) => setAnswer({ ...answer, falls })}
        options=${[{ value: false, say: t("make.no") }, { value: true, say: t("make.yes") }]} />
    `}
    <div class="acts"><${Next} off=${its.several && answer.falls === null} onNext=${next} /></div>
  `;
}

/** Two moments, found on the film itself. @param {Props} props */
function When({ its, question, tell, onward }) {
  const { fps, count } = its.film;
  const [marks, setMarks] = useState(its.when);
  const now = Math.round(clock.value * fps);
  const free = question.free; // from when on nobody touches anything is a moment of its own
  const { still, rest, start } = marks;
  const ordered = (still ?? 0) < (rest ?? count) && (!free || (start !== null && start < (rest ?? count)));
  const right = ordered && (its.several ? still !== null || rest !== null : still !== null && rest !== null);
  useLayoutEffect(() => {
    if (free && start !== null) clock.value = start / fps; // one look at it tells whether anybody still holds something
  }, []);
  const next = async () => {
    const after = await tell({ when: marks });
    if (after) onward(after);
  };
  /** `least`: the first picture that it can be. @type {{name: "still" | "start" | "rest", says: string, least: number}[]} */
  const every = [
    { name: "still", says: t(free ? "make.when_comes" : "make.when_begins"), least: 1 },
    { name: "start", says: t("make.when_free"), least: 0 },
    { name: "rest", says: t("make.when_rests"), least: 1 },
  ];
  const rows = every.filter(({ name }) => free || name !== "start");
  const all = rows.every(({ name }) => marks[name] !== null);
  return html`
    <${Head} its=${its} question=${question} ask=${t("make.when")}>${t(all ? "make.when_found" : "make.when_how")} ${its.several && !free && !all && t("make.when_one")}<//>
    ${question.by_hand && html`<${Note}>${t(its.when.start === null ? "make.when_let_go" : "make.when_by_hand")}<//>`}
    <${Timeline} at=${clock} seconds=${(count - 1) / fps} fps=${fps} onSeek=${(/** @type {number} */ to) => (clock.value = to)} />
    ${rows.map(({ name, says, least }) => {
      const mark = marks[name];
      return html`
        <p class="make-edge" key=${name}><span>${says}</span>
          ${mark !== null && html`<${Button} kind="quiet" onPress=${() => (clock.value = mark / fps)}>${t("unit.s", { n: (mark / fps).toFixed(1) })}<//>`}
          <${Button} onPress=${() => setMarks({ ...marks, [name]: Math.max(now, least) })}>${t("make.here")}<//></p>
      `;
    })}
    <div class="acts"><${Next} off=${!right} onNext=${next} /></div>
  `;
}

// --- all of them -----------------------------------------------------------------------------------

/** By the first part of a question's id: the component, and what it asks. @type {Record<string, {View: any, title: (question: Question) => string}>} */
export const QUESTIONS = {
  things: { View: Things, title: () => t("make.the_things") },
  ruler: { View: Ruler, title: (question) => t(question.answer?.by === "seen" ? "make.is_sheet" : "make.ruler") },
  what: { View: What, title: (question) => t((question.things?.length ?? 1) > 1 ? "make.what_are" : "make.what_is") },
  size: { View: Size, title: (question) => t((question.things?.length ?? 1) > 1 ? "make.how_large_one" : "make.how_large") },
  on: { View: On, title: () => t("make.stands_on") },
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
  const moves = kind === "when" || mode?.later; // somebody looks for a moment in it
  const chosen = /** @type {string[]} */ (mode?.chosen ?? []);
  const stacked = question?.below && [...Object.keys(question.below), ...Object.values(question.below).flat()];
  const about = kind === "starter" ? its.things.filter((thing) => thing.role === "driver") : question?.things || stacked ? thingsOf(its, question?.things ?? stacked ?? []) : its.things;
  const { frame, shows } = pictureOf(its, kind === "ground" || kind === "ruler" || moves || !question || mode?.drawing ? [] : chosen.length === 1 ? thingsOf(its, chosen) : about);
  const marks = about.filter(shows);
  const aside = kind === "things" ? its.aside.filter((piece) => piece.frame === 0 && frame < (its.when.still ?? 1)).map((piece) => ({ ...piece, aside: true })) : [];
  /** @param {string} id */
  const press = (id) => {
    if (its.things.some((thing) => thing.id === id)) setMode({ chosen: chosen.includes(id) ? chosen.filter((other) => other !== id) : [...chosen, id] });
  };
  return html`
    <${Picture} src=${its.film.first?.replace("frame-0", `frame-${frame}`)} film=${moves ? its.film.film : null} size=${its.film.size} says=${t("make.first_picture")}
      marks=${mode?.drawing ? [] : [...marks, ...aside]} chosen=${chosen} onPress=${kind === "things" ? press : undefined} wall=${kind === "ground" ? its.ground.wall : null}
      drawing=${mode?.drawing} mayBegin=${kind === "things"} onDraw=${(/** @type {Drawing} */ drawing) => setMode({ ...mode, drawing })} />
  `;
}
