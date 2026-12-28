// Files to take along. A film is made here, picture by picture: the video on the left, the run on the right, below them what each side is and whose
// video it is. The server writes the pictures into an mp4.

import { signal } from "@preact/signals";
import { upload } from "../../api.js";
import { say, t } from "../../state.js";
import { toast } from "../../ui/parts.js";
import { motionOf, Painter } from "./painter.js";
import { alone, other, range, shown } from "./runs.js";
import { called, calledVideo, player, worldOf } from "./stage.js";
import { named } from "./values.js";

/** @typedef {import("../../api.js").Scene} Scene */

const SIDE = 960; // px, the width of one side
const FOOT = { height: 84, name: 30, small: 20, edge: 24, name_at: 36, small_at: 66 }; // px
const QUALITY = 0.94; // of the pictures on their way to the server

/** The scene whose films are made; the view sets it. */
export const filmed = signal(/** @type {Scene | null} */ (null));
/** The film that is being made: how much of it is done, from 0 to 1, and about how many seconds are left. */
export const making = signal(/** @type {{done: number, left_s: number | null} | null} */ (null));
let over = new AbortController();

/** @param {string} address */
export function fetchFile(address) {
  Object.assign(document.createElement("a"), { href: address, download: "" }).click();
}

/** Makes a film of what is on the stage and hands it over. One at a time. */
export async function makeFilm() {
  const [scene, id] = [filmed.peek(), shown.peek()];
  if (!scene || !id || making.peek() !== null) return;
  over = new AbortController();
  making.value = { done: 0, left_s: null };
  player.peek()?.pause(); // the stage draws with the same hands
  try {
    const pictures = await draw(scene, id, over.signal);
    const lengths = new Uint32Array([pictures.length, ...pictures.map((picture) => picture.size)]);
    const { film } = await upload(`tries/${id}/film`, /** @type {any} */ (new Blob([lengths, ...pictures])), () => {});
    fetchFile(film);
  } catch (error) {
    if (!over.signal.aborted) toast(/** @type {any} */ (error).say ? say(/** @type {any} */ (error).say) : t("lab.no_film"));
  } finally {
    making.value = null;
  }
}

export const stopFilm = () => over.abort();

/** @param {Scene} scene @param {string} id @param {AbortSignal} over @returns {Promise<Blob[]>} a jpeg for every picture of the video */
async function draw(scene, id, over) {
  const { film } = scene;
  const [width, height] = [SIDE, 2 * Math.round((SIDE * film.size[1]) / film.size[0] / 2)];
  const left = other.peek();
  const painter = await Painter.open(worldOf(scene.id, id), [width, height], over);
  const [run, beside] = await Promise.all([id, left].map((one) => one && motionOf(`api/tries/${one}/motion.bin`, over)));
  const video = Object.assign(document.createElement("video"), { muted: true, preload: "auto", src: film.both }); // the real side is its upper half
  const canvas = Object.assign(document.createElement("canvas"), { width: 2 * width, height: height + FOOT.height });
  const g = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d", { alpha: false }));
  const names = [left ? `${called(left)}, ${t("stage.exact")}` : calledVideo(scene.drawn), `${called(id)}, ${t("stage.exact")}`];
  foot(g, width, height, names, [credit(scene), changed(film)]);
  const [pictures, begin] = [/** @type {Blob[]} */ ([]), performance.now()];
  try {
    for (let k = 0; k < film.frames; k++) {
      const at = film.t0 + k / film.fps;
      if (beside) g.drawImage(painter.draw(beside, at), 0, 0);
      else {
        await seek(video, (k + 0.5) / film.plays, over);
        g.drawImage(video, 0, 0, ...film.size, 0, 0, width, height);
      }
      g.drawImage(painter.draw(/** @type {import("./motion.js").Motion} */ (run), at), width, 0);
      pictures.push(await new Promise((done) => canvas.toBlob((made) => done(/** @type {Blob} */ (made)), "image/jpeg", QUALITY)));
      over.throwIfAborted();
      const done = (k + 1) / film.frames;
      making.value = { done, left_s: ((performance.now() - begin) / 1000) * (1 / done - 1) };
    }
  } finally {
    painter.close();
    video.removeAttribute("src");
  }
  return pictures;
}

/** @param {HTMLVideoElement} video @param {number} t s @param {AbortSignal} over @returns {Promise<void>} */
function seek(video, t, over) {
  return new Promise((done, fail) => {
    const ends = new AbortController();
    const end = (/** @type {() => void} */ how) => () => {
      ends.abort();
      how();
    };
    video.addEventListener("seeked", end(done), { signal: ends.signal });
    video.addEventListener("error", end(fail), { signal: ends.signal });
    over.addEventListener("abort", end(fail), { signal: ends.signal });
    video.currentTime = t;
  });
}

/** What both sides are, and below it whose video it is and what was changed. @param {CanvasRenderingContext2D} g @param {number} width of a side
 * @param {number} height of a side @param {string[]} names @param {string[]} small */
function foot(g, width, height, names, small) {
  const style = getComputedStyle(document.documentElement);
  const token = (/** @type {string} */ name) => style.getPropertyValue(name);
  g.fillStyle = token("--stage");
  g.fillRect(0, height, 2 * width, FOOT.height);
  names.forEach((name, side) => {
    g.fillStyle = token("--stage-ink");
    g.font = `${token("--fw-strong")} ${FOOT.name}px ${token("--font")}`;
    g.fillText(name, side * width + FOOT.edge, height + FOOT.name_at, width - 2 * FOOT.edge);
    g.fillStyle = token("--stage-ink-quiet");
    g.font = `${token("--fw-text")} ${FOOT.small}px ${token("--font")}`;
    g.fillText(small[side], side * width + FOOT.edge, height + FOOT.small_at, width - 2 * FOOT.edge);
  });
}

/** @param {Scene} scene */
const credit = ({ credit: whose, terms }) => [whose, ...terms].filter(Boolean).join(" · ");

/** What was changed, in one line, and that one looks at it slowed down; in a range the names of the sides have the values.
 * @param {import("../../api.js").Film} film */
const changed = ({ fps, plays }) =>
  [...(range.peek() ? [named(/** @type {any} */ (range.peek()).vary)] : (alone.peek()?.say ?? []).map(say)), fps > plays && t("ui.slower", { n: Math.round(fps / plays) }), "real2sim"]
    .filter(Boolean)
    .join(" · ");
