// Draws a picture that holds real above simulated: laid over each other with a line between them, beside each other, or their difference. Every
// pane looks through the same eye, so that both sides show the same place. All lengths are in CSS pixels.

/** What is seen of a picture: at `zoom` 1 it fits the pane as a whole; (x, y), from 0 to 1, is its place in the middle of the pane.
 * @typedef {{zoom: number, x: number, y: number}} Eye */
/** @typedef {{x: number, y: number, width: number, height: number}} Box */
/** @typedef {"over" | "beside" | "difference"} Look */

/** @type {Eye} */
export const WHOLE = { zoom: 1, x: 0.5, y: 0.5 };
export const CLOSEST = 8;
/** The difference is shown this many times as strong, or most of it could not be seen. */
export const STRONGER = 4;
const SQUARES = 6; // from so many screen pixels per pixel of the film on, those are shown as what they are

/** The parts of the stage: one, or for `beside` two, which lie one below the other where the stage is higher than wide.
 * @param {Look} look @param {number} width @param {number} height @returns {Box[]} */
export function panes(look, width, height) {
  if (look !== "beside") return [{ x: 0, y: 0, width, height }];
  const half = width >= height ? { width: width / 2, height } : { width, height: height / 2 };
  return [{ x: 0, y: 0, ...half }, { x: width - half.width, y: height - half.height, ...half }];
}

/** Where the whole picture lies when a pane shows it through this eye. It leaves no gap at an edge that it could fill.
 * @param {Box} pane @param {[number, number]} size of the picture @param {Eye} eye @returns {Box} */
export function placed(pane, [width, height], eye) {
  const scale = eye.zoom * Math.min(pane.width / width, pane.height / height);
  /** @param {number} room @param {number} long @param {number} share */
  const start = (room, long, share) => (long <= room ? (room - long) / 2 : Math.min(0, Math.max(room - long, room / 2 - share * long)));
  return {
    x: pane.x + start(pane.width, width * scale, eye.x),
    y: pane.y + start(pane.height, height * scale, eye.y),
    width: width * scale,
    height: height * scale,
  };
}

/** The eye that sees the picture `factor` times as large and by (dx, dy) further on, with what is under the point (x, y) of the stage still under it.
 * @param {Eye} eye @param {Box} pane @param {[number, number]} size @param {{x: number, y: number, factor?: number, dx?: number, dy?: number}} act @returns {Eye} */
export function moved(eye, pane, size, { x, y, factor = 1, dx = 0, dy = 0 }) {
  const zoom = Math.min(CLOSEST, Math.max(1, eye.zoom * factor));
  const before = placed(pane, size, eye);
  const grown = zoom / eye.zoom;
  /** @param {number} point @param {number} start @param {number} long @param {number} middle */
  const share = (point, start, long, middle) => ((point - start) * grown - point + middle) / (long * grown);
  const wished = {
    zoom,
    x: share(x, before.x + dx, before.width, pane.x + pane.width / 2),
    y: share(y, before.y + dy, before.height, pane.y + pane.height / 2),
  };
  const after = placed(pane, size, wished); // where the edges allow it to lie, so that no pull is lost beyond them
  return {
    zoom,
    x: (pane.x + pane.width / 2 - after.x) / after.width,
    y: (pane.y + pane.height / 2 - after.y) / after.height,
  };
}

/** @param {HTMLCanvasElement} canvas @param {CanvasImageSource} picture real above simulated @param {[number, number]} size of one side
 * @param {{look: Look, line: number, eye: Eye}} how `line`: how far from the left the line stands, 0 to 1 */
export function paint(canvas, picture, size, { look, line, eye }) {
  const g = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d", { alpha: false }));
  const ratio = canvas.width / canvas.clientWidth;
  const [width, height] = [canvas.clientWidth, canvas.clientHeight];
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, width, height);
  const [first, second = first] = panes(look, width, height);

  /** @param {0 | 1} side @param {Box} pane @param {Box} [seen] of the pane */
  const draw = (side, pane, seen = pane) => {
    const at = placed(pane, size, eye);
    g.save();
    g.beginPath();
    g.rect(seen.x, seen.y, seen.width, seen.height);
    g.clip();
    g.imageSmoothingEnabled = (at.width * ratio) / size[0] < SQUARES;
    g.imageSmoothingQuality = "high";
    if (look === "difference" && side) g.globalCompositeOperation = "difference";
    g.drawImage(picture, 0, side * size[1], size[0], size[1], at.x, at.y, at.width, at.height);
    g.restore();
  };

  draw(0, first);
  draw(1, second, look === "over" ? { ...first, x: line * width, width: (1 - line) * width } : second);
  if (look !== "difference") return;
  g.globalCompositeOperation = "lighter"; // onto itself: twice as strong each time
  for (let strong = 1; strong < STRONGER; strong *= 2) g.drawImage(canvas, 0, 0, width, height);
  g.globalCompositeOperation = "source-over";
}
