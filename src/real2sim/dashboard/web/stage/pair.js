// Draws a picture that holds real above simulated: laid over each other with a line between them, beside each other, or their difference. Both
// sides are looked at through the same eye, so they always show the same place. All lengths are in CSS pixels.

/** What is seen of a picture: at `zoom` 1 all of it fits; (x, y), from 0 to 1, is its place in the middle of what is seen.
 * @typedef {{zoom: number, x: number, y: number}} Eye */
/** @typedef {{x: number, y: number, width: number, height: number}} Box */
/** `pane` is what is seen of a side, and `whole` where all of its picture would lie. @typedef {{pane: Box, whole: Box}} Shown */
/** @typedef {"over" | "beside" | "difference"} Look */
/** @typedef {[number, number]} Size width and height */

/** @type {Eye} */
export const WHOLE = { zoom: 1, x: 0.5, y: 0.5 };
export const CLOSEST = 8;
/** The difference is shown this many times as strong, or most of it could not be seen. */
export const STRONGER = 4;
const GAP_PX = 12; // between two pictures
const CLEARLY = 1.1; // so much larger they have to be to lie below each other
const SQUARES = 6; // from so many screen pixels per pixel of the film on, those are shown as what they are

/** @param {number} value @param {number} low @param {number} high */
const within = (value, low, high) => Math.min(high, Math.max(low, value));

/** Where the sides lie on the stage: one place for both, or for `beside` two, which lie one below the other where that makes them larger.
 * They are as large as they fit and stand in the middle; the closer the eye, the more of the stage they fill.
 * @param {Look} look @param {Size} room of the stage @param {Size} size of one side @param {Eye} eye @returns {Shown[]} */
export function laid(look, room, size, eye) {
  /** @param {0 | 1 | null} along the axis on which two follow each other: 0 is x, 1 is y */
  const share = (along) => {
    const most = room.map((long, axis) => (axis === along ? (long - GAP_PX) / 2 : long));
    return { along, most, fits: Math.min(most[0] / size[0], most[1] / size[1]) };
  };
  const [beside, below] = [share(0), share(1)];
  const { along, most, fits } = look !== "beside" ? share(null) : below.fits > CLEARLY * beside.fits ? below : beside;
  const scale = eye.zoom * fits;
  const [width, height] = size.map((long) => long * scale);
  const seen = [Math.min(most[0], width), Math.min(most[1], height)];
  const hidden = [within(eye.x * width - seen[0] / 2, 0, width - seen[0]), within(eye.y * height - seen[1] / 2, 0, height - seen[1])];
  return (along === null ? [0] : [0, 1]).map((side) => {
    const [x, y] = seen.map((long, axis) => {
      const taken = axis === along ? 2 * long + GAP_PX : long;
      return (room[axis] - taken) / 2 + (axis === along ? side * (long + GAP_PX) : 0);
    });
    return { pane: { x, y, width: seen[0], height: seen[1] }, whole: { x: x - hidden[0], y: y - hidden[1], width, height } };
  });
}

/** The smallest stage on which two pictures are as large as in this room. @param {Size} room @param {Size} size of one side @returns {Size} */
export function snug(room, size) {
  const [first, second] = laid("beside", room, size, WHOLE).map(({ pane }) => pane);
  return [second.x + second.width - first.x, second.y + second.height - first.y];
}

/** The side under a point of the stage, or null. @param {Look} look @param {Size} room @param {Size} size @param {Eye} eye @param {{x: number, y: number}} point */
export function sideAt(look, room, size, eye, { x, y }) {
  const side = laid(look, room, size, eye).findIndex(({ pane }) => x >= pane.x && x < pane.x + pane.width && y >= pane.y && y < pane.y + pane.height);
  return side < 0 ? null : /** @type {0 | 1} */ (side);
}

/** The eye that sees the picture `factor` times as large and pulled by (dx, dy); what is under the point (x, y) of the stage then lies under it.
 * Without a point it is the middle of what is seen. @param {Eye} eye @param {Look} look @param {Size} room @param {Size} size
 * @param {{x?: number, y?: number, factor?: number, dx?: number, dy?: number}} act @returns {Eye} */
export function moved(eye, look, room, size, { x, y, factor = 1, dx = 0, dy = 0 }) {
  const zoom = within(eye.zoom * factor, 1, CLOSEST);
  const before = laid(look, room, size, eye);
  const side = (x === undefined || y === undefined ? 0 : sideAt(look, room, size, eye, { x, y })) ?? 0;
  const { pane, whole } = before[side];
  const after = laid(look, room, size, { ...eye, zoom })[side];
  const point = { x: x ?? pane.x + pane.width / 2, y: y ?? pane.y + pane.height / 2 };
  const goal = x === undefined || y === undefined ? centre(after.pane) : point;
  return seenBy(zoom, laid(look, room, size, {
    zoom,
    x: (point.x - dx - whole.x) / whole.width + (centre(after.pane).x - goal.x) / after.whole.width,
    y: (point.y - dy - whole.y) / whole.height + (centre(after.pane).y - goal.y) / after.whole.height,
  })[side]);
}

/** @param {Box} box */
const centre = ({ x, y, width, height }) => ({ x: x + width / 2, y: y + height / 2 });

/** The eye that a side is seen by: where an edge stopped a pull, nothing of the rest of it is remembered. @param {number} zoom @param {Shown} shown */
const seenBy = (zoom, { pane, whole }) => ({ zoom, x: (centre(pane).x - whole.x) / whole.width, y: (centre(pane).y - whole.y) / whole.height });

/** The row of a picture at which a side begins: the first at its upper edge; the second, which there is a seam before, ends at its lower one.
 * @param {any} picture @param {number} side 0 or 1 @param {Size} size of a side */
export const beginOf = (picture, side, size) => side && (picture.displayHeight ?? picture.naturalHeight ?? picture.height) - size[1];

/** @param {HTMLCanvasElement} canvas @param {CanvasImageSource} picture one side at its upper edge, the other at its lower one @param {Size} size of a side
 * @param {{look: Look, line: number, eye: Eye}} how `line`: how far from the left the line stands, 0 to 1 */
export function paint(canvas, picture, size, { look, line, eye }) {
  const g = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d"));
  const { clientWidth: width, clientHeight: height } = canvas;
  const ratio = canvas.width / width;
  const sides = laid(look, [width, height], size, eye);
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, width, height);
  g.imageSmoothingEnabled = (sides[0].whole.width * ratio) / size[0] < SQUARES;
  g.imageSmoothingQuality = "high";

  /** @param {0 | 1} side @param {Shown} shown @param {number} [from] the place on the stage left of which nothing of it is drawn */
  const draw = (side, { pane, whole }, from = pane.x) => {
    g.save();
    g.beginPath();
    g.rect(from, pane.y, pane.x + pane.width - from, pane.height);
    g.clip();
    if (look === "difference" && side) g.globalCompositeOperation = "difference";
    g.drawImage(picture, 0, beginOf(picture, side, size), size[0], size[1], whole.x, whole.y, whole.width, whole.height);
    g.restore();
  };

  draw(0, sides[0]);
  if (look === "over") draw(1, sides[0], Math.max(sides[0].pane.x, line * width));
  else draw(1, sides[1] ?? sides[0]);
  if (look !== "difference") return;
  g.globalCompositeOperation = "lighter"; // onto itself: twice as strong each time
  for (let strong = 1; strong < STRONGER; strong *= 2) g.drawImage(canvas, 0, 0, width, height);
  g.globalCompositeOperation = "source-over";
}
