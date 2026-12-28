// What a mouse and fingers do to a picture on the stage: slide the line, pull the picture, or bring it closer.
//
// A finger that goes up or down scrolls the page and changes nothing: it takes hold when it goes sideways, or when the picture is close already.

const SURE_PX = 6;
const CLOSER = 2.5; // times, for two quick presses

/** @typedef {{x: number, y: number}} Point in CSS pixels from the corner of the stage */
/** @typedef {{slide?: (x: number) => void, move?: (act: Point & {factor?: number, dx?: number, dy?: number}) => void, close?: () => boolean}} Acts
 *   `close` says whether the picture is larger than the stage: then one finger pulls it */

/** @param {Acts} acts @returns {Record<string, (event: any) => void>} */
export function hands({ slide, move, close = () => false }) {
  const held = /** @type {Map<number, Point>} */ (new Map());
  let start = /** @type {Point | null} */ (null); // of a finger that has not taken hold yet

  /** @param {PointerEvent} event @returns {Point} */
  const at = (event) => {
    const stage = /** @type {HTMLElement} */ (event.currentTarget).closest(".stage")?.getBoundingClientRect() ?? new DOMRect();
    return { x: event.clientX - stage.x, y: event.clientY - stage.y };
  };
  const middle = () => {
    const [a, b = a] = held.values();
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, apart: Math.hypot(a.x - b.x, a.y - b.y) };
  };

  return {
    onPointerDown: (event) => {
      if (event.button) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      held.set(event.pointerId, at(event));
      const mouse = event.pointerType === "mouse";
      start = mouse || close() || held.size > 1 ? null : at(event);
      if (mouse && !close()) slide?.(at(event).x);
    },
    onPointerMove: (event) => {
      if (!held.has(event.pointerId)) return;
      const now = at(event);
      if (start && held.size === 1 && Math.abs(now.x - start.x) < SURE_PX) return;
      start = null;
      const before = middle();
      held.set(event.pointerId, now);
      const after = middle();
      if (held.size === 1 && !close()) return slide?.(now.x);
      move?.({ x: after.x, y: after.y, dx: after.x - before.x, dy: after.y - before.y, factor: before.apart ? after.apart / before.apart : 1 });
    },
    onPointerUp: (event) => held.delete(event.pointerId),
    onPointerCancel: (event) => held.delete(event.pointerId),
    onWheel: (event) => {
      if (!event.ctrlKey || !move) return; // a wheel alone scrolls the page; two fingers on a touchpad come as a wheel with Ctrl
      event.preventDefault();
      move({ ...at(event), factor: Math.exp(-event.deltaY / 100) });
    },
    onDblClick: (event) => move?.({ ...at(event), factor: close() ? 0 : CLOSER }),
  };
}
