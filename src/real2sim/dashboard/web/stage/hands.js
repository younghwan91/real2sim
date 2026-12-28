// What a mouse and fingers do to a picture on the stage: slide the line, pull the picture, bring it closer, or choose it.
//
// A finger that goes up or down scrolls the page and changes nothing: it takes hold when it goes sideways, or when the picture is close already.
// While the picture is close, one finger pulls it, unless it came down on the line.

import { useMemo, useRef } from "preact/hooks";

const SURE_PX = 6;
const CLOSER = 2.5; // times, for two quick presses

/** @typedef {{x: number, y: number}} Point in CSS pixels from the corner of the stage */
/** @typedef {{slide?: (x: number) => void, move?: (act: Point & {factor?: number, dx?: number, dy?: number}) => void, close?: () => boolean,
 *   pick?: (at: Point) => void}} Acts `close` says whether the picture is larger than the stage. `pick` is a press that stays in its place; with it
 *   two quick presses do not bring the picture closer */

/** The handlers for the element that holds the picture and, when there is one, the line (`role="slider"`). They stay the same ones while it is drawn anew, or a finger that is down would be forgotten at its first step.
 * @param {Acts} acts @returns {Record<string, (event: any) => void>} */
export function useHands(acts) {
  const latest = useRef(acts);
  latest.current = acts;
  return useMemo(() => hands(() => latest.current), []);
}

/** @param {() => Acts} acts @returns {Record<string, (event: any) => void>} */
function hands(acts) {
  const held = /** @type {Map<number, Point>} */ (new Map());
  let press = /** @type {Point | null} */ (null); // where the only pointer came down, as long as it has not left that place
  let slides = false; // the line, not the picture
  let waits = false; // for a finger to go sideways
  const isClose = () => acts().close?.() ?? false;

  /** @param {PointerEvent} event @returns {Point} */
  const at = (event) => {
    const stage = /** @type {HTMLElement} */ (event.currentTarget).closest(".stage")?.getBoundingClientRect() ?? new DOMRect();
    return { x: event.clientX - stage.x, y: event.clientY - stage.y };
  };
  const middle = () => {
    const [a, b = a] = held.values();
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, apart: Math.hypot(a.x - b.x, a.y - b.y) };
  };
  /** @param {PointerEvent} event */
  const gone = (event) => {
    held.delete(event.pointerId);
    press = null;
  };

  return {
    onPointerDown: (event) => {
      if (event.button) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      held.set(event.pointerId, at(event));
      press = held.size === 1 ? at(event) : null;
      if (held.size > 1) return void (waits = false);
      const mouse = event.pointerType === "mouse";
      slides = !isClose() || Boolean(event.target.closest("[role=slider]"));
      waits = !mouse && slides;
      if (mouse && slides) acts().slide?.(at(event).x);
    },
    onPointerMove: (event) => {
      if (event.pointerType === "mouse" && !event.buttons) gone(event); // let go where nobody heard it, such as outside of the window
      if (!held.has(event.pointerId)) return;
      const now = at(event);
      if (press && Math.hypot(now.x - press.x, now.y - press.y) >= SURE_PX) {
        waits &&= Math.abs(now.x - press.x) < SURE_PX;
        if (!waits) press = null;
      }
      if (waits || (press && acts().pick)) return;
      const before = middle();
      held.set(event.pointerId, now);
      const after = middle();
      if (held.size === 1 && slides) return acts().slide?.(now.x);
      acts().move?.({ x: after.x, y: after.y, dx: after.x - before.x, dy: after.y - before.y, factor: before.apart ? after.apart / before.apart : 1 });
    },
    onPointerUp: (event) => {
      if (press && Math.hypot(at(event).x - press.x, at(event).y - press.y) < SURE_PX) acts().pick?.(press);
      gone(event);
    },
    onPointerCancel: gone,
    onWheel: (event) => {
      if (!event.ctrlKey) return; // a wheel alone scrolls the page; two fingers on a touchpad come as a wheel with Ctrl
      event.preventDefault();
      acts().move?.({ ...at(event), factor: Math.exp(-event.deltaY / 100) });
    },
    onDblClick: (event) => !acts().pick && acts().move?.({ ...at(event), factor: isClose() ? 0 : CLOSER }),
  };
}
