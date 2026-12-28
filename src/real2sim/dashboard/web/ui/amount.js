// Numbers as people read them: 0.02 kg is 20 g, and in Korean 1.3 s is 1.3초.

import { t } from "../state.js";

/** For each unit of the server those the page shows instead, the largest first, and how many of the first make one of them. */
const SHOWN = /** @type {Record<string, [string, number][]>} */ ({
  kg: [["kg", 1], ["g", 1e-3]],
  m: [["m", 1], ["cm", 1e-2], ["mm", 1e-3]],
  "m/s": [["m/s", 1], ["cm/s", 1e-2]],
  Pa: [["MPa", 1e6], ["kPa", 1e3], ["Pa", 1]],
});

/** Units that differ from one language to the other. */
const WORDS = /** @type {Record<string, string>} */ ({ s: "unit.s", min: "unit.min", px: "unit.px", frames: "unit.frames", times: "unit.times" });

/** The unit in which a number of about this size reads best. @param {string} unit @param {number} typical @returns {{unit: string, factor: number}} */
export function readable(unit, typical) {
  const choice = SHOWN[unit] ?? [[unit, 1]];
  const [name, factor] = choice.find(([, factor]) => Math.abs(typical) >= factor * 0.9995) ?? choice[choice.length - 1];
  return { unit: name === "1" ? "" : name, factor };
}

/** Three digits at most, none that only says zero. @param {number} value */
export const plain = (value) => String(Number(value.toPrecision(3))).replace("-", "\u2212");

/** A number with its unit, never parted at the end of a line. @param {number} value @param {string} [unit] */
export function amount(value, unit = "") {
  const its = readable(unit, value);
  return withUnit(plain(value / its.factor), its.unit);
}

/** @param {string} number @param {string} unit as `readable` names it */
export const withUnit = (number, unit) => (WORDS[unit] ? t(WORDS[unit], { n: number }) : unit === "%" ? `${number}%` : unit ? `${number}\u00a0${unit}` : number);

/** What stands behind a field that holds the number itself. @param {string} unit */
export const unitAlone = (unit) => withUnit("", unit).trim();
