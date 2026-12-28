// When things happen, on the line of time below a film.

/** @typedef {Pick<import("../api.js").Scene, "film" | "moments">} Filmed */

/** The moments of a scene in the seconds of its played film, without those before or after it. That begins at 0; the clip it was cut from may have
 * begun long before. @param {Filmed} scene */
export const onLine = ({ film, moments }) =>
  moments.map((moment) => ({ ...moment, t: moment.t - film.t0 })).filter(({ t }) => t >= 0 && t <= film.frames / film.fps);
