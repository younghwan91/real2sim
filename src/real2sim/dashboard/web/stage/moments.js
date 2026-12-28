// When things happen, on the line of time below a film or a live scene.

/** The moments of a scene in the seconds of what is played, without those before or after it. Its clock begins at 0; that is `begins` in the clip,
 * whose beginning may be long before. @param {import("../api.js").Moment[]} moments @param {number} begins s @param {number} seconds */
export const onLine = (moments, begins, seconds) =>
  moments.map((moment) => ({ ...moment, t: moment.t - begins })).filter(({ t }) => t >= 0 && t <= seconds);

/** Below the film of a scene. @param {Pick<import("../api.js").Scene, "film" | "moments">} scene */
export const onFilm = ({ film, moments }) => onLine(moments, film.t0, film.frames / film.fps);
