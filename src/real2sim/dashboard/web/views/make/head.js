import { t, useHead } from "../../state.js";

/** @typedef {"video" | "things" | "make"} Step */

/** What the video is called, and the three steps where a scene has its tabs. One that cannot be gone to yet stands there all the same.
 * @param {{name: string, here: Step, to?: Partial<Record<Step, string>>}} its */
export function useSteps({ name, here, to = {} }) {
  const steps = /** @type {[Step, string][]} */ ([["video", t("common.video")], ["things", t("make.the_things")], ["make", t("make.make_it")]]);
  useHead(name, t("make.steps_of"), steps.map(([step, say]) => ({ to: to[step] ?? "", say, here: step === here, off: !to[step] && step !== here })));
}
