// Files of a scene. A request that breaks off, because a network came or went, is made again.

const TIMES = 6;
const PAUSE_MS = 250; // the first time, then twice as long every time

/** What the server refuses it refuses again: its `code` and its words, `say`, come with the error.
 * @param {string} address @param {AbortSignal} [over] @returns {Promise<Response>} */
export async function bring(address, over) {
  for (let left = TIMES - 1; ; left--) {
    const answer = await fetch(address, { signal: over }).catch((error) => {
      if (over?.aborted || !left) throw error;
    });
    if (answer?.ok) return answer;
    if (answer && answer.status < 502) throw Object.assign(new Error(`${address}: ${answer.status}`), await answer.json().catch(() => ({})));
    if (!left) throw new Error(`${address} cannot be reached`);
    await new Promise((done) => setTimeout(done, PAUSE_MS * 2 ** (TIMES - 1 - left)));
  }
}
