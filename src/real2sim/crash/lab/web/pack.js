// Reads what pack.py writes: gzip, and in it the length of the head, the head as JSON and the arrays, all little-endian.

const KINDS = { float32: Float32Array, uint32: Uint32Array, int32: Int32Array, uint16: Uint16Array, int16: Int16Array, uint8: Uint8Array, int8: Int8Array };

/** @param {ReadableStream<any>} stream @returns {Promise<{head: any, arrays: Record<string, any>}>} */
export async function read(stream) {
  const buffer = await new Response(stream.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  const length = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const arrays = Object.entries(head.arrays).map(([name, { type, shape, at }]) => {
    const count = shape.reduce((/** @type {number} */ all, /** @type {number} */ one) => all * one, 1);
    return [name, new KINDS[/** @type {keyof typeof KINDS} */ (type)](buffer, 4 + length + at, count)];
  });
  return { head, arrays: Object.fromEntries(arrays) };
}

/** @param {string} address */
export async function bring(address) {
  const answer = await fetch(address);
  if (!answer.ok || !answer.body) throw new Error(`${address}: ${answer.status}`);
  return read(answer.body);
}

/** Back from steps to values, line by line of `long` numbers. @template {Int16Array | Uint16Array | Int32Array} T @param {T} values @param {number} long */
export function summed(values, long) {
  for (let i = 0; i < values.length; i++) if (i % long) values[i] += values[i - 1];
  return values;
}
