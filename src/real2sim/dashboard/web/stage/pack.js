// Reads what `pack` in export.py writes: the length of the head, the head as JSON, then arrays, all little-endian.

const KINDS = { float32: Float32Array, uint32: Uint32Array, int16: Int16Array, uint8: Uint8Array };

/** @param {ArrayBuffer} buffer @returns {{head: any, arrays: Record<string, any>}} the arrays are views of `buffer` */
export function unpack(buffer) {
  const length = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const arrays = Object.entries(head.arrays).map(([name, { type, shape, at }]) => {
    const count = shape.reduce((/** @type {number} */ all, /** @type {number} */ one) => all * one, 1);
    return [name, new KINDS[/** @type {keyof typeof KINDS} */ (type)](buffer, 4 + length + at, count)];
  });
  return { head, arrays: Object.fromEntries(arrays) };
}
