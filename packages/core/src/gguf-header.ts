/** Sizes of the plain value types, by their number in the GGUF format. */
const PLAIN: Record<number, [size: number, read: (v: DataView, at: number) => number | boolean]> = {
  0: [1, (v, i) => v.getUint8(i)], 1: [1, (v, i) => v.getInt8(i)],
  2: [2, (v, i) => v.getUint16(i, true)], 3: [2, (v, i) => v.getInt16(i, true)],
  4: [4, (v, i) => v.getUint32(i, true)], 5: [4, (v, i) => v.getInt32(i, true)], 6: [4, (v, i) => v.getFloat32(i, true)],
  7: [1, (v, i) => v.getUint8(i) !== 0],
  10: [8, (v, i) => Number(v.getBigUint64(i, true))], 11: [8, (v, i) => Number(v.getBigInt64(i, true))], 12: [8, (v, i) => v.getFloat64(i, true)],
};
const STRING = 8;
const LIST = 9;

export type GgufValues = Record<string, unknown>;

/**
 * The settings at the start of a GGUF file, up to its word list, which is long and not needed.
 * `complete` is false when the piece given ends before that.
 */
export function readHeader(piece: ArrayBuffer): { values: GgufValues; complete: boolean } {
  const view = new DataView(piece);
  if (piece.byteLength < 24 || view.getUint32(0, true) !== 0x46554747) throw new Error("This is not a GGUF file.");
  const values: GgufValues = {};
  let at = 8;
  const whole = () => { const n = Number(view.getBigUint64(at, true)); at += 8; return n; };
  const text = () => {
    const length = whole();
    if (at + length > piece.byteLength) throw new RangeError();
    at += length;
    return new TextDecoder().decode(new Uint8Array(piece, at - length, length));
  };
  const value = (type: number): unknown => {
    if (type === STRING) return text();
    if (type === LIST) {
      const inner = view.getUint32(at, true);
      at += 4;
      return Array.from({ length: inBounds(whole()) }, () => value(inner));
    }
    const plain = PLAIN[type];
    if (!plain) throw new Error("This GGUF file has a value of an unknown type.");
    at += plain[0];
    return plain[1](view, at - plain[0]);
  };
  // Every list entry takes at least a byte, so a longer list goes beyond the piece.
  const inBounds = (length: number) => { if (length > piece.byteLength - at) throw new RangeError(); return length; };
  try {
    whole();
    for (let left = whole(); left > 0; left--) {
      const name = text();
      if (name.startsWith("tokenizer.")) return { values, complete: true };
      const type = view.getUint32(at, true);
      at += 4;
      values[name] = value(type);
    }
    return { values, complete: true };
  } catch (error) {
    if (error instanceof RangeError) return { values, complete: false };
    throw error;
  }
}
