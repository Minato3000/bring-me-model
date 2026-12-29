const CRC = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let i = 0; i < 8; i++) n = n & 1 ? (n >>> 1) ^ 0xedb88320 : n >>> 1;
  return n;
});
const crc32 = (bytes: Uint8Array) => ~bytes.reduce((crc, byte) => CRC[(crc ^ byte) & 255]! ^ (crc >>> 8), -1) >>> 0;

/** An uncompressed zip holding one folder. One download keeps the files together and the name `.env` intact. */
export function zip(folder: string, files: Record<string, string>, now = new Date()): Uint8Array<ArrayBuffer> {
  const text = new TextEncoder();
  const time = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
  const date = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
  const record = (fields: [bytes: 2 | 4, value: number][]) => {
    const view = new DataView(new ArrayBuffer(fields.reduce((sum, [bytes]) => sum + bytes, 0)));
    let at = 0;
    for (const [bytes, value] of fields) {
      if (bytes === 2) view.setUint16(at, value, true);
      else view.setUint32(at, value, true);
      at += bytes;
    }
    return new Uint8Array(view.buffer);
  };
  const local: Uint8Array[] = [];
  const central: Uint8Array[] = [];
  let offset = 0;
  for (const [file, content] of Object.entries(files)) {
    const name = text.encode(`${folder}/${file}`);
    const data = text.encode(content);
    // Version, UTF-8 names, stored, time, date, checksum, sizes, name length, no extra field.
    const common: [2 | 4, number][] = [[2, 20], [2, 0x800], [2, 0], [2, time], [2, date], [4, crc32(data)], [4, data.length], [4, data.length], [2, name.length], [2, 0]];
    const head = record([[4, 0x04034b50], ...common]);
    // .env can hold the API key, so only its owner may read it once unpacked.
    const mode = file === ".env" ? 0o100600 : 0o100644;
    central.push(record([[4, 0x02014b50], [2, (3 << 8) | 20], ...common, [2, 0], [2, 0], [2, 0], [4, mode * 0x10000], [4, offset]]), name);
    local.push(head, name, data);
    offset += head.length + name.length + data.length;
  }
  const size = central.reduce((sum, part) => sum + part.length, 0);
  const count = Object.keys(files).length;
  const parts = [...local, ...central, record([[4, 0x06054b50], [2, 0], [2, 0], [2, count], [2, count], [4, size], [4, offset], [2, 0]])];
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

/** Downloads one file, or a zip of the folder. */
export function save(files: Record<string, string>, folder?: string): void {
  const [[name, content]] = Object.entries(files) as [[string, string]];
  const url = URL.createObjectURL(folder ? new Blob([zip(folder, files)], { type: "application/zip" }) : new Blob([content], { type: "text/plain" }));
  Object.assign(document.createElement("a"), { href: url, download: folder ? `${folder}.zip` : name }).click();
  URL.revokeObjectURL(url);
}

/** Copies text; browsers offer the clipboard only on HTTPS or localhost, so older copying is the fallback. */
export async function copy(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = Object.assign(document.createElement("textarea"), { value: text });
    document.body.append(area);
    area.select();
    const done = document.execCommand("copy");
    area.remove();
    return done;
  }
}
