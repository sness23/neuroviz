// Minimal safetensors parser (format: https://github.com/huggingface/safetensors).
// Header: u64-le N, then N bytes of JSON, then raw tensor data.

import type { SafetensorDType, SafetensorEntry, SafetensorFile } from "./types";
import { decodeFloat16Array } from "./float16";

interface RawHeaderEntry {
  dtype: SafetensorDType;
  shape: number[];
  data_offsets: [number, number];
}

export function parseSafetensors(buffer: ArrayBuffer): SafetensorFile {
  const dv = new DataView(buffer);
  // u64 length, little-endian. JS Number is fine up to ~9 PB.
  const lo = dv.getUint32(0, true);
  const hi = dv.getUint32(4, true);
  const headerLen = hi * 0x1_0000_0000 + lo;
  const bodyOffset = 8 + headerLen;

  const headerBytes = new Uint8Array(buffer, 8, headerLen);
  const headerJson = new TextDecoder("utf-8").decode(headerBytes);
  const header = JSON.parse(headerJson) as Record<string, RawHeaderEntry | Record<string, string>>;

  const entries: Record<string, SafetensorEntry> = {};
  let metadata: Record<string, string> = {};
  for (const [name, value] of Object.entries(header)) {
    if (name === "__metadata__") {
      metadata = value as Record<string, string>;
      continue;
    }
    const entry = value as RawHeaderEntry;
    entries[name] = {
      dtype: entry.dtype,
      shape: entry.shape,
      data_offsets: entry.data_offsets,
    };
  }

  return { entries, bodyOffset, buffer, metadata };
}

// Total elements implied by a shape.
function numel(shape: number[]): number {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

const TYPED_ARRAY_FOR: Partial<Record<SafetensorDType, { ctor: any; bytes: number }>> = {
  F32: { ctor: Float32Array, bytes: 4 },
  F64: { ctor: Float64Array, bytes: 8 },
  I64: { ctor: BigInt64Array, bytes: 8 },
  I32: { ctor: Int32Array, bytes: 4 },
  I16: { ctor: Int16Array, bytes: 2 },
  I8: { ctor: Int8Array, bytes: 1 },
  U32: { ctor: Uint32Array, bytes: 4 },
  U16: { ctor: Uint16Array, bytes: 2 },
  U8: { ctor: Uint8Array, bytes: 1 },
};

export interface DecodedTensor {
  data: Float32Array | Int32Array;
  shape: number[];
  dtypeOriginal: SafetensorDType;
}

// Decode a tensor into a JS typed array suitable for math/WebGL.
// f16/bf16 are upcast to Float32; i64 narrowed to Int32 (interp viz only needs up to ~50k token ids).
export function decodeTensor(file: SafetensorFile, name: string): DecodedTensor {
  const entry = file.entries[name];
  if (!entry) throw new Error(`tensor not found: ${name}`);
  const [start, end] = entry.data_offsets;
  const absoluteStart = file.bodyOffset + start;
  const byteLength = end - start;
  const elemCount = numel(entry.shape);

  if (entry.dtype === "F16") {
    const data = decodeFloat16Array(file.buffer, absoluteStart, byteLength);
    return { data, shape: entry.shape, dtypeOriginal: entry.dtype };
  }
  if (entry.dtype === "BF16") {
    // bf16 -> f32: shift the 16 bits into the high half of an f32.
    const dv = new DataView(file.buffer, absoluteStart, byteLength);
    const out = new Float32Array(elemCount);
    const buf = new ArrayBuffer(4);
    const ubuf = new Uint32Array(buf);
    const fbuf = new Float32Array(buf);
    for (let i = 0; i < elemCount; i++) {
      ubuf[0] = dv.getUint16(i * 2, true) << 16;
      out[i] = fbuf[0];
    }
    return { data: out, shape: entry.shape, dtypeOriginal: entry.dtype };
  }
  if (entry.dtype === "I64") {
    const big = new BigInt64Array(file.buffer.slice(absoluteStart, absoluteStart + byteLength));
    const out = new Int32Array(elemCount);
    for (let i = 0; i < elemCount; i++) out[i] = Number(big[i]);
    return { data: out, shape: entry.shape, dtypeOriginal: entry.dtype };
  }

  const spec = TYPED_ARRAY_FOR[entry.dtype];
  if (!spec) throw new Error(`unsupported dtype: ${entry.dtype}`);
  const ta = new spec.ctor(file.buffer.slice(absoluteStart, absoluteStart + byteLength));
  // Coerce to Float32 unless it's already an integer view we want to preserve.
  if (entry.dtype === "F32" || entry.dtype === "F64") {
    return { data: new Float32Array(ta), shape: entry.shape, dtypeOriginal: entry.dtype };
  }
  return { data: new Int32Array(ta), shape: entry.shape, dtypeOriginal: entry.dtype };
}
