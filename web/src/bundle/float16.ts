// IEEE 754 binary16 → binary32 conversion.
// Used to decode float16 tensors stored in safetensors bundles into Float32Array
// for use with WebGL textures and JS math (which has no native f16 type).

export function float16ToFloat32(u16: number): number {
  const sign = (u16 & 0x8000) >> 15;
  const exp = (u16 & 0x7c00) >> 10;
  const frac = u16 & 0x03ff;

  if (exp === 0) {
    // Subnormal or zero.
    if (frac === 0) return sign ? -0 : 0;
    return (sign ? -1 : 1) * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 0x1f) {
    if (frac === 0) return sign ? -Infinity : Infinity;
    return NaN;
  }
  return (sign ? -1 : 1) * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

export function decodeFloat16Array(src: ArrayBuffer, byteOffset: number, byteLength: number): Float32Array {
  const n = byteLength / 2;
  const view = new DataView(src, byteOffset, byteLength);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = float16ToFloat32(view.getUint16(i * 2, /* littleEndian */ true));
  }
  return out;
}
