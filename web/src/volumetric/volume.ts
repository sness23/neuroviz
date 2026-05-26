// Build per-layer RGBA textures from a bundle's residual stream.  Each texture is
// shape (T × D) where T = n_tokens, D = d_model.  Bipolar colormap:
// red = positive activation, blue = negative, alpha = |value|^gamma.
//
// We render the textures as a stack of transparent planes (one per layer); each
// plane is a thin "sheet" of activation through (token × dim) at a given layer.
// This is the cheapest path to volume-rendered residual-stream visualization
// and works for L=12 layers × D=768 dims × T=8 tokens (~10k texels per slice).

import * as THREE from "three";
import type { Bundle } from "../bundle";
import type { HookStage } from "../daw/state";

export interface VolumeSlices {
  textures: THREE.DataTexture[]; // one per layer
  T: number;
  D: number;
  L: number;
  scale: number; // the magnitude scale used to normalize values to [-1, 1]
}

function getHookView(bundle: Bundle, layer: number, hook: HookStage) {
  if (hook === "mlp_out") return bundle.mlpOut(layer);
  const stage = hook === "resid_pre" ? "pre" : hook === "resid_mid" ? "mid" : "post";
  return bundle.resid(layer, stage);
}

/** True if the bundle exposes at least one of the volumetric-renderable hooks. */
export function bundleHasVolumetricData(bundle: Bundle): boolean {
  return bundle.hasResidual("post") || bundle.hasResidual("pre") ||
         bundle.hasResidual("mid") || bundle.hasMlp();
}

/** Compute a robust magnitude scale across all layers (99th percentile of |value|). */
function computeScale(bundle: Bundle, hook: HookStage): number {
  let acc: number[] = [];
  const stride = 19; // sample every 19th value to keep the percentile cheap
  for (let layer = 0; layer < bundle.nLayers; layer++) {
    const data = getHookView(bundle, layer, hook).data as Float32Array;
    for (let i = 0; i < data.length; i += stride) acc.push(Math.abs(data[i]));
  }
  acc.sort((a, b) => a - b);
  const idx = Math.floor(acc.length * 0.99);
  return Math.max(1e-6, acc[idx]);
}

export interface VolumeOptions {
  /** transfer-function exponent; alpha = |value|^gamma. 1.0 = linear; >1 suppresses noise. */
  gamma?: number;
  /** discard any voxel whose post-gamma alpha is below this. 0 = render everything. */
  threshold?: number;
}

export function buildVolumeSlices(
  bundle: Bundle,
  hook: HookStage,
  opts: VolumeOptions = {},
): VolumeSlices {
  const gamma = opts.gamma ?? 1.6;
  const threshold = opts.threshold ?? 0;
  const L = bundle.nLayers;
  const T = bundle.nTokens;
  const D = bundle.dModel;
  const scale = computeScale(bundle, hook);
  const textures: THREE.DataTexture[] = [];

  for (let layer = 0; layer < L; layer++) {
    const view = getHookView(bundle, layer, hook); // (T, D)
    const src = view.data as Float32Array;
    const pixels = new Uint8Array(T * D * 4);
    for (let pos = 0; pos < T; pos++) {
      for (let d = 0; d < D; d++) {
        const v = src[pos * D + d] / scale; // signed, ~[-1, 1]
        const aMag = Math.min(1, Math.abs(v));
        const alpha = Math.pow(aMag, gamma);
        if (alpha < threshold) continue; // leave the pixel as default (transparent black)
        const r = v > 0 ? v : 0;
        const b = v < 0 ? -v : 0;
        const g = aMag * 0.18;
        const px = pos;
        const py = D - 1 - d;
        const i = (py * T + px) * 4;
        pixels[i + 0] = Math.round(r * 255);
        pixels[i + 1] = Math.round(g * 255);
        pixels[i + 2] = Math.round(b * 255);
        pixels[i + 3] = Math.round(alpha * 255);
      }
    }
    const tex = new THREE.DataTexture(pixels, T, D, THREE.RGBAFormat);
    tex.minFilter = THREE.NearestFilter;
    tex.magFilter = THREE.NearestFilter;
    tex.needsUpdate = true;
    textures.push(tex);
  }

  return { textures, T, D, L, scale };
}

/** Dispose textures; call when the bundle/hook changes. */
export function disposeSlices(slices: VolumeSlices): void {
  for (const t of slices.textures) t.dispose();
}
