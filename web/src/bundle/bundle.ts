// Bundle: in-memory representation of a loaded neuroviz bundle, with typed accessors.

import type { BundleManifest, LogitLensStrings, SafetensorFile, View } from "./types";
import { decodeTensor } from "./safetensors";

export class Bundle {
  readonly url: string;
  readonly manifest: BundleManifest;
  private activations: SafetensorFile;
  private logitLens: SafetensorFile | null;
  private logitLensStrings: LogitLensStrings | null;

  // Decoded tensor cache so we only upcast f16 → f32 once per tensor.
  private cache: Map<string, View> = new Map();

  constructor(
    url: string,
    manifest: BundleManifest,
    activations: SafetensorFile,
    logitLens: SafetensorFile | null,
    logitLensStrings: LogitLensStrings | null = null,
  ) {
    this.url = url;
    this.manifest = manifest;
    this.activations = activations;
    this.logitLens = logitLens;
    this.logitLensStrings = logitLensStrings;
  }

  get nLayers(): number { return this.manifest.model.n_layers; }
  get nHeads(): number { return this.manifest.model.n_heads; }
  get dModel(): number { return this.manifest.model.d_model; }
  get nTokens(): number { return this.manifest.prompt.n_tokens; }
  get tokens(): string[] { return this.manifest.prompt.tokens; }
  get hookNames(): string[] { return Object.keys(this.activations.entries).sort(); }

  /** Predicates for partial bundles (e.g. HeadVis imports lack residual/MLP). */
  hasHook(name: string): boolean { return name in this.activations.entries; }
  hasResidual(stage: "pre" | "mid" | "post" = "post"): boolean {
    return this.hasHook(`blocks.0.hook_resid_${stage}`);
  }
  hasAttention(): boolean { return this.hasHook("blocks.0.attn.hook_pattern"); }
  hasMlp(): boolean { return this.hasHook("blocks.0.hook_mlp_out"); }

  /** Generic hook accessor — returns a decoded view of any captured hook tensor. */
  hook(name: string): View {
    const cached = this.cache.get(name);
    if (cached) return cached;
    const t = decodeTensor(this.activations, name);
    const view: View = { data: t.data, shape: t.shape };
    this.cache.set(name, view);
    return view;
  }

  // -- Convenience accessors keyed by canonical TL hook names. --

  /** Residual stream at a given stage of a given layer.  Shape: (n_tokens, d_model) */
  resid(layer: number, stage: "pre" | "mid" | "post"): View {
    return this.hook(`blocks.${layer}.hook_resid_${stage}`);
  }

  /** Attention pattern (post-softmax) for a layer. Shape: (n_heads, n_tokens, n_tokens) */
  attentionPattern(layer: number): View {
    return this.hook(`blocks.${layer}.attn.hook_pattern`);
  }

  /** Per-head output before W_O. Shape: (n_tokens, n_heads, d_head) */
  headOutputs(layer: number): View {
    return this.hook(`blocks.${layer}.attn.hook_z`);
  }

  /** MLP contribution added to residual. Shape: (n_tokens, d_model) */
  mlpOut(layer: number): View {
    return this.hook(`blocks.${layer}.hook_mlp_out`);
  }

  // -- Logit lens accessors. --

  hasLogitLens(): boolean {
    return this.logitLens !== null;
  }

  /** Top-k token IDs at (layer, position). Shape of each: (k,) */
  logitLensTop(layer: number, position: number): { ids: Int32Array; probs: Float32Array } {
    if (!this.logitLens) throw new Error("no logit lens in this bundle");
    const ids = decodeTensor(this.logitLens, "logit_lens.top_k_ids");
    const probs = decodeTensor(this.logitLens, "logit_lens.top_k_probs");
    const [, T, K] = ids.shape;
    const base = (layer * T + position) * K;
    return {
      ids: (ids.data as Int32Array).subarray(base, base + K),
      probs: (probs.data as Float32Array).subarray(base, base + K),
    };
  }

  /** Decoded top-k strings at (layer, position). Length k. */
  logitLensTopStrings(layer: number, position: number): string[] {
    if (!this.logitLensStrings) return [];
    return this.logitLensStrings.strings[layer]?.[position] ?? [];
  }
}
