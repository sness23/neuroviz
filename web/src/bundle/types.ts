// Bundle manifest types — mirrors docs/bundle-schema.md (v0.1).

export interface BundleManifest {
  neuroviz_schema: string;
  neuroviz_version: string;
  run_id: string;
  created_at: string;
  model: ModelConfig;
  prompt: PromptInfo;
  capture: CaptureInfo;
  precomputed: Precomputed;
  /** v0.2+: user analysis overlays. Empty array on bundles without panels. */
  extra_panels?: ExtraPanel[];
}

export type ExtraPanelType = "histogram" | "table" | "image" | "tensor";

export interface ExtraPanel {
  key: string;
  label: string;
  type: ExtraPanelType;
  file: string;
  produced_by?: string;
  schema?: Record<string, unknown>;
}

export interface ModelConfig {
  id: string;
  library: string;
  n_layers: number;
  n_heads: number;
  d_model: number;
  d_head: number;
  d_mlp: number;
  n_ctx: number;
  d_vocab: number;
  dtype: string;
}

export interface PromptInfo {
  text: string;
  n_tokens: number;
  tokens: string[];
  token_ids: number[];
  char_offsets: (number[] | null)[];
}

export interface CaptureInfo {
  hooks: string[];
  tensor_dtype: "float16" | "float32" | "bfloat16";
  device: string;
  n_layers_captured: number;
}

export interface Precomputed {
  logit_lens: LogitLensInfo | null;
  umap_resid: UmapInfo | null;
}

export interface LogitLensInfo {
  file: string;
  /** Optional path to a JSON sidecar with [layer][position][k] decoded strings. */
  strings_file?: string;
  top_k: number;
  stages: string[];
}

/** Decoded logit-lens strings as written by the extractor sidecar. */
export interface LogitLensStrings {
  n_layers: number;
  n_tokens: number;
  top_k: number;
  strings: string[][][];
}

/** bundles/index.json — written by the extractor after every `capture`. */
export interface BundleIndex {
  neuroviz_index_schema: string;
  generated_at: string;
  n_bundles: number;
  bundles: BundleIndexEntry[];
}

export interface BundleIndexEntry {
  path: string;        // e.g. "gpt2/run_f0ab0621"
  run_id: string;
  model: string;
  prompt: string;
  n_tokens: number;
  created_at: string;
  neuroviz_schema: string;
}

export interface UmapInfo {
  file: string;
  n_components: number;
}

/** Tensor view exposed to consumers: typed data + shape, no axis labels. */
export interface View {
  data: Float32Array | Int32Array;
  shape: number[];
}

// Safetensors per-tensor descriptor (subset we care about).
export interface SafetensorEntry {
  dtype: SafetensorDType;
  shape: number[];
  data_offsets: [number, number];
}

export type SafetensorDType =
  | "F64" | "F32" | "F16" | "BF16"
  | "I64" | "I32" | "I16" | "I8"
  | "U64" | "U32" | "U16" | "U8"
  | "BOOL";

export interface SafetensorFile {
  entries: Record<string, SafetensorEntry>;
  bodyOffset: number; // first byte after the JSON header
  buffer: ArrayBuffer;
  metadata: Record<string, string>;
}
