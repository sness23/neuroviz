# neuroviz bundle schema (v0.2)

A **bundle** is one forward pass of one model on one prompt, persisted as a directory the web viewer can load and replay.

## Layout

```
bundles/<model_slug>/<run_id>/
├── manifest.json
├── activations.safetensors
├── precomputed/
│   ├── logit_lens.safetensors    (optional)
│   └── umap_resid.safetensors    (optional, per-layer)
└── panels/                       (optional, user analysis overlays — see extra_panels)
    └── <panel_key>.{json|safetensors|png}
```

- `<model_slug>` — sanitized HF model id, e.g. `gpt2`, `pythia-1.4b`, `meta-llama-3.2-3b`
- `<run_id>` — short content hash over (model_id, prompt, capture_spec, neuroviz_version) → 8 hex chars

## manifest.json

```jsonc
{
  "neuroviz_schema": "0.2",
  "neuroviz_version": "0.0.1",
  "run_id": "a3f29b71",
  "created_at": "2026-05-22T20:43:01Z",

  "model": {
    "id": "gpt2",                 // HF / TL model id
    "library": "transformer-lens",
    "n_layers": 12,
    "n_heads": 12,
    "d_model": 768,
    "d_head": 64,
    "d_mlp": 3072,
    "n_ctx": 1024,
    "d_vocab": 50257,
    "dtype": "float32"
  },

  "prompt": {
    "text": "The Eiffel Tower is in",
    "n_tokens": 6,
    "tokens": ["The", " Eiffel", " Tower", " is", " in", "<bos?>"],
    "token_ids": [464, 25492, 8765, 318, 287, 50256],
    "char_offsets": [[0,3],[3,10],[10,16],[16,19],[19,22],null]
  },

  "capture": {
    "hooks": [
      "blocks.0.hook_resid_pre", "blocks.0.hook_resid_mid", "blocks.0.hook_resid_post",
      "blocks.0.attn.hook_pattern", "blocks.0.attn.hook_z", "blocks.0.hook_mlp_out",
      // ... per layer
    ],
    "tensor_dtype": "float16",   // storage dtype; activations cast on save
    "device": "cuda:0",
    "n_layers_captured": 12
  },

  "precomputed": {
    "logit_lens": {
      "file": "precomputed/logit_lens.safetensors",
      "top_k": 10,
      "stages": ["resid_post"]
    },
    "umap_resid": null
  },

  "extra_panels": [
    // Optional user-attached analysis overlays. The viewer renders these
    // alongside built-in views without needing a fork.
    {
      "key": "induction_score_by_head",
      "label": "Induction Score (per head)",
      "type": "histogram",             // histogram | table | image | tensor
      "file": "panels/induction_score_by_head.json",
      "produced_by": "my_analysis.py", // free-form attribution
      "schema": { "x": "head_id", "y": "induction_score" }
    }
  ]
}
```

## activations.safetensors

A flat dict keyed by **TransformerLens hook names**, verbatim. Researchers can grep these names in the TL source.

| key | shape | meaning |
|---|---|---|
| `blocks.{i}.hook_resid_pre`  | `(n_tokens, d_model)` | residual stream entering layer i |
| `blocks.{i}.hook_resid_mid`  | `(n_tokens, d_model)` | after attention, before MLP |
| `blocks.{i}.hook_resid_post` | `(n_tokens, d_model)` | after MLP, exiting layer i |
| `blocks.{i}.attn.hook_pattern` | `(n_heads, n_tokens, n_tokens)` | attention probabilities |
| `blocks.{i}.attn.hook_z`     | `(n_tokens, n_heads, d_head)` | per-head output before W_O |
| `blocks.{i}.hook_mlp_out`    | `(n_tokens, d_model)` | MLP contribution added to residual |

Batch dimension is **squeezed** — bundles store one example, not a batch.

Per-tensor metadata in safetensors holds: `{ "dtype_original": "float32", "hook_name": "..." }`.

## precomputed/logit_lens.safetensors

Optional. For each (layer, position), the top-k tokens you'd predict if you unembedded the residual stream there.

| key | shape | dtype | meaning |
|---|---|---|---|
| `logit_lens.top_k_ids`   | `(n_layers, n_tokens, k)` | int32 | top-k token IDs |
| `logit_lens.top_k_probs` | `(n_layers, n_tokens, k)` | float16 | softmax probs |

## Why TransformerLens hook names

- Zero translation layer for the v1 audience (mech-interp researchers).
- Identical naming to TL's `run_with_cache` output → bundles can be reconstructed by anyone running TL on the same model + prompt.
- Adapters from nnsight / Neuronpedia formats can be added later as import scripts; bundles themselves stay TL-canonical.

## extra_panels (v0.2+)

The `extra_panels` array lets an external analysis script attach a view to a bundle without forking the viewer. Each entry:

| field | meaning |
|---|---|
| `key` | unique slug; viewer addresses the panel by this name |
| `label` | human display string |
| `type` | one of `histogram`, `table`, `image`, `tensor` (more later) |
| `file` | path relative to bundle root, typically under `panels/` |
| `produced_by` | optional free-form attribution (script name / git sha) |
| `schema` | optional type-specific shape hint (column names, axis labels, etc.) |

The pattern mirrors HeadVis's `custom_plots` / `custom_tables` config keys: any user emitting a small JSON/safetensors/PNG file plus a manifest entry gets a viewer-rendered overlay, without merging code.

## Versioning

- `neuroviz_schema` follows semver-minor: `0.1` → `0.2` for additive changes, `1.0` when stable.
- Viewer reads `neuroviz_schema` and refuses bundles it doesn't understand.
- **v0.2 changes (additive, backward-compatible with v0.1 readers that ignore unknown fields):** added `extra_panels` array; added optional `panels/` directory in the bundle layout.

## Sizes

For GPT-2 small (n_layers=12, d_model=768, n_heads=12), 64-token prompt, fp16 storage:

| component | size |
|---|---|
| residual stream (pre/mid/post × 12 layers) | ~3.5 MB |
| attention patterns (12 × 12 heads × 64²) | ~1.2 MB |
| head outputs (z) | ~1.2 MB |
| MLP out | ~1.2 MB |
| logit lens (top-10, fp16 + int32) | ~0.5 MB |
| **total** | **~8 MB** |

For Llama 3 8B (n_layers=32, d_model=4096), 256-token prompt, fp16: ~150 MB residuals + ~270 MB attention. Needs subsampling or LOD; out of scope for v1.
