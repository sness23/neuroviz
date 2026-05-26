# HeadVis study — prior-art analysis for neuroviz

*Reading notes on Anthropic's HeadVis (2026), written for the neuroviz design phase. Sources: GitHub `anthropics/headvis@304acba`, paper at `transformer-circuits.pub/2026/headvis/index.html`. The repo README explicitly tags it as a "reference implementation… not maintained, not accepting contributions." That posture matters for our differentiation story (see §8).*

---

## 1. TL;DR

HeadVis is a single-page **per-attention-head explorer** for transformer language models, aimed at mech-interp researchers who want to study one head at a time across a fixed dataset. Pick a head from a scatter plot of head-level metrics (induction score, previous-token score, pattern entropy, QK-distance, etc.), then drill into that head's top-activating sequences (decile-bucketed), its rendered attention matrices, per-head summary plots/tables, a 3D PCA/UMAP cloud of its Q/K/O/V vectors at high-attention positions, and — if you've trained a sparse dictionary — per-edge attribution into (query-feature, key-feature) pairs. The architecture is **static-first**: a Python pipeline writes a `data/` tree of small JSON files, the Svelte SPA reads them directly, an optional FastAPI server unlocks live prompt ingestion and on-demand attribution. It is fundamentally a **2D, per-head, multi-tab dashboard** with one 3D scatter and no temporal/forward-pass scrubbing.

---

## 2. Architecture map

### 2.1 Backend (Python, offline + optional runtime)

There are exactly two Python files. Both are deliberately **skeletons** — the README and docstrings are the spec; the `NotImplementedError` bodies are meant to be filled in by Claude Code against whatever model+dataset the researcher has. This is a striking design choice (see §5).

**`data_pipeline.py`** — offline, run once per (model, dataset, head set):

- Walks a dataset of `N_SEQUENCES = 20_000` text sequences through the target model.
- Per `(layer, head)` pair in `HEADS_TO_STUDY`:
  - Computes 11 scalar head metrics: `self_attention_score`, `previous_token_score`, `pattern_entropy`, `qk_distance`, `qk_distance_variance`, `induction_score`, `logit_std`, `top_logit_margin`, `logit_z_score`, `query_token_entropy`, `key_token_entropy`. Three of these (`logit_*`) need **pre-softmax** QK scores, so the user has to hook the attention module or recompute `Q @ K.T`; the rest run on post-softmax weights.
  - Buckets each sequence's max-attention into `N_INTERVALS=10` deciles and reservoir-samples `SAMPLES_PER_INTERVAL=20` per bucket — so each head gets ~200 representative sequences, stratified by activation strength.
  - Extracts Q/K/O/V vectors at the top ~5000 (sequence, q_pos, k_pos) triples for that head and fits PCA(n_components=3) on each of the four stacks separately. Optionally also fits `umap.UMAP` with configurable `n_neighbors`/`min_dist` — the JSON's `views` array can hold multiple UMAP runs, frontend lets the user toggle.
  - Computes a Q-K distance histogram (log-spaced bins) and ranks top tokens by marginal attention mass on query and key side separately.
- Model-agnosticism: the docstrings call out that "framework-agnostic parts (decile bucketing, COO sparsification, histogram binning) are pure data transforms — implementable once and reusable. Only the attention-extraction and vector-extraction bits depend on your model framework." So HeadVis is **not married to TransformerLens, HuggingFace, nnsight, or anything else** — by design.
- Numerical hygiene: docstrings warn to round floats to ~4 decimals before serializing (and to cast to float64 first to avoid float32 representational noise), and to **skip row 0 and column 0** of the attention matrix when computing `max_activation` because the frontend's reductions also skip them.
- File-size discipline: target 5–15 MB per head JSON; top-8-per-row sparse COO with a 0.005 threshold lands there for `seq_len=512`. Dense attention is explicitly called out as unworkable.

**`server.py`** — runtime, optional. FastAPI with permissive CORS, 6 POST endpoints, all under `/api/head_vis/public/<name>/v0`:

| endpoint | purpose | dependency |
|---|---|---|
| `add_custom_sequence` | tokenize raw text, forward-pass, return this head's attention as a `CustomSequence` | model + tokenizer |
| `delete_custom_sequence` | remove from `data/custom_sequences/L{l}H{h}.json` | file I/O |
| `project_to_umap` | apply saved PCA rotation (+optional UMAP `transform`) to a new triple | model + saved PCA |
| `save_umap_clusters` | persist user-lassoed cluster labels into `data/umap/L{l}H{h}.json` | file I/O |
| `qk_attributions` | bilinear decomposition `(q_act * q_decoder) @ W_Q.T @ W_K @ (k_decoder * k_act)` into top feature pairs | sparse dictionary (SAE/transcoder) |
| `ov_attributions` | same but through `W_V @ W_O` | sparse dictionary |

Every request carries a `context: dict` field that the frontend forwards verbatim from `data/server_config.json` — an opaque escape hatch for the user's runtime config (model path, cache dir, head-coord mapping). The frontend never inspects it.

**Side-effect contract** worth noting: endpoints that produce durable output (custom sequences, attributions, clusters) are expected to **write back into `data/`** so the next page load hits the static cache instead of re-POSTing. The frontend tries `data/attributions/{qk,ov}/L{l}H{h}S{seq}Q{q}K{k}.json` first, then falls back to POST. This blurs the static/dynamic boundary in a clever way — the backend is effectively a JSON-file generator with a network shim.

### 2.2 Frontend (Svelte 5 + Vite + D3 + Plotly)

`package.json` keeps the dependency tree astonishingly small:

- `svelte@^5.32.1` (the new runes-era Svelte, with `.svelte.js` reactive modules)
- `vite@^6` + `@sveltejs/vite-plugin-svelte@^5`
- `d3@^7.9` (used for scales, color, axes — not its DOM helpers)
- `plotly.js-dist-min@^3` (used for the 3D scatter and the per-head plots)

No React, no react-three-fiber, no Three.js directly (Plotly's `scatter3d` is the entire 3D story), no state-management library, no router, no TypeScript. Build is `vite build` → static `dist/`; dev is `vite --port 3100`. The Vite config has one notable trick: if env var `DATA_URL` is set, `/data` is proxied to that URL — so a dev can point a local frontend at production data without copying it.

**Component tree** (from `src/` listing):

- `Index.svelte` (21 KB) — the SPA shell. Parses URL params, owns top-level state, mounts the tab system.
- `components/Sidebar.svelte` — head selector / metric scatter axes / search.
- `components/ScatterPlot.svelte` — the **head-picker** 2D scatter (one dot per head, x/y axes chosen from the 11 metrics, click to select).
- `components/SequencesTab.svelte` + `SequenceDisplay.svelte` + `Token.svelte` + `Colorbar.svelte` — the per-head "top sequences" view: decile dropdown, sequences listed with attention rendered as token-level highlighting.
- `components/MetricsTab.svelte` + `LinePlot.svelte` + `TokenRankTable.svelte` — per-head metrics (histograms, top-token tables, statistics) configured via `custom_plots`/`custom_tables` keys in `config.json`.
- `components/UmapView.svelte` (49 KB — by far the largest file) — the **3D PCA/UMAP cloud**: per-Q/K/O/V projection, lasso, cluster save, view toggling, custom-point projection via `project_to_umap`.
- `components/AttributionTab.svelte` + `FeaturePairList.svelte` + `FeaturePanel.svelte` + `FeatureSnippets.svelte` — the SAE-feature-pair decomposition view.
- `components/AddSequenceForm.svelte` + `Example.svelte` — custom prompt entry.
- `components/HelpTab.svelte` — inline docs.

**State management.** `src/lib/stores.svelte.js` — Svelte 5 runes (`$state`, `$derived`) in a `.svelte.js` module. Not Redux, not Zustand, not stores-in-the-old-sense. Reactive state lives in a single shared module imported across components.

**URL state.** Documented in the README and parsed in `Index.svelte`: `?layer=L&head=H&tab=T&interval=N`, and for attribution permalinks `?layer=L&head=H&attr=qk&seq=ID&qpos=P&kpos=P`. So every meaningful view is shareable.

**Build/deploy.** Pure static: `vite build` produces `dist/`, copy `dist/` next to a populated `data/` directory, serve with any HTTP server. No SSR, no Node runtime.

### 2.3 Data format

```
data/
├── config.json                                 # frontend reads this first
├── scatter_data.json                           # one row per head: {layer, head, <metric>: float, ...}
├── server_config.json                          # {} = static-only mode
├── heads/
│   └── L{layer}H{head}.json                    # per-head: {sequences, qk_distance_histogram, top_query_tokens, top_key_tokens, histogram?, statistics?}
├── umap/
│   ├── L{layer}H{head}.json                    # {seq_idx, top_q, top_k, norms, pca:{Q,K,O,V}, views?, clusters}
│   └── sequences.json                          # shared seq_idx → tokens lookup
├── attributions/
│   ├── manifest.json                           # which attributions are cached
│   ├── qk/L{l}H{h}S{seq}Q{q}K{k}.json          # cached QK feature-pair decomp
│   └── ov/L{l}H{h}S{seq}Q{q}K{k}.json          # cached OV feature-pair decomp
└── custom_sequences/
    └── L{layer}H{head}.json                    # user-typed prompts, per head
```

**Storage primitive: JSON, everywhere.** No binary, no safetensors, no Parquet, no msgpack. Attention is stored as **sparse COO** with `attention_indices: [flat_index]` (where `flat_index = q * seq_len + k`) and parallel `attention_values: [float]`. Floats are pre-rounded to ~4 decimals to keep file size down.

Example `heads/L{l}H{h}.json` per the docstring:

```jsonc
{
  "sequences": [
    {
      "sequence_id": 1234,
      "interval": 10,                // 10 = highest-activation decile
      "tokens": ["The", " cat", " sat"],
      "attention_indices": [5, 12, ...],   // COO flat: q*seq_len + k
      "attention_values": [0.7421, 0.1133, ...],
      "seq_len": 64,
      "max_activation": 0.7421
    }
  ],
  "qk_distance_histogram": {"bin_edges": [0,1,2,4,8,...], "bin_values": [...]},
  "top_query_tokens": [{"token": "the", "weight": 0.34}, ...],
  "top_key_tokens": [...],
  "histogram": {...},
  "statistics": {...}
}
```

`config.json` carries display metadata: `metrics: [str]`, `metric_descriptions`, `head_data_pattern: "L{layer}H{head}.json"`, `has_umap`, `umap_heads: [[l,h], ...]`, and the `custom_plots`/`custom_tables`/`statistics_display` keys that drive the metrics tab. This is the **one config-driven seam** in HeadVis: a researcher can add a new metric or a new histogram by writing it into the head JSON and registering it in `config.json` — no frontend code changes.

---

## 3. Visualization inventory

Six distinct views, organized as a left sidebar + a 6-tab top bar:

1. **Head-picker scatter (sidebar, always visible).** A 2D Plotly scatter with one dot per `(layer, head)`. Three user-controlled axis dropdowns (X, Y, color) that can each be any of the 11 head metrics (`induction_score`, `pattern_entropy`, `qk_distance`, `previous_token_score`, etc.) or the discrete `layer`/`head` axes. Color uses Viridis with a horizontal colorbar on top. Selected head is outlined with an orange ring; click any dot to jump to that head. Config-driven defaults via `scatter.default_{x,y,color}`. The "head" axis can be made discrete via `scatter.discrete_axes` so it ticks integer-only.

2. **Sequences tab (default).** Per-head top-activating sequences. A decile-interval dropdown (`10 of 10` … `1 of 10`, plus optional `Custom`) filters to that activation bucket. Each sequence renders as a horizontal strip of monospace tokens; tokens are colored by their **reduced** attention. Two reduction modes:
   - `max` — each token colored by its max-attention to/from any other token; on hover, switches dynamically to the **hovered token's full attention row/column** (or column with the `t` transpose hotkey / Alt). So hover acts as a probe over the dense matrix without ever showing it directly.
   - `pairwise_max` — highlights only the single strongest `(query, key)` pair across the sequence.
   - Position 0 (typically BOS) is hard-skipped in all reductions — explicitly flagged as `TODO(portability)` in `lib/sparse.js`.
   - Globally normalized color scale across all sequences in the head (and custom prompts), so visual brightness is comparable across deciles.

3. **Metrics tab.** Per-head detail panels driven by `custom_plots`/`custom_tables` in `config.json`. Out of the box: an **activation histogram** (log-y, falls back to computing-from-sequences if not precomputed), a **QK-distance histogram** (log-spaced bins), a **top-query-tokens table** and **top-key-tokens table** (ranked by marginal attention mass), plus a free-form `statistics` dict rendered as a key/value table with configurable label and format (`default`, `percent`, etc.).

4. **UMAP tab (the 3D view).** Up to 5 side-by-side 3D Plotly `scatter3d` panels for `Q`, `K`, `O`, `V`, and `R` (residual) projections of the top ~5000 (sequence, q_pos, k_pos) triples for this head, toggleable individually. Each panel is independently camera-controlled (with computed-tight-eye autoframing); points colored either by the **rank-normalized norm** (Viridis colorscale, or a single dark-brown lightness ramp if `uniformColor` is set), or by user-defined **clusters** (15 distinct colors).
   - **Projection toggle**: PCA vs UMAP. When UMAP data has multiple `views` (different `n_neighbors`/`min_dist`), prev/next arrow buttons step through them.
   - **Lasso cluster labeling**: enter "labeling mode" → all 3D panels flatten to 2D (HeadVis re-implements perspective projection by hand in `projectToCamera`) so Plotly's lasso works. Lassoed points become a named cluster, persisted via `save_umap_clusters` POST.
   - **Cross-panel point selection**: clicking a point in one panel highlights the same triple in all visible panels (a clever use of identity mapping `(seq_idx, q, k) → positional index`).
   - **Custom point projection**: from the sequences tab, click a `(query, key)` pair → calls `project_to_umap` → if found in cloud, highlights it; otherwise appends it to the cloud as a new point and persists it.
   - **Overlap jitter**: `lib/jitter.js` detects duplicate coordinates and stochastically picks among them on hover so overlapping points stay individually inspectable.

5. **QK attribution tab.** Activated by clicking a `(query_token, key_token)` pair in the sequences tab. Decomposes the pre-softmax score `(q_act * q_decoder) @ W_Q.T @ W_K @ (k_decoder * k_act)` into the top contributing **(query-feature, key-feature)** pairs from a sparse dictionary. UI: `FeaturePairList` — ranked list of pairs with attribution values; `FeaturePanel` — selected pair's details; `FeatureSnippets` — top-activating snippets per feature (decile-bucketed like the head's sequences). Cache-aware: tokens with cached attribution get a colored under-line indicator; the URL `?attr=qk&seq=…&qpos=…&kpos=…` deep-links to a specific decomposition.

6. **OV attribution tab.** Identical UX to QK but decomposing through `W_V @ W_O`. Same cache pattern, same feature-pair UI.

7. **Help tab.** Static inline docs, includes the `metric_descriptions` from config.

**Other UI surfaces worth noting** (not full tabs):
- **Colorbar** in the panel header showing the global attention-color scale.
- **Add Sequence form** (sequences tab, custom interval) — free-text input that POSTs to `add_custom_sequence` and prepends the result.
- **Keyboard navigation**: `h`/`l` next/prev head, `[`/`]` cycle intervals (with `-1` for custom), `t` toggle transpose, Alt as a momentary transpose, `r` toggle reduction mode, `m` jump to metrics, `?` help. Documented in HelpTab.

---

## 4. Side-by-side with neuroviz's plan

| dimension | **HeadVis (Anthropic 2026)** | **neuroviz (planned)** |
|---|---|---|
| **Primary visual unit** | One attention head at a time | One forward pass at a time (all layers, all hooks) |
| **Bundle format** | Many small JSON files in a tree (`data/heads/L{l}H{h}.json`, etc.); attention as sparse COO arrays; pre-rounded floats | Single safetensors blob (`activations.safetensors`) + `manifest.json`, keyed by **TransformerLens hook names verbatim** (`blocks.5.hook_resid_post`); f16 storage |
| **Storage primitive** | JSON; sparse COO for attention; PCA/UMAP coords as `{d0, d1, d2}` arrays | safetensors (binary, zero-copy mmap-capable); dense full tensors |
| **Model-coupling** | Framework-agnostic by design — pipeline is a skeleton, user supplies the model-bridge (HF, TL, anything) | TransformerLens-canonical; hook names are the contract |
| **Backend** | Optional FastAPI w/ 6 endpoints; static-first | None planned (static bundle, no server) |
| **Frontend stack** | Svelte 5 (runes) + Vite, D3 + Plotly | React + react-three-fiber + Three.js |
| **3D viz** | Plotly `scatter3d` (4 small panels: Q/K/O/V/R PCA or UMAP, ~5k points) | r3f volumetric / scientific-viz idioms (residual-stream as a volume; full forward pass) |
| **2D viz** | Heavy: scatter plot for head picker, attention rendered as token coloring, histograms, line plots, token-rank tables | Lighter / supporting; not the centerpiece |
| **Temporal interaction** | None — view is static per (head, interval). Hover scrubs the attention matrix; that's it | DAW-style timeline scrubbing across the **forward pass** (layers as time); play/pause, scrub, loop |
| **Dataset assumption** | Walks 20k sequences offline → 200 representative ones per head, decile-bucketed | One prompt, one forward pass, bundled |
| **Atlas / multi-prompt** | Implicit — the 200 sampled sequences ARE the atlas, but no SAE-feature atlas | SAE feature atlas planned; per-feature lensing |
| **Attribution** | QK/OV bilinear decomposition into SAE feature pairs (cached + on-demand) | Logit-lens precomputed per layer/position; bigger circuits viz out of scope for v1 |
| **State / sharing** | Full URL state, deep-linkable per attribution | TBD — but shareable bundles are the differentiator |
| **Deployment** | `vite build` → static `dist/`; serve next to `data/` | Static bundle hosted with the viewer; same model |
| **Audience** | Mech-interp researchers studying individual heads | Mech-interp researchers studying full forward passes |
| **Use case** | "What does L5H8 do across my dataset?" | "What happens inside the model as it processes THIS prompt?" |

The crucial difference is **what's varying along the primary axis**: HeadVis varies the *head* (and within a head, the dataset slice); neuroviz varies the *layer* (and within a forward pass, the position).

---

## 5. What we should borrow

These are HeadVis patterns I'd lift directly:

1. **URL-state convention.** Every meaningful piece of state — selected head, active tab, interval, transpose, attribution permalink — is in the query string and round-trips. `Index.svelte` uses a `restoringFromUrl` flag + `initialLoadDone` flag to prevent the load→render cycle from clobbering the URL. We should adopt the same pattern: every layer/position/hook selection should be sharable. Our equivalent would be `?layer=5&hook=resid_post&pos=12&play=1&t=0.4s` for "scrub through layer 5 residual stream at position 12, playing, currently 40% through."

2. **Config-driven extension points.** The `custom_plots`/`custom_tables`/`statistics_display` keys in `config.json` let a researcher add a new histogram or table by emitting the data and registering the key — no frontend code changes. Our `manifest.json` should expose similar slots (e.g. `extra_panels: [{key, label, type: "histogram"|"table"|"image"}]`) so users can attach analysis-specific overlays without forking the viewer.

3. **Cache-aware UI hints.** Tokens with cached attribution get an underline color hint; the frontend tries cache before POST. We could mirror this for precomputed views (e.g. badge "logit lens cached" / "UMAP cached" / "needs server").

4. **Side-effect contract = "write back into the bundle."** When the backend computes something durable, it appends to the static tree so the next load is a pure-static hit. This is brilliant for shareability — POST endpoints are functionally "JSON-file generators with a network shim." Our extractor should follow this: if you precompute a new view via a CLI tool, it lands in the bundle directory and the viewer reads it as if it had always been there.

5. **The skeleton-as-spec pattern.** `data_pipeline.py` and `server.py` are deliberately `NotImplementedError`-stub files whose docstrings ARE the format contract. README explicitly says "hand them to Claude Code with your model and dataset." For neuroviz this is a powerful onboarding play: ship an extractor skeleton documenting the safetensors schema, let users adapt it to nnsight or HF directly without us maintaining N adapters.

6. **Single-prompt, framework-agnostic neutrality on storage.** HeadVis is JSON because it has to interop with whatever your model framework is. We're TL-coupled by choice, but we should make it **easy to import** — a small adapter from nnsight cache or Neuronpedia bundles into our safetensors layout (mentioned in bundle-schema.md but worth making first-class).

7. **`computeTightCameraEye`.** HeadVis computes the tightest camera distance that frames all points given Plotly's `auto-aspect` normalization. For our volumetric views we'll want analogous autoframing — fit-to-content on layer change. The math in `UmapView.svelte` lines 98–118 is reusable in r3f with minor adaptation.

8. **`overlapGroups` jitter.** `lib/jitter.js` detects coincident points and randomly samples among them on hover. We'll have the same issue with discrete attention patterns or quantized residual-stream tokens; worth borrowing the technique.

9. **`base: './'` Vite config for relative paths.** Means the built `dist/` works from any directory or file:// URL. Bundles-as-shareable-folders need exactly this.

10. **The `DATA_URL` proxy trick.** `vite.config.js` proxies `/data` to a remote URL when `DATA_URL` is set. We should support the same so a dev can point at a published bundle from localhost.

---

## 6. What we should explicitly NOT do

These are the things HeadVis already does well; reinventing them would be a strategic mistake.

1. **Per-head OV/QK PCA scatter.** HeadVis's UMAP tab is detailed, well-considered, supports multiple UMAP views with `n_neighbors`/`min_dist`, lasso clustering, custom-point projection, cross-panel highlighting, and norm-rank coloring. If a neuroviz user asks "what does L5H8's Q/K space look like?" → link them to HeadVis. We can render attention patterns in our forward-pass timeline, but we should NOT compete on the per-head Q/K/O/V projection cloud.

2. **SAE feature-pair attribution UI.** The `FeaturePairList` + `FeaturePanel` + `FeatureSnippets` trio is already polished, and the bilinear QK/OV decomposition is well-grounded in circuit theory. We have logit-lens; we shouldn't try to be a feature-pair browser in v1.

3. **Decile-bucketed top-activating sequences across a dataset.** This requires walking 20k sequences offline, which is fundamentally a different operational model than "one bundle = one prompt." We are a **per-prompt** tool. If a user wants population statistics, point them at HeadVis (or Neuronpedia for SAE features).

4. **Per-head metrics scatter.** The "induction_score / previous_token_score / pattern_entropy" head taxonomy is HeadVis's signature head-picker UX. We can show head metrics for a single prompt (a derived view), but the across-dataset scatter for picking interesting heads is HeadVis's home turf.

5. **Custom-prompt ingestion as a backend feature.** HeadVis has `add_custom_sequence` for this. We are bundle-only — the user re-runs the extractor for a new prompt. Don't bolt on a runtime tokenizer/forward-pass server; that's HeadVis's job.

---

## 7. Crisp differentiation statement

**HeadVis is a per-head, per-dataset, static-dashboard explorer; neuroviz is a per-prompt, per-forward-pass, scrubbable 3D viewer.** Where HeadVis answers "what does head L5H8 do across 20,000 sequences?" with decile-bucketed examples and Q/K/O/V projections, neuroviz answers "what happens inside the model as it processes *this single prompt*?" with timeline-scrubbed volumetric views of the residual stream, attention, and logit lens across all layers and positions. HeadVis's primary axis is the head; neuroviz's primary axis is the forward pass.

---

## 8. Risks our plan now faces given HeadVis exists

**Risk 1: Researchers already have a per-head tool, so "transformer interpretability viewer" is a busy shelf.**
*Mitigation:* Lean hard into the differentiation. Our pitch is NOT "another interp viz tool" — it's "scrubbable forward-pass + volumetric residual stream + shareable bundle." Never compete on attention-matrix rendering or per-head scatter; we'll lose.

**Risk 2: HeadVis's static-bundle architecture is genuinely good and could be extended.** A motivated user could fork HeadVis, add a "layers/positions" tab, and start eating our wedge before we ship.
*Mitigation:* (a) Ship the DAW-style timeline scrub fast — that's the part that's hardest to bolt onto a 2D-scatter mental model. (b) The TransformerLens-hook-name bundle schema and safetensors storage are real differentiators for our audience; lock those in and document them as "the neuroviz bundle format" (separate from the viewer). (c) Use r3f / volumetric idioms that genuinely *don't* fit Plotly — make our viz physically un-reimplementable in HeadVis's stack.

**Risk 3: "Anthropic" provenance is a marketing moat we can't match.**
*Mitigation:* (a) The README's "reference implementation… not maintained" framing is actually an opening — HeadVis is explicitly a frozen artifact tied to one paper, so positioning neuroviz as the *actively-developed* community tool is credible. (b) Interop story: ship an adapter that **imports HeadVis `data/` trees into neuroviz bundles** (one head's attention is just a subset of our `blocks.{i}.attn.hook_pattern`). Be the friendly downstream consumer, not a competitor.

**Risk 4: HeadVis already proves "JSON-tree bundles work; safetensors is over-engineered."** Our binary format is harder to inspect, harder to diff, harder to grep.
*Mitigation:* (a) Justify the choice — fp16 safetensors is ~5–10× smaller than JSON for dense tensors, mmap-loads fast, and TL users already speak this language. (b) Provide a CLI inspector (`neuroviz inspect bundle/`) that prints schema, shapes, byte counts. (c) Optionally support a JSON sidecar for small-prompt bundles where the binary advantage is small (e.g. < 16 tokens × 12 layers).

**Risk 5: SAE feature-pair attribution is becoming table stakes for circuit work.** HeadVis has it; we don't.
*Mitigation:* Out-of-scope for v1, explicitly. v1 = "forward-pass + residual + attention + logit lens." A v2 SAE story can come later, and HeadVis-style per-edge decomposition is one possible direction, but it isn't the flagship.

**Risk 6: Plotly + Svelte is a smaller bundle than React + r3f + Three.js.** Our static dist/ will be ~5× theirs.
*Mitigation:* Aggressive code-splitting; lazy-load r3f only when the user opens a 3D view; ship a "lite mode" 2D-only path for embedded uses.

**Risk 7: HeadVis's `context: dict` opaque-config pattern is a clean way to keep frontend/backend decoupled.** We don't have an analogous escape hatch because we're static-only.
*Mitigation:* If we ever add an optional backend (e.g. for live ablation or activation patching), borrow this pattern verbatim — make the frontend forward a per-bundle `context` field it never inspects.

---

*End of study. Total reading: README + `data_pipeline.py` (12 KB) + `server.py` (7 KB) + `package.json` + `vite.config.js` + Svelte components inventory + deep reads of `Index.svelte`, `Sidebar.svelte`, `ScatterPlot.svelte`, `SequencesTab.svelte`, `Example.svelte` (first half), `MetricsTab.svelte` (first half), `UmapView.svelte` (first 500 lines / 49 KB total), `lib/{sparse,reductions,data,stores.svelte}.js`. Paper read via section headings only — the paper HTML is bundled as an interactive Svelte app whose prose is in JS chunks, so detailed quotation isn't possible from a static fetch. The four paper case-study headings (Fuzzy Induction, A Polysemantic Attention Head, Answer Selection, Same-Set Suppression) confirm HeadVis's audience and use case: published interpretability findings demonstrated through the tool. No quotes from paper prose are claimed.*
