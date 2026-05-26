---
title: neuroviz — LLM mechanistic interpretability viewer
type: architecture
created: 2026-05-25
updated: 2026-05-25
tags: [interpretability, visualization, transformers, mech-interp, sci-viz, three.js, transformer-lens]
project_home: ~/github/sness23/neuroviz/
status: pre-alpha, active development
---

# neuroviz

A pre-rendered, browser-native viewer for what's happening inside a transformer as it processes a single prompt. **Scientific-visualization idioms (VMD / ParaView / brain viewers) and DAW-style timeline interaction applied to LLM mechanistic interpretability.**

## Context & motivation

The founding question: *can we visualize an LLM's forward pass — the flow of data, layer by layer, in a way that makes what the model is doing legible?*

Most existing interpretability visualization is 2D heatmaps and dashboards (CircuitsVis, sae_vis, Neuronpedia, BertViz, ecco, Inseq…) or 2D circuit diagrams (Anthropic's circuit-tracer, Neuronpedia attribution graphs, HeadVis per-head scatter). These are mature and well-served. The genuinely empty quadrants in the landscape are:

1. **3D / volumetric viz of real activation captures** — not pedagogy, but actual numbers from a forward pass rendered in space
2. **Timeline scrubbing of the forward pass** — treat layers as time, scrub through them like a DAW
3. **Pre-rendered, shareable bundles** for big-model interp that don't need a GPU on the visitor side

neuroviz's thesis is that **applying scientific-visualization techniques** — volumetric rendering, transfer functions, multi-representation views, brain-viewer aesthetics — combined with **DAW-style transport interaction** — scrub, play/pause, multi-track lanes, breakpoints — gives mech interp researchers a class of tools they don't have today. The name "neuroviz" picks the bio/neuro framing on purpose: this is sci-viz lineage applied to a different organ.

Audience for v1: **mechanistic interpretability researchers** comfortable with TransformerLens. Later audiences (public/educator) are downstream of the same bundle format.

## Architecture at a glance

```
   ┌─────────────────────────────┐         ┌─────────────────────────────┐         ┌──────────────────────────────┐
   │  Python extractor           │   →     │  asset bundle               │   →     │  React + r3f static viewer    │
   │  (Runpod L40S / local GPU)  │         │  manifest.json +            │         │  DAW (tracks + transport)     │
   │  TransformerLens hooks      │         │  activations.safetensors +  │         │  Volumetric (slice stack)     │
   │                             │         │  precomputed/logit_lens     │         │  Compare Theatre (side-by-side)│
   └─────────────────────────────┘         └─────────────────────────────┘         └──────────────────────────────┘
       neuroviz capture                       bundles/<model>/run_<hash>/              vite build → static dist/
```

- **Extractor** runs once per (model, prompt) on a GPU. Heavy compute happens here.
- **Bundle** is a versioned, shareable directory. ~0.7 MB for GPT-2 small, ~2 MB for gpt2-medium per prompt.
- **Viewer** is a pure static web app. No backend, no GPU dependency for visitors. URL state makes every selection deep-linkable.

This split is deliberate: heavy compute is reproducible and offline; the viewer is cheap to host and link to; the bundle is the publishable artifact that travels with the demo.

## Bundle format (v0.2)

```
bundles/<model_slug>/<run_id>/
├── manifest.json
├── activations.safetensors
├── precomputed/
│   ├── logit_lens.safetensors        (top-k IDs + probs per layer/position)
│   └── logit_lens_strings.json       (decoded top-k strings, sidecar)
└── panels/                            (optional, user analysis overlays)
    └── <panel_key>.{json|safetensors|png}
```

Key choices:

- **TransformerLens hook names verbatim** as canonical keys: `blocks.5.hook_resid_post`, `blocks.7.attn.hook_pattern`, `blocks.3.attn.hook_z`, `blocks.2.hook_mlp_out`. Researchers can grep them in TL source; no naming layer to maintain.
- **One bundle = one (model, prompt) forward pass.** Corpora are just directories of bundles. Multi-prompt views read N bundles.
- **safetensors for tensors, JSON for manifest.** safetensors handles named tensors with per-tensor metadata, streams well, has a TypeScript reader; JSON manifest is small and human-diffable.
- **Storage dtype f16** by default. 5–10× smaller than JSON for dense tensors; mmap-loads fast.
- **`extra_panels` slot** in the manifest (HeadVis-inspired, see comparison below) lets users attach analysis overlays without forking the viewer.

Size sanity (fp16 storage):

| model         | n_layers | d_model | 64-token bundle |
|---------------|----------|---------|----------------|
| GPT-2 small   | 12       | 768     | ~0.7 MB         |
| GPT-2 medium  | 24       | 1024    | ~2 MB           |
| Llama 3.2 1B  | 16       | 2048    | ~5 MB (est.)    |
| Llama 3 8B    | 32       | 4096    | ~150 MB residuals + 270 MB attn — needs subsampling/LOD |

Full schema spec in `docs/bundle-schema.md`.

## Components

### Python extractor (`src/neuroviz/`)

```
src/neuroviz/
├── __init__.py            # version
├── cli.py                 # typer CLI dispatch
├── extractor.py           # capture(spec, out_root) → bundle_dir
├── inspect.py             # neuroviz inspect <bundle>
└── import_headvis.py      # neuroviz import-headvis <data-dir>
```

CLI surface:

| command | purpose |
|---|---|
| `neuroviz version`              | print version |
| `neuroviz info --model gpt2`    | load via TL and dump architecture summary (smoke test) |
| `neuroviz capture "<prompt>" --model gpt2` | run forward pass with hooks, write a bundle |
| `neuroviz inspect <bundle-dir>` | print manifest summary, tensor shapes, byte counts (makes safetensors as legible as JSON) |
| `neuroviz reindex --out bundles` | rebuild `bundles/index.json` for the viewer's picker (also auto-called after every capture) |
| `neuroviz import-headvis <data-dir>` | convert a HeadVis `data/` tree into attention-only neuroviz bundles |

The extractor uses `transformer_lens.HookedTransformer.from_pretrained()` + `model.run_with_cache(tokens, names_filter=...)` to capture: residual stream pre/mid/post per layer, attention patterns, per-head z outputs, MLP output. 72 hook tensors per GPT-2 small forward pass. Logit lens is precomputed: for each (layer, position), the top-k token IDs and probabilities from unembedding the residual stream — plus decoded strings as a JSON sidecar so the viewer can render predictions without shipping a 50k-row vocab file.

### Web viewer (`web/`)

Stack: **React 18 + react-three-fiber + three.js + Vite + TypeScript**, plus drei (OrbitControls, Stats, Html) and leva. No backend.

```
web/src/
├── App.tsx                       # top-level: bundle loading, layout, URL sync
├── bundle/                       # bundle loader + safetensors parser
│   ├── types.ts                  # manifest/index/loader TS types
│   ├── safetensors.ts            # minimal parser, ~150 lines
│   ├── float16.ts                # IEEE 754 f16 → f32 decode
│   ├── loader.ts                 # loadBundle, loadBundleIndex
│   └── bundle.ts                 # Bundle class w/ typed accessors
├── daw/                          # DAW (timeline + tracks + transport)
│   ├── DawProvider.tsx           # owns reducer, URL sync, play loop, keyboard
│   ├── state.ts                  # DawState, reducer, context
│   ├── url-state.ts              # useUrlParams hook (popstate-driven)
│   ├── DAW.tsx                   # layout
│   ├── TokenStrip.tsx            # clickable prompt chips
│   ├── Track.tsx                 # one (L × T) heatmap with cursor
│   ├── TransportBar.tsx          # play/pause/step + scrub
│   ├── BundlePicker.tsx          # picker dropdown w/ "compare with" submenu
│   ├── tracks.ts                 # metric computation (logit-lens p, attn entropy, MLP norm, resid norm)
│   └── theme.ts                  # shared colors + sizes (Phoenix palette)
└── volumetric/                   # 3D viewport
    ├── Volumetric.tsx            # top-level r3f component, camera presets, graceful degradation
    ├── VolumetricStack.tsx       # stacked transparent slice planes, cursor box, hover tooltips
    ├── volume.ts                 # build slice DataTextures from a bundle
    └── Controls.tsx              # HTML overlay: hook selector, threshold/gamma sliders, camera presets
```

Three coordinated views, all driven from a single `DawContext` so the cursor stays in lockstep:

- **Volumetric Residual Stream**: stack of 12 (or N) transparent DataTexture planes, one per layer, additively blended back-to-front. Bipolar colormap (red = positive activation, blue = negative). Transfer-function controls: threshold slider (discards voxels below |value|^γ), gamma slider. Four camera presets (iso / front / side / top). Hover tooltips show `(layer, pos, dim, ±value)`. Cursor box at the (current layer, current pos) column. Faint cage outline for orientation.
- **DAW (timeline)**: token strip (clickable chips with current pos highlighted) + four metric tracks (logit-lens p(top1), attn entropy, ‖mlp_out‖, ‖resid_post‖) rendered as (L × T) heatmaps with cursor row/column highlights. Transport bar at the bottom: ⏮ ▶ ⏭, scrub slider, `L05/12 P07/8 t=0.55 · 4× layers/s` readout. Play loop advances `t` via requestAnimationFrame. Keyboard: space (play/pause), arrows (step layer), shift+arrows (step position).
- **Comparison Theatre**: when `?cmp=<bundle-path>` is in the URL, the top half splits into two side-by-side r3f Canvases (each with its own Volumetric + Controls panel labeled A/B), and the DAW tracks double up — `A · logit-lens p(top1)` above `B · logit-lens p(top1)`, etc. Both viewports + both track sets stay synchronized via the shared transport `t` ∈ [0, 1]; each side derives its own layer = `round(t × (n_layers − 1))`. The header shows both predictions: `top pred: A ruins p=0.044  B Paris p=0.358`.

URL state (round-trip restored via `restoringFromUrl` + `replaceState` pattern, full grammar in `docs/url-state.md`):

| key | meaning |
|---|---|
| `bundle` | path under `bundles/` (e.g. `gpt2/run_f0ab0621`) |
| `cmp`    | secondary bundle path; presence enables Compare Theatre |
| `layer`  | active layer index |
| `pos`    | active token position |
| `hook`   | residual stage (`resid_pre`/`mid`/`post`) or `mlp_out` |
| `play`   | `0` paused / `1` playing |
| `t`      | transport position 0..1 across the forward pass |
| `th`     | volumetric threshold |
| `g`      | volumetric gamma |
| `cam`    | camera preset (`iso`/`front`/`side`/`top`) |

### HeadVis import adapter (`src/neuroviz/import_headvis.py`)

Reads a HeadVis `data/` tree (`config.json` + `heads/L{l}H{h}.json`) and reorganizes the sparse-COO attention by `sequence_id` into one neuroviz bundle per sequence. Missing (sequence, layer, head) cells are filled with uniform-attention fallback so the tensor is well-formed; a `headvis_import` manifest field records actual coverage per layer. Imported bundles contain only attention patterns — no residual, no MLP, no logit lens (HeadVis doesn't store those).

The viewer **gracefully degrades** for partial bundles:
- `Bundle.hasResidual()` / `hasMlp()` / `hasAttention()` / `hasHook(name)` predicates
- DAW filters tracks to those whose data exists (HeadVis bundle shows only `attn entropy`)
- Volumetric shows a clean "attention-only bundle" explainer instead of throwing
- Logit-lens header readout shows `—` when not present

This makes neuroviz the friendly downstream consumer of HeadVis bundles rather than a competitor — see comparison below.

## Key design decisions

| decision | alternative considered | why |
|---|---|---|
| TransformerLens hook names as canonical bundle keys | framework-agnostic JSON (HeadVis-style) | Narrower audience but zero translation cost. v1 user is an interp researcher who already speaks TL — `blocks.5.hook_resid_post` is the contract they already understand. nnsight / Neuronpedia importers can be added later as adapters. |
| Pre-render-only viewer | live inference backend (FastAPI + GPU pool) | Cheap static hosting, no GPU dependency for visitors, shareable URLs are the killer feature, "look at this with me" is the social loop. Live inference can be a v2 hosted feature. |
| React + react-three-fiber | Svelte + Plotly (HeadVis stack) | Native 3D substrate via three.js is the part HeadVis structurally can't bolt on. We pay the bundle-size cost (~5× heavier dist/) for genuine 3D capability. |
| Slice-stack volumetric | true raymarched 3D-texture volume rendering | 12 textured planes per bundle, ~10k texels per slice. Interactive at 60 FPS with no shader work. Looks like real volume rendering thanks to additive blending. Can graduate to raymarching later. |
| safetensors for tensors | per-head JSON files (HeadVis-style) | f16 safetensors is ~5–10× smaller than JSON for dense tensors and mmap-loads instantly. `neuroviz inspect` covers the readability concern. |
| sci-viz framing | generic "transformer viz" | The differentiator. The lit review confirmed sci-viz idioms applied to LLMs is an essentially empty quadrant. The bio/neuro-viz lineage is the distinctive lens. |

## Landscape — lit review highlights

Full landscape in `lit-review.md` (592 lines, web-verified). The shape of the field as of 2026-05:

**Saturated / well-served**
- **2D widgets and dashboards**: CircuitsVis, sae_vis, Neuronpedia (SAE feature browser), BertViz, ecco, Inseq, OpenAI Microscope, OpenAI Transformer Debugger.
- **2D circuit graphs**: Anthropic's circuit-tracer (uses transcoders not SAEs; lives at `safety-research/circuit-tracer`; supports Gemma-2 2B, Llama-3.2 1B/3.1 8B, Qwen-3 0.6B–14B, GPT-OSS 20B, Gemma-3), Neuronpedia attribution graphs.
- **3D architecture pedagogy**: one mature artifact — Brendan Bycroft's `bbycroft.net/llm`. Architecture-only, not activation-driven.

**Near-empty white space neuroviz targets**
- **3D activation viz on real captures**: Penzai/Treescope renders NDArrays but not spatially; no LLM-specific 3D viewer exists at research-grade quality.
- **Volumetric / sci-viz idioms applied to LLMs**: streamlines, transfer functions, isosurfaces, VolMap-style densities are absent from the interp toolkit.
- **Timeline scrubbing of forward passes / training**: static animations exist; interactive DAW-style scrubbing does not.
- **Debugger-style breakpoints in forward passes**: TDB had a primitive version (frozen). No modern artifact.
- **Pre-rendered bundles for browser exploration of big-model interp**: HeadVis (Anthropic 2026) is the new precedent; Neuronpedia hosts dashboards but not full activation captures.
- **NLA-driven legible labeling of every voxel**: now feasible thanks to Anthropic's 2026 NLA release. Pairs naturally with volumetric.

**Top 5 ranked project ideas (from lit review)**
1. **Volumetric Residual Stream** (flagship) — *shipped in v1*
2. **Forward-Pass DAW** — *shipped in v1*
3. **Pythia Training Atlas** — pre-render captures at every Pythia checkpoint, scrub training step, watch induction heads crystallize
4. **NLA Tooltip Everywhere** — compute a natural-language description for every (token, layer) voxel; hover → "this representation thinks about: 'France's capital'"
5. **SAE Feature Atlas with VMD-style multi-representation** — 3D atlas of SAE/transcoder features as glyphs whose shape encodes activation pattern, with swappable scatter / isosurface / connectivity views

**Risks called out by lit review**
- *"Pretty but not useful"* — each artifact needs a "the new thing you can now do is X" story.
- *"Too generic"* — specificity to mech-interp objects (named heads, SAE features, NLA labels) is the antidote.
- *Pre-rendering tax* — bundles balloon for large models; need LOD / streaming (Neuroglancer is the reference) before Llama 8B+.
- *Adoption* — interp researchers live in notebooks; browser tools must be cheaper to invoke than `display(circuitsvis.attention(...))`, or have a clear "look at this with me" sharing story.

## HeadVis comparison

Full comparison in `headvis-study.md` (256 lines, 3944 words, sourced directly from the HeadVis repo). Crisp summary:

> **HeadVis is a per-head, per-dataset, static-dashboard explorer; neuroviz is a per-prompt, per-forward-pass, scrubbable 3D viewer.** HeadVis answers "what does L5H8 do across 20,000 sequences?" with decile-bucketed examples and Q/K/O/V projections. neuroviz answers "what happens inside the model as it processes *this single prompt*?" with timeline-scrubbed volumetric views of the residual stream, attention, and logit lens across all layers and positions. HeadVis varies the head along the primary axis; neuroviz varies the layer.

**What neuroviz borrows from HeadVis**

- **URL state convention** — every meaningful selection deep-linkable, with `restoringFromUrl` / `initialLoadDone` flags to prevent load↔render clobbering. neuroviz implements the same pattern in `web/src/daw/url-state.ts` + `DawProvider.tsx`.
- **Side-effect contract: write back into the bundle** — backend-computed views land in the static tree so the next load is a pure-static hit. POST endpoints are "JSON-file generators with a network shim." Our extractor follows this: precomputed views (logit_lens, future UMAP) live in `precomputed/` and the viewer reads them as if always there.
- **`extra_panels` slot** in manifest (analog of HeadVis's `custom_plots` / `custom_tables`) for user analysis overlays without viewer forks.
- **Skeleton-as-spec onboarding** — HeadVis ships `data_pipeline.py` as a `NotImplementedError` skeleton whose docstring IS the format contract; README literally says "hand it to Claude Code with your model." Our extractor is similarly self-documenting.
- **`base: './'` in Vite + `DATA_URL` proxy** — makes `dist/` work from any path or `file://` URL; lets dev point at a published bundle.

**What neuroviz explicitly does not build** (HeadVis owns it; link out instead)

- **Per-head OV/QK PCA/UMAP scatter clouds** — HeadVis's UmapView is 49 KB of polished code with multiple UMAP views, lasso clustering, custom-point projection, norm-rank coloring. If a user asks "what does L5H8's Q/K space look like?" → point them at HeadVis.
- **SAE feature-pair attribution UI** — HeadVis's `FeaturePairList` + `FeaturePanel` + `FeatureSnippets` trio is well-grounded in circuit theory.
- **Decile-bucketed top-activating sequences across a dataset** — fundamentally different operational model from "one bundle = one prompt." We are per-prompt by design.
- **Per-head metrics scatter for head-picker UX** — induction_score / pattern_entropy taxonomy is HeadVis's signature.
- **Custom-prompt runtime ingestion as a backend feature** — we're bundle-only.

**Interop**: `neuroviz import-headvis <data-dir>` converts HeadVis bundles into partial neuroviz bundles (attention only). The viewer gracefully degrades. Position: friendly downstream consumer, not competitor.

**Risks HeadVis creates and our mitigations**

- *Per-head tool already exists* → lean hard into the 3D + scrubbing differentiation; never compete on attention-matrix rendering or per-head scatter.
- *HeadVis architecture could be extended* by a motivated fork → ship DAW + Volumetric fast (hardest to bolt onto a 2D-scatter mental model); use r3f idioms physically un-reimplementable in Plotly.
- *Anthropic provenance is a marketing moat* → HeadVis is explicitly a "reference implementation, not maintained" tied to one paper; position neuroviz as the actively-developed community tool.
- *safetensors over-engineered vs JSON tree* → ship `neuroviz inspect` so bundles are as legible as JSON; the fp16 + mmap + TL-fluency advantages stand.

## Current status (2026-05-25)

### Shipped

- **Python extractor + CLI**: `version | info | capture | inspect | reindex | import-headvis`. End-to-end tested on GPT-2 / gpt2-medium.
- **Bundle schema v0.2**: TL canonical hook names, safetensors + JSON, decoded logit-lens strings sidecar, `extra_panels` slot, `panels/` directory.
- **TypeScript bundle loader**: minimal safetensors parser, IEEE 754 f16 decode (bit-exact vs Python: verified `[0.3091, 0.0722, 0.5186, ...]` matches), typed `Bundle` class with `hook()` accessor + `hasResidual()`/`hasMlp()`/`hasAttention()` predicates.
- **DAW**: four metric tracks (logit-lens p(top1), attn entropy, ‖mlp_out‖, ‖resid_post‖) on the new Phoenix palette (black → navy → electric blue → magenta → red → hot-gold). Token strip with clickable chips. Transport bar with play/pause/step/scrub. Keyboard shortcuts. Tracks collapsible.
- **Volumetric Residual Stream**: 12 (or N) stacked DataTexture planes, bipolar colormap, threshold + gamma + camera-preset controls, hover tooltips with raycast → `(layer, pos, dim, value)`, cursor box, cage outline.
- **Comparison Theatre**: side-by-side viewports + dual A/B tracks, synchronized cursor + transport via shared `t`, dual top-pred readout in header, "+ compare" picker in DAW header.
- **HeadVis import adapter** + end-to-end test against a synthetic 4-layer × 3-head × 5-sequence fixture (5 partial bundles produced and rendered in the viewer with the graceful-degradation path).
- **Bundle picker** with auto-discovery via `bundles/index.json` (extractor keeps it fresh; `neuroviz reindex` rebuilds manually).
- **Full URL state**: `bundle`, `cmp`, `layer`, `pos`, `hook`, `play`, `t`, `th`, `g`, `cam` all round-trip via `replaceState` (continuous) and `pushState` (discrete transitions).

### Bundle inventory (13 bundles)

| model | run_id | prompt | top-pred (final layer, final pos) |
|---|---|---|---|
| gpt2 | f0ab0621 | The Eiffel Tower is in | " ruins" p=0.044 |
| gpt2 | 54166acc | The capital of France is | " reeling" |
| gpt2 | 39a027a3 | IOI (When John and Mary went to the store, John gave a drink to) | " Mary" p=0.994 ✓ |
| gpt2 | 901d5b10 | 1 2 3 4 5 6 | " 7" ✓ |
| gpt2-medium | 0e744321 | The Eiffel Tower is in | " Paris" p=0.358 ✓ |
| gpt2-medium | 79796ca6 | The capital of France is | " Paris" ✓ |
| gpt2-medium | a5a95b7c | IOI | " Mary" ✓ |
| gpt2-medium | 3e004176 | 1 2 3 4 5 6 | " 7" ✓ |
| fixture-mini-headvis | (5 runs) | synthetic | (attention-only) |

### Kill demo

```
?bundle=gpt2/run_f0ab0621&cmp=gpt2-medium/run_0e744321&pos=7&layer=11
```

Same prompt ("The Eiffel Tower is in"), same shared cursor at the final position. Header reads:

> top pred: **A** ruins p=0.044   **B** Paris p=0.358

GPT-2 small doesn't know the Eiffel Tower is in Paris; gpt2-medium does. The Compare Theatre makes the model-scale jump immediately visible. Same demo works for "The capital of France is" (small: "reeling"; medium: "Paris").

### Deferred (with rationale)

- **NLA tooltip everywhere** — gated on Anthropic's NLA model availability. Pushed up to #4 in the lit review's project ranking because the 2026 NLA release makes it tractable for the first time.
- **Public deploy / hosting** — depends on hosting decision and on having a first "showcase" bundle worth deploying.
- **Streamlines on volumetric** — per-token residual trajectory through layers as 3D curves. Natural follow-up to the slice stack; would meaningfully sharpen the visual identity.
- **Diff mode in Compare Theatre** — A−B as a third lane per metric, highlighting where the models genuinely disagree.
- **Per-viewport independent threshold/gamma/preset** — currently shared in Compare mode for simplicity.
- **More models** — Pythia 1.4B (for induction-head emergence demos), Llama 3.2 1B/3B, Qwen 2.5 1.5B. Pythia in particular unlocks the Pythia Training Atlas (project idea #3).
- **HeadVis adapter against real data** — the adapter ships and is verified on a synthetic fixture; no real HeadVis `data/` tree has been processed yet.
- **Custom shader path on volumetric** — current additive-blending is bright/forgiving but not "true" volume rendering. Worth doing for visual quality once the basics are stable.

## Running it

### Python extractor

```bash
cd ~/github/sness23/neuroviz
pip install -e .                                # uses paperz conda env; torch + transformers already present
neuroviz capture "The Eiffel Tower is in" --model gpt2
neuroviz capture "The capital of France is" --model gpt2-medium
neuroviz inspect bundles/gpt2-medium/run_79796ca6
neuroviz reindex                                # auto-called after capture, but available manually
```

Heavy models (Llama 3 8B etc.) should run on Runpod (L40S default, H100 for larger). Local 8–16GB GPU is for iteration on small models (GPT-2, Pythia 1.4B, Llama 3.2 1B/3B, Qwen 2.5 1.5B).

### Web viewer

```bash
cd ~/github/sness23/neuroviz/web
npm install
npm run dev      # opens at http://localhost:5173/ (or next free port)
```

Deep-linkable URL params:

```
?bundle=gpt2/run_f0ab0621&layer=8&pos=2&cam=front&th=0.15
?bundle=gpt2/run_f0ab0621&cmp=gpt2-medium/run_0e744321&pos=7&layer=11
```

`DATA_URL=https://your-host/bundles npm run dev` proxies `/bundles` to a published location so dev can run against remote bundles.

### HeadVis import

```bash
neuroviz import-headvis /path/to/headvis/data --out bundles --max-bundles 10
```

Writes attention-only bundles under `bundles/<headvis-model>-headvis/`. The viewer detects partial bundles via `bundle.hasResidual()` and gracefully renders only available tracks + an explainer in the volumetric viewport.

## Related

- `lit-review.md` (in-repo, 592 lines) — full landscape, web-verified, citations to spot-check before external use
- `headvis-study.md` (in-repo, 256 lines) — full HeadVis architecture deep-dive sourced directly from the repo
- `docs/bundle-schema.md` (in-repo) — bundle format spec v0.2
- `docs/url-state.md` (in-repo) — URL grammar for deep-linking + `restoringFromUrl` pattern
- `ideas.md` (in-repo) — the original brainstorm
- Project memory at `~/.claude/projects/-home-sness-github-sness23-neuroviz/memory/` — distilled facts about the project, the v1 decisions, the HeadVis comparison, and user-profile context

— *neuroviz, 2026-05-25*
