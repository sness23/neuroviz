# neuroviz

Applying neuroscience-visualization and scientific-visualization idioms (VMD, ParaView, brain viewers, volumetric rendering, flow fields) to LLM mechanistic interpretability — combined with DAW/debugger-style interaction (timeline scrubbing, breakpoints, inspectors).

## Status

Pre-alpha. Lit review in progress (`lit-review.md`).

## Architecture

```
┌──────────────────┐    ┌───────────────┐    ┌──────────────────┐
│ neuroviz CLI     │ →  │ asset bundle  │ →  │ React + r3f      │
│ (cloud GPU)      │    │ (manifest +   │    │ viewer (static)  │
│ TransformerLens  │    │  safetensors) │    │                  │
└──────────────────┘    └───────────────┘    └──────────────────┘
```

- **Extractor (Python):** runs on Runpod (L40S / H100), captures activations from open models, writes asset bundles
- **Asset bundle:** versioned, shareable; schema TBD post-lit-review
- **Viewer (React + react-three-fiber):** static web app, loads bundles, no live inference

## Develop

### Python extractor

```bash
pip install -e .
neuroviz version
neuroviz info --model gpt2
neuroviz capture "The Eiffel Tower is in" --model gpt2
```

`capture` writes a bundle to `bundles/<model>/run_<hash>/` — see `docs/bundle-schema.md` for the format. Heavier models (Llama 3 8B, etc.) should run on Runpod. Local 8-16GB GPU is for iteration on small models (GPT-2, Pythia 1.4B, Llama 3.2 1B/3B).

### Web viewer

```bash
cd web
npm install
npm run dev
```

## Layout

- `src/neuroviz/` — Python extractor package
- `web/` — React + r3f viewer (Vite)
- `bundles/` — generated asset bundles (gitignored)
- `docs/bundle-schema.md` — bundle format spec
- `lit-review.md` — landscape of existing interp visualization work
- `ideas.md` — original brainstorm

## First-sprint artifacts (in flight)

1. **Forward-Pass DAW** — timeline-scrub the forward pass; multi-track lanes for logit lens, attention, SAE/MLP
2. **Volumetric Residual Stream** — token × hidden-dim × layer voxel field with transfer functions, slice planes, isosurfaces

Both drive off the same bundle. See ranked project ideas in `lit-review.md` for the longer arc.
