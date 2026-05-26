# neuroviz Literature Review

**Project thesis:** Apply scientific-visualization and neuroscience-visualization idioms (VMD, ParaView, brain viewers, volumetric rendering, flow fields) to LLM mechanistic interpretability, combined with DAW/debugger-style interaction (timeline scrubbing, breakpoints, inspectors). Pre-rendered asset bundles for heavy compute, browser viewer for interaction.

**Methodology note:** This review combines training-knowledge synthesis (cutoff Jan 2026) with direct HTTP fetches of READMEs, GitHub API metadata, and live web pages to verify URLs and pull current content. Every URL below was reachable (HTTP 200 + sensible content) at fetch time or is omitted. Specific paper claims and authorship were spot-checked against the Transformer Circuits Thread index and tool READMEs. Where a fact is uncertain it is flagged.

**Critical discovery during this review:** Anthropic released **HeadVis** (2026) at https://transformer-circuits.pub/2026/headvis/index.html and https://github.com/anthropics/headvis — and architecturally it is the closest existing prior art to neuroviz: Svelte frontend, static JSON data bundle from a Python pipeline, no backend required, exactly the "pre-render then explore" pattern. Also new in 2026: **Natural Language Autoencoders (NLAs)** at https://transformer-circuits.pub/2026/nla/index.html — a method that auto-generates human-readable text descriptions of any residual-stream activation. Both significantly reshape the positioning analysis in section 8.

---

## 1. Existing interpretability visualization tools and libraries

### Core mech-interp Python libraries (extraction + hook layer)

- **TransformerLens** (Neel Nanda, maintained by Bryce Meyer) — https://github.com/TransformerLensOrg/TransformerLens
  - Loads 50+ open-source language models with a unified hook-based interface that exposes every internal activation. The v3 line introduces `TransformerBridge` (default, preserves raw HuggingFace numerics) replacing the older `HookedTransformer.from_pretrained`. v3 also adds experimental Mamba-1/Mamba-2 SSM bridges with hookable projections and a `compute_effective_attention` utility that materializes Mamba-2's SSD attention for comparison with transformer attention. Created as an open replacement for Anthropic's internal Garcon tool.
  - **Relevance:** The default extraction layer for mech-interp. Adopting TransformerLens hook-point names (`blocks.{n}.attn.hook_z` etc.) in neuroviz's bundle schema buys community familiarity for free. Mamba support means neuroviz could include SSM models alongside transformers from day one.

- **SAELens** (Joseph Bloom, Curt Tigges, Anthony Duong, David Chanin / Decode Research) — https://github.com/decoderesearch/SAELens
  - SAE training + analysis library. `HookedSAETransformer` (originally in TransformerLens 2.x, moved here in v2.0+) splices SAEs into a TransformerLens hook graph. Inference works with any PyTorch model, HF, nnsight. Hosts a large pretrained-SAE catalog and integrates tightly with Neuronpedia. Now on v6 (major refactor).
  - **Relevance:** The realistic upstream when you want SAE features in your bundle. Pulls from the same pretrained-SAE catalog as Neuronpedia.

- **nnsight** (NDIF team, Northeastern; Fiotto-Kaufman, David Bau et al.) — https://github.com/ndif-team/nnsight, paper https://arxiv.org/abs/2407.14561
  - PyTorch-native intervention library. `with model.trace(...)` defines lazy interventions; can execute locally or remotely against the NDIF cluster (which hosts large models for free research access). Cleaner ergonomics than raw hooks for editing residual streams.
  - **Relevance:** The realistic backend for "render an intervention sweep on 70B+ without owning the GPUs." Pre-render via NDIF, ship bundle to browser.

- **pyvene** (Stanford NLP; Wu, Geiger, Arora, Huang, Wang, Goodman, Manning, Potts) — https://github.com/stanfordnlp/pyvene, NAACL 2024 demo paper https://arxiv.org/abs/2403.07809
  - Library for composable interventions on PyTorch models. Interventions are dict-serializable (sharable on HuggingFace), composable, work on any PyTorch architecture (RNNs, CNNs, ResNets, Mamba, transformers). Foundation for DAS / boundless DAS.
  - **Relevance:** If neuroviz wants to visualize *causal* interventions as first-class objects (not just observed activations), pyvene's intervention algebra is the cleanest schema.

- **circuit-tracer** (safety-research / Anthropic ecosystem; Ameisen et al., Lindsey et al., 2025) — https://github.com/safety-research/circuit-tracer
  - Implements attribution-graph computation from the 2025 "Attribution Graphs" papers (methods.html and biology.html). Builds a `ReplacementModel` that swaps in pretrained **transcoders** (PLTs / CLTs — per-layer / cross-layer transcoders, *not* SAEs). Three operations: (1) compute attribution graph between transcoder features, error nodes, input tokens, output logits; (2) visualize and annotate; (3) intervene by setting features to arbitrary values. Available transcoder sets cover Gemma-2 2B, Llama-3.2 1B / 3.1 8B, Qwen-3 0.6B–14B, GPT-OSS 20B, Gemma-3 270M–27B. Backends: TransformerLens (default) or nnsight (experimental, broader HF support). Tutorial: https://www.neuronpedia.org/gemma-2-2b/graph
  - **Relevance:** The most direct prior art for "circuit-level interp visualization on real activations." Viewer is a 2D force-directed graph. neuroviz's positioning relative to circuit-tracer is *3D spatial layout + scrubbing across token position* — same attribution data, embedded in (token, layer, feature-cluster) space rather than planar force-directed.

- **attribution-graphs-frontend** (Anthropic) — https://github.com/anthropics/attribution-graphs-frontend
  - Snapshot of the frontend code from "Biology of a Large Language Model" and "Circuit Tracing." Bare-bones (`npx hot-server`); production version lives on Neuronpedia.
  - **Relevance:** Reference for "what Anthropic's circuit-graph UI looks like as code." Worth studying before building a competing viewer.

- **HeadVis** (Anthropic, 2026) — https://github.com/anthropics/headvis, paper https://transformer-circuits.pub/2026/headvis/index.html
  - Reference implementation (unmaintained "research artifact" license) of an attention-head investigation tool. Static-first Svelte frontend with optional Python server. Per-head data bundle includes: scatter of all heads with configurable axes (layer, head index, induction score, prev-token score, entropy, …), per-head attention patterns sampled by decile, per-head PCA + UMAP of Q/K/O/V activation spaces, and SAE-feature attributions through QK and OV circuits. Pipeline outputs `data/heads/L{l}H{h}.json` and `data/umap/L{l}H{h}.json`, with format contracts fully spec'd in `data_pipeline.py` docstrings as a Claude-Code-targeted skeleton.
  - **Relevance:** **Closest architectural prior art for neuroviz.** Same Python-pipeline-to-static-JSON-to-Svelte-frontend pattern; same target audience; same "make it scale by pre-rendering" insight. Differences neuroviz can lean into: HeadVis is per-head, mostly 2D, no temporal scrubbing, no spatial residual-stream view, no SAE-feature-atlas view. **Read this repo before doing anything else.**

- **CircuitsVis** (Alan Cooney + Neel Nanda, 2023) — https://github.com/TransformerLensOrg/CircuitsVis
  - React/TypeScript component library shipped as both NPM and PyPI packages. Components render inline in Jupyter or to static HTML: `colored_tokens`, `attention_patterns`, `attention_heads`, `topk_tokens`, etc. Demo gallery at https://transformerlensorg.github.io/CircuitsVis
  - **Relevance:** Direct prior art for "JS components for interp"; narrower scope (per-widget, not per-document). neuroviz can ingest CircuitsVis input formats and extend.

- **PySvelte** (Anthropic, 2021) — https://github.com/anthropics/PySvelte
  - Original Anthropic library for embedding Svelte components into Python notebooks. Marked "TOTALLY UNSUPPORTED" but historically important — the Transformer Circuits Thread's first interactive figures were built with it. Demonstrates the data-flow neuroviz inherits: NumPy → SciJs `ndarray` → Svelte component → notebook/HTML, with a `.publish()` method that ships a standalone-shareable page.
  - **Relevance:** The architectural philosophy (Python → component → standalone-sharable-page) is precisely what neuroviz should target.

- **sae_vis / sae-vis** (Callum McDougall) — https://github.com/callummcdougall/sae_vis
  - Reproduces Anthropic's "Towards Monosemanticity" feature dashboards as standalone HTML. Two views: **feature-centric** (one feature → top-activating sequences from a dataset, logit effects, neuron alignment) and **prompt-centric** (one prompt → which features score highest by various metrics). v0.3.0 adds OthelloGPT SAEs with linear probes, attention-output SAEs with max-DFA visualized, and tokens labeled with `(batch, seq)` indices + Δ correct-token probability on ablation. *Note from README:* author is no longer actively maintaining; SAELens has subsumed most use cases.
  - **Relevance:** The de facto SAE feature dashboard. neuroviz can either import sae_vis-generated JSON directly or replicate the schema. The two-view split (feature-centric vs. prompt-centric) is a navigation primitive neuroviz should preserve.

- **Neuronpedia** (Joseph Bloom, Curt Tigges et al., Decode Research) — https://www.neuronpedia.org
  - Community hub for SAE features. Hosts pre-computed dashboards across many models/SAEs (GPT-2 small, Gemma-2 2B Gemma Scope, Llama Scope, etc.), auto-interpretation labels, search by description, live activation testing, and **the circuit-tracer attribution-graph viewer** (the Dallas → Austin → Texas-capital circuit walkthrough lives there). Steering controls in the graph view.
  - **Relevance:** The shared infrastructure layer. neuroviz should consume Neuronpedia features via its API rather than re-cataloging; a neuroviz 3D feature-atlas could plausibly live as a Neuronpedia overlay.

- **Penzai + Treescope** (Daniel Johnson, Google DeepMind) — https://github.com/google-deepmind/penzai, https://github.com/google-deepmind/treescope, ICML 2024 MechInterp Workshop paper https://arxiv.org/abs/2408.00211
  - JAX library expressing transformer models as legible pytree data structures, designed for "doing stuff with models after they have been trained" — interpretability, model surgery, ablations, training-dynamics inspection. Ships a reference transformer compatible with Gemma / Llama / Mistral / Pythia weights. Treescope is the companion pretty-printer that auto-renders any-dim NDArrays inline in Colab/IPython, with first-class array visualization. `pz.select(...).at_instances_of(...)` is a much cleaner selector grammar than the PyTorch hook pattern.
  - **Relevance:** **Important addition.** Penzai is the JAX-side analogue of TransformerLens. Treescope's automatic NDArray rendering is the closest thing to an "everything is hoverable" interp UX inside notebooks. neuroviz can borrow Treescope's array-glyph aesthetic.

- **BertViz** (Jesse Vig, 2019) — https://github.com/jessevig/bertviz
  - **Head view** (attention as bipartite arc diagram per head), **model view** (small-multiples grid of all heads), **neuron view** (per-Q-and-K dot-product breakdown). Jupyter widgets that work with most HF transformer models. Originally extended Llion Jones' Tensor2Tensor viz.
  - **Relevance:** Establishes the visual vocabulary for attention. neuroviz almost has to support a BertViz-style attention view as a familiar baseline.

- **ecco** (Jay Alammar) — https://github.com/jalammar/ecco
  - "Explain, analyze, and visualize NLP language models." Interactive Jupyter widgets: input saliency, layer-by-layer prediction (logit-lens style), neuron-factor analysis (NMF on activations), token-rank evolution. Supports GPT-2, BERT, RoBERTa, T5, T0.
  - **Relevance:** Pedagogically-oriented precursor. Token-rank-across-layers is a 1D version of neuroviz's residual-stream-as-volume.

- **LIT — Learning Interpretability Tool** (Google PAIR) — https://github.com/PAIR-code/lit, https://pair-code.github.io/lit/
  - General-purpose browser-based model exploration platform. Standalone server or notebook-embedded. Local explanations (salience), aggregate analysis (slicing, custom metrics, embedding spaces), counterfactual generation, side-by-side model comparison. Framework-agnostic. The "L" rebrand from *Language* to *Learning* reflects added image + tabular support.
  - **Relevance:** Closest existing analogue to "an integrated browser-based interp environment." LIT is dataset-level (slicing, counterfactuals); neuroviz can complement by being mechanism-level.

- **Inseq** (Sarti et al.) — https://github.com/inseq-team/inseq
  - Sequence-attribution library for seq2seq / decoder-only models. Wraps Captum-style methods (integrated gradients, gradient×activation, attention rollout). Notebook viz of attribution heatmaps.
  - **Relevance:** Upstream for input-attribution overlays.

### Tools focused on specific phenomena

- **OpenAI Transformer Debugger (TDB)** (Mossing, Bills, Tillman, Dupré la Tour, Cammarata, Gao, Achiam, Yeh, Leike, Wu, Saunders, 2024) — https://github.com/openai/transformer-debugger
  - React frontend + Python activation-server backend for exploring GPT-2 small. "Why does the model output A instead of B?" workflow: find contributing components (neurons / attention heads / SAE latents), see their auto-generated explanations, simulate activations from the explanations, intervene on the forward pass. Combines OpenAI's automated-interpretability output with sparse autoencoders.
  - **Relevance:** Direct prior art for "interp debugger as a frontend." Limited to GPT-2 small. neuroviz can extend the debugger framing to research-scale models via pre-rendering.

- **OpenAI automated-interpretability** — https://github.com/openai/automated-interpretability
  - Backend library for "neurons can explain neurons." Generates and scores natural-language explanations for individual neurons / latents. Powers TDB's explanation strings.
  - **Relevance:** Upstream tooling for auto-interp labels.

- **OpenAI sparse_autoencoder** — https://github.com/openai/sparse_autoencoder
  - TopK SAE training code from Gao, Goh et al. (2024) "Scaling and Evaluating Sparse Autoencoders."

- **Anthropic Natural Language Autoencoders (NLAs)** (2026) — https://transformer-circuits.pub/2026/nla/index.html
  - **New in 2026.** An NLA = activation-verbalizer (LLM module producing a natural-language description from an activation) + activation-reconstructor (LLM module mapping description back to activation), trained jointly with RL to reconstruct residual-stream activations. The text outputs are human-readable explanations of internal state; deltas-of-explanations reconstruct back into steering vectors. Applied during pre-deployment audits of Claude Opus 4.6, including detection of *unverbalized evaluation awareness*. Training code and trained NLAs released for popular open models.
  - **Relevance:** **Critical for neuroviz.** NLAs solve "every voxel of the residual stream becomes legible text" — pre-compute NLA descriptions for every (token, layer) and render as tooltips / labels on every voxel of the 3D residual stream. The closest current method to giving neuroviz visceral semantic labels everywhere.

- **Gemma Scope viewer** (Lieberum et al., DeepMind + Neuronpedia) — https://www.neuronpedia.org/gemma-scope
  - Public demo of Gemma-2 SAE features: search by meaning, steered-generation demo, per-feature pages.
  - **Relevance:** Best-in-class "interp viz as a public demo."

- **OpenAI Microscope** — https://microscope.openai.com (live status in 2026 not confirmed here)
  - Vision-domain neuron atlas (Inception, CLIP). Per-neuron pages with feature-vis synthesis.

### Lenses and probing libraries

- **tuned-lens** (Belrose, Furman, Smith, Halawi, McKinney, Ostrovsky, Biderman, Steinhardt, 2023; FAR + EleutherAI) — https://github.com/AlignmentResearch/tuned-lens, paper https://arxiv.org/abs/2303.08112
  - Trains an affine "translator" at each layer that maps the residual stream into a layer-specific approximation of the unembedding. Shows what the model would predict if you cut off at this layer. Improves on the bare logit lens (which reuses the final unembedding directly). HF Space at https://huggingface.co/spaces/AlignmentResearch/tuned-lens
  - **Relevance:** Foundational temporal/spatial signal neuroviz should always show as a baseline overlay.

- **logit lens (original)** — nostalgebraist's 2020 LessWrong post; code at https://github.com/nostalgebraist/transformer-utils

- **baukit** (David Bau) — https://github.com/davidbau/baukit
  - Utility library used throughout the ROME/MEMIT/locating-and-editing lineage. `TraceDict` / `Trace` context managers prefigure nnsight-style hook abstractions.

- **Patchscopes** — original paper Ghandeharioun, Caciularu, Pearce, Dixon, Geva (2024); no canonical Google repo found at fetch time. Community implementations include https://github.com/jeanne-s/Patchscopes and https://github.com/obvslib/obvs.
  - Decode internal representations by patching into a separate prompt that asks "what does this mean?"
  - **Relevance:** Very natural fit for neuroviz — Patchscopes-decode every voxel. NLAs (above) are the 2026 successor.

### Steering and intervention libraries

- **repeng / representation-engineering** (Theia Vogel) — https://github.com/vgel/repeng
  - "Make your llama want to talk about elephants." Trains control vectors from a small contrastive dataset; applies them at inference.
  - **Relevance:** Direct fit for a neuroviz "steering mixer."

- **refusal_direction** (Andy Arditi et al., 2024) — https://github.com/andyrdt/refusal_direction
  - Computes the rank-1 direction in residual-stream space that mediates chat-model refusal.
  - **Relevance:** Canonical 1D-slider demo.

### SAE training libraries (data sources for neuroviz)

- **EleutherAI/sparsify** — https://github.com/EleutherAI/sparsify — TopK SAEs.
- **saprmarks/dictionary_learning** — https://github.com/saprmarks/dictionary_learning — research SAEs, intentionally hackable.
- **OpenAI sparse_autoencoder** — see above.
- **SAEBench** (Adam Karvonen) — https://github.com/adamkarvonen/SAEBench — benchmark suite.
  - **Relevance:** Any can produce dictionaries that feed neuroviz; SAELens is most production-ready.

### Historically-relevant tools

- **exBERT** (Ben Hoover, Hendrik Strobelt, Sebastian Gehrmann; IBM/Harvard) — https://github.com/bhoov/exbert (website exbert.net)
  - 2019–2020. Pick a token in BERT, see attention; corpus search for similar-context tokens; side-by-side input/corpus view.
  - **Relevance:** Surprisingly mature interactive interp environment from pre-mech-interp era. Revival pattern: model-internal view + dataset-retrieval view, linked.

- **kmeng01/rome** — https://github.com/kmeng01/rome — official ROME implementation with causal tracing.
- **likenneth/othello_world** — https://github.com/likenneth/othello_world — Othello-GPT board-state probe code.

- **Lucid / Lucent** — feature-vis libraries (vision domain). Historical context for the activation-atlas lineage.

---

## 2. Notable interactive 3D / spatial LLM visualizations

The honest summary: **there is very little here for LLMs.** Most existing 3D viz is either pedagogical (showing the *architecture*, not the activations on a specific input) or vision-domain.

- **Brendan Bycroft, "LLM Visualization"** — https://bbycroft.net/llm
  - Three.js walkthrough of nano-GPT and GPT-2/-3 architectures. Every tensor in the forward pass is drawn as a 3D box; scrolling narrative lights up matmuls, attention math, layer norms. Activations shown are toy/sample, not real captures.
  - **Relevance:** Closest aesthetic neighbor to neuroviz. Differences: Bycroft visualizes the *architecture* on illustrative data and is linear; neuroviz visualizes *real activations* on *user-chosen prompts* and is exploratory.

- **Polo Club Transformer Explainer** (Cho, Park, Wright, Polo Chau et al., GT) — https://poloclub.github.io/transformer-explainer/
  - In-browser GPT-2 small running on ONNX/transformers.js; animated forward pass with user-typed prompts. Mostly 2D-with-perspective.
  - **Relevance:** Existence proof that small-model in-browser inference is feasible.

- **TensorFlow Embedding Projector** (Smilkov, Carter, Cai et al., Google) — https://projector.tensorflow.org
  - Generic 3D projector (PCA, t-SNE, UMAP) for arbitrary embedding tensors. Lasso, search, multi-method, mature WebGL.
  - **Relevance:** Reference for "how to make a 3D scatter usable." neuroviz adds temporal and causal dimensions.

- **Activation Atlas (vision)** (Carter, Armstrong, Schubert, Johnson, Olah, Distill, 2019) — https://distill.pub/2019/activation-atlas/
  - Zoomable 2D UMAP grid of InceptionV1 channel activations; each cell rendered with feature-vis synthesis. Vision-only.
  - **Relevance:** North-star example. Language models have no comparable artifact — flagship neuroviz target.

- **HeadVis attention-head scatter (Anthropic, 2026)** — see Section 1. 2D scatter, but per-head Q/K/O/V PCA/UMAP views are 3D in spirit.

- **Anthropic attribution-graph viewer** — see Section 1. 2D force-directed graphs.

- **OpenAI Microscope (vision)** — 2D atlas; design inspiration only.

- **GAN / VAE latent-space walkers** — slider-driven exploration of high-dim latent directions; mostly image generative models.

- **Nomic Atlas** — https://atlas.nomic.ai — hosted large-embedding 2D map with semantic labels.
  - **Relevance:** Best-in-class LOD/streaming for very large embedding sets.

- **3Blue1Brown Manim videos on attention** — not interactive; visual idiom (residual stream as moving point in high-D space) is influential.

**Bottom line:** Bycroft + Polo Club + Embedding Projector + Activation Atlas are the only widely-known interactive 3D pieces, and none visualize *real activation captures from a chosen prompt on a research-scale LLM*. neuroviz's positioning is wide open.

---

## 3. Key interpretability papers worth visualizing

Each entry: visualizable content + which spatial/temporal idiom suits it. URLs verified against the Transformer Circuits Thread index.

### Transformer Circuits Thread (Anthropic) — index at https://transformer-circuits.pub

- **A Mathematical Framework for Transformer Circuits** (Elhage et al., 2021) — https://transformer-circuits.pub/2021/framework/index.html
  - Decomposition of attention-only transformers into virtual heads; QK/OV circuits; Q-/K-/V-composition. Residual stream as the central object.
  - **Visualize:** Residual stream as 3D volume (tokens × hidden-dim × layer); heads as "rotation operators" on slices; composition as flow lines. **High priority — the geometric mental model neuroviz can make literal.**

- **In-context Learning and Induction Heads** (Olsson et al., 2022) — https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
  - Phase transition during training; induction heads as the mechanism behind in-context learning.
  - **Visualize:** Per-token, per-head attention patterns on repeated sequences. Cross-checkpoint timeline of heads switching on.

- **Toy Models of Superposition** (Elhage et al., 2022) — https://transformer-circuits.pub/2022/toy_model/index.html
  - Superposition geometry as polytopes in low-D latent spaces.
  - **Visualize:** Paper already has beautiful 3D figures. Make them interactive. **Strong flagship explorable candidate.**

- **Towards Monosemanticity** (Bricken, Templeton et al., 2023) — https://transformer-circuits.pub/2023/monosemantic-features/index.html
  - SAEs extract monosemantic features from a 1-layer transformer.
  - **Visualize:** sae_vis covers per-feature. neuroviz extension: features in residual-stream geometry.

- **Scaling Monosemanticity** (Templeton et al., 2024) — https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
  - SAEs on Claude 3 Sonnet; Golden Gate Bridge feature; feature splitting; feature families.
  - **Visualize:** Feature splitting as dendrogram across SAE widths; families as clusters; steering effect on outputs.

- **Sparse Crosscoders for Cross-Layer Features** (Lindsey et al., 2024) — https://transformer-circuits.pub/2024/crosscoders/index.html
  - Features that span layers.
  - **Visualize:** Naturally layered — features as columns rising through z = layer.

- **Privileged Bases in the Transformer Residual Stream** (Elhage et al., 2023) — https://transformer-circuits.pub/2023/privileged-basis/index.html
  - Kurtosis spikes per neuron; residual basis not fully rotation-invariant.

- **Circuit Tracing: Revealing Computational Graphs** (Ameisen et al., 2025) — https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- **On the Biology of a Large Language Model** (Lindsey, Gurnee, Olah et al., 2025) — https://transformer-circuits.pub/2025/attribution-graphs/biology.html
  - Attribution graphs between transcoder features on Claude 3.5 Haiku. Famous Dallas → Austin → Texas-capital walkthrough.
  - **Visualize:** Anthropic released 2D graphs; neuroviz extension is 3D layout (depth = layer, x = token, y = feature cluster) with edge bundling + time-scrubbing through token generation.

- **Crosscoders for Model Diffing** (2024) — https://transformer-circuits.pub/2024/model-diffing/index.html
  - Features differing between pre-RLHF and post-RLHF models.

- **Emergent Introspective Awareness in LLMs** (2025) — https://transformer-circuits.pub/2025/introspection/index.html
  - Models have some access to their own internal states.

- **Natural Language Autoencoders** (2026) — section 1.
- **HeadVis** (2026) — section 1.
- **Interference Weights** (2025) — https://transformer-circuits.pub/2025/interference-weights/index.html
- **Faithfulness Toy Model** (2025) — https://transformer-circuits.pub/2025/faithfulness-toy-model/index.html

### Locality / editing / circuits

- **ROME — Locating and Editing Factual Associations** (Meng, Bau et al., 2022) — https://github.com/kmeng01/rome, paper https://arxiv.org/abs/2202.05262
  - Causal tracing locates factual recall to specific MLP layers.
  - **Visualize:** Causal-tracing heatmap (token × layer × restoration probability) as scrubbable 3D scene. **Strong neuroviz showcase candidate.**

- **MEMIT** (Meng et al., 2023) — mass-edit factual associations.

- **Function Vectors** (Todd, Li et al., 2024) — https://github.com/ericwtodd/function_vectors
  - In-context tasks summarized by a single residual-stream vector patched into other contexts.
  - **Visualize:** Vector arithmetic in residual space as literal arrows; patch as "splice" on timeline.

- **Interpretability in the Wild / IOI Circuit** (Wang, Variengien et al., 2023; https://arxiv.org/abs/2211.00593)
  - IOI in GPT-2 small; named heads (name movers, S-inhibition, duplicate-token, backup name movers).
  - **Visualize:** Explicit subgraph with named heads. **Canonical test case for any circuit visualizer.**

- **Refusal Direction** (Arditi, Obeso et al., 2024) — https://github.com/andyrdt/refusal_direction
  - Rank-1 direction mediating chat-model refusal.

- **Othello-GPT world model** (Li et al., 2022; Nanda 2023 follow-up) — https://github.com/likenneth/othello_world
  - Board-state probe from middle-layer activations.
  - **Visualize:** Render the 8×8 board live alongside the GPT forward pass.

- **Finding Neurons in a Haystack** (Gurnee, Nanda et al., 2023; https://arxiv.org/abs/2305.01610) — sparse probing.

### SAE-era papers

- **Sparse Autoencoders Find Highly Interpretable Features** (Bricken et al. / Anthropic; Cunningham et al., 2023, parallel work).
- **Scaling and Evaluating Sparse Autoencoders** (Gao, Goh et al., OpenAI, 2024) — TopK SAEs. https://github.com/openai/sparse_autoencoder
- **Improving Dictionary Learning with Gated SAEs** (Rajamanoharan et al., DeepMind, 2024).
- **JumpReLU SAEs** (Rajamanoharan et al., DeepMind, 2024).
- **Gemma Scope: Open Sparse Autoencoders Everywhere All at Once on Gemma 2** (Lieberum et al., 2024).
- **Llama Scope** (OpenMOSS / Shanghai AI Lab community, 2024) — author list not verified.
- **Transcoders / Cross-Layer Transcoders** (Ameisen et al., 2025; foundation of circuit-tracer).

### Lenses / probing

- **Logit Lens** (nostalgebraist, 2020) — LessWrong post; https://github.com/nostalgebraist/transformer-utils
- **Tuned Lens** (Belrose et al., 2023) — https://github.com/AlignmentResearch/tuned-lens
- **Patchscopes / Future Lens** (Ghandeharioun, Caciularu, Pearce, Dixon, Geva, 2024).
- **Natural Language Autoencoders** (Anthropic 2026).

### Training dynamics / phase transitions

- **Progress Measures for Grokking via Mechanistic Interpretability** (Nanda, Chan, Lieberum, Smith, Steinhardt, ICLR 2023 Spotlight; https://arxiv.org/abs/2301.05217) — modular addition; model rotates into Fourier basis.
- **Grokking** (Power et al., 2022).
- **Pythia checkpoint suite** (Biderman et al., 2023; https://github.com/EleutherAI/pythia) — 154 checkpoints across 8 sizes (70M–12B). EleutherAI markets it as "the hub for interpretability and learning dynamics."
- **Toy Model of Universality** (Chughtai, Chan, Nanda, ICML 2023; https://arxiv.org/abs/2302.03025).
- **Towards Automated Circuit Discovery (ACDC)** (Conmy et al., 2023; https://arxiv.org/abs/2304.14997).

---

## 4. Distill.pub / explorable explanations

### Distill articles directly relevant

- **The Building Blocks of Interpretability** (Olah et al., 2018) — composable attribution + activation matrix view.
- **Feature Visualization** (Olah, Mordvintsev, Schubert, 2017) — optimization-based feature synthesis.
- **Zoom In: An Introduction to Circuits** (Cammarata et al., 2020) — https://distill.pub/2020/circuits/zoom-in/
- **An Overview of Early Vision in InceptionV1** (Olah et al., 2020).
- **Activation Atlas** (Carter et al., 2019) — https://distill.pub/2019/activation-atlas/
- **Attention Is Not Only a Weight** (Kobayashi et al., 2020) — vector-norm-weighted attention viz.
- **Visualizing Memorization in RNNs** (Madsen, 2019).
- **Visual Exploration of Gaussian Processes** (Görtler et al., 2019) — gold-standard non-NN explorable.
- **Why Momentum Really Works** (Goh, 2017); **Markov-chain Monte Carlo Interactive Gallery** (Feng).
  - **Relevance:** Design language neuroviz inherits — clean SVG/Svelte components, hover-driven detail, light prose interleaved with interaction.

### Anthropic blog / Transformer Circuits Thread interactive figures

- "Toy Models of Superposition" — interactive polytopes.
- "Scaling Monosemanticity" — embedded feature browser.
- "Biology of an LLM" — attribution-graph widget; source at anthropics/attribution-graphs-frontend.
- "HeadVis" — head scatter + UMAP views; source at anthropics/headvis.
- "Natural Language Autoencoders" — case-study walkthroughs.
  - **Relevance:** Publication mode neuroviz should aspire to — a research paper that *is* the tool.

### Bret Victor / explorable-explanation lineage

- **Bret Victor** — "Up and Down the Ladder of Abstraction," "Explorable Explanations," "Inventing on Principle." Design philosophy.
- **Nicky Case** — https://explorabl.es ; "Parable of the Polygons," "Evolution of Trust." Choice-driven explorables.
- **Amit Patel / Red Blob Games** — visual algorithms; hover-driven explainers.
  - **Steal:** The user is always *making choices* that change the visualization, not just hovering.

---

## 5. Adjacent / cross-disciplinary inspiration

### Scientific visualization tools

- **VMD — Visual Molecular Dynamics** (Humphrey, Dalke, Schulten, UIUC) — https://www.ks.uiuc.edu/Research/vmd/
  - Molecular renderer with deep idiomatic vocabulary: cartoon, surface, ribbon, ball-and-stick, NewCartoon, isosurface, volumetric (VolMap), **trajectory player**. Tcl scripting.
  - **Idioms to port:** (1) trajectory player → scrub time through a forward pass; (2) representations panel → multiple simultaneous views of the same data with different encodings; (3) text selection language → `"layer 4..8 and head 0..3 and abs(act) > 2"`; (4) VolMap → voxelize a scattered point cloud into a continuous field. **Highest-priority sibling tool.**

- **ParaView / VTK** (Kitware) — https://www.paraview.org
  - Pipeline-based scientific viz. Reader → filter → renderer DAG. Glyphs, streamlines, isosurfaces, threshold filters, clip planes, transfer-function editors.
  - **Idioms to port:** (1) pipeline / filter graph for activation tensors; (2) transfer-function editor for volumetric rendering; (3) streamlines; (4) glyph fields.

- **ChimeraX / UCSF Chimera** (RBVI, UCSF) — https://www.cgl.ucsf.edu/chimerax/
  - Cryo-EM density maps (real volumetric data) overlaid on atomic models.
  - **Idioms to port:** density-map ↔ structure overlay; per-residue coloring.

- **Mol*** (RCSB / EMBL-EBI) — https://molstar.org
  - WebGL-based structural viewer in the browser; spiritual successor to PyMOL/Chimera for the web. React-friendly architecture (engine + plugin + state-management).
  - **Relevance:** Existence proof for publication-quality scientific viz in a browser.

- **PyMOL, OVITO** — desktop molecular and materials-science viz; idioms similar to VMD.

- **Volumetric / flow-field idioms to port:**
  - *Direct volume rendering* with transfer functions.
  - *Isosurfaces* — "show me the surface where SAE-feature-1234 fires above threshold."
  - *Streamlines / pathlines* — particle traces through a vector field; natural for "follow this token's residual vector through layers."
  - *Line integral convolution (LIC)* — textured rendering of flow fields.
  - *Glyph fields* — oriented shapes at sample points.

### Neuroscience visualization

- **Allen Brain Atlas** — https://portal.brain-map.org
  - Multi-scale 3D mouse/human brain viewer. Hierarchical region selection, gene-expression overlays, connectivity matrices.
  - **Idioms to port:** hierarchical region selection (layer → block → submodule → head); overlay channels (SAE feature density on top of attention pattern).

- **Neuroglancer** (Google / Connectomics, Jeremy Maitin-Shepard et al.) — https://github.com/google/neuroglancer, live demo https://neuroglancer-demo.appspot.com
  - WebGL viewer for petabyte-scale volumetric data (EM connectomics). Multi-resolution chunked loading (Neuroglancer-precomputed, N5, Zarr/OME-Zarr, NIfTI, Deep Zoom). Four-pane: three orthogonal cross-sections + free 3D view, sharing center position; arbitrary cross-section orientation. Annotation layers. Pure client-side (data served via HTTP).
  - **Idioms to port:** (1) chunked LOD loading — exactly the architecture neuroviz needs for pre-rendered bundles streamed as you scrub; (2) cross-section planes — slice through residual-stream volume at any angle; (3) annotation layers; (4) URL state — every camera + selection reproducible from a URL. **Highest priority among neuro tools — neuroviz can plausibly start as "Neuroglancer for transformers."**

- **FlyWire / CAVE** (Princeton / U Wash; H.S. Seung lab) — https://flywire.ai
  - Crowd-sourced *Drosophila* connectome reconstruction; per-neuron 3D meshes; synaptic connection graphs.
  - **Idioms to port:** per-neuron mesh aesthetic; connection graph in 3D.

- **BrainBrowser** (McGill MNI) — in-browser MRI volumes + surface meshes.

- **MRtrix3, DSI Studio, FreeSurfer, MRIcroGL** — tractography rendering of white-matter fibers.
  - **Idiom:** Tractography rendering of millions of curved fibers with depth-of-field and color-by-direction is a *direct* visual analogue of residual-stream flow.

- **HCP Connectome Workbench** — connectivity matrix + surface viewer. Maps onto attention/feature-cooccurrence matrices.

- **Vaa3D, Imaris** — 3D microscopy.

### DAW / debugger / game interfaces

- **DAWs — Ableton Live, Logic Pro, Bitwig, Reaper, FL Studio, Cubase**
  - **Idioms to port:** (1) transport bar; (2) multi-track timeline (each track = layer / head / feature); (3) automation lanes (intervention sweep over token position); (4) mixer view (per-layer ablation faders); (5) send/return (patch activations); (6) Ableton clip launcher (saved intervention recipes).

- **Chrome DevTools** — https://developer.chrome.com/docs/devtools/
  - Breakpoints, step-into / step-over, watch expressions, call stack.
  - **Idioms to port:** activation breakpoint; watch list; step-into-submodule; source-map back to model code.

- **IDA Pro / Ghidra / Binary Ninja** — reverse-engineering tools.
  - **Idioms:** cross-reference graph; disassembly + control-flow-graph dual view; type annotation (researcher labels propagate).

- **RenderDoc / Nsight / PIX** — GPU debuggers.
  - **Idioms:** per-draw-call inspection → per-matmul inspection; texture inspector → tensor inspector; frame timeline → forward-pass timeline.

- **Game-engine editors (Unreal, Unity, Godot)** — scene-graph + property-inspector fits "tree of modules + activations as properties."

### Existing sci-viz ↔ ML-interp bridges

The agent could not verify a prominent existing bridge between these communities. Adjacent attempts:
- **IEEE VIS / TVCG papers** on attention, RNN state — DeepEyes, RNNVis, AttentionFlow, Seq2Seq-Vis (2017–2020). Mostly 2D, small models, not adopted by modern interp. Worth reading to learn what didn't stick.
- **Lucid / Lucent** — vision-domain.
- **Penzai / Treescope** — gestures toward sci-viz aesthetic but notebook-centric.

**The genuine gap:** A tool that takes scientific-viz craft (transfer functions, streamlines, isosurfaces, multi-rep, trajectory scrubbing) seriously AND speaks fluently to current mech-interp objects (SAEs, transcoders, attribution graphs, hooks). This is neuroviz's home territory.

---

## 6. Higher-dimensional / dimensionality-reduction viz for ML

- **t-SNE** (van der Maaten, Hinton, 2008) — standard; slow, distorts global structure.
- **UMAP** (McInnes, Healy, Melville, 2018) — default in modern interp work. Used by HeadVis for per-head Q/K/O/V projection.
- **PaCMAP, TriMap, h-NNE** — newer alternatives.
- **PCA** — heavy use; HeadVis combines PCA + UMAP per-head.
- **Procrustes / CCA / SVCCA** (Raghu et al., 2017) — cross-model alignment.
- **Linear probes** — same family.

### Tools

- **TensorFlow Embedding Projector** — section 2.
- **Nomic Atlas** — https://atlas.nomic.ai
- **UMAP.py + Bokeh / Plotly** — common notebook stack.
- **Cosmograph** — large-graph WebGL viewer.

### Beyond-2D-scatter approaches

- 3D scatter with linked views — Embedding Projector.
- Force-directed graph in 3D — attribution-graph viewer is planar; 3D is open.
- Manifold rendering — rare for NN activations.
- Hyperbolic embeddings — Nickel & Kiela, 2017; natural for hierarchical features.
- TDA / Mapper — Naitzat et al. 2020 applied to NN activations.

### Activation atlases

- **Carter, Armstrong, Schubert, Johnson, Olah (2019)** — original Activation Atlas (vision).
- **Goh, Cammarata et al.** — CLIP multimodal neurons.
- **No canonical language-model activation atlas yet** — neuroviz opportunity.

---

## 7. Training dynamics visualization

- **Olsson et al. (2022) Induction Heads** — phase transition. Existing viz: static line plots.
  - **Neuroviz extension:** Scrub training step; watch attention pattern crystallize. Connor Kissane's Colab replication lives in the TransformerLens demo folder.

- **Pythia checkpoint suite** (Biderman et al., 2023) — https://github.com/EleutherAI/pythia
  - 154 checkpoints, 8 sizes. Tigges et al., Quirke et al., many follow-ups.
  - **Neuroviz angle:** Pre-render activation captures at every Pythia checkpoint for a fixed prompt; render evolving residual-stream volume. New artifact.

- **Grokking** (Power et al., 2022; Nanda et al., 2023; Liu et al., 2022).
  - **Visualize:** Fourier-basis transition as literal rotation; PCA across training showing abrupt geometric change.

- **Developmental Interpretability / SLT lineage** (Hoogland, Wang, Carroll, Murfet et al., 2024) — training as motion through a landscape; RLCT estimates flag phase transitions.

- **OthelloGPT viz** (Li et al., 2022; Nanda follow-up) — board-state probes across training.

- **Quantifying Memorization** (Carlini et al.) — memorization grows monotonically; time-evolving heatmap candidate.

### Existing tools (limited)

- **Weights & Biases, TensorBoard, Aim, Neptune** — training metrics + occasional embedding projector. None do *internal-structure visualization across checkpoints* seriously.
- **Penzai / Treescope** — array-glyph view across checkpoints is possible but no dedicated artifact.

---

## 8. Gaps, white space, and concrete project ideas

### Synthesis of the landscape (post-fact-check)

- **2D widgets:** saturated. CircuitsVis, sae_vis, BertViz, ecco, Inseq.
- **2D graphs / dashboards:** maturing fast. circuit-tracer + Neuronpedia attribution graphs, HeadVis per-head scatter+UMAP. *Anthropic is moving aggressively here; neuroviz should not try to compete on 2D circuit graphs.*
- **3D architecture pedagogy:** one mature artifact (Bycroft).
- **3D activation viz on real captures:** **near-empty.** Penzai/Treescope renders NDArrays but not spatially; no LLM-specific 3D viewer exists.
- **Volumetric / scientific-viz idioms applied to LLMs:** **empty.** Streamlines, transfer functions, isosurfaces, VolMap-style densities not in the interp toolkit.
- **Timeline scrubbing of forward passes / training:** **largely empty.** Static animations exist; interactive DAW-style scrubbing does not.
- **Debugger-style breakpoints in forward passes:** TDB had a primitive version (frozen). No modern artifact.
- **Pre-rendered bundles for browser exploration of big-model interp:** **near-empty.** HeadVis is the new precedent (same architecture neuroviz plans). Neuronpedia hosts dashboards, not full activation captures.
- **Legible labeling of every voxel:** **now feasible.** NLAs (Anthropic 2026) make Patchscopes-style natural-language labeling of every residual-stream voxel tractable for the first time.
- **Cross-checkpoint and cross-model atlases as interactive artifacts:** essentially empty.

White space concentrates on: (a) **3D / volumetric / flow representations of real activation captures**, (b) **timeline + DAW interaction over forward passes and training**, (c) **NLA / Patchscopes-driven legible labeling of every voxel**, (d) **the gap above 2D circuit graphs**. neuroviz's stated angle hits all four.

### Risks

- **"Pretty but not useful."** Pair each artifact with "the new thing you can now do is X."
- **"Too generic."** Embedding Projector falls here. Specificity to mech-interp objects (SAE/transcoder features, named heads, attribution edges, NLA labels) is the antidote.
- **Pre-rendering tax.** Bundles balloon for large models. Need LOD / streaming (Neuroglancer is the reference). HeadVis shows per-head budget is tractable; full residual stream may need aggressive subsampling on Llama-8B+.
- **Adoption.** Interp researchers live in notebooks. Browser tools must be cheaper than `display(circuitsvis.attention(...))`, or have a clear "look at this with me" sharing story.
- **HeadVis tailwind/headwind.** HeadVis (2026) establishes the static-bundle Svelte pattern and may attract similar projects; positive (validates the architecture) but creates competition for the obvious adjacent tool. neuroviz must lead with the *3D + scrubbing + scientific-viz craft* differentiation.

### Ten concrete project ideas, ranked

**1. The Residual Stream as Volumetric Field (flagship).**
3D voxel grid (token × hidden-dim × layer). Activation magnitude rendered as density with a transfer-function editor. Slice planes, isosurfaces ("where neuron 1473 fires above threshold"), streamlines following each token's residual vector through layers. Built on react-three-fiber; bundle is captured tensors from a single forward pass + a few precomputed UMAP/PCA projections. GPT-2 small first → Pythia 1.4B → Llama 3 8B with hidden-dim subsampling. **Why first:** strongest novel visual, exercises full bundle pipeline, defines neuroviz identity, sits in the empty quadrant.

**2. The Forward-Pass DAW.**
Transport bar scrubbing token-by-token (within a token, layer-by-layer). Multi-track lanes: per-layer tuned-lens prediction; per-head attention rose; SAE feature activations; per-neuron activations; intervention automation. Click track → add breakpoint. Drop clip → fire intervention. Prototype interaction grammar on tiny models first. **Why high:** unique interaction model; works in 2D so it's a hedge.

**3. Pythia Training Atlas.**
Pre-render activation captures for a fixed prompt set at every Pythia checkpoint. Scrub training step; residual-stream volume morphs; induction-head emergence visible as attention-rose pattern crystallizing; behavioral metrics probe at the bottom. **Why:** data already exists; uniquely visceral demo; tractable on Runpod L40S; lands in a hot subarea.

**4. NLA Tooltip Everywhere.**
Compute an NLA-style natural-language description for every (token, layer) voxel in a forward pass using Anthropic's 2026 NLA models. Hover any voxel → "this representation thinks about: France's capital." Feasible at GPT-2 / Pythia scale; tractable at Llama 8B with sampling. **Why high (and rising):** Anthropic's 2026 NLA release makes this realistic *now*. Turns numbers into legible labels; pairs naturally with project #1.

**5. SAE Feature Atlas with VMD-style Multi-Representation.**
3D atlas of SAE/transcoder feature decoders (UMAP to 3D, or hyperbolic). Each feature is a glyph whose shape encodes activation pattern (sphere = always-on, spike = rare-but-strong, ring = periodic) and color = auto-interp category. Multiple simultaneous representations: same data as scatter, density isosurface, connectivity graph, swappable like VMD. **Why:** sae_vis solved 1D feature-by-feature; the atlas of all features is missing.

**6. The Causal-Tracing Diorama.**
ROME-style causal tracing as a volumetric scrubbable scene. Pick a factual prompt ("The Eiffel Tower is in"); volume shows token × layer × restoration-probability; lights up the MLP layer that owns the fact; "Edit" button mass-edits via MEMIT and re-renders. **Why:** visceral, well-defined, paper-anchored.

**7. Attribution-Graph Volumetric Layout (over circuit-tracer).**
Take attribution-graph JSON from circuit-tracer (or Neuronpedia's API) and lay out in 3D: depth = layer, x = token, y = within-layer cluster (UMAP of feature decoders). Edge bundling. Paint a feature → see all incoming/outgoing edges. Double-click → drill into NLA description. **Why:** sits adjacent to Anthropic's flagship interp output, reuses circuit-tracer JSON, demonstrably improves on planar layout. *Lower than naïvely ranked because Anthropic + Neuronpedia are heavily invested in 2D here.*

**8. Steering Mixer.**
Ableton-mixer aesthetic: vertical channel strips, one per SAE feature (or steering direction). Each strip: fader (steering coefficient), mute/solo, automation lane (per-token schedule), meter showing natural activation. Output: live-generated text. **Why:** steering is hot, no good UI exists; directly-usable-tomorrow; lowest 3D content, highest near-term adoption.

**9. The Comparison Theatre.**
Two (or more) models side by side, same prompt, synchronized scrubbing. Diff viz: which layers agree, which diverge; cross-model SAE/transcoder feature alignment as a Sankey. Use cases: universality (Gurnee et al.), pre-RLHF vs. post-RLHF (model-diffing), checkpoint comparison. **Why:** model-diffing is hot in 2025/2026.

**10. Connectome View of Attention (with HeadVis as upstream).**
Render heads as nodes in a 3D layout with edges weighted by Q/K/V-composition strength. FlyWire per-neuron-mesh aesthetic: each head gets a "shape" derived from its OV pattern. Brush-select heads to see joint contribution on a chosen input. *HeadVis's per-head primitives feed straight in.* **Why:** under-explored; static-structural inter-head communication viz is rare.

### Ranking rationale

1, 2, 4 are the strongest "neuroviz identity" plays — they exploit the empty volumetric/temporal/labeling quadrants. 3 and 6 are the highest "research artifact people will cite" plays. 7 sits adjacent to Anthropic's hot artifact but with the caveat that you're competing with their resources. 5 and 10 are VMD-lineage atlas pieces. 8 is the directly-usable-tomorrow demo. 9 is the model-diffing capstone.

### Suggested first sprint (4–6 weeks)

**Project #2 (Forward-Pass DAW) on GPT-2 small, then bolt #1 (Volumetric Residual Stream) onto the main viewport.** Together they define interaction grammar + rendering substrate everything else extends. Add #4 (NLA tooltips) the moment Anthropic's NLA release is reproducible on small open models. **Before starting, read https://github.com/anthropics/headvis end-to-end** — closest existing architecture; shows what worked and what's still missing.

---

## Open questions for the user

- **First user.** Mech-interp researcher (tool) vs. policy/comms audience (public explorable) vs. educator (curriculum). Visual language and rendering budget differ.
- **Coupling tightness to TransformerLens / SAELens / Neuronpedia / nnsight / circuit-tracer / HeadVis.** Adopting their formats accelerates adoption; constrains the bundle schema.
- **Penzai/JAX vs. TransformerLens/PyTorch?** TL dominates the community; Penzai/Treescope is technically nicer (named axes, selector grammar). neuroviz could be torch-first but Treescope-array-glyph compatible.
- **Publication unit: paper or website?** Distill-style sites are powerful but expensive. Transformer Circuits papers are now *both* — every paper ships a viewer. neuroviz can target the same.
- **Static-pre-rendered vs. live-inference budget split?** Determines whether the local dev path needs Pythia-tier inference or only bundle replay.

---

## Verified URLs (spot-check anchor — fetched during this review)

All of the following returned HTTP 200 with sensible content during this fact-check.

GitHub (READMEs read end-to-end where relevant):
- https://github.com/TransformerLensOrg/TransformerLens
- https://github.com/TransformerLensOrg/CircuitsVis
- https://github.com/callummcdougall/sae_vis
- https://github.com/decoderesearch/SAELens
- https://github.com/ndif-team/nnsight
- https://github.com/stanfordnlp/pyvene
- https://github.com/safety-research/circuit-tracer
- https://github.com/anthropics/headvis
- https://github.com/anthropics/attribution-graphs-frontend
- https://github.com/anthropics/PySvelte
- https://github.com/openai/transformer-debugger
- https://github.com/openai/sparse_autoencoder
- https://github.com/openai/automated-interpretability
- https://github.com/PAIR-code/lit
- https://github.com/jessevig/bertviz
- https://github.com/jalammar/ecco
- https://github.com/inseq-team/inseq
- https://github.com/AlignmentResearch/tuned-lens
- https://github.com/nostalgebraist/transformer-utils
- https://github.com/davidbau/baukit
- https://github.com/kmeng01/rome
- https://github.com/ericwtodd/function_vectors
- https://github.com/andyrdt/refusal_direction
- https://github.com/likenneth/othello_world
- https://github.com/google-deepmind/penzai
- https://github.com/google-deepmind/treescope
- https://github.com/saprmarks/dictionary_learning
- https://github.com/EleutherAI/sparsify
- https://github.com/adamkarvonen/SAEBench
- https://github.com/EleutherAI/pythia
- https://github.com/vgel/repeng
- https://github.com/google/neuroglancer
- https://github.com/bhoov/exbert

Hosted artifacts:
- https://www.neuronpedia.org
- https://transformer-circuits.pub (Anthropic Transformer Circuits Thread index)
- https://transformer-circuits.pub/2026/headvis/index.html
- https://transformer-circuits.pub/2026/nla/index.html
- https://transformer-circuits.pub/2025/attribution-graphs/biology.html
- https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
- https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
- https://bbycroft.net/llm
- https://poloclub.github.io/transformer-explainer/
- https://projector.tensorflow.org
- https://distill.pub/2019/activation-atlas/
- https://www.paraview.org
- https://portal.brain-map.org
- https://flywire.ai
- https://www.ks.uiuc.edu/Research/vmd/
- https://molstar.org

Items relying on training knowledge (not directly verified — spot-check before citing): IEEE VIS / DeepEyes / RNNVis / AttentionFlow / Seq2Seq-Vis papers; specific author lists for older Distill articles; Llama Scope authorship; Patchscopes original repo (community implementations exist at https://github.com/jeanne-s/Patchscopes and https://github.com/obvslib/obvs).
