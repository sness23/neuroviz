# URL state grammar

Every meaningful selection in the neuroviz viewer must be encoded in the URL so any view can be shared, bookmarked, and reproduced. This document fixes the conventions **before** the DAW and Volumetric viewports lock in their own ad-hoc query keys.

Inspiration: HeadVis's `Index.svelte` uses a `restoringFromUrl` / `initialLoadDone` flag pair to keep `popstate`-driven loads from clobbering the URL on re-render. We do the same.

## URL shape

```
https://neuroviz.example/                ← viewer host (or file:// or localhost)
   ?bundle=gpt2/run_f0ab0621             ← which bundle (path under /bundles)
   &view=daw                             ← top-level view
   &layer=5                              ← current layer
   &pos=12                               ← current token position
   &hook=resid_post                      ← which residual stage / hook variant
   &head=3                               ← optional head index
   &play=1                               ← transport: 1 = playing, 0 = paused
   &t=0.40                               ← transport position, 0..1 across forward pass
   &panel=induction_score_by_head        ← active extra_panel key (if any)
   &cmp=gpt2/run_b73af212                ← optional comparison bundle (for view=compare)
```

Only fields whose value differs from the bundle's natural default are written, so a "fresh" link stays short. Defaults below.

## Field reference

| key | type | values | default | applies to |
|---|---|---|---|---|
| `bundle` | path | `<model_slug>/<run_id>` | (none — required) | all views |
| `view` | enum | `daw` \| `volumetric` \| `compare` \| `inspect` | `daw` | all |
| `layer` | int | `0..n_layers-1` | `0` | daw, volumetric |
| `pos` | int | `0..n_tokens-1` | `n_tokens-1` | daw, volumetric |
| `hook` | enum | `resid_pre` \| `resid_mid` \| `resid_post` \| `mlp_out` | `resid_post` | daw, volumetric |
| `head` | int | `0..n_heads-1` | (unset = "all heads") | daw |
| `play` | 0/1 | `0` or `1` | `0` | daw |
| `t` | float | `0..1` | `0` | daw |
| `panel` | string | an `extra_panels[].key` | (unset) | daw |
| `cmp` | path | `<model_slug>/<run_id>` | (unset) | compare view |
| `iso` | float | volumetric isosurface level, `0..1` of max | `0.5` | volumetric |
| `tf` | string | transfer-function preset name | `default` | volumetric |

Unknown keys are preserved in the URL (round-trip-friendly) but ignored by the viewer. This lets extension panels write their own keys without collision.

## State machine

Mirrors HeadVis's pattern:

1. App mounts → reads query string into a snapshot.
2. Sets `restoringFromUrl = true`.
3. Loads bundle, applies snapshot (selects layer/pos/etc.).
4. Sets `initialLoadDone = true`; clears `restoringFromUrl`.
5. From this point on, any user selection updates the URL via `history.replaceState` (no new history entries during drag/scrub).
6. `popstate` re-enters step 2 — URL changes from back/forward override state without triggering write-back.

## Why `replaceState` not `pushState`

DAW scrubbing produces hundreds of state changes per second. `pushState` would bloat browser history. Single `pushState` only on **discrete** transitions (view change, bundle change, play→pause, panel select). Everything that's a continuous knob (layer, pos, t, iso) uses `replaceState`.

Add a **"copy link"** button that snapshots the current URL via `pushState`, so users can deliberately mark a sharable moment.

## Bookmark / share affordances

- A small "🔗" button in the header → copies current URL to clipboard and adds it to history.
- Keyboard `Cmd/Ctrl-L` → focus URL bar (browser native; nothing to do).
- A "Reset" button → strips all state keys except `bundle` and `view`.

## Coexistence with the file:// case

The bundle path is resolved against the page's directory: `./bundles/<bundle>`. With `base: './'` in vite.config.ts (already set), the built dist works when opened from disk, and `?bundle=...` URLs travel with the folder.

## Open questions

- Multi-bundle workspaces (e.g., a notebook of saved views): defer to v2; for now `cmp=` is the only multi-bundle key.
- Encoding sets / lists (e.g., "selected heads: {0, 3, 7}"): plan to use comma-separated ints (`heads=0,3,7`) when needed; not in v1.
- Versioning the URL grammar itself: `v=2` would let us rev later without breaking old links. Defer until we have one breaking change worth versioning.

## Implementation pointers (for the DAW PR)

- Single hook `useUrlState<T>(key, default, parse, format)` that reads on mount, replaceState on change, popstate on back/forward.
- One reducer for the full snapshot rather than N independent hooks, so atomic multi-key updates (e.g., bundle change resets layer to 0) stay coherent.
- All transitions logged to a small in-app dev console while building, so we can confirm no clobbering happens.
