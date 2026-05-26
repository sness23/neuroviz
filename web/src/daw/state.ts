// DAW selection state — single reducer keeps all the URL-relevant knobs coherent.

import { createContext, useContext } from "react";

export type HookStage = "resid_pre" | "resid_mid" | "resid_post" | "mlp_out";
export const HOOK_STAGES: HookStage[] = ["resid_pre", "resid_mid", "resid_post", "mlp_out"];

export interface DawState {
  layer: number;
  pos: number;
  hook: HookStage;
  play: boolean;
  /** transport position, 0..1 — derived from `layer` while paused, but kept
   * as a continuous float when playing so we get smooth scrubbing. */
  t: number;
  /** playback speed (layers per second). */
  speed: number;
  nLayers: number;
  nTokens: number;
}

export const INITIAL_STATE: DawState = {
  layer: 0,
  pos: 0,
  hook: "resid_post",
  play: false,
  t: 0,
  speed: 4, // 4 layers/sec → 3 seconds for a 12-layer pass
  nLayers: 0,
  nTokens: 0,
};

export type DawAction =
  | { type: "INIT"; nLayers: number; nTokens: number; from: Partial<DawState> }
  | { type: "SET_LAYER"; layer: number }
  | { type: "SET_POS"; pos: number }
  | { type: "SET_HOOK"; hook: HookStage }
  | { type: "TOGGLE_PLAY" }
  | { type: "PLAY" }
  | { type: "PAUSE" }
  | { type: "SET_T"; t: number }
  | { type: "STEP"; delta: number }
  | { type: "SET_SPEED"; speed: number }
  | { type: "RESTORE_FROM_URL"; from: Partial<DawState> };

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function tFromLayer(layer: number, nLayers: number): number {
  return nLayers > 1 ? layer / (nLayers - 1) : 0;
}

function layerFromT(t: number, nLayers: number): number {
  return clamp(Math.round(t * (nLayers - 1)), 0, nLayers - 1);
}

export function dawReducer(state: DawState, action: DawAction): DawState {
  switch (action.type) {
    case "INIT": {
      const next = { ...state, ...action.from, nLayers: action.nLayers, nTokens: action.nTokens };
      next.layer = clamp(next.layer, 0, action.nLayers - 1);
      next.pos = clamp(next.pos, 0, action.nTokens - 1);
      next.t = tFromLayer(next.layer, action.nLayers);
      return next;
    }
    case "RESTORE_FROM_URL": {
      const next = { ...state, ...action.from };
      next.layer = clamp(next.layer, 0, state.nLayers - 1);
      next.pos = clamp(next.pos, 0, state.nTokens - 1);
      next.t = tFromLayer(next.layer, state.nLayers);
      return next;
    }
    case "SET_LAYER": {
      const layer = clamp(action.layer, 0, state.nLayers - 1);
      return { ...state, layer, t: tFromLayer(layer, state.nLayers) };
    }
    case "SET_POS":
      return { ...state, pos: clamp(action.pos, 0, state.nTokens - 1) };
    case "SET_HOOK":
      return { ...state, hook: action.hook };
    case "TOGGLE_PLAY":
      return { ...state, play: !state.play };
    case "PLAY":
      return { ...state, play: true };
    case "PAUSE":
      return { ...state, play: false };
    case "SET_T": {
      const t = clamp(action.t, 0, 1);
      return { ...state, t, layer: layerFromT(t, state.nLayers) };
    }
    case "STEP": {
      const layer = clamp(state.layer + action.delta, 0, state.nLayers - 1);
      return { ...state, layer, t: tFromLayer(layer, state.nLayers), play: false };
    }
    case "SET_SPEED":
      return { ...state, speed: clamp(action.speed, 0.25, 32) };
  }
}

// -- URL <-> state codec --

export function stateToParams(state: DawState, prev: URLSearchParams): URLSearchParams {
  const out = new URLSearchParams(prev);
  const setOrDel = (key: string, value: string, fallback: string) => {
    if (value === fallback) out.delete(key);
    else out.set(key, value);
  };
  setOrDel("layer", String(state.layer), "0");
  setOrDel("pos", String(state.pos), String(state.nTokens - 1));
  setOrDel("hook", state.hook, "resid_post");
  setOrDel("play", state.play ? "1" : "0", "0");
  return out;
}

export function paramsToState(params: URLSearchParams): Partial<DawState> {
  const out: Partial<DawState> = {};
  const layer = params.get("layer");
  if (layer != null) out.layer = parseInt(layer, 10);
  const pos = params.get("pos");
  if (pos != null) out.pos = parseInt(pos, 10);
  const hook = params.get("hook") as HookStage | null;
  if (hook && HOOK_STAGES.includes(hook)) out.hook = hook;
  const play = params.get("play");
  if (play === "1") out.play = true;
  return out;
}

// -- Context for prop-drilling-free access --

export interface DawContextValue {
  state: DawState;
  dispatch: (action: DawAction) => void;
}

export const DawContext = createContext<DawContextValue | null>(null);

export function useDaw(): DawContextValue {
  const ctx = useContext(DawContext);
  if (!ctx) throw new Error("useDaw must be used within a DawContext provider");
  return ctx;
}
