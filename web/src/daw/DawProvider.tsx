// Owns DAW state, URL sync, play loop, and keyboard.  Provides DawContext to all children
// (including those rendered inside react-three-fiber Canvas, which propagates context).

import { useEffect, useReducer, useRef } from "react";
import type { Bundle } from "../bundle";
import { DawContext, INITIAL_STATE, dawReducer, paramsToState, stateToParams } from "./state";
import { setUrlParams } from "./url-state";

interface DawProviderProps {
  bundle: Bundle;
  children: React.ReactNode;
}

export function DawProvider({ bundle, children }: DawProviderProps) {
  const [state, dispatch] = useReducer(dawReducer, INITIAL_STATE, (init) => ({
    ...init,
    nLayers: bundle.nLayers,
    nTokens: bundle.nTokens,
    pos: bundle.nTokens - 1,
  }));

  const restored = useRef(false);
  useEffect(() => {
    if (restored.current) return;
    restored.current = true;
    const fromUrl = paramsToState(new URLSearchParams(window.location.search));
    dispatch({ type: "INIT", nLayers: bundle.nLayers, nTokens: bundle.nTokens, from: fromUrl });
  }, [bundle.nLayers, bundle.nTokens]);

  useEffect(() => {
    if (!restored.current) return;
    const next = stateToParams(state, new URLSearchParams(window.location.search));
    setUrlParams(next);
  }, [state]);

  // Play loop
  useEffect(() => {
    if (!state.play) return;
    let raf = 0;
    let prev = performance.now();
    let t = state.t;
    const tick = (now: number) => {
      const dt = (now - prev) / 1000;
      prev = now;
      t += (state.speed * dt) / Math.max(1, state.nLayers - 1);
      if (t >= 1) {
        dispatch({ type: "SET_T", t: 1 });
        dispatch({ type: "PAUSE" });
        return;
      }
      dispatch({ type: "SET_T", t });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state.play, state.speed, state.nLayers]);

  // Keyboard
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement | null)?.tagName === "INPUT") return;
      if (e.key === " ") { e.preventDefault(); dispatch({ type: "TOGGLE_PLAY" }); }
      else if (e.key === "ArrowLeft") {
        if (e.shiftKey) dispatch({ type: "SET_POS", pos: state.pos - 1 });
        else dispatch({ type: "STEP", delta: -1 });
      } else if (e.key === "ArrowRight") {
        if (e.shiftKey) dispatch({ type: "SET_POS", pos: state.pos + 1 });
        else dispatch({ type: "STEP", delta: 1 });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [state.pos]);

  return <DawContext.Provider value={{ state, dispatch }}>{children}</DawContext.Provider>;
}
