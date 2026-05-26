// Hooks for round-tripping DAW state through the URL.  Implements the pattern
// from docs/url-state.md: snapshot on mount, replaceState on every change,
// popstate re-snapshots without write-back.

import { useEffect, useRef, useSyncExternalStore } from "react";

function subscribe(cb: () => void): () => void {
  window.addEventListener("popstate", cb);
  return () => window.removeEventListener("popstate", cb);
}

function getSnapshot(): string {
  return window.location.search;
}

function getServerSnapshot(): string {
  return "";
}

/** Hot URLSearchParams reflecting the current address bar. Re-renders on popstate. */
export function useUrlParams(): URLSearchParams {
  const search = useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
  return new URLSearchParams(search);
}

/** Replace the current URL with a new set of params, without pushing history. */
export function setUrlParams(params: URLSearchParams): void {
  const search = params.toString();
  const next = search ? `?${search}` : window.location.pathname;
  window.history.replaceState(null, "", next);
}

/** Push a new history entry — for "copy link" buttons and discrete transitions only. */
export function pushUrlParams(params: URLSearchParams): void {
  const search = params.toString();
  const next = search ? `?${search}` : window.location.pathname;
  window.history.pushState(null, "", next);
}

/** Whether we're in the initial URL-restoration phase. Components can use this
 * to avoid writing values back to the URL before the user has actually changed
 * anything. */
export function useRestoringFromUrl(loaded: boolean): boolean {
  const restoring = useRef(true);
  useEffect(() => {
    if (loaded) {
      // Defer to next tick so all components have applied the URL state.
      const id = requestAnimationFrame(() => { restoring.current = false; });
      return () => cancelAnimationFrame(id);
    }
  }, [loaded]);
  return restoring.current;
}
