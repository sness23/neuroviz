// High-level bundle loader. Fetches manifest + safetensors files and returns a Bundle.

import type { BundleIndex, BundleManifest, LogitLensStrings, SafetensorFile } from "./types";
import { Bundle } from "./bundle";
import { parseSafetensors } from "./safetensors";

export interface LoadOptions {
  /** include precomputed/logit_lens.safetensors if listed in the manifest */
  loadLogitLens?: boolean;
}

async function fetchJson<T>(url: string): Promise<T> {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`fetch ${url} → ${resp.status}`);
  return resp.json() as Promise<T>;
}

async function fetchSafetensors(url: string): Promise<SafetensorFile> {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`fetch ${url} → ${resp.status}`);
  const buf = await resp.arrayBuffer();
  return parseSafetensors(buf);
}

export async function loadBundle(rootUrl: string, opts: LoadOptions = {}): Promise<Bundle> {
  const root = rootUrl.replace(/\/$/, "");
  const manifest = await fetchJson<BundleManifest>(`${root}/manifest.json`);

  if (!manifest.neuroviz_schema?.startsWith("0.")) {
    throw new Error(`unsupported neuroviz_schema: ${manifest.neuroviz_schema}`);
  }

  const activations = await fetchSafetensors(`${root}/activations.safetensors`);

  let logitLens: SafetensorFile | null = null;
  let logitLensStrings: LogitLensStrings | null = null;
  if ((opts.loadLogitLens ?? true) && manifest.precomputed.logit_lens) {
    const info = manifest.precomputed.logit_lens;
    logitLens = await fetchSafetensors(`${root}/${info.file}`);
    if (info.strings_file) {
      logitLensStrings = await fetchJson<LogitLensStrings>(`${root}/${info.strings_file}`);
    }
  }

  return new Bundle(rootUrl, manifest, activations, logitLens, logitLensStrings);
}

/** Load bundles/index.json from the bundles root.  Returns null if missing. */
export async function loadBundleIndex(bundlesRoot: string): Promise<BundleIndex | null> {
  try {
    const resp = await fetch(`${bundlesRoot.replace(/\/$/, "")}/index.json`);
    if (!resp.ok) return null;
    return (await resp.json()) as BundleIndex;
  } catch {
    return null;
  }
}
