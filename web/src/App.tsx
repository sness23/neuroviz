import { useEffect, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Stats } from "@react-three/drei";
import { loadBundle, loadBundleIndex, type Bundle, type BundleIndex } from "./bundle";
import { DawProvider } from "./daw/DawProvider";
import { DAW } from "./daw/DAW";
import { Volumetric, type CameraPreset } from "./volumetric/Volumetric";
import { VolumetricControls } from "./volumetric/Controls";

const BUNDLES_ROOT = "./bundles";
const DEFAULT_BUNDLE_PATH = "gpt2/run_f0ab0621";
const DEFAULT_THRESHOLD = 0.08;
const DEFAULT_GAMMA = 1.6;
const DEFAULT_PRESET: CameraPreset = "iso";

function readUrl() {
  const p = new URLSearchParams(window.location.search);
  const presetParam = (p.get("cam") ?? DEFAULT_PRESET) as CameraPreset;
  return {
    bundle: p.get("bundle") ?? DEFAULT_BUNDLE_PATH,
    cmp: p.get("cmp"),
    threshold: parseFloat(p.get("th") ?? String(DEFAULT_THRESHOLD)),
    gamma: parseFloat(p.get("g") ?? String(DEFAULT_GAMMA)),
    preset: ["iso", "front", "side", "top"].includes(presetParam) ? presetParam : DEFAULT_PRESET,
  };
}

export function App() {
  const initial = readUrl();
  const [bundle, setBundle] = useState<Bundle | null>(null);
  const [cmpBundle, setCmpBundle] = useState<Bundle | null>(null);
  const [index, setIndex] = useState<BundleIndex | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [threshold, setThreshold] = useState(initial.threshold);
  const [gamma, setGamma] = useState(initial.gamma);
  const [preset, setPreset] = useState<CameraPreset>(initial.preset);
  const [bundlePath, setBundlePath] = useState<string>(initial.bundle);
  const [cmpPath, setCmpPath] = useState<string | null>(initial.cmp);

  useEffect(() => { loadBundleIndex(BUNDLES_ROOT).then(setIndex); }, []);

  useEffect(() => {
    setBundle(null);
    setError(null);
    loadBundle(`${BUNDLES_ROOT}/${bundlePath}`)
      .then(setBundle)
      .catch((e) => setError(String(e)));
  }, [bundlePath]);

  useEffect(() => {
    if (!cmpPath) { setCmpBundle(null); return; }
    setCmpBundle(null);
    loadBundle(`${BUNDLES_ROOT}/${cmpPath}`)
      .then(setCmpBundle)
      .catch((e) => setError(`cmp: ${e}`));
  }, [cmpPath]);

  useEffect(() => {
    const p = new URLSearchParams(window.location.search);
    const setOrDel = (k: string, v: string, dflt: string) => {
      if (v === dflt) p.delete(k); else p.set(k, v);
    };
    setOrDel("th", threshold.toFixed(2), DEFAULT_THRESHOLD.toFixed(2));
    setOrDel("g", gamma.toFixed(2), DEFAULT_GAMMA.toFixed(2));
    setOrDel("cam", preset, DEFAULT_PRESET);
    const search = p.toString();
    window.history.replaceState(null, "", search ? `?${search}` : window.location.pathname);
  }, [threshold, gamma, preset]);

  useEffect(() => {
    const onPop = () => {
      const u = readUrl();
      setBundlePath(u.bundle);
      setCmpPath(u.cmp);
      setThreshold(u.threshold);
      setGamma(u.gamma);
      setPreset(u.preset);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const navUpdate = (mutate: (p: URLSearchParams) => void) => {
    const p = new URLSearchParams(window.location.search);
    mutate(p);
    window.history.pushState(null, "", `?${p.toString()}`);
  };

  const onPickBundle = (path: string) => {
    navUpdate((p) => { p.set("bundle", path); p.delete("layer"); p.delete("pos"); });
    setBundlePath(path);
  };
  const onPickCmp = (path: string | null) => {
    navUpdate((p) => { if (path) p.set("cmp", path); else p.delete("cmp"); });
    setCmpPath(path);
  };

  if (error) return <Overlay color="#ff8888">error: {error}</Overlay>;
  if (!bundle) return <Overlay color="#bbb">loading bundle…</Overlay>;
  const compareActive = cmpPath !== null && cmpBundle !== null;

  return (
    <div style={{ width: "100vw", height: "100vh", position: "relative", overflow: "hidden" }}>
      <DawProvider bundle={bundle} key={bundlePath}>
        <div style={{ position: "absolute", inset: 0, display: "flex" }}>
          <ViewportPane
            bundle={bundle}
            threshold={threshold}
            gamma={gamma}
            preset={preset}
            label={compareActive ? "A" : undefined}
            onThreshold={setThreshold}
            onGamma={setGamma}
            onPreset={setPreset}
            controlsPosition="left"
          />
          {compareActive && cmpBundle && (
            <ViewportPane
              bundle={cmpBundle}
              threshold={threshold}
              gamma={gamma}
              preset={preset}
              label="B"
              onThreshold={setThreshold}
              onGamma={setGamma}
              onPreset={setPreset}
              controlsPosition="right"
            />
          )}
        </div>
        <DAW
          bundle={bundle}
          cmpBundle={cmpBundle}
          index={index}
          currentPath={bundlePath}
          cmpPath={cmpPath}
          onPickBundle={onPickBundle}
          onPickCmp={onPickCmp}
        />
      </DawProvider>
    </div>
  );
}

interface ViewportPaneProps {
  bundle: Bundle;
  threshold: number;
  gamma: number;
  preset: CameraPreset;
  label?: string;
  onThreshold: (v: number) => void;
  onGamma: (v: number) => void;
  onPreset: (p: CameraPreset) => void;
  controlsPosition: "left" | "right";
}

function ViewportPane({
  bundle, threshold, gamma, preset, label, onThreshold, onGamma, onPreset, controlsPosition,
}: ViewportPaneProps) {
  return (
    <div style={{ flex: 1, position: "relative", borderRight: controlsPosition === "left" && label ? "1px solid rgba(60,70,95,0.35)" : undefined }}>
      <Canvas camera={{ position: [4.6, 2.0, 4.6], fov: 45 }}>
        <color attach="background" args={["#06070b"]} />
        <ambientLight intensity={0.45} />
        <Volumetric bundle={bundle} threshold={threshold} gamma={gamma} preset={preset} />
        <OrbitControls makeDefault target={[0, 0, 0]} enableDamping dampingFactor={0.08} />
        <Stats />
      </Canvas>
      <VolumetricControls
        threshold={threshold}
        gamma={gamma}
        preset={preset}
        onThreshold={onThreshold}
        onGamma={onGamma}
        onPreset={onPreset}
        position={controlsPosition}
        label={label}
      />
    </div>
  );
}

function Overlay({ color, children }: { color: string; children: React.ReactNode }) {
  return (
    <div style={{ position: "absolute", top: 12, left: 12, color, background: "rgba(20,20,28,0.85)", padding: 10, borderRadius: 4, fontFamily: "monospace", fontSize: 12 }}>
      {children}
    </div>
  );
}
