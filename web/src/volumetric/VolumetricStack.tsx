// Stack of transparent slice planes, one per layer.  Cursor highlights the current
// (layer, position) column.

import { useEffect, useMemo, useState } from "react";
import { Html } from "@react-three/drei";
import { ThreeEvent } from "@react-three/fiber";
import * as THREE from "three";
import type { Bundle } from "../bundle";
import { useDaw, type HookStage } from "../daw/state";
import { buildVolumeSlices, disposeSlices } from "./volume";

// World-space box dimensions.  d_model gets the tallest axis since it has the most entries.
const TOKEN_WIDTH = 3.2;
const DIM_HEIGHT = 4.5;
const LAYER_DEPTH = 3.8;

interface VolumetricStackProps {
  bundle: Bundle;
  threshold: number;
  gamma: number;
}

interface HoverInfo {
  layer: number;
  pos: number;
  d: number;
  value: number;
  worldPos: [number, number, number];
}

export function VolumetricStack({ bundle, threshold, gamma }: VolumetricStackProps) {
  const { state } = useDaw();
  const [hover, setHover] = useState<HoverInfo | null>(null);

  const slices = useMemo(
    () => buildVolumeSlices(bundle, state.hook, { gamma, threshold }),
    [bundle, state.hook, gamma, threshold],
  );
  useEffect(() => () => disposeSlices(slices), [slices]);

  const { textures, L, T, D } = slices;

  // Derive cursor layer from the shared transport `t` so secondary (compare)
  // bundles with different layer counts stay synchronized.
  const cursorLayer = L > 1 ? Math.round(state.t * (L - 1)) : 0;

  const zForLayer = (layer: number) =>
    L > 1 ? (0.5 - layer / (L - 1)) * LAYER_DEPTH : 0;

  const tokenCellW = TOKEN_WIDTH / Math.max(1, T);
  const xForPos = (pos: number) =>
    -TOKEN_WIDTH / 2 + (pos + 0.5) * tokenCellW;

  // Translate a slice pointer hit into (pos, d) and read the signed value from the bundle.
  const handleHover = (layer: number) => (e: ThreeEvent<PointerEvent>) => {
    if (!e.uv) return;
    e.stopPropagation();
    // u: 0..1 along token axis. v: 0..1 along dim axis (we packed py = D-1-d, so v=1 → d=0).
    const u = e.uv.x;
    const v = e.uv.y;
    const pos = Math.max(0, Math.min(T - 1, Math.floor(u * T)));
    const d = Math.max(0, Math.min(D - 1, Math.floor((1 - v) * D)));
    const data = getHookData(bundle, layer, state.hook);
    const value = data[pos * D + d];
    setHover({ layer, pos, d, value, worldPos: [e.point.x, e.point.y, e.point.z] });
  };

  return (
    <group>
      {textures.map((tex, layer) => (
        <mesh
          key={layer}
          position={[0, 0, zForLayer(layer)]}
          renderOrder={-layer}
          onPointerMove={handleHover(layer)}
          onPointerOut={() => setHover(null)}
        >
          <planeGeometry args={[TOKEN_WIDTH, DIM_HEIGHT]} />
          <meshBasicMaterial
            map={tex}
            transparent
            depthWrite={false}
            side={THREE.DoubleSide}
            blending={THREE.AdditiveBlending}
            toneMapped={false}
          />
        </mesh>
      ))}

      <CursorBox
        x={xForPos(state.pos)}
        y={0}
        z={zForLayer(cursorLayer)}
        w={tokenCellW * 1.05}
        h={DIM_HEIGHT * 1.02}
        d={(LAYER_DEPTH / Math.max(1, L)) * 0.6}
      />

      <Cage />

      {hover && (
        <Html position={hover.worldPos} style={{ pointerEvents: "none" }} zIndexRange={[100, 0]}>
          <HoverChip info={hover} tokens={bundle.tokens} />
        </Html>
      )}
    </group>
  );
}

function getHookData(bundle: Bundle, layer: number, hook: HookStage): Float32Array {
  if (hook === "mlp_out") return bundle.mlpOut(layer).data as Float32Array;
  const stage = hook === "resid_pre" ? "pre" : hook === "resid_mid" ? "mid" : "post";
  return bundle.resid(layer, stage).data as Float32Array;
}

function HoverChip({ info, tokens }: { info: HoverInfo; tokens: string[] }) {
  const sign = info.value > 0 ? "+" : "";
  return (
    <div
      style={{
        background: "rgba(8, 8, 14, 0.94)",
        border: "1px solid rgba(80, 90, 110, 0.5)",
        borderRadius: 3,
        padding: "5px 8px",
        color: "#e6e6ea",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        fontSize: 11,
        whiteSpace: "nowrap",
        transform: "translate(12px, -50%)",
      }}
    >
      <div style={{ color: "#9fb6ff" }}>
        L{String(info.layer).padStart(2, "0")} · pos{info.pos} · d{info.d}
      </div>
      <div style={{ color: info.value > 0 ? "#ff9a8a" : "#7aa6ff", fontWeight: 600 }}>
        {sign}{info.value.toFixed(4)}
      </div>
      <div style={{ color: "rgba(230,230,234,0.5)", marginTop: 2, fontSize: 10 }}>
        {tokens[info.pos]?.replace(/\n/g, "\\n").slice(0, 18)}
      </div>
    </div>
  );
}

function CursorBox({
  x, y, z, w, h, d,
}: { x: number; y: number; z: number; w: number; h: number; d: number }) {
  return (
    <group position={[x, y, z]}>
      <mesh>
        <boxGeometry args={[w, h, d]} />
        <meshBasicMaterial color="#ffce4a" wireframe transparent opacity={0.7} toneMapped={false} />
      </mesh>
    </group>
  );
}

function Cage() {
  return (
    <mesh>
      <boxGeometry args={[TOKEN_WIDTH, DIM_HEIGHT, LAYER_DEPTH]} />
      <meshBasicMaterial color="#3b4256" wireframe transparent opacity={0.18} />
    </mesh>
  );
}
