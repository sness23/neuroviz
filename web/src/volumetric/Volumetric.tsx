// Top-level r3f component for the Volumetric Residual Stream view.
// Mounts inside <Canvas> in App.tsx.

import { useEffect } from "react";
import { useThree } from "@react-three/fiber";
import { Html } from "@react-three/drei";
import type { Bundle } from "../bundle";
import { VolumetricStack } from "./VolumetricStack";
import { bundleHasVolumetricData } from "./volume";

export type CameraPreset = "iso" | "front" | "side" | "top";

const PRESETS: Record<CameraPreset, [number, number, number]> = {
  iso:   [4.6, 2.0, 4.6],
  front: [0, 0, 6.2],
  side:  [6.2, 0, 0],
  top:   [0, 6.2, 0.01],
};

interface VolumetricProps {
  bundle: Bundle;
  threshold: number;
  gamma: number;
  preset: CameraPreset;
}

export function Volumetric({ bundle, threshold, gamma, preset }: VolumetricProps) {
  const { camera, controls } = useThree();
  useEffect(() => {
    const [x, y, z] = PRESETS[preset];
    camera.position.set(x, y, z);
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
    // Reset OrbitControls target so user-orbit starts from the new pose.
    if (controls && "target" in controls && "update" in controls) {
      // @ts-expect-error drei OrbitControls type isn't surfaced through useThree
      controls.target.set(0, 0, 0);
      // @ts-expect-error
      controls.update();
    }
  }, [bundle, camera, controls, preset]);

  if (!bundleHasVolumetricData(bundle)) {
    return (
      <Html center wrapperClass="vol-placeholder" zIndexRange={[10, 0]}>
        <div
          style={{
            width: 380,
            padding: "12px 16px",
            background: "rgba(8,8,14,0.88)",
            border: "1px solid rgba(80,90,110,0.5)",
            borderRadius: 4,
            color: "#e6e6ea",
            fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
            fontSize: 12,
            lineHeight: 1.5,
            whiteSpace: "normal",
          }}
        >
          <div style={{ color: "#9fb6ff", fontWeight: 600, marginBottom: 6 }}>
            attention-only bundle
          </div>
          <div style={{ color: "rgba(230,230,234,0.7)" }}>
            This bundle was imported from HeadVis and contains only attention
            patterns. The volumetric view needs residual-stream tensors that
            HeadVis doesn't record. The DAW's <span style={{ color: "#9fb6ff" }}>attn entropy</span> track
            is available below.
          </div>
        </div>
      </Html>
    );
  }

  return (
    <group>
      <VolumetricStack bundle={bundle} threshold={threshold} gamma={gamma} />
    </group>
  );
}
