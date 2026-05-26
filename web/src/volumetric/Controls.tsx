// HTML overlay (top-left of the 3D viewport) for hook stage, threshold, gamma, camera presets.

import { COLORS } from "../daw/theme";
import { useDaw, HOOK_STAGES } from "../daw/state";
import type { CameraPreset } from "./Volumetric";

interface ControlsProps {
  threshold: number;
  gamma: number;
  preset: CameraPreset;
  onThreshold: (v: number) => void;
  onGamma: (v: number) => void;
  onPreset: (p: CameraPreset) => void;
  /** Anchor side of the viewport. */
  position?: "left" | "right";
  /** Optional "A"/"B" pane label in compare mode. */
  label?: string;
}

const CAMERA_PRESETS: { key: CameraPreset; label: string; title: string }[] = [
  { key: "iso",   label: "iso",   title: "isometric 3/4 view" },
  { key: "front", label: "front", title: "facing slices (token × dim)" },
  { key: "side",  label: "side",  title: "edge-on, layers receding" },
  { key: "top",   label: "top",   title: "looking down the dim axis" },
];

export function VolumetricControls({ threshold, gamma, preset, onThreshold, onGamma, onPreset, position = "left", label }: ControlsProps) {
  const { state, dispatch } = useDaw();

  return (
    <div
      style={{
        position: "absolute",
        top: 12,
        [position]: 12,
        padding: "10px 12px",
        background: "rgba(8, 8, 14, 0.78)",
        border: `1px solid ${COLORS.panelBorder}`,
        borderRadius: 4,
        color: COLORS.text,
        fontSize: 11,
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        minWidth: 220,
        backdropFilter: "blur(6px)",
        userSelect: "none",
      }}
    >
      <div style={{ color: COLORS.accent, fontWeight: 600, marginBottom: 8, letterSpacing: 0.4, display: "flex", alignItems: "center", gap: 8 }}>
        {label && (
          <span style={{ background: COLORS.cursor, color: "#101015", padding: "1px 6px", borderRadius: 2, fontSize: 10 }}>
            {label}
          </span>
        )}
        volumetric · residual stream
      </div>

      <Row label="hook">
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {HOOK_STAGES.map((h) => (
            <button
              key={h}
              onClick={() => dispatch({ type: "SET_HOOK", hook: h })}
              style={{
                background: state.hook === h ? COLORS.accent : "transparent",
                color: state.hook === h ? "#101015" : COLORS.textDim,
                border: `1px solid ${state.hook === h ? COLORS.accent : COLORS.panelBorder}`,
                padding: "3px 7px",
                borderRadius: 3,
                cursor: "pointer",
                fontFamily: "inherit",
                fontSize: 10,
                fontWeight: state.hook === h ? 600 : 400,
              }}
            >
              {h.replace("resid_", "r·")}
            </button>
          ))}
        </div>
      </Row>

      <Row label={`threshold  ${threshold.toFixed(2)}`}>
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={threshold}
          onChange={(e) => onThreshold(parseFloat(e.target.value))}
          style={{ width: "100%", accentColor: COLORS.cursor }}
        />
      </Row>

      <Row label={`gamma  ${gamma.toFixed(2)}`}>
        <input
          type="range"
          min={0.4}
          max={3}
          step={0.05}
          value={gamma}
          onChange={(e) => onGamma(parseFloat(e.target.value))}
          style={{ width: "100%", accentColor: COLORS.cursor }}
        />
      </Row>

      <Row label="camera">
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {CAMERA_PRESETS.map((p) => (
            <button
              key={p.key}
              onClick={() => onPreset(p.key)}
              title={p.title}
              style={{
                background: preset === p.key ? COLORS.accent : "transparent",
                color: preset === p.key ? "#101015" : COLORS.textDim,
                border: `1px solid ${preset === p.key ? COLORS.accent : COLORS.panelBorder}`,
                padding: "3px 7px",
                borderRadius: 3,
                cursor: "pointer",
                fontFamily: "inherit",
                fontSize: 10,
                fontWeight: preset === p.key ? 600 : 400,
              }}
            >
              {p.label}
            </button>
          ))}
        </div>
      </Row>

      <div style={{ marginTop: 8, color: COLORS.textDim, fontSize: 10, lineHeight: 1.45 }}>
        <span style={{ color: COLORS.text }}>red</span> = +,{" "}
        <span style={{ color: "#7aa6ff" }}>blue</span> = −,{" "}
        α = |v|<sup>γ</sup>
      </div>
    </div>
  );
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div style={{ marginBottom: 8 }}>
      <div style={{ color: COLORS.textDim, fontSize: 10, marginBottom: 3, letterSpacing: 0.4, textTransform: "uppercase" }}>
        {label}
      </div>
      {children}
    </div>
  );
}
