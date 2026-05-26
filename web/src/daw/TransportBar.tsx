// Bottom transport: play/pause, prev/next layer, scrub bar, position readout.

import { COLORS, SIZES } from "./theme";
import { useDaw } from "./state";

export function TransportBar() {
  const { state, dispatch } = useDaw();
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 12,
        height: SIZES.transportHeight,
        padding: "0 14px",
        borderTop: `1px solid ${COLORS.panelBorder}`,
        background: "rgba(8,8,12,0.92)",
        fontSize: 12,
        color: COLORS.textDim,
      }}
    >
      <Button onClick={() => dispatch({ type: "STEP", delta: -1 })} title="prev layer (←)">⏮</Button>
      <Button
        onClick={() => dispatch({ type: "TOGGLE_PLAY" })}
        title="play / pause (space)"
        style={{ color: state.play ? COLORS.cursor : COLORS.text, fontSize: 18 }}
      >
        {state.play ? "❚❚" : "▶"}
      </Button>
      <Button onClick={() => dispatch({ type: "STEP", delta: 1 })} title="next layer (→)">⏭</Button>

      <div style={{ flex: 1, display: "flex", alignItems: "center", gap: 10 }}>
        <input
          type="range"
          min={0}
          max={1000}
          value={Math.round(state.t * 1000)}
          onChange={(e) => dispatch({ type: "SET_T", t: parseInt(e.target.value, 10) / 1000 })}
          style={{ flex: 1, accentColor: COLORS.cursor }}
        />
      </div>

      <div style={{ fontFamily: "ui-monospace, monospace", color: COLORS.text }}>
        L<strong>{String(state.layer).padStart(2, "0")}</strong>
        <span style={{ color: COLORS.textDim }}> / {state.nLayers}</span>
        <span style={{ marginLeft: 14 }}>P<strong>{String(state.pos).padStart(2, "0")}</strong></span>
        <span style={{ color: COLORS.textDim }}> / {state.nTokens}</span>
        <span style={{ marginLeft: 14, color: COLORS.textDim }}>t={state.t.toFixed(2)}</span>
        <span style={{ marginLeft: 14, color: COLORS.textDim }}>· {state.speed}× layers/s</span>
      </div>
    </div>
  );
}

function Button({
  children,
  onClick,
  title,
  style,
}: {
  children: React.ReactNode;
  onClick: () => void;
  title?: string;
  style?: React.CSSProperties;
}) {
  return (
    <button
      onClick={onClick}
      title={title}
      style={{
        background: "transparent",
        border: "1px solid rgba(80, 90, 110, 0.45)",
        color: COLORS.text,
        padding: "4px 10px",
        borderRadius: 3,
        cursor: "pointer",
        fontSize: 14,
        fontFamily: "inherit",
        ...style,
      }}
    >
      {children}
    </button>
  );
}
