// A single DAW track: a (L × T) heatmap with cursor highlights and click handling.

import { useMemo } from "react";
import { COLORS, SIZES } from "./theme";
import { useDaw } from "./state";
import { colormap, rgb, type TrackGrid } from "./tracks";

interface TrackProps {
  label: string;
  grid: TrackGrid;
  /** Optional formatter for the value tooltip. */
  format?: (v: number) => string;
}

export function Track({ label, grid, format }: TrackProps) {
  const { state, dispatch } = useDaw();
  const { L, T, values, min, max } = grid;
  const range = max - min || 1;

  // Derive the cursor row from the transport position. For the primary bundle's
  // tracks this matches state.layer exactly; for a secondary (compare) bundle
  // with a different layer count, this maps the same `t` into its own row space.
  const cursorRow = L > 1 ? Math.round(state.t * (L - 1)) : 0;

  // Layout
  const labelW = SIZES.trackLabelWidth;
  const trackH = SIZES.trackHeight;
  const innerH = trackH - 8;

  // Cells — memoized so we don't rebuild on cursor move.
  const cells = useMemo(() => {
    const out: { x: number; y: number; w: number; h: number; fill: string; layer: number; pos: number; v: number }[] = [];
    for (let layer = 0; layer < L; layer++) {
      for (let pos = 0; pos < T; pos++) {
        const v = values[layer * T + pos];
        const norm = (v - min) / range;
        out.push({
          x: pos / T,
          y: 1 - (layer + 1) / L,
          w: 1 / T,
          h: 1 / L,
          fill: rgb(colormap(norm)),
          layer,
          pos,
          v,
        });
      }
    }
    return out;
  }, [L, T, values, min, range]);

  return (
    <div style={{ display: "flex", alignItems: "stretch", height: trackH, borderBottom: `1px solid ${COLORS.panelBorder}` }}>
      <div
        style={{
          width: labelW,
          padding: "6px 10px",
          color: COLORS.textDim,
          fontSize: 11,
          letterSpacing: 0.6,
          textTransform: "uppercase",
          borderRight: `1px solid ${COLORS.panelBorder}`,
          flexShrink: 0,
        }}
      >
        <div style={{ color: COLORS.text, fontSize: 12, textTransform: "none", letterSpacing: 0 }}>{label}</div>
        <div style={{ marginTop: 2, fontSize: 10 }}>
          {format ? format(values[cursorRow * T + state.pos]) : values[cursorRow * T + state.pos].toFixed(3)}
        </div>
      </div>
      <svg
        viewBox="0 0 1 1"
        preserveAspectRatio="none"
        style={{ flex: 1, height: innerH, alignSelf: "center", background: COLORS.trackBg }}
        onMouseDown={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const u = (e.clientX - rect.left) / rect.width;
          const v = (e.clientY - rect.top) / rect.height;
          const pos = Math.max(0, Math.min(T - 1, Math.floor(u * T)));
          const row = Math.max(0, Math.min(L - 1, Math.floor((1 - v) * L)));
          // Map the row back through `t` so clicks on a secondary track update
          // the shared transport position consistently for both bundles.
          dispatch({ type: "SET_POS", pos });
          dispatch({ type: "SET_T", t: L > 1 ? row / (L - 1) : 0 });
        }}
      >
        {cells.map((c, i) => (
          <rect key={i} x={c.x} y={c.y} width={c.w} height={c.h} fill={c.fill} />
        ))}
        {/* Position column highlight */}
        <rect x={state.pos / T} y={0} width={1 / T} height={1} fill={COLORS.cursorAlpha} stroke="none" />
        {/* Layer row highlight */}
        <rect x={0} y={1 - (cursorRow + 1) / L} width={1} height={1 / L} fill={COLORS.cursorAlpha} stroke="none" />
        {/* Cursor cell border */}
        <rect
          x={state.pos / T}
          y={1 - (cursorRow + 1) / L}
          width={1 / T}
          height={1 / L}
          fill="none"
          stroke={COLORS.cursor}
          strokeWidth={0.012}
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    </div>
  );
}
