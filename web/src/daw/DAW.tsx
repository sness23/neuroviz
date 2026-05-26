// DAW UI: header + token strip + tracks + transport bar.  State lives in DawProvider
// (one level up) so the 3D viewport above can read the same cursor.

import { useMemo, useState } from "react";
import type { Bundle, BundleIndex } from "../bundle";
import { COLORS, SIZES } from "./theme";
import { useDaw } from "./state";
import { TokenStrip } from "./TokenStrip";
import { Track } from "./Track";
import { TransportBar } from "./TransportBar";
import { BundlePicker } from "./BundlePicker";
import {
  attentionEntropyGrid,
  logitLensConfidenceGrid,
  mlpMagnitudeGrid,
  residualMagnitudeGrid,
} from "./tracks";

function truncate(s: string, n: number): string {
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

interface DAWProps {
  bundle: Bundle;
  cmpBundle?: Bundle | null;
  index: BundleIndex | null;
  currentPath: string;
  cmpPath?: string | null;
  onPickBundle: (path: string) => void;
  onPickCmp?: (path: string | null) => void;
}

function computeGrids(b: Bundle) {
  return {
    logitLens: b.hasLogitLens() ? logitLensConfidenceGrid(b) : null,
    attentionEntropy: b.hasAttention() ? attentionEntropyGrid(b) : null,
    mlpMag: b.hasMlp() ? mlpMagnitudeGrid(b) : null,
    residPost: b.hasResidual("post") ? residualMagnitudeGrid(b, "post") : null,
  };
}

export function DAW({ bundle, cmpBundle, index, currentPath, cmpPath, onPickBundle, onPickCmp }: DAWProps) {
  const { state } = useDaw();
  const [tracksCollapsed, setTracksCollapsed] = useState(false);

  const grids = useMemo(() => computeGrids(bundle), [bundle]);
  const cmpGrids = useMemo(() => (cmpBundle ? computeGrids(cmpBundle) : null), [cmpBundle]);
  const compareActive = cmpBundle != null;

  const topPred = bundle.hasLogitLens()
    ? bundle.logitLensTopStrings(state.layer, state.pos)[0] ?? ""
    : "";
  const topProb = bundle.hasLogitLens()
    ? bundle.logitLensTop(state.layer, state.pos).probs[0]
    : 0;

  // In compare mode, also surface bundle B's top prediction at its
  // derived layer (computed from the shared transport `t`).
  const cmpDerivedLayer = cmpBundle && cmpBundle.nLayers > 1
    ? Math.round(state.t * (cmpBundle.nLayers - 1))
    : 0;
  const cmpPred = cmpBundle?.hasLogitLens()
    ? cmpBundle.logitLensTopStrings(cmpDerivedLayer, state.pos)[0] ?? ""
    : "";
  const cmpProb = cmpBundle?.hasLogitLens()
    ? cmpBundle.logitLensTop(cmpDerivedLayer, state.pos).probs[0]
    : 0;

  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        bottom: 0,
        background: COLORS.panel,
        borderTop: `1px solid ${COLORS.panelBorder}`,
        backdropFilter: "blur(8px)",
        color: COLORS.text,
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
      }}
    >
      <Header
        bundle={bundle}
        topPred={topPred}
        topProb={topProb}
        cmpPred={cmpPred}
        cmpProb={cmpProb}
        tracksCollapsed={tracksCollapsed}
        onToggle={() => setTracksCollapsed((v) => !v)}
        index={index}
        currentPath={currentPath}
        cmpPath={cmpPath ?? null}
        onPickBundle={onPickBundle}
        onPickCmp={onPickCmp}
      />
      <TokenStrip tokens={bundle.tokens} />
      {!tracksCollapsed && (
        <div style={{ display: "flex", flexDirection: "column" }}>
          <TrackPair label="logit-lens p(top1)" a={grids.logitLens} b={cmpGrids?.logitLens} format={(v) => `p=${v.toFixed(3)}`} compare={compareActive} />
          <TrackPair label="attn entropy"      a={grids.attentionEntropy} b={cmpGrids?.attentionEntropy} format={(v) => v.toFixed(3)} compare={compareActive} />
          <TrackPair label="‖mlp_out‖"          a={grids.mlpMag} b={cmpGrids?.mlpMag} format={(v) => v.toFixed(2)} compare={compareActive} />
          <TrackPair label="‖resid_post‖"       a={grids.residPost} b={cmpGrids?.residPost} format={(v) => v.toFixed(2)} compare={compareActive} />
        </div>
      )}
      <TransportBar />
    </div>
  );
}

function TrackPair({
  label, a, b, format, compare,
}: {
  label: string;
  a: ReturnType<typeof computeGrids>["logitLens"];
  b?: ReturnType<typeof computeGrids>["logitLens"] | null;
  format?: (v: number) => string;
  compare: boolean;
}) {
  if (!a && !b) return null;
  if (!compare) {
    return a ? <Track label={label} grid={a} format={format} /> : null;
  }
  return (
    <>
      {a ? <Track label={`A · ${label}`} grid={a} format={format} /> : <EmptyTrack label={`A · ${label}`} />}
      {b ? <Track label={`B · ${label}`} grid={b} format={format} /> : <EmptyTrack label={`B · ${label}`} />}
    </>
  );
}

function EmptyTrack({ label }: { label: string }) {
  return (
    <div style={{ display: "flex", alignItems: "stretch", height: SIZES.trackHeight, borderBottom: `1px solid ${COLORS.panelBorder}` }}>
      <div style={{ width: SIZES.trackLabelWidth, padding: "6px 10px", color: COLORS.textDim, fontSize: 11, letterSpacing: 0.6, textTransform: "uppercase", borderRight: `1px solid ${COLORS.panelBorder}`, flexShrink: 0 }}>
        <div style={{ color: COLORS.text, fontSize: 12, textTransform: "none", letterSpacing: 0 }}>{label}</div>
        <div style={{ marginTop: 2, fontSize: 10, fontStyle: "italic" }}>not available</div>
      </div>
      <div style={{ flex: 1, background: COLORS.trackBg, opacity: 0.4 }} />
    </div>
  );
}

function Header({
  bundle, topPred, topProb, cmpPred, cmpProb, tracksCollapsed, onToggle, index, currentPath, cmpPath, onPickBundle, onPickCmp,
}: {
  bundle: Bundle; topPred: string; topProb: number;
  cmpPred: string; cmpProb: number;
  tracksCollapsed: boolean; onToggle: () => void;
  index: BundleIndex | null; currentPath: string; cmpPath: string | null;
  onPickBundle: (path: string) => void;
  onPickCmp?: (path: string | null) => void;
}) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 12,
        height: SIZES.headerHeight,
        padding: "0 14px",
        borderBottom: `1px solid ${COLORS.panelBorder}`,
        fontSize: 12,
        background: "rgba(8,8,12,0.92)",
      }}
    >
      <span style={{ color: COLORS.accent, fontWeight: 600 }}>neuroviz</span>
      <span style={{ color: COLORS.textDim }}>·</span>
      {index && index.bundles.length > 1 ? (
        <>
          <BundlePicker entries={index.bundles} current={currentPath} onPick={onPickBundle} />
          {onPickCmp && (
            cmpPath ? (
              <button
                onClick={() => onPickCmp(null)}
                title="exit compare mode"
                style={{
                  background: "transparent", border: `1px solid ${COLORS.panelBorder}`,
                  color: COLORS.cursor, padding: "3px 8px", borderRadius: 3, cursor: "pointer",
                  fontFamily: "inherit", fontSize: 11,
                }}
              >
                ✕ compare: {cmpPath.split("/")[0]}
              </button>
            ) : (
              <details style={{ position: "relative" }}>
                <summary
                  style={{
                    listStyle: "none", cursor: "pointer",
                    border: `1px solid ${COLORS.panelBorder}`, borderRadius: 3,
                    padding: "3px 8px", color: COLORS.textDim, fontSize: 11,
                  }}
                >
                  + compare
                </summary>
                <div style={{
                  position: "absolute", top: "100%", left: 0, marginTop: 4, zIndex: 60,
                  minWidth: 320, maxHeight: 280, overflowY: "auto",
                  background: "rgba(8,8,14,0.97)", border: `1px solid ${COLORS.panelBorder}`,
                  borderRadius: 4, boxShadow: "0 8px 24px rgba(0,0,0,0.6)",
                }}>
                  {index.bundles.filter((e) => e.path !== currentPath).map((e) => (
                    <div
                      key={e.path}
                      onClick={() => onPickCmp(e.path)}
                      style={{ padding: "5px 10px", cursor: "pointer", borderBottom: `1px solid ${COLORS.panelBorder}`, fontSize: 11 }}
                    >
                      <span style={{ color: COLORS.accent, fontWeight: 600 }}>{e.model}</span>
                      <span style={{ marginLeft: 8, color: COLORS.text }}>{truncate(e.prompt, 40)}</span>
                    </div>
                  ))}
                </div>
              </details>
            )
          )}
        </>
      ) : (
        <>
          <span style={{ color: COLORS.text }}>{bundle.manifest.model.id}</span>
          <span style={{ color: COLORS.textDim }}>·</span>
          <span style={{ color: COLORS.textDim }}>"</span>
          <span>{bundle.manifest.prompt.text}</span>
          <span style={{ color: COLORS.textDim }}>"</span>
        </>
      )}
      <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 14, color: COLORS.textDim }}>
        <span>
          {cmpPath && <span style={{ background: COLORS.cursor, color: "#101015", padding: "0 4px", borderRadius: 2, marginRight: 4, fontSize: 10 }}>A</span>}
          top pred:{" "}
          <span style={{ color: COLORS.cursor, fontWeight: 600 }}>{topPred || "—"}</span>
          {topPred && <span style={{ marginLeft: 6, color: COLORS.textDim }}>p={topProb.toFixed(3)}</span>}
        </span>
        {cmpPath && (
          <span>
            <span style={{ background: COLORS.cursor, color: "#101015", padding: "0 4px", borderRadius: 2, marginRight: 4, fontSize: 10 }}>B</span>
            <span style={{ color: COLORS.cursor, fontWeight: 600 }}>{cmpPred || "—"}</span>
            {cmpPred && <span style={{ marginLeft: 6, color: COLORS.textDim }}>p={cmpProb.toFixed(3)}</span>}
          </span>
        )}
        <button
          onClick={onToggle}
          title={tracksCollapsed ? "show tracks" : "hide tracks"}
          style={{
            background: "transparent",
            border: `1px solid ${COLORS.panelBorder}`,
            color: COLORS.textDim,
            padding: "2px 8px",
            borderRadius: 3,
            cursor: "pointer",
            fontFamily: "inherit",
            fontSize: 11,
          }}
        >
          {tracksCollapsed ? "▾ tracks" : "▴ tracks"}
        </button>
      </div>
    </div>
  );
}
