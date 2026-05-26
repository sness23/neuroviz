// Dropdown showing all bundles in bundles/index.json. Selecting one navigates
// to ?bundle=<path>, which App reads on mount and uses to load the bundle.

import { useState } from "react";
import type { BundleIndexEntry } from "../bundle";
import { COLORS } from "./theme";

interface BundlePickerProps {
  entries: BundleIndexEntry[];
  current: string;
  onPick: (path: string) => void;
}

export function BundlePicker({ entries, current, onPick }: BundlePickerProps) {
  const [open, setOpen] = useState(false);
  const active = entries.find((e) => e.path === current);

  return (
    <div style={{ position: "relative" }}>
      <button
        onClick={() => setOpen((v) => !v)}
        title="switch bundle"
        style={{
          background: "transparent",
          border: `1px solid ${COLORS.panelBorder}`,
          color: COLORS.text,
          padding: "3px 10px 3px 8px",
          borderRadius: 3,
          cursor: "pointer",
          fontFamily: "inherit",
          fontSize: 11,
          display: "flex",
          alignItems: "center",
          gap: 6,
        }}
      >
        <span style={{ color: COLORS.accent, fontWeight: 600 }}>{active?.model ?? "?"}</span>
        <span style={{ color: COLORS.textDim, maxWidth: 240, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {active ? truncate(active.prompt, 36) : current}
        </span>
        <span style={{ color: COLORS.textDim }}>▾</span>
      </button>
      {open && (
        <>
          <div
            onClick={() => setOpen(false)}
            style={{ position: "fixed", inset: 0, zIndex: 50, background: "transparent" }}
          />
          <div
            style={{
              position: "absolute",
              top: "100%",
              left: 0,
              marginTop: 4,
              zIndex: 51,
              minWidth: 360,
              maxHeight: 320,
              overflowY: "auto",
              background: "rgba(8, 8, 14, 0.97)",
              border: `1px solid ${COLORS.panelBorder}`,
              borderRadius: 4,
              boxShadow: "0 8px 24px rgba(0,0,0,0.6)",
              backdropFilter: "blur(8px)",
            }}
          >
            {entries.map((e) => {
              const isActive = e.path === current;
              return (
                <div
                  key={e.path}
                  onClick={() => {
                    setOpen(false);
                    onPick(e.path);
                  }}
                  style={{
                    padding: "6px 10px",
                    cursor: "pointer",
                    background: isActive ? "rgba(159, 182, 255, 0.12)" : "transparent",
                    borderBottom: `1px solid ${COLORS.panelBorder}`,
                    fontSize: 11,
                  }}
                >
                  <div style={{ display: "flex", gap: 8, alignItems: "baseline" }}>
                    <span style={{ color: COLORS.accent, fontWeight: 600 }}>{e.model}</span>
                    <span style={{ color: COLORS.textDim }}>{e.run_id}</span>
                    <span style={{ marginLeft: "auto", color: COLORS.textDim, fontSize: 10 }}>
                      {e.n_tokens} tok
                    </span>
                  </div>
                  <div style={{ color: COLORS.text, marginTop: 2 }}>{truncate(e.prompt, 60)}</div>
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}

function truncate(s: string, n: number): string {
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}
