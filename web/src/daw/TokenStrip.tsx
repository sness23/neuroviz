// Top strip: prompt text broken into clickable token chips with cursor highlight.

import { COLORS, SIZES } from "./theme";
import { useDaw } from "./state";

interface TokenStripProps {
  tokens: string[];
}

export function TokenStrip({ tokens }: TokenStripProps) {
  const { state, dispatch } = useDaw();
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 4,
        height: SIZES.tokenStripHeight,
        padding: "0 12px",
        borderBottom: `1px solid ${COLORS.panelBorder}`,
        background: "rgba(8,8,12,0.85)",
        fontSize: 12,
        userSelect: "none",
      }}
    >
      <div style={{ color: COLORS.textDim, fontSize: 10, letterSpacing: 0.6, textTransform: "uppercase", marginRight: 6 }}>
        tokens
      </div>
      {tokens.map((tok, i) => {
        const active = i === state.pos;
        return (
          <button
            key={i}
            onClick={() => dispatch({ type: "SET_POS", pos: i })}
            style={{
              padding: "3px 7px",
              borderRadius: 3,
              border: "none",
              background: active ? COLORS.cursor : "rgba(60, 60, 80, 0.45)",
              color: active ? "#101015" : COLORS.text,
              fontFamily: "inherit",
              fontSize: 12,
              cursor: "pointer",
              whiteSpace: "pre",
            }}
            title={`position ${i}`}
          >
            {displayToken(tok)}
          </button>
        );
      })}
    </div>
  );
}

function displayToken(s: string): string {
  if (s === "<|endoftext|>") return "⟨bos⟩";
  if (s === "") return "∅";
  return s.replace(/\n/g, "↵").replace(/\t/g, "→");
}
