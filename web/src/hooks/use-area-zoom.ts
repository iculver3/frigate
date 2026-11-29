import { useEffect, useState } from "react";

type Crop = { x: number; y: number; size: number };
const fullFrame: Crop = { x: 0, y: 0, size: 1 };

export function useAreaZoom(enabled: boolean) {
  const [history, setHistory] = useState<Crop[]>([]);
  const [selecting, setSelecting] = useState(false);
  const crop = enabled ? (history.at(-1) ?? fullFrame) : fullFrame;

  useEffect(() => {
    if (!enabled || !selecting) return;
    const cancel = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopImmediatePropagation();
        setSelecting(false);
      }
    };
    window.addEventListener("keydown", cancel, true);
    return () => window.removeEventListener("keydown", cancel, true);
  }, [enabled, selecting]);

  return {
    crop,
    selecting: enabled && selecting,
    canSelect: enabled && crop.size > 1 / 8,
    canUndo: enabled && history.length > 0,
    toggle: () => setSelecting((current) => !current),
    apply: (next: Crop) => {
      setHistory((steps) => [...steps, next]);
      setSelecting(false);
    },
    undo: () => {
      setSelecting(false);
      setHistory((steps) => steps.slice(0, -1));
    },
  };
}

export type AreaZoom = ReturnType<typeof useAreaZoom>;
