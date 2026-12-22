import { useState, type PointerEvent, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { AreaZoom } from "@/hooks/use-area-zoom";

type Point = { x: number; y: number };
const clamp = (value: number, max = 1) => Math.max(0, Math.min(value, max));

function point(event: PointerEvent<HTMLDivElement>): Point {
  const rect = event.currentTarget.getBoundingClientRect();
  return {
    x: clamp((event.clientX - rect.left) / rect.width),
    y: clamp((event.clientY - rect.top) / rect.height),
  };
}

export default function DesktopAreaZoom({
  children,
  aspectRatio,
  zoom,
}: {
  children: ReactNode;
  aspectRatio: number;
  zoom: AreaZoom;
}) {
  const { t } = useTranslation("views/live");
  const { crop, selecting } = zoom;
  const [drag, setDrag] = useState<{ start: Point; end: Point } | null>(null);

  function finish(event: PointerEvent<HTMLDivElement>) {
    if (!drag || !event.currentTarget.hasPointerCapture(event.pointerId))
      return;
    const end = point(event);
    const width = Math.abs(end.x - drag.start.x);
    const height = Math.abs(end.y - drag.start.y);
    const bounds = event.currentTarget.getBoundingClientRect();
    setDrag(null);
    if (width * bounds.width < 6 || height * bounds.height < 6) return;
    // Use the larger fraction so the whole selection fits without stretching.
    const size = Math.max(1 / 8, crop.size * Math.max(width, height));
    if (size >= crop.size) return;
    const x = clamp(
      crop.x + (crop.size * (drag.start.x + end.x)) / 2 - size / 2,
      1 - size,
    );
    const y = clamp(
      crop.y + (crop.size * (drag.start.y + end.y)) / 2 - size / 2,
      1 - size,
    );
    zoom.apply({ x, y, size });
  }

  return (
    <div className="relative w-full overflow-hidden" style={{ aspectRatio }}>
      <div
        className="absolute inset-0 origin-top-left"
        style={{
          transform: `scale(${1 / crop.size}) translate(${-100 * crop.x}%, ${-100 * crop.y}%)`,
        }}
      >
        {children}
      </div>
      {selecting && (
        <div
          role="region"
          aria-label={t("areaZoom.select")}
          title={t("areaZoom.select")}
          className="absolute inset-0 z-20 cursor-crosshair select-none"
          onPointerDown={(event) => {
            if (event.pointerType !== "mouse" || event.button !== 0) return;
            event.preventDefault();
            event.currentTarget.setPointerCapture(event.pointerId);
            const start = point(event);
            setDrag({ start, end: start });
          }}
          onPointerMove={(event) => {
            if (
              drag &&
              event.currentTarget.hasPointerCapture(event.pointerId)
            ) {
              setDrag({ ...drag, end: point(event) });
            }
          }}
          onPointerUp={finish}
          onLostPointerCapture={() => setDrag(null)}
        >
          {drag && (
            <div
              className="pointer-events-none absolute border-2 border-white bg-black/20 shadow"
              style={{
                left: `${100 * Math.min(drag.start.x, drag.end.x)}%`,
                top: `${100 * Math.min(drag.start.y, drag.end.y)}%`,
                width: `${100 * Math.abs(drag.end.x - drag.start.x)}%`,
                height: `${100 * Math.abs(drag.end.y - drag.start.y)}%`,
              }}
            />
          )}
        </div>
      )}
    </div>
  );
}
