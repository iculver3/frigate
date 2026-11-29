import { useEffect, useState, type PointerEvent, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { MdZoomIn, MdZoomOut } from "react-icons/md";
import { Button } from "@/components/ui/button";

type Point = { x: number; y: number };
type Crop = Point & { size: number };
const fullFrame: Crop = { x: 0, y: 0, size: 1 };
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
  disabled,
}: {
  children: ReactNode;
  aspectRatio: number;
  disabled: boolean;
}) {
  const { t } = useTranslation("views/live");
  const [history, setHistory] = useState<Crop[]>([]);
  const [selecting, setSelecting] = useState(false);
  const [drag, setDrag] = useState<{ start: Point; end: Point } | null>(null);
  const crop = disabled ? fullFrame : (history.at(-1) ?? fullFrame);
  useEffect(() => {
    if (!selecting) return;
    const cancel = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopImmediatePropagation();
        setSelecting(false);
        setDrag(null);
      }
    };
    window.addEventListener("keydown", cancel, true);
    return () => window.removeEventListener("keydown", cancel, true);
  }, [selecting]);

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
    setHistory((steps) => [...steps, { x, y, size }]);
    setSelecting(false);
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
      {!disabled && selecting && (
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
      {!disabled && (
        <div className="absolute right-2 top-2 z-30 flex gap-1">
          <Button
            size="icon"
            className="size-8"
            aria-label={t("areaZoom.in")}
            title={t("areaZoom.select")}
            aria-pressed={selecting}
            disabled={crop.size <= 1 / 8}
            onClick={() => {
              setSelecting(!selecting);
              setDrag(null);
            }}
          >
            <MdZoomIn />
          </Button>
          <Button
            size="icon"
            className="size-8"
            aria-label={t("areaZoom.out")}
            title={t("areaZoom.out")}
            disabled={!history.length}
            onClick={() => {
              setSelecting(false);
              setDrag(null);
              setHistory((steps) => steps.slice(0, -1));
            }}
          >
            <MdZoomOut />
          </Button>
        </div>
      )}
    </div>
  );
}
