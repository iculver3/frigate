import type { AreaZoom } from "@/hooks/use-area-zoom";
import TooltipButton from "@/views/button/TooltipButton";
import { useTranslation } from "react-i18next";
import { MdZoomIn, MdZoomOut } from "react-icons/md";

export default function AreaZoomButtons({
  zoom,
  className,
  onAction,
}: {
  zoom: AreaZoom;
  className?: string;
  onAction?: () => void;
}) {
  const { t } = useTranslation("views/live");
  return (
    <>
      <TooltipButton
        label={t("areaZoom.in")}
        className={className}
        disabled={!zoom.canSelect}
        aria-pressed={zoom.selecting}
        onClick={() => {
          zoom.toggle();
          onAction?.();
        }}
      >
        <MdZoomIn />
      </TooltipButton>
      <TooltipButton
        label={t("areaZoom.out")}
        className={className}
        disabled={!zoom.canUndo}
        onClick={() => {
          zoom.undo();
          onAction?.();
        }}
      >
        <MdZoomOut />
      </TooltipButton>
    </>
  );
}
