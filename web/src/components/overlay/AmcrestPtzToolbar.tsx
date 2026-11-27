import { useCallback, useEffect, useRef } from "react";
import { useTranslation } from "react-i18next";
import {
  FaAngleDown,
  FaAngleLeft,
  FaAngleRight,
  FaAngleUp,
} from "react-icons/fa";
import { MdOpenWith, MdZoomIn, MdZoomOut } from "react-icons/md";
import useSWR from "swr";
import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { CameraPtzInfo } from "@/types/ptz";
import TooltipButton from "@/views/button/TooltipButton";

const actions = [
  ["pt", "MOVE_LEFT", "ptz.move.left.label", FaAngleLeft],
  ["pt", "MOVE_RIGHT", "ptz.move.right.label", FaAngleRight],
  ["pt", "MOVE_UP", "ptz.move.up.label", FaAngleUp],
  ["pt", "MOVE_DOWN", "ptz.move.down.label", FaAngleDown],
  ["zoom", "ZOOM_IN", "ptz.zoom.in.label", MdZoomIn],
  ["zoom", "ZOOM_OUT", "ptz.zoom.out.label", MdZoomOut],
] as const;

type Props = {
  camera: string;
  compact: boolean;
  send: (command: string) => void;
};

export default function AmcrestPtzToolbar({ camera, compact, send }: Props) {
  const { t } = useTranslation("views/live");
  const { data, error } = useSWR<CameraPtzInfo>(`${camera}/ptz/info`);
  if (
    error ||
    data?.name !== camera ||
    !/^amcrest(?:\s|$)/i.test(data.manufacturer?.trim() ?? "") ||
    !actions.some(([feature]) => data.features?.includes(feature))
  ) {
    return null;
  }

  const label = t("ptz.controls");
  const buttons = <NudgeButtons features={data.features} send={send} />;
  if (!compact) {
    return (
      <div role="group" aria-label={label} className="flex gap-1">
        {buttons}
      </div>
    );
  }
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button size="icon" className="size-8 rounded-lg" aria-label={label}>
          <MdOpenWith className="size-5" />
        </Button>
      </PopoverTrigger>
      <PopoverContent
        disablePortal
        aria-label={label}
        className="flex w-auto gap-1 p-1"
      >
        {buttons}
      </PopoverContent>
    </Popover>
  );
}

function NudgeButtons({
  features,
  send,
}: Pick<CameraPtzInfo, "features"> & Pick<Props, "send">) {
  const { t } = useTranslation("views/live");
  const timer = useRef<number | undefined>(undefined);
  const stop = useCallback(() => {
    if (timer.current === undefined) return;
    window.clearTimeout(timer.current);
    timer.current = undefined;
    send("STOP");
  }, [send]);
  useEffect(() => {
    window.addEventListener("blur", stop);
    window.addEventListener("pagehide", stop);
    return () => {
      window.removeEventListener("blur", stop);
      window.removeEventListener("pagehide", stop);
      stop();
    };
  }, [stop]);

  return actions
    .filter(([feature]) => features.includes(feature))
    .map(([, command, key, Icon]) => (
      <TooltipButton
        key={command}
        label={t(key)}
        className="size-8 rounded-lg p-0 text-secondary-foreground"
        onClick={() => {
          stop();
          send(command);
          timer.current = window.setTimeout(stop, 250);
        }}
      >
        <Icon className="size-5" />
      </TooltipButton>
    ));
}
