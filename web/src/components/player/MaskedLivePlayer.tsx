import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { baseUrl } from "@/api/baseUrl";
import { useDetectState } from "@/api/ws";
import type {
  LivePlayerError,
  LivePlayerMode,
  TwoWayTalkError,
} from "@/types/live";
import MSEPlayer from "./MsePlayer";
import WebRtcPlayer from "./WebRTCPlayer";

type Props = {
  camera: string;
  enabled: boolean;
  stream: string;
  mode: LivePlayerMode;
  audio: boolean;
  mic: boolean;
  playInBackground: boolean;
  onError: (error: LivePlayerError) => void;
  onMicrophoneError: (error: TwoWayTalkError) => void;
};

export default function MaskedLivePlayer({
  camera,
  enabled,
  stream,
  mode,
  audio,
  mic,
  playInBackground,
  onError,
  onMicrophoneError,
}: Props) {
  const { t } = useTranslation("views/live");
  const { payload: detect } = useDetectState(camera);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!failed || !enabled || detect !== "ON") return;
    const retry = window.setTimeout(() => setFailed(false), 3000);
    return () => window.clearTimeout(retry);
  }, [detect, enabled, failed]);
  return (
    <div className="flex size-full items-center justify-center bg-black text-white">
      {enabled && detect === "ON" && !failed ? (
        <img
          className="size-full object-contain"
          src={`${baseUrl}api/${encodeURIComponent(camera)}/body-mask.mjpeg`}
          alt={t("bodyMask.picture")}
          draggable={false}
          onError={() => setFailed(true)}
        />
      ) : (
        <span role="status">{t("bodyMask.unavailable")}</span>
      )}
      {enabled &&
        stream &&
        (audio || mic) &&
        (mode === "webrtc" ? (
          <WebRtcPlayer
            key={stream}
            className="hidden"
            camera={stream}
            audioOnly
            audioEnabled={audio}
            microphoneEnabled={mic}
            onMicrophoneError={onMicrophoneError}
            onError={onError}
          />
        ) : mode === "mse" ? (
          <MSEPlayer
            key={stream}
            className="hidden"
            camera={stream}
            audioOnly
            audioEnabled={audio}
            playInBackground={playInBackground}
            onError={onError}
          />
        ) : null)}
    </div>
  );
}
