import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useTranslation } from "react-i18next";
import useSWR from "swr";
import axios from "axios";
import { Button } from "@/components/ui/button";
import Heading from "@/components/ui/heading";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { ClipResult } from "@/types/activityAnalysis";
import { FrigateConfig } from "@/types/frigateConfig";
import ActivityIndicator from "@/components/indicators/activity-indicator";
import { getTranslatedLabel } from "@/utils/i18n";

const endpoint = "activity-analysis/jobs";
const limit = 250 * 1024 * 1024;
const active = (result?: ClipResult) =>
  !result || result.status === "queued" || result.status === "running";

function errorCode(error: unknown): string {
  if (!axios.isAxiosError(error)) return "generic";
  switch (error.response?.status) {
    case 403:
      return "protected_admin_required";
    case 404:
      return "job_not_found";
    case 413:
      return "upload_too_large";
    case 429:
      return "job_limit";
    default:
      return error.response?.data?.detail ?? "generic";
  }
}

export default function ActivityAnalysis() {
  const { t } = useTranslation("views/activityAnalysis");
  const { data: config, isLoading: configLoading } =
    useSWR<FrigateConfig>("config");
  const { data: profile, isLoading: profileLoading } = useSWR<{
    username: string;
    role: string;
  }>("profile");
  if (configLoading || profileLoading) return <ActivityIndicator />;
  if (
    !config?.auth.enabled ||
    profile?.role !== "admin" ||
    !profile.username ||
    profile.username === "anonymous"
  ) {
    return (
      <p role="alert" className="p-4">
        {t("error.protected_admin_required")}
      </p>
    );
  }
  return <ClipWorkspace />;
}

function ClipWorkspace() {
  const { t } = useTranslation("views/activityAnalysis");
  const [params, setParams] = useSearchParams();
  const id = params.get("job");
  const url = id ? `${endpoint}/${encodeURIComponent(id)}` : null;
  const [file, setFile] = useState<File>();
  const [upload, setUpload] = useState<number | null>(null);
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const {
    data,
    error: pollError,
    mutate,
  } = useSWR<ClipResult>(
    url,
    (key: string) => axios.get<ClipResult>(key).then((r) => r.data),
    {
      refreshInterval: (result) => (active(result) ? 1000 : 0),
      shouldRetryOnError: false,
    },
  );
  useEffect(() => () => controller.current?.abort(), []);

  async function submit() {
    if (!file || controller.current) return;
    if (file.size > limit || !file.size) {
      setError(file.size ? "upload_too_large" : "invalid_upload");
      return;
    }
    const abort = new AbortController();
    controller.current = abort;
    setError(undefined);
    setUpload(0);
    const form = new FormData();
    form.set("clip", file);
    try {
      const response = await axios.post<{ id: string }>(endpoint, form, {
        signal: abort.signal,
        onUploadProgress: ({ progress }) =>
          setUpload(Math.round(100 * (progress ?? 0))),
      });
      setParams({ job: response.data.id }, { replace: true });
      setFile(undefined);
    } catch (e) {
      if (!abort.signal.aborted) setError(errorCode(e));
    } finally {
      controller.current = null;
      setUpload(null);
    }
  }

  async function change(remove: boolean) {
    if (!url) return;
    setBusy(true);
    setError(undefined);
    try {
      if (remove) {
        await axios.delete(url);
        await mutate(undefined, { revalidate: false });
        setParams({}, { replace: true });
      } else {
        await axios.post(`${url}/cancel`);
        await mutate();
      }
    } catch (e) {
      setError(errorCode(e));
    } finally {
      setBusy(false);
    }
  }
  const problem =
    error ?? (pollError ? errorCode(pollError) : data?.error_code);
  return (
    <main className="size-full overflow-y-auto p-4 md:p-8">
      <div className="mx-auto flex max-w-2xl flex-col gap-4">
        <Heading as="h1">{t("title")}</Heading>
        <p>{t("scope")}</p>
        <p className="text-sm text-muted-foreground">{t("privacy")}</p>
        {!id && (
          <>
            <Label htmlFor="activity-clip">{t("choose")}</Label>
            <Input
              id="activity-clip"
              type="file"
              accept=".mp4,video/mp4"
              disabled={upload !== null}
              onChange={(e) => {
                setFile(e.target.files?.[0]);
                setError(undefined);
              }}
            />
            <p>{t("limits")}</p>
            {upload === null ? (
              <Button disabled={!file} onClick={submit}>
                {t("submit")}
              </Button>
            ) : (
              <>
                <p aria-live="polite">{t("uploading", { percent: upload })}</p>
                <Progress aria-label={t("transfer")} value={upload} />
                <Button
                  variant="outline"
                  onClick={() => controller.current?.abort()}
                >
                  {t("cancelUpload")}
                </Button>
              </>
            )}
          </>
        )}
        {id && (
          <>
            <p className="break-all">{t("job", { id })}</p>
            {data && (
              <>
                <p role="status">{t(`status.${data.status}`)}</p>
                <div>
                  {t("analysis", {
                    percent: Math.round(data.progress_percent),
                  })}
                  <Progress
                    aria-label={t("analysisLabel")}
                    value={data.progress_percent}
                  />
                </div>
                <p>{t("coverage", data.coverage)}</p>
                {data.status === "success" && (
                  <>
                    <Heading as="h2">{t("objects.title")}</Heading>
                    {data.objects?.detector_ran ? (
                      <>
                        <p>
                          {t("objects.frames", {
                            frames: data.objects.sampled_frames,
                          })}
                        </p>
                        {data.objects.labels.length === 0 &&
                          !data.objects.truncated && <p>{t("objects.none")}</p>}
                        <ul>
                          {data.objects.labels.map((item) => (
                            <li key={item.label}>
                              <strong>{getTranslatedLabel(item.label)}</strong>:{" "}
                              {t("objects.summary", {
                                boxes: item.detections,
                                confidence: item.max_confidence.toFixed(2),
                                first: item.first_s.toFixed(2),
                                last: item.last_s.toFixed(2),
                              })}
                            </li>
                          ))}
                        </ul>
                        {data.objects.truncated && (
                          <p>{t("objects.truncated")}</p>
                        )}
                      </>
                    ) : (
                      <p>{t("objects.notRun")}</p>
                    )}
                    <Heading as="h2">{t("results")}</Heading>
                    <ul>
                      {data.classifiers.map((c) => (
                        <li key={c.action}>
                          {t(`actions.${c.action}`)}:{" "}
                          {t(`verdict.${c.verdict}`)}
                          {c.model_version && <> ({c.model_version})</>}
                          {c.action === "possible_fall" &&
                            c.verdict === "unvalidated" &&
                            c.evidence_score !== null &&
                            c.onset_s !== null && (
                              <p>
                                {t("experimentalFall", {
                                  onset: c.onset_s.toFixed(2),
                                  score: c.evidence_score.toFixed(2),
                                })}
                              </p>
                            )}
                        </li>
                      ))}
                    </ul>
                    <ul>
                      {data.incidents.map((i) => (
                        <li
                          className="mt-2 rounded border p-2"
                          key={i.incident_id}
                        >
                          <strong>{t(`actions.${i.action}`)}</strong>
                          <p>
                            {t("incident", {
                              track: i.track_id,
                              time: i.onset_s.toFixed(2),
                              score: i.evidence_score.toFixed(2),
                              version: i.model_version,
                            })}
                          </p>
                          <p>{t(`incidentStatus.${i.status}`)}</p>
                        </li>
                      ))}
                    </ul>
                  </>
                )}
              </>
            )}
            {data && active(data) && (
              <Button
                disabled={busy}
                variant="outline"
                onClick={() => change(false)}
              >
                {t("cancelJob")}
              </Button>
            )}
            {data && (
              <Button
                disabled={busy}
                variant="destructive"
                onClick={() => change(true)}
              >
                {t("delete")}
              </Button>
            )}
            {pollError && (
              <Button variant="outline" onClick={() => mutate()}>
                {t("retry")}
              </Button>
            )}
            {pollError && (
              <Button
                variant="outline"
                onClick={() => {
                  setError(undefined);
                  setParams({});
                }}
              >
                {t("new")}
              </Button>
            )}
          </>
        )}
        {problem && (
          <p role="alert">{t([`error.${problem}`, "error.generic"])}</p>
        )}
      </div>
    </main>
  );
}
