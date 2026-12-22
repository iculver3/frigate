import { Button } from "@/components/ui/button";
import Heading from "@/components/ui/heading";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { useIsAdmin } from "@/hooks/use-is-admin";
import { useUserPersistence } from "@/hooks/use-user-persistence";
import { getTimezoneList, manualUtc, wallTime } from "@/utils/cameraClockTime";
import axios from "axios";
import { useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";
import useSWR from "swr";
import { z } from "zod";

type CameraClock = {
  mode: "manual" | "ntp";
  utc: string | null;
  ntp_server: string | null;
};

type Draft = { mode: CameraClock["mode"]; utc: string; server: string };
const zones = [...new Set(["UTC", ...getTimezoneList()])];

function validServer(server: string) {
  if (/^[\d.]+$/.test(server)) return z.ipv4().safeParse(server).success;
  return (
    z.hostname().safeParse(server).success || z.ipv6().safeParse(server).success
  );
}

export default function CameraClockSettingsView({
  selectedCamera,
}: {
  selectedCamera: string;
}) {
  const { t } = useTranslation("views/settings");
  const isAdmin = useIsAdmin();
  if (!isAdmin) return null;
  if (!selectedCamera) return <p>{t("cameraSetting.noCamera")}</p>;
  return <ClockForm key={selectedCamera} camera={selectedCamera} />;
}

function ClockForm({ camera }: { camera: string }) {
  const { t } = useTranslation("views/settings");
  const path = `${encodeURIComponent(camera)}/clock`;
  const { data, error, mutate, isValidating } = useSWR<CameraClock>(path, {
    shouldRetryOnError: false,
  });
  const [draft, setDraft] = useState<Draft | null>(null);
  const [storedZone, setZone, zoneLoaded] = useUserPersistence<string>(
    "camera-clock-display-zone",
    "UTC",
  );
  const zone = storedZone && zones.includes(storedZone) ? storedZone : "UTC";
  const [invalidWall, setInvalidWall] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [result, setResult] = useState<"applied" | { status?: number } | null>(
    null,
  );
  function errorMessage(
    status: number | undefined,
    operation: "read" | "write",
  ) {
    switch (status) {
      case 403:
        return t("cameraClock.forbidden");
      case 404:
        return t("cameraClock.notFound");
      case 409:
        return t("cameraClock.unsupported");
      case 422:
        return t("cameraClock.invalidSettings");
      default:
        return operation === "read"
          ? t("cameraClock.readError")
          : t("cameraClock.writeError");
    }
  }
  const reportedUtc = data?.utc
    ? new Date(data.utc).toISOString().slice(0, 19)
    : "";
  const form = draft ?? {
    mode: data?.mode ?? "manual",
    utc: reportedUtc,
    server: data?.ntp_server ?? "",
  };
  const server = form.server.trim();
  const reportedWall = data?.utc ? wallTime(Date.parse(data.utc), zone) : "";
  const inputWall =
    invalidWall ?? (form.utc ? wallTime(Date.parse(`${form.utc}Z`), zone) : "");
  const valid =
    form.mode === "manual"
      ? !!form.utc && invalidWall === null
      : validServer(server);
  const dirty =
    data &&
    (form.mode !== data.mode ||
      (form.mode === "manual"
        ? form.utc !== reportedUtc
        : server !== (data.ntp_server ?? "")));
  function edit(change: Partial<Draft>) {
    setResult(null);
    setDraft({ ...form, ...change });
  }
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!dirty || !valid || saving || error) return;
    setResult(null);
    setSaving(true);
    const body =
      form.mode === "manual"
        ? { mode: form.mode, utc: new Date(`${form.utc}Z`).toISOString() }
        : { mode: form.mode, ntp_server: server };
    try {
      // PUT returns the device's read-back, not the requested settings.
      await mutate(
        async () => (await axios.put<CameraClock>(path, body)).data,
        { revalidate: false },
      );
      setDraft(null);
      setInvalidWall(null);
      setResult("applied");
    } catch (err) {
      setResult({
        status: axios.isAxiosError(err) ? err.response?.status : undefined,
      });
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="max-w-xl space-y-4 p-2">
      <Heading as="h4" className="hidden md:block">
        {t("menu.cameraClock")}
      </Heading>
      <p className="text-sm text-muted-foreground">
        {t("cameraClock.description")}
      </p>
      <div className="space-y-2">
        <Label htmlFor="clock-zone">{t("cameraClock.zone")}</Label>
        <select
          id="clock-zone"
          className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm"
          value={zone}
          disabled={!zoneLoaded || saving}
          onChange={(event) => {
            setInvalidWall(null);
            setZone(event.target.value);
          }}
        >
          {zones.map((id) => (
            <option key={id} value={id}>
              {id}
            </option>
          ))}
        </select>
      </div>
      {error ? (
        <p role="alert">
          {errorMessage(
            axios.isAxiosError(error) ? error.response?.status : undefined,
            "read",
          )}
        </p>
      ) : (
        !data && <p role="status">{t("cameraClock.loading")}</p>
      )}
      {data && (
        <dl className="grid grid-cols-2 gap-2 text-sm">
          <dt>{t("cameraClock.reportedTime", { zone })}</dt>
          <dd>
            {reportedWall.replace("T", " ") || t("cameraClock.notReported")}
          </dd>
          <dt>{t("cameraClock.reportedSource")}</dt>
          <dd>
            {data.mode === "manual"
              ? t("cameraClock.manual")
              : t("cameraClock.ntp")}
          </dd>
          {data.mode === "ntp" && (
            <>
              <dt>{t("cameraClock.configuredServer")}</dt>
              <dd className="break-all">
                {data.ntp_server || t("cameraClock.notReported")}
              </dd>
            </>
          )}
        </dl>
      )}
      <Button
        type="button"
        variant="outline"
        disabled={saving || isValidating}
        onClick={() => {
          setResult(null);
          void mutate();
        }}
      >
        {t("cameraClock.refresh")}
      </Button>
      {data && (
        <form onSubmit={submit}>
          <fieldset disabled={saving || !!error} className="space-y-3">
            <legend id="clock-source" className="mb-2 font-medium">
              {t("cameraClock.source")}
            </legend>
            <RadioGroup
              aria-labelledby="clock-source"
              disabled={saving || !!error}
              value={form.mode}
              onValueChange={(mode: CameraClock["mode"]) => edit({ mode })}
            >
              <div className="flex items-center gap-2">
                <RadioGroupItem value="manual" id="clock-manual" />
                <Label htmlFor="clock-manual">{t("cameraClock.manual")}</Label>
              </div>
              <div className="flex items-center gap-2">
                <RadioGroupItem value="ntp" id="clock-ntp" />
                <Label htmlFor="clock-ntp">{t("cameraClock.ntp")}</Label>
              </div>
            </RadioGroup>
            {form.mode === "manual" ? (
              <div className="space-y-2">
                <Label htmlFor="clock-utc">
                  {t("cameraClock.manualTime", { zone })}
                </Label>
                <Input
                  id="clock-utc"
                  type="datetime-local"
                  step="1"
                  required
                  value={inputWall}
                  aria-invalid={!!invalidWall}
                  aria-describedby={
                    invalidWall ? "clock-wall-error" : undefined
                  }
                  onChange={(e) => {
                    const value = e.target.value;
                    const utc = manualUtc(value, zone);
                    setInvalidWall(utc === null ? value : null);
                    if (utc !== null) edit({ utc });
                    else setResult(null);
                  }}
                />
                {invalidWall && (
                  <p id="clock-wall-error" className="text-sm text-destructive">
                    {t("cameraClock.invalidWall")}
                  </p>
                )}
              </div>
            ) : (
              <div className="space-y-2">
                <Label htmlFor="clock-server">{t("cameraClock.server")}</Label>
                <Input
                  id="clock-server"
                  required
                  value={form.server}
                  aria-invalid={!!server && !valid}
                  aria-describedby="clock-server-hint"
                  onChange={(e) => edit({ server: e.target.value })}
                />
                <p
                  id="clock-server-hint"
                  className="text-sm text-muted-foreground"
                >
                  {server && !valid
                    ? t("cameraClock.invalidServer")
                    : t("cameraClock.ntpHint")}
                </p>
              </div>
            )}
            <Button
              type="submit"
              variant="select"
              disabled={!dirty || !valid || saving || !!error}
            >
              {t("cameraClock.apply")}
            </Button>
          </fieldset>
        </form>
      )}
      {result === "applied" && <p role="status">{t("cameraClock.applied")}</p>}
      {result && result !== "applied" && (
        <p role="alert">{errorMessage(result.status, "write")}</p>
      )}
    </section>
  );
}
