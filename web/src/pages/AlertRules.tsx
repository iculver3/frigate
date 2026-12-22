import AlertRuleTypeSelect, {
  type AlertRuleType,
} from "@/components/input/AlertRuleTypeSelect";
import { Button } from "@/components/ui/button";
import type { FrigateConfig } from "@/types/frigateConfig";
import axios from "axios";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import useSWR from "swr";

type Channel = "email" | "push";
type Definition = {
  name: string;
  rule_type: AlertRuleType;
  camera: string;
  zone: string;
  object_type: string;
  severity: string;
  duration_seconds: number;
  minimum_fps?: number | null;
  disconnect_count?: number | null;
  window_seconds?: number | null;
  minimum_confidence: number;
  audio_threshold_rms?: number | null;
  permitted_hours?: { start: string; end: string; timezone: string } | null;
  schedule: string;
  cooldown_seconds: number;
  enabled: boolean;
  repeat_while_active: boolean;
  notification_channels: Channel[];
};
const levelTypes = ["loud_noise", "extended_loud_noise"];
const soundClasses = [
  "possible_glass_breaking",
  "possible_gunshot",
  "alarm_detected",
];
type Saved = Definition & { id: string };
type Draft = Omit<Definition, "rule_type"> & { rule_type: AlertRuleType | "" };
const defaultDurations: Partial<Record<Draft["rule_type"], number>> = {
  no_motion: 7200,
  camera_offline: 7200,
  stream_frozen: 60,
  camera_obstructed: 15,
  camera_moved: 15,
  low_frame_rate: 30,
  extended_inactivity: 14400,
  extended_loud_noise: 30,
};
const visualTypes = [
  "object_detected",
  "zone_enter",
  "zone_exit",
  "smoke_detected",
  "fire_detected",
];
type Match = {
  name: string;
  camera: string;
  time: number;
  status: Record<string, string>;
};
const defaults: Definition = {
  name: "",
  rule_type: "no_motion",
  camera: "all",
  zone: "entire_frame",
  object_type: "any",
  severity: "warning",
  duration_seconds: 7200,
  minimum_confidence: 0,
  schedule: "always",
  cooldown_seconds: 1800,
  enabled: false,
  repeat_while_active: false,
  notification_channels: ["email", "push"],
};
const field =
  "w-full rounded-full border border-input bg-background px-4 py-2 text-primary disabled:opacity-50";

export default function AlertRules() {
  const { t } = useTranslation(["views/alertRules"]);
  const { data: config } = useSWR<FrigateConfig>("config");
  const { data, error, mutate } = useSWR<{ rules: Saved[]; history: Match[] }>(
    "alert-rules",
    { refreshInterval: 15000 },
  );
  const [draft, setDraft] = useState<Draft>(defaults);
  const [id, setId] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const timed = defaultDurations[draft.rule_type] !== undefined;
  const lowFps = draft.rule_type === "low_frame_rate";
  const unstable = draft.rule_type === "connection_instability";
  const timedHealth =
    lowFps ||
    ["stream_frozen", "camera_obstructed", "camera_moved"].includes(
      draft.rule_type,
    );
  const health =
    timedHealth ||
    unstable ||
    ["camera_offline", "camera_restored", "recording_failure"].includes(
      draft.rule_type,
    );
  const level = levelTypes.includes(draft.rule_type);
  const soundClass = soundClasses.includes(draft.rule_type);
  const objects = visualTypes.includes(draft.rule_type);
  const zoneFrame = [
    "zone_occupied",
    "zone_vacant",
    "zone_after_hours",
  ].includes(draft.rule_type);
  const hours = draft.permitted_hours;
  const environmental =
    draft.rule_type === "smoke_detected" || draft.rule_type === "fire_detected";
  const cams = Object.entries(config?.cameras ?? {}).filter(
    ([k]) => draft.camera === "all" || draft.camera === k,
  );
  const zones = [
    ...new Set(cams.flatMap(([, c]) => Object.keys(c.zones ?? {}))),
  ].sort();
  const labels = [
    ...new Set(cams.flatMap(([, c]) => c.objects?.track ?? [])),
  ].sort();
  function update(values: Partial<Draft>) {
    setDraft((d) => ({ ...d, ...values }));
    setNotice("");
  }
  function healthNumber(
    key: "minimum_fps" | "disconnect_count" | "window_seconds",
    label: string,
    min: number,
    max: number,
  ) {
    return (
      <label className="grid gap-1 text-sm">
        {label}
        <input
          className={field}
          required
          type="number"
          min={min}
          max={max}
          step={key === "minimum_fps" ? "any" : 1}
          value={draft[key] ?? ""}
          onChange={(e) =>
            update({
              [key]: e.target.value === "" ? null : Number(e.target.value),
            })
          }
        />
      </label>
    );
  }
  function load(rule?: Saved, clone = false) {
    if (!rule) {
      setDraft(defaults);
      setId(undefined);
    } else {
      const { id: key, ...values } = rule;
      setDraft({ ...values, enabled: clone ? false : values.enabled });
      setId(clone ? undefined : key);
    }
    setNotice("");
  }
  async function action(work: () => Promise<void>) {
    setBusy(true);
    setNotice("");
    try {
      await work();
    } catch (err) {
      switch (axios.isAxiosError(err) && err.response?.data?.detail) {
        case "health_camera_unavailable":
          setNotice(t("healthUnavailable"));
          break;
        case "zone_detection_unavailable":
          setNotice(t("zoneUnavailable"));
          break;
        case "audio_detection_unavailable":
          setNotice(t("audioUnavailable"));
          break;
        case "extended_inactivity_unavailable":
          setNotice(t("inactivityUnavailable"));
          break;
        case "environmental_detection_unavailable":
          setNotice(t("environmentUnavailable"));
          break;
        case "live_fall_unavailable":
          setNotice(t("fallUnavailable"));
          break;
        case "fall_pose_model_unavailable":
          setNotice(t("fallModelUnavailable"));
          break;
        default:
          setNotice(t("error"));
      }
    } finally {
      setBusy(false);
    }
  }
  async function submit(validate = false) {
    if (
      lowFps &&
      !(draft.minimum_fps && draft.minimum_fps > 0 && draft.minimum_fps <= 240)
    ) {
      setNotice(t("invalidFps"));
      return;
    }
    if (
      draft.rule_type === "zone_after_hours" &&
      (!hours?.start ||
        !hours.end ||
        !hours.timezone.trim() ||
        hours.start === hours.end)
    ) {
      setNotice(t("invalidHours"));
      return;
    }
    if (
      !draft.rule_type ||
      !draft.name.trim() ||
      !draft.notification_channels.length ||
      (timed && !draft.duration_seconds) ||
      (level &&
        (draft.audio_threshold_rms == null ||
          !Number.isInteger(draft.audio_threshold_rms) ||
          draft.audio_threshold_rms < 0 ||
          draft.audio_threshold_rms > 32767)) ||
      (draft.repeat_while_active && !draft.cooldown_seconds) ||
      (draft.rule_type.startsWith("zone_") && draft.zone === "entire_frame")
    ) {
      setNotice(t("invalid"));
      return;
    }
    await action(async () => {
      if (validate) {
        await axios.post("alert-rules/validate", draft);
        setNotice(t("valid"));
        return;
      }
      if (id) await axios.put(`alert-rules/${id}`, draft);
      else await axios.post("alert-rules", draft);
      await mutate();
      load();
    });
  }
  function select(
    label: string,
    value: string,
    values: readonly string[],
    change: (v: string) => void,
    display: (v: string) => string = (v) => t(v),
    disabled = false,
  ) {
    return (
      <label className="grid gap-1 text-sm">
        {t(label)}
        <select
          className={field}
          value={value}
          disabled={disabled}
          onChange={(e) => change(e.target.value)}
        >
          {values.map((v) => (
            <option key={v} value={v}>
              {display(v)}
            </option>
          ))}
        </select>
      </label>
    );
  }
  return (
    <main className="h-full overflow-y-auto p-4 md:p-6">
      <div className="mx-auto grid max-w-4xl gap-6 pb-8">
        <header>
          <h1 className="text-2xl font-semibold">{t("title")}</h1>
          <p className="mt-1 text-muted-foreground">{t("intro")}</p>
        </header>
        <form
          className="grid gap-4 rounded-xl border border-border bg-background p-5"
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          <h2 className="border-b pb-3 text-lg font-semibold">
            {t("builder")}
          </h2>
          <label className="grid gap-1 text-sm">
            {t("name")}
            <input
              required
              maxLength={80}
              value={draft.name}
              className={field}
              onChange={(e) => update({ name: e.target.value })}
            />
          </label>
          <AlertRuleTypeSelect
            value={draft.rule_type}
            onChange={(v) => {
              const useObjects = visualTypes.includes(v);
              update({
                rule_type: v,
                zone: v.startsWith("zone_")
                  ? (zones[0] ?? "entire_frame")
                  : "entire_frame",
                object_type: "any",
                minimum_confidence:
                  useObjects || soundClasses.includes(v) ? 0.8 : 0,
                audio_threshold_rms: levelTypes.includes(v) ? 1000 : undefined,
                permitted_hours:
                  v === "zone_after_hours"
                    ? {
                        start: "09:00",
                        end: "17:00",
                        timezone: config?.ui?.timezone || "UTC",
                      }
                    : undefined,
                duration_seconds: defaultDurations[v] ?? 0,
                minimum_fps: v === "low_frame_rate" ? 2 : undefined,
                disconnect_count:
                  v === "connection_instability" ? 3 : undefined,
                window_seconds:
                  v === "connection_instability" ? 600 : undefined,
                repeat_while_active: false,
              });
            }}
          />
          {health && (
            <p className="text-sm text-muted-foreground">
              {t(`healthHelp.${draft.rule_type}`)}
            </p>
          )}
          {environmental && (
            <p className="text-sm text-muted-foreground">
              {draft.rule_type === "smoke_detected"
                ? t("smokeHelp")
                : t("fireHelp")}{" "}
              {t("environmentSafety")}
            </p>
          )}
          {zoneFrame && (
            <p className="text-sm text-muted-foreground">
              {t(`zoneHelp.${draft.rule_type}`)}
            </p>
          )}
          {draft.rule_type === "zone_after_hours" && hours && (
            <div className="grid gap-4 sm:grid-cols-3">
              {(["start", "end", "timezone"] as const).map((key) => (
                <label key={key} className="grid gap-1 text-sm">
                  {t(`permittedHours.${key}`)}
                  <input
                    className={field}
                    required
                    type={key === "timezone" ? "text" : "time"}
                    value={hours[key]}
                    onChange={(e) =>
                      update({
                        permitted_hours: { ...hours, [key]: e.target.value },
                      })
                    }
                  />
                </label>
              ))}
            </div>
          )}
          {draft.rule_type === "possible_fall" && (
            <p className="text-sm text-muted-foreground">{t("fallHelp")}</p>
          )}
          {soundClass && (
            <p className="text-sm text-muted-foreground">
              {t(`audioHelp.${draft.rule_type}`)} {t("audioClassifierHelp")}
            </p>
          )}
          {level && (
            <label className="grid gap-1 text-sm">
              {t("rmsThreshold")}
              <input
                type="number"
                min="0"
                max="32767"
                required
                className={field}
                value={draft.audio_threshold_rms ?? ""}
                onChange={(e) =>
                  update({
                    audio_threshold_rms:
                      e.target.value === "" ? null : Number(e.target.value),
                  })
                }
              />
              <span className="text-muted-foreground">{t("volumeHelp")}</span>
            </label>
          )}
          {draft.rule_type === "extended_inactivity" && (
            <p className="text-sm text-muted-foreground">
              {t("inactivityHelp")}
            </p>
          )}
          <div className="grid gap-4 sm:grid-cols-2">
            {select(
              "camera",
              draft.camera,
              ["all", ...Object.keys(config?.cameras ?? {})],
              (v) =>
                update({ camera: v, zone: "entire_frame", object_type: "any" }),
              (v) =>
                v === "all" ? t("all") : config?.cameras[v]?.friendly_name || v,
            )}
            {!health &&
              select(
                "zone",
                draft.zone,
                ["entire_frame", ...zones],
                (v) => update({ zone: v }),
                (v) => (v === "entire_frame" ? t(v) : v),
                !objects && !zoneFrame,
              )}
            {!health &&
              !environmental &&
              !level &&
              !soundClass &&
              draft.rule_type !== "extended_inactivity" &&
              select(
                "object",
                draft.object_type,
                ["any", ...labels],
                (v) => update({ object_type: v }),
                (v) => (v === "any" ? t(v) : v),
                !objects && !zoneFrame,
              )}
            {select(
              "severity",
              draft.severity,
              ["info", "warning", "critical"],
              (v) => update({ severity: v }),
            )}
          </div>
          {lowFps && healthNumber("minimum_fps", t("minimumFps"), 0, 240)}
          {unstable && (
            <div className="grid gap-4 sm:grid-cols-2">
              {healthNumber("disconnect_count", t("disconnectCount"), 2, 1000)}
              {healthNumber("window_seconds", t("disconnectWindow"), 1, 86400)}
            </div>
          )}
          {timedHealth || draft.rule_type === "extended_loud_noise" ? (
            <label className="grid gap-1 text-sm">
              {timedHealth ? t("healthDuration") : t("loudDuration")}
              <input
                type="number"
                min="1"
                max="2592000"
                required
                className={field}
                value={draft.duration_seconds || ""}
                onChange={(e) =>
                  update({ duration_seconds: Number(e.target.value) })
                }
              />
            </label>
          ) : (
            (!health || timed) && (
              <fieldset disabled={!timed}>
                <legend className="mb-2 text-sm">{t("duration")}</legend>
                <div className="grid grid-cols-2 gap-4">
                  {(["hours", "minutes"] as const).map((unit, i) => (
                    <label key={unit} className="grid gap-1 text-sm">
                      <input
                        className={field}
                        type="number"
                        min="0"
                        max={i ? 59 : 720}
                        value={
                          i
                            ? Math.floor(draft.duration_seconds / 60) % 60
                            : Math.floor(draft.duration_seconds / 3600)
                        }
                        onChange={(e) => {
                          const n = Number(e.target.value);
                          update({
                            duration_seconds: i
                              ? Math.floor(draft.duration_seconds / 3600) *
                                  3600 +
                                n * 60
                              : n * 3600 + (draft.duration_seconds % 3600),
                          });
                        }}
                      />
                      {t(unit)}
                    </label>
                  ))}
                </div>
              </fieldset>
            )
          )}
          {!health && (
            <label className="grid gap-2 text-sm">
              <span className="flex justify-between">
                {t("confidence")}
                <b>{Math.round(draft.minimum_confidence * 100)}%</b>
              </span>
              <input
                type="range"
                min="0"
                max="100"
                disabled={!objects && !soundClass}
                value={Math.round(draft.minimum_confidence * 100)}
                onChange={(e) =>
                  update({ minimum_confidence: Number(e.target.value) / 100 })
                }
              />
            </label>
          )}
          <div className="grid gap-4 sm:grid-cols-2">
            {select(
              "schedule",
              draft.schedule,
              ["always", "weekdays", "weekends"],
              (v) => update({ schedule: v }),
            )}
            <label className="grid gap-1 text-sm">
              {t("cooldown")}
              <input
                type="number"
                className={field}
                min="0"
                max="43200"
                value={draft.cooldown_seconds / 60}
                onChange={(e) =>
                  update({ cooldown_seconds: Number(e.target.value) * 60 })
                }
              />
            </label>
          </div>
          <fieldset className="border-t pt-2">
            <legend className="font-semibold">{t("channels")}</legend>
            <div className="grid grid-cols-2 gap-3">
              {(["email", "sms", "push", "webhook"] as const).map((v) => {
                const supported = v === "email" || v === "push";
                return (
                  <label key={v} className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      disabled={!supported}
                      checked={
                        supported && draft.notification_channels.includes(v)
                      }
                      onChange={(e) =>
                        supported &&
                        update({
                          notification_channels: e.target.checked
                            ? [...draft.notification_channels, v]
                            : draft.notification_channels.filter(
                                (c) => c !== v,
                              ),
                        })
                      }
                    />
                    {t(v)}
                  </label>
                );
              })}
            </div>
          </fieldset>
          <fieldset className="grid gap-2">
            <legend className="font-semibold">{t("options")}</legend>
            {(!health || timed) && (
              <label>
                <input
                  type="checkbox"
                  disabled={!timed}
                  checked={draft.repeat_while_active}
                  onChange={(e) =>
                    update({ repeat_while_active: e.target.checked })
                  }
                />{" "}
                {t("repeat")}
              </label>
            )}
            <label>
              <input
                type="checkbox"
                checked={draft.enabled}
                onChange={(e) => update({ enabled: e.target.checked })}
              />{" "}
              {t("enabled")}
            </label>
            <p className="text-sm text-muted-foreground">{t("enabledHelp")}</p>
          </fieldset>
          {draft.rule_type && (
            <details>
              <summary>{t("generated")}</summary>
              <pre className="overflow-x-auto p-2 text-xs">
                {JSON.stringify(draft, null, 2)}
              </pre>
              <Button
                type="button"
                variant="outline"
                onClick={() =>
                  void action(async () => {
                    await navigator.clipboard.writeText(
                      JSON.stringify(draft, null, 2),
                    );
                    setNotice(t("copied"));
                  })
                }
              >
                {t("copy")}
              </Button>
            </details>
          )}
          <div className="flex flex-wrap gap-2">
            <Button disabled={busy || !data || !draft.rule_type} type="submit">
              {t("save")}
            </Button>
            <Button
              type="button"
              variant="outline"
              disabled={busy || !draft.rule_type}
              onClick={(event) => {
                if (!health || event.currentTarget.form?.reportValidity())
                  void submit(true);
              }}
            >
              {t("validate")}
            </Button>
            <Button type="button" variant="ghost" onClick={() => load()}>
              {t("new")}
            </Button>
          </div>
          <p role="status">{notice || (error ? t("error") : "")}</p>
        </form>
        <section>
          <h2 className="mb-2 text-lg font-semibold">{t("saved")}</h2>
          {data?.rules.length === 0 && <p>{t("empty")}</p>}
          {data?.rules.map((rule) => (
            <div
              key={rule.id}
              className="flex flex-wrap items-center gap-2 border-b py-2"
            >
              <strong>{rule.name}</strong>
              <span className="mr-auto text-sm">
                {t(rule.enabled ? "active" : "paused")}
              </span>
              <Button variant="outline" size="sm" onClick={() => load(rule)}>
                {t("edit")}
              </Button>
              <Button
                variant="outline"
                size="sm"
                onClick={() => load(rule, true)}
              >
                {t("clone")}
              </Button>
              <Button
                size="sm"
                disabled={busy}
                variant="outline"
                onClick={() =>
                  void action(async () => {
                    const { id: key, ...def } = rule;
                    await axios.put(`alert-rules/${key}`, {
                      ...def,
                      enabled: !rule.enabled,
                    });
                    await mutate();
                    if (id === key) load();
                  })
                }
              >
                {t(rule.enabled ? "pause" : "activate")}
              </Button>
              <Button
                size="sm"
                disabled={busy}
                variant="ghost"
                onClick={() => {
                  if (window.confirm(t("confirm", { name: rule.name })))
                    void action(async () => {
                      await axios.delete(`alert-rules/${rule.id}`);
                      await mutate();
                      if (id === rule.id) load();
                    });
                }}
              >
                {t("delete")}
              </Button>
            </div>
          ))}
        </section>
        <section>
          <h2 className="mb-2 text-lg font-semibold">{t("history")}</h2>
          {data?.history.length === 0 && <p>{t("historyEmpty")}</p>}
          {data?.history.map((h, i) => (
            <p key={i} className="border-b py-2 text-sm">
              {new Date(h.time * 1000).toLocaleString()} · {h.name} · {h.camera}{" "}
              ·{" "}
              {Object.entries(h.status)
                .map(([channel, status]) => `${t(channel)}: ${t(status)}`)
                .join(", ")}
            </p>
          ))}
        </section>
      </div>
    </main>
  );
}
