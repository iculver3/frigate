import { formatInTimeZone } from "date-fns-tz";

export function getTimezoneList(): string[] {
  const intl = Intl as typeof Intl & {
    supportedValuesOf?: (key: string) => string[];
  };
  return (
    intl.supportedValuesOf?.("timeZone") ?? [
      Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC",
    ]
  );
}

export function wallTime(instant: number, zone: string): string {
  return formatInTimeZone(instant, zone, "yyyy-MM-dd'T'HH:mm:ss");
}

// datetime-local has no offset. Try the offsets on either side of a possible
// DST transition; only a unique round trip represents an unambiguous instant.
export function manualUtc(value: string, zone: string): string | null {
  const wall = value.length === 16 ? `${value}:00` : value;
  const naive = Date.parse(`${wall}Z`);
  if (!Number.isFinite(naive)) return null;
  const candidates = new Set<number>();
  for (const day of [-1, 0, 1]) {
    const sample = naive + day * 86_400_000;
    const offset = Date.parse(`${wallTime(sample, zone)}Z`) - sample;
    const instant = naive - offset;
    if (wallTime(instant, zone) === wall) candidates.add(instant);
  }
  if (candidates.size !== 1) return null;
  return new Date([...candidates][0]).toISOString().slice(0, 19);
}
