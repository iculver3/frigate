export interface LiveActivityIncident {
  schema_version: 1;
  incident_id: string;
  source_kind: "live";
  source_id: string;
  track_id: string;
  action: "possible_fall" | "possible_slip";
  onset_s: number;
  decision_s: number;
  end_s: number | null;
  status: "active" | "recovered" | "ended_unobserved";
  evidence_score: number;
  model_version: string;
}

export interface Event {
  id: string;
  label: string;
  sub_label?: string;
  camera: string;
  start_time: number;
  end_time?: number;
  false_positive: boolean;
  zones: string[];
  thumbnail: string;
  has_clip: boolean;
  has_snapshot: boolean;
  retain_indefinitely: boolean;
  plus_id?: string;
  model_hash?: string;
  data: {
    top_score: number;
    score: number;
    sub_label_score?: number;
    region: number[];
    box: number[];
    area: number;
    ratio: number;
    type: "object" | "audio" | "manual";
    recognized_license_plate?: string;
    path_data: [number[], number][];
    activity_incidents?: LiveActivityIncident[];
    // Allow arbitrary keys for attributes (e.g., model_name, model_name_score)
    [key: string]:
      | number
      | number[]
      | string
      | [number[], number][]
      | LiveActivityIncident[]
      | undefined;
  };
}
