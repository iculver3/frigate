export type ClipAction = "possible_fall" | "possible_slip";
export type ClipAssessment = {
  action: ClipAction;
  verdict:
    | "positive"
    | "negative"
    | "insufficient_evidence"
    | "unavailable"
    | "unvalidated";
  model_version: string | null;
  evidence_score: number | null;
  onset_s: number | null;
  recovery_s: number | null;
};
export type ClipResult = {
  id: string;
  schema_version: 1;
  status: "queued" | "running" | "success" | "cancelled" | "failed";
  progress_percent: number;
  classifiers: ClipAssessment[];
  objects: {
    detector_ran: boolean;
    sampled_frames: number;
    truncated: boolean;
    labels: {
      label: string;
      detections: number;
      max_confidence: number;
      first_s: number;
      last_s: number;
    }[];
  };
  coverage: { seen: number; analyzed: number; dropped: number };
  incidents: {
    schema_version: 1;
    incident_id: string;
    source_kind: "upload";
    source_id: string;
    track_id: string;
    action: ClipAction;
    onset_s: number;
    decision_s: number;
    end_s: number | null;
    status: "active" | "recovered" | "ended_unobserved";
    evidence_score: number;
    model_version: string;
  }[];
  error_code: string | null;
};
