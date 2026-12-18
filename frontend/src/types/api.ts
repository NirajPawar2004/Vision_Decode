export interface HealthResponse {
  status: string;
  engine: string;
  brand: string;
  version: string;
  pairing_required: boolean;
  cuda_available: boolean;
  execution_mode: 'CUDA' | 'CPU';
  gpu_name: string | null;
  database_ok: boolean;
}

export interface GPUInfoResponse {
  pytorch_version: string;
  cuda_built_version: string | null;
  cuda_available: boolean;
  cuda_device_count: number;
  gpu_name: string | null;
  compute_capability: string | null;
  supported_cuda_arches: string[];
  gpu_total_memory_mb: number | null;
  gpu_free_memory_mb: number | null;
  gpu_allocated_memory_mb: number | null;
  cuda_tensor_verified: boolean;
  requested_mode: string;
  active_device: string;
  execution_mode: 'CUDA' | 'CPU';
  fallback_reason: string | null;
  amp_supported: boolean;
}

export interface SystemInfoResponse {
  app_name: string;
  brand_name: string;
  version: string;
  env: string;
  data_dir: string;
  hardware: GPUInfoResponse & {
    cpu_name: string;
    cpu_cores_physical: number | null;
    cpu_cores_logical: number | null;
    ram_total_gb: number;
    ram_used_gb: number;
    ram_percent: number;
  };
  database: {
    ok: boolean;
    integrity: string;
    foreign_key_violations: number;
    schema_version: number;
    database_size_bytes: number;
  };
  overview_stats: {
    registered_writers: number;
    accepted_pages: number;
    total_uploaded_pages: number;
    dna_model_trained: boolean;
    dna_model_status: string;
    last_training_date: string | null;
    last_validation_accuracy: number | null;
    last_test_accuracy: number | null;
    active_training_job: {
      job_id: string;
      status: string;
      current_epoch: number;
      epochs: number;
    } | null;
    recent_activity: Array<{
      id: number;
      feature_type: string;
      mode: string;
      predicted_label: string;
      confidence: number | null;
      decision_status: string;
      model_version: string;
      execution_device: string;
      latency_ms: number;
      created_at: string;
    }>;
  };
  models_status: Record<string, { ready: boolean; path: string }>;
}

export interface SampleOut {
  id: number;
  writer_id: number;
  original_filename: string;
  file_format: string;
  page_number: number;
  sha256_hash: string;
  perceptual_hash: string;
  width: number;
  height: number;
  quality_score: number;
  quality_status: string;
  quality_issues: string[];
  is_accepted: boolean;
  is_duplicate: boolean;
  line_count: number;
  patch_count: number;
  slant_angle: number;
  stroke_width_px: number;
  baseline_score: number;
  original_url: string;
  processed_url: string | null;
  created_at: string;
}

export interface WriterOut {
  id: number;
  writer_code: string;
  full_name: string;
  age: number | null;
  notes: string | null;
  consent_confirmed: boolean;
  consent_timestamp: string | null;
  photo_url: string | null;
  status: string;
  is_draft: boolean;
  sample_count: number;
  accepted_sample_count: number;
  segment_count: number;
  quality_score: number;
  min_required_samples: number;
  ready_for_training: boolean;
  created_at: string;
  updated_at: string;
  samples: SampleOut[];
}

export interface SampleUploadResult {
  uploaded_count: number;
  accepted_count: number;
  rejected_count: number;
  samples: SampleOut[];
  warnings: string[];
}

export interface PreprocessingPreviewOut {
  sample_id: number;
  original_base64: string;
  processed_base64: string;
  lines_preview_base64: string;
  patch_previews_base64: string[];
  metrics: Record<string, unknown>;
}

export interface DatasetSummaryResponse {
  eligible_writers: number;
  total_writers: number;
  total_accepted_pages: number;
  total_segments: number;
  min_pages_required: number;
  can_train: boolean;
  reason: string | null;
  writers: Array<{
    id: number;
    writer_code: string;
    full_name: string;
    accepted_pages: number;
    segments: number;
    consent_confirmed: boolean;
    is_draft: boolean;
    eligible: boolean;
  }>;
}

export interface TrainingJobStatus {
  job_id: string;
  model_type: string;
  status: 'queued' | 'preparing' | 'running' | 'completed' | 'failed' | 'cancelled';
  device_requested: string;
  device_used: string;
  epochs: number;
  current_epoch: number;
  progress_percent: number;
  batch_size: number;
  learning_rate: number;
  train_loss: number | null;
  val_loss: number | null;
  train_accuracy: number | null;
  val_accuracy: number | null;
  test_accuracy: number | null;
  macro_precision: number | null;
  macro_recall: number | null;
  macro_f1: number | null;
  open_set_threshold: number | null;
  far_unknown: number | null;
  frr_known: number | null;
  elapsed_seconds: number;
  eta_seconds: number | null;
  gpu_memory_used_mb: number | null;
  dataset_summary: Record<string, unknown>;
  metrics_history: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    train_accuracy: number;
    val_accuracy: number;
    lr: number;
  }>;
  confusion_matrix: {
    labels?: string[];
    matrix?: number[][];
  };
  per_writer_metrics: Array<{
    writer_id: number;
    writer_code: string;
    full_name: string;
    precision: number;
    recall: number;
    f1_score: number;
    support: number;
  }>;
  baseline_comparison: Record<string, unknown> | null;
  logs: string[];
  error_message: string | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface WriterCandidate {
  writer_id: number;
  writer_code: string;
  full_name: string;
  photo_url: string | null;
  cosine_similarity: number;
  relative_score_percent: number;
  score_type: string;
}

export interface DNAIdentifyResponse {
  outcome:
    | 'Likely Registered Writer'
    | 'Low Confidence Match'
    | 'Unknown / Unregistered Writer'
    | 'Insufficient Handwriting'
    | 'Invalid Input'
    | 'Model Not Trained';
  is_known_writer: boolean;
  most_likely_writer: WriterCandidate | null;
  top_candidates: WriterCandidate[];
  open_set_threshold: number;
  best_similarity: number;
  score_label: string;
  model_version: string;
  execution_device: string;
  processing_time_ms: number;
  input_quality: Record<string, unknown>;
  handwriting_characteristics: Record<string, unknown>;
  original_preview_base64: string;
  processed_preview_base64: string;
  disclaimer: string;
}

export interface ClassProbability {
  label: string;
  probability: number;
}

export interface DigitRecognitionResponse {
  predicted_text: string;
  is_multi_digit: boolean;
  confidence: number;
  top_predictions: ClassProbability[];
  all_probabilities: ClassProbability[];
  segments: Array<{
    index: number;
    bbox: number[];
    predicted_digit: string;
    confidence: number;
    top_predictions: ClassProbability[];
    preprocessed_base64: string;
  }>;
  preprocessed_preview_base64: string;
  latency_ms: number;
  model_name: string;
  execution_device: string;
}

export interface CharacterRecognitionResponse {
  predicted_character: string;
  case_type: 'uppercase' | 'lowercase';
  confidence: number;
  top_predictions: ClassProbability[];
  ambiguity_note: string | null;
  preprocessed_preview_base64: string;
  latency_ms: number;
  model_name: string;
  execution_device: string;
}

export interface TextRecognitionResponse {
  recognized_text: string;
  line_count: number;
  lines: Array<{
    line_index: number;
    bbox: number[];
    text: string;
    token_confidence: number | null;
    preview_base64: string;
  }>;
  score_note: string;
  preprocessed_preview_base64: string;
  latency_ms: number;
  model_name: string;
  execution_device: string;
}
