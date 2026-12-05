/**
 * TypeScript types for API responses and data structures.
 */

export interface LogContext {
  image_id?: string;
  duration?: number;
  stage?: string;
}

export interface PreprocessResponse {
  image_id: string;
  original_url: string;
  grayscale_url: string;
  denoised_url: string;
  motion_reduced_url: string;
  contrast_url: string;
  sharpened_url: string;
  normalized_url: string;
  log_context: LogContext;
}

export interface SegmentResponse {
  image_id: string;
  mask_url: string;
  overlay_url: string;
  segmented_url: string;
  mask_area_pct: number;
  log_context: LogContext;
}

export interface ClassifyResponse {
  image_id: string;
  class: string;
  confidence: number;
  logits: number[];
  probabilities: number[];
  log_context: LogContext;
}

export interface ModelInfo {
  key: string;
  kind: 'classifier' | 'segmenter';
  label: string;
  short: string;
  description: string;
  params: number | null;
  input_size: number;
  checkpoint_present: boolean;
  loaded: boolean;
}

export interface ModelDefaults {
  classifier: string;
  segmenter: string;
  skip_preprocessing: boolean;
}

export interface ModelsResponse {
  classifiers: ModelInfo[];
  segmenters: ModelInfo[];
  defaults: ModelDefaults;
}

export interface InferenceResponse {
  image_id: string;
  original_url: string;
  preprocessing: {
    grayscale?: string;
    denoised?: string;
    motion_reduced?: string;
    contrast?: string;
    sharpened?: string;
    normalized?: string;
  };
  models?: {
    classifier: string;
    classifier_name: string;
    segmenter: string | null;
    segmenter_name: string | null;
    preprocessing_applied: boolean;
  };
  segmentation_stats?: {
    mask_area_pct: number;
  };
  stage_durations?: {
    preprocessing: number;
    classification: number;
    segmentation: number;
  };
  tumor_segmentation?: {
    mask: string;
    overlay: string;
    segmented: string;
    heatmap?: string;
    probability_map?: string;
  };
  classification: {
    class: string;
    confidence: number;
    logits: number[];
    probabilities: number[];
  };
  duration_seconds: number;
  log_context: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  version: string;
  models_loaded: Record<string, boolean>;
  models_available?: Record<string, boolean>;
  defaults?: ModelDefaults;
}
