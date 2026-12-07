export type BatchFileState =
  | 'waiting-file'
  | 'pending'
  | 'converting'
  | 'running'
  | 'done'
  | 'failed';

export type TaskState = 'pending' | 'processing' | 'completed' | 'partial' | 'failed' | 'expired';

export interface ExtractProgress {
  extracted_pages: number;
  total_pages: number;
  start_time?: string;
  current_segment?: number;
  segment_pages?: number;
  phase?: 'parsing' | 'packaging';
}

export interface ExtractResultItem {
  file_name: string;
  state: BatchFileState;
  err_msg: string;
  err_code?: number | null;
  data_id?: string;
  full_zip_url?: string;
  extract_progress?: ExtractProgress;
}

export interface BatchFileStatus extends ExtractResultItem {
  localUploadError?: string;
  remoteZipExpired?: boolean;
}

export interface SubmitOptions {
  formula: boolean;
  table: boolean;
  allPages: boolean;
  startPage: number;
  endPage: number | null;
}

export interface TaskRecord {
  task_id: string;
  status: TaskState;
  backend: string;
  file_names: string[];
  original_names: string[];
  sizes: number[];
  data_ids?: string[];
  file_states: BatchFileStatus[];
  created_at: string;
  completed_at: string | null;
  error: string | null;
  options?: SubmitOptions;
}

export interface FileResult {
  md_content?: string;
  middle_json?: string;
  model_output?: string;
  content_list?: string;
  images?: Record<string, string>;
}

export type PageQualityStatus = 'ok' | 'recovered' | 'degraded';

export interface LayoutPageInfo {
  page_idx: number;
  page_size?: [number, number];
  status?: PageQualityStatus;
  output_tokens?: number;
  trimmed_tokens?: number;
  retried?: boolean;
  warning?: string;
  para_blocks?: unknown[];
  discarded_blocks?: unknown[];
}

export interface ContentListItem {
  type: string;
  page_idx?: number;
  bbox?: number[];
  category?: string;
  text?: string;
  text_level?: number;
  table_body?: string;
  list_items?: string[];
  sub_type?: string;
  img_path?: string;
  [key: string]: unknown;
}

export interface TaskResult {
  backend: string;
  version: string;
  results: Record<string, FileResult>;
}

export interface HealthStatus {
  ready: boolean;
  status: string;
  device: string;
  backend: string;
  model: string;
  auth_required: boolean;
  queued_tasks: number;
  processing_tasks: number;
  completed_tasks: number;
  failed_tasks: number;
  waiting_upload_tasks: number;
  max_queue_size: number;
  max_batch_files: number;
  max_file_bytes: number;
  max_pages: number | null;
  task_ttl_sec: number;
}

export interface Toast {
  id: number;
  kind: 'error' | 'success' | 'info';
  message: string;
}

export type ThemePreference = 'light' | 'dark' | 'system';

export interface OpenApiSchema {
  type?: string;
  format?: string;
  title?: string;
  description?: string;
  default?: unknown;
  enum?: unknown[];
  items?: OpenApiSchema;
  properties?: Record<string, OpenApiSchema>;
  required?: string[];
  oneOf?: OpenApiSchema[];
  anyOf?: OpenApiSchema[];
  allOf?: OpenApiSchema[];
  $ref?: string;
  [key: string]: unknown;
}

export interface OpenApiParameter {
  name: string;
  in: string;
  required?: boolean;
  description?: string;
  schema?: OpenApiSchema;
}

export interface OpenApiOperation {
  summary?: string;
  description?: string;
  operationId?: string;
  tags?: string[];
  parameters?: OpenApiParameter[];
  requestBody?: {
    required?: boolean;
    content?: Record<string, { schema?: OpenApiSchema }>;
  };
  responses?: Record<string, { description?: string; content?: Record<string, unknown> }>;
  security?: Record<string, string[]>[];
}

export interface OpenApiDocument {
  openapi: string;
  info: {
    title: string;
    version: string;
    summary?: string;
    description?: string;
  };
  tags?: { name: string; description?: string }[];
  paths: Record<string, Record<string, OpenApiOperation | unknown>>;
  components?: {
    schemas?: Record<string, OpenApiSchema>;
    securitySchemes?: Record<string, { type?: string; name?: string; in?: string; description?: string }>;
  };
}
