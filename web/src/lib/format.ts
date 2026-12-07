import type {
  BatchFileState,
  BatchFileStatus,
  ExtractResultItem,
  FileResult,
  SubmitOptions,
  TaskRecord,
  TaskState
} from './types';
import { defaultOptions } from './storage';

export const terminalStates: TaskState[] = ['completed', 'partial', 'failed', 'expired'];
export const terminalFileStates: BatchFileState[] = ['done', 'failed'];
export const acceptedExtensions = '.pdf,.png,.jpg,.jpeg,.webp,.bmp,.gif,.jp2,.j2k';
export const supportedFilePattern = /\.(pdf|png|jpe?g|webp|bmp|gif|jp2|j2k)$/i;

export function statusText(status: TaskState): string {
  return {
    pending: '排队中',
    processing: '解析中',
    completed: '已完成',
    partial: '部分完成',
    failed: '失败',
    expired: '服务端已清理'
  }[status];
}

export function fileStateText(state: BatchFileState): string {
  return {
    'waiting-file': '等待上传',
    pending: '排队中',
    converting: '转换中',
    running: '解析中',
    done: '已完成',
    failed: '失败'
  }[state];
}

export function deriveBatchStatus(fileStates: BatchFileStatus[]): TaskState {
  if (fileStates.length === 0) return 'pending';
  if (fileStates.some((item) => item.state === 'running' || item.state === 'converting')) {
    return 'processing';
  }
  if (fileStates.some((item) => item.state === 'pending' || item.state === 'waiting-file')) {
    return 'pending';
  }
  const doneCount = fileStates.filter((item) => item.state === 'done').length;
  if (doneCount === fileStates.length) return 'completed';
  if (doneCount === 0) return 'failed';
  return 'partial';
}

export function formatDate(value: string | null): string {
  if (!value) return '—';
  return new Intl.DateTimeFormat('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit'
  }).format(new Date(value));
}

export function formatSize(bytes: number): string {
  if (!bytes) return '—';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function formatDuration(seconds: number): string {
  if (seconds >= 3600) {
    const hours = Math.round(seconds / 3600);
    return `${hours} 小时`;
  }
  if (seconds >= 60) {
    return `${Math.round(seconds / 60)} 分钟`;
  }
  return `${seconds} 秒`;
}

export function optionsSummary(options: SubmitOptions): string {
  const pages = options.allPages
    ? '全部页'
    : options.endPage === null
      ? `第 ${options.startPage} 页起`
      : `第 ${options.startPage}–${options.endPage} 页`;
  const extras = [options.formula ? '公式' : '', options.table ? '表格' : ''].filter(Boolean);
  return `${pages}${extras.length ? ` · ${extras.join('/')}` : ' · 仅文本'}`;
}

export function isOptionsChanged(options: SubmitOptions): boolean {
  return (
    options.formula !== defaultOptions.formula ||
    options.table !== defaultOptions.table ||
    options.allPages !== defaultOptions.allPages ||
    (!options.allPages && (options.startPage !== 1 || options.endPage !== null))
  );
}

export function expandArtifact(artifact?: FileResult): Record<string, unknown> {
  if (!artifact) return {};
  const expanded: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(artifact)) {
    if (typeof value === 'string' && key !== 'md_content') {
      try {
        expanded[key] = JSON.parse(value);
      } catch {
        expanded[key] = value;
      }
    } else {
      expanded[key] = value;
    }
  }
  return expanded;
}

export function mergeBatchResults(record: TaskRecord, fileStates: ExtractResultItem[]): TaskRecord {
  const serverByDataId = new Map<string, ExtractResultItem>();
  for (const item of fileStates) {
    if (item.data_id) {
      serverByDataId.set(item.data_id, item);
    }
  }
  return withBatchStates(record, record.file_states.map((prev) => {
    const serverItem = prev.data_id ? serverByDataId.get(prev.data_id) : undefined;
    if (prev.localUploadError !== undefined && (!serverItem || serverItem.state === 'waiting-file')) {
      return {
        ...(serverItem ?? prev),
        state: 'failed',
        err_msg: prev.localUploadError,
        localUploadError: prev.localUploadError
      };
    }
    if (!serverItem) return prev;
    if (prev.remoteZipExpired && serverItem.full_zip_url === prev.full_zip_url) {
      return { ...serverItem, remoteZipExpired: true };
    }
    return serverItem;
  }));
}

export function withBatchStates(record: TaskRecord, fileStates: BatchFileStatus[]): TaskRecord {
  const status = deriveBatchStatus(fileStates);
  const failedMessages = fileStates
    .filter((item) => item.state === 'failed' && item.err_msg)
    .map((item) => `${item.file_name}: ${item.err_msg}`);
  const isTerminal = terminalStates.includes(status);
  return {
    ...record,
    status,
    file_states: fileStates,
    completed_at: isTerminal ? record.completed_at ?? new Date().toISOString() : null,
    error: status === 'failed' ? failedMessages[0] ?? '解析失败' : null
  };
}
