import { loadToken } from './storage';
import { MAX_PREVIEW_ZIP_BYTES, PreviewTooLargeError } from './zip';
import type {
  ExtractResultItem,
  HealthStatus,
  OpenApiDocument,
  SubmitOptions
} from './types';

export class AuthError extends Error {
  status: number;
  msgCode?: string;

  constructor(message: string, status = 401, msgCode?: string) {
    super(message);
    this.name = 'AuthError';
    this.status = status;
    this.msgCode = msgCode;
  }
}

export class BatchExpiredError extends Error {
  constructor(message = '服务端已清理或任务已过期') {
    super(message);
    this.name = 'BatchExpiredError';
  }
}

export class ApiBusinessError extends Error {
  code: number;
  msgCode?: string;

  constructor(message: string, code: number, msgCode?: string) {
    super(message);
    this.name = 'ApiBusinessError';
    this.code = code;
    this.msgCode = msgCode;
  }
}

interface V4Envelope<T> {
  code: number;
  msg?: string;
  msgCode?: string;
  trace_id?: string;
  data?: T;
}

function defaultOrigin(): string {
  return typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
}

function resolveScopedSameOriginUrl(rawUrl: string, prefix: '/uploads/' | '/results/', origin = defaultOrigin()): string {
  if (!rawUrl || !rawUrl.trim()) {
    throw new Error(`无效的${prefix === '/uploads/' ? '上传' : '结果'}地址：URL 为空`);
  }
  const parsed = new URL(rawUrl, origin);
  if (!parsed.pathname.startsWith(prefix)) {
    throw new Error(`非法路径：仅允许 ${prefix} 同源路径`);
  }
  return `${origin}${parsed.pathname}${parsed.search}`;
}

export function resolveUploadUrl(rawUrl: string, origin = defaultOrigin()): string {
  return resolveScopedSameOriginUrl(rawUrl, '/uploads/', origin);
}

export function resolveResultUrl(rawUrl: string, origin = defaultOrigin()): string {
  return resolveScopedSameOriginUrl(rawUrl, '/results/', origin);
}

function buildAuthHeaders(extra?: Record<string, string>): HeadersInit {
  const headers: Record<string, string> = { ...extra };
  const token = loadToken();
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  return headers;
}

async function parseV4Json<T>(response: Response): Promise<T> {
  let payload: V4Envelope<T> | null = null;
  try {
    payload = (await response.json()) as V4Envelope<T>;
  } catch {
    payload = null;
  }

  if (response.status === 401 || payload?.msgCode === 'A0202') {
    throw new AuthError(payload?.msg || '需要有效的 Bearer Token', response.status, payload?.msgCode);
  }

  if (!response.ok) {
    const message = payload?.msg || `请求失败（HTTP ${response.status}）`;
    if (payload?.code === -60012 || response.status === 404) {
      throw new BatchExpiredError(message);
    }
    throw new ApiBusinessError(message, payload?.code ?? response.status, payload?.msgCode);
  }

  if (!payload || typeof payload.code !== 'number') {
    throw new Error('服务端响应格式异常');
  }

  if (payload.code !== 0) {
    const detail = payload.msg || `业务错误（${payload.code}）`;
    if (payload.code === -60012) {
      throw new BatchExpiredError(detail);
    }
    throw new ApiBusinessError(detail, payload.code, payload.msgCode);
  }

  if (payload.data === undefined) {
    throw new Error('服务端未返回有效数据');
  }

  return payload.data;
}

export function formatPageRanges(options: SubmitOptions): string | undefined {
  if (options.allPages) return undefined;
  const start = Math.max(1, Math.floor(options.startPage || 1));
  if (options.endPage === null || options.endPage === undefined) {
    return `${start}--1`;
  }
  const end = Math.max(start, Math.floor(options.endPage));
  return `${start}-${end}`;
}

export async function getHealth(signal?: AbortSignal): Promise<HealthStatus> {
  const response = await fetch('/health', { signal });
  if (!response.ok) {
    throw new Error(`健康检查失败（${response.status}）`);
  }
  return (await response.json()) as HealthStatus;
}

export interface BatchUrlsPayload {
  batch_id: string;
  file_urls: string[];
  data_ids: string[];
}

function createDataId(index: number): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `f${index}-${crypto.randomUUID()}`;
  }
  return `f${index}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export async function requestBatchUploadUrls(
  files: File[],
  options: SubmitOptions
): Promise<BatchUrlsPayload> {
  const pageRanges = formatPageRanges(options);
  const dataIds = files.map((_, index) => createDataId(index));
  const body = {
    enable_formula: options.formula,
    enable_table: options.table,
    files: files.map((file, index) => ({
      name: file.name,
      data_id: dataIds[index],
      ...(pageRanges ? { page_ranges: pageRanges } : {})
    }))
  };

  const response = await fetch('/api/v4/file-urls/batch', {
    method: 'POST',
    headers: buildAuthHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(body)
  });

  const data = await parseV4Json<{ batch_id: string; file_urls: string[] }>(response);
  return {
    batch_id: data.batch_id,
    file_urls: data.file_urls,
    data_ids: dataIds
  };
}

export async function uploadFileToUrl(fileUrl: string, file: File): Promise<void> {
  const targetUrl = resolveUploadUrl(fileUrl);
  const response = await fetch(targetUrl, {
    method: 'PUT',
    redirect: 'error',
    body: file
  });
  if (!response.ok) {
    if (response.status === 413) {
      throw new Error('文件大小超出服务端限制');
    }
    if (response.status === 403) {
      throw new Error('上传链接已过期');
    }
    if (response.status === 409) {
      throw new Error('当前文件正在上传中，请勿并发重复上传');
    }
    if (response.status === 507) {
      let detail = '';
      try {
        const text = (await response.text()).trim();
        if (text) {
          try {
            const parsed = JSON.parse(text) as { msg?: unknown; message?: unknown; error?: unknown };
            if (typeof parsed.msg === 'string' && parsed.msg.trim()) {
              detail = parsed.msg.trim();
            } else if (typeof parsed.message === 'string' && parsed.message.trim()) {
              detail = parsed.message.trim();
            } else if (typeof parsed.error === 'string' && parsed.error.trim()) {
              detail = parsed.error.trim();
            }
          } catch {
            detail = text;
          }
        }
      } catch {
        detail = '';
      }
      throw new Error(detail || '服务端磁盘空间不足，无法接收上传文件');
    }
    throw new Error(`文件上传失败（HTTP ${response.status}）`);
  }
}

export async function getBatchExtractResults(batchId: string): Promise<ExtractResultItem[]> {
  const response = await fetch(`/api/v4/extract-results/batch/${encodeURIComponent(batchId)}`, {
    headers: buildAuthHeaders()
  });
  const data = await parseV4Json<{ batch_id?: string; extract_result: ExtractResultItem[] }>(response);
  return data.extract_result ?? [];
}

export async function downloadResultZip(fullZipUrl: string): Promise<Blob> {
  const targetUrl = resolveResultUrl(fullZipUrl);
  const response = await fetch(targetUrl, { redirect: 'error' });
  if (!response.ok) {
    throw new Error(`结果压缩包下载失败（HTTP ${response.status}）`);
  }
  const contentLengthHeader = response.headers.get('content-length');
  if (contentLengthHeader) {
    const contentLength = Number(contentLengthHeader);
    if (Number.isFinite(contentLength) && contentLength > MAX_PREVIEW_ZIP_BYTES) {
      await response.body?.cancel().catch(() => undefined);
      throw new PreviewTooLargeError();
    }
  }
  if (!response.body) {
    const blob = await response.blob();
    if (blob.size > MAX_PREVIEW_ZIP_BYTES) {
      throw new PreviewTooLargeError();
    }
    return blob;
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let receivedBytes = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      receivedBytes += value.byteLength;
      if (receivedBytes > MAX_PREVIEW_ZIP_BYTES) {
        await reader.cancel().catch(() => undefined);
        throw new PreviewTooLargeError();
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const merged = new Uint8Array(receivedBytes);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return new Blob([merged], { type: 'application/zip' });
}

export async function getOpenApiDocument(signal?: AbortSignal): Promise<OpenApiDocument> {
  const response = await fetch('/openapi.json', { signal });
  if (!response.ok) {
    throw new Error(`OpenAPI 文档读取失败（${response.status}）`);
  }
  return (await response.json()) as OpenApiDocument;
}
