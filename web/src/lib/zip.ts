import type { FileResult } from './types';

const EOCD_SIGNATURE = 0x06054b50;
const CD_SIGNATURE = 0x02014b50;
const LH_SIGNATURE = 0x04034b50;
const MAX_CORE_ENTRY_BYTES = 32 * 1024 * 1024;
const MAX_IMAGE_ENTRY_BYTES = 16 * 1024 * 1024;
const MAX_TOTAL_BYTES = 64 * 1024 * 1024;
export const MAX_PREVIEW_ZIP_BYTES = 64 * 1024 * 1024;

export class PreviewTooLargeError extends Error {
  constructor(message = '解析已完成，结果体积超出浏览器在线预览上限，请直接下载完整 ZIP 查看') {
    super(message);
    this.name = 'PreviewTooLargeError';
  }
}

interface ZipEntry {
  filename: string;
  compressionMethod: number;
  expectedCrc: number;
  compressed: Uint8Array;
  uncompressedSize: number;
}

const imageMimeTypes: Record<string, string> = {
  png: 'image/png',
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  webp: 'image/webp',
  gif: 'image/gif',
  bmp: 'image/bmp'
};

const crcTable = new Uint32Array(256);
for (let i = 0; i < 256; i += 1) {
  let c = i;
  for (let k = 0; k < 8; k += 1) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  crcTable[i] = c >>> 0;
}

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    crc = crcTable[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function entryKind(path: string): 'core' | 'image' | undefined {
  const normalized = path.replace(/^\/+/, '');
  if (!normalized || normalized.endsWith('/')) return;
  const basename = normalized.split('/').pop() ?? normalized;
  if (
    basename === 'full.md' ||
    basename === 'layout.json' ||
    basename.endsWith('_content_list.json') ||
    basename.endsWith('_model.json')
  ) {
    return 'core';
  }
  const inImagesDir = normalized.startsWith('images/') || normalized.includes('/images/');
  if (!inImagesDir) return;
  const ext = basename.split('.').pop()?.toLowerCase() ?? '';
  if (imageMimeTypes[ext]) return 'image';
}

function findEocdOffset(bytes: Uint8Array, view: DataView): number {
  if (bytes.length < 22) {
    throw new Error('无效的 ZIP 文件：文件过小');
  }
  const minOffset = Math.max(0, bytes.length - 65557);
  for (let offset = bytes.length - 22; offset >= minOffset; offset -= 1) {
    if (view.getUint32(offset, true) === EOCD_SIGNATURE) {
      const commentLength = view.getUint16(offset + 20, true);
      if (offset + 22 + commentLength === bytes.length) {
        return offset;
      }
    }
  }
  throw new Error('无效的 ZIP 文件：缺少目录结束标记');
}

async function decompressDeflateRaw(
  compressed: Uint8Array,
  filename: string,
  uncompressedSize: number
): Promise<Uint8Array> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('当前浏览器不支持原生 DEFLATE 解压');
  }
  const copy = new Uint8Array(compressed.byteLength);
  copy.set(compressed);
  const stream = new Blob([copy]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  const reader = stream.getReader();
  const chunks: Uint8Array[] = [];
  let entryBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      entryBytes += value.byteLength;
      if (entryBytes > uncompressedSize) {
        await reader.cancel();
        throw new Error(`ZIP 条目长度校验失败：${filename}`);
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  const output = new Uint8Array(entryBytes);
  let offset = 0;
  for (const chunk of chunks) {
    output.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return output;
}

async function extractEntry(entry: ZipEntry): Promise<Uint8Array> {
  const { filename, compressionMethod, expectedCrc, compressed, uncompressedSize } = entry;
  if (compressionMethod !== 0 && compressionMethod !== 8) {
    throw new Error(`不支持的 ZIP 压缩算法 (${compressionMethod})：${filename}`);
  }
  const output = compressionMethod === 0
    ? compressed
    : await decompressDeflateRaw(compressed, filename, uncompressedSize);
  if (output.byteLength !== uncompressedSize) {
    throw new Error(`ZIP 条目长度校验失败：${filename}`);
  }
  if (crc32(output) !== expectedCrc) {
    throw new Error(`ZIP 条目 CRC-32 校验失败：${filename}`);
  }
  return compressionMethod === 0 ? output.slice() : output;
}

function bytesToDataUrl(bytes: Uint8Array, mime: string): string {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return `data:${mime};base64,${btoa(binary)}`;
}

export async function unzipFiles(buffer: ArrayBuffer): Promise<Map<string, Uint8Array>> {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  const eocdOffset = findEocdOffset(bytes, view);
  const entryCount = view.getUint16(eocdOffset + 10, true);
  const cdSize = view.getUint32(eocdOffset + 12, true);
  const cdOffset = view.getUint32(eocdOffset + 16, true);
  if (entryCount === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) {
    throw new PreviewTooLargeError('结果归档为 ZIP64 格式，超出浏览器在线预览能力，请直接下载完整 ZIP 查看');
  }
  const cdEnd = cdOffset + cdSize;
  if (cdEnd > eocdOffset) {
    throw new Error('无效的 ZIP 文件：中央目录范围越界');
  }

  const decoder = new TextDecoder('utf-8');
  const entriesByKind: Record<'core' | 'image', ZipEntry[]> = { core: [], image: [] };
  let offset = cdOffset;

  for (let index = 0; index < entryCount; index += 1) {
    if (offset + 46 > cdEnd || view.getUint32(offset, true) !== CD_SIGNATURE) {
      throw new Error('无效的 ZIP 文件：中央目录损坏');
    }
    const compressionMethod = view.getUint16(offset + 10, true);
    const expectedCrc = view.getUint32(offset + 16, true);
    const compressedSize = view.getUint32(offset + 20, true);
    const uncompressedSize = view.getUint32(offset + 24, true);
    const nameLength = view.getUint16(offset + 28, true);
    const extraLength = view.getUint16(offset + 30, true);
    const commentLength = view.getUint16(offset + 32, true);
    const localHeaderOffset = view.getUint32(offset + 42, true);
    if (
      compressedSize === 0xffffffff ||
      uncompressedSize === 0xffffffff ||
      localHeaderOffset === 0xffffffff
    ) {
      throw new PreviewTooLargeError('结果归档包含 ZIP64 大条目，超出浏览器在线预览能力，请直接下载完整 ZIP 查看');
    }
    const nameStart = offset + 46;
    offset = nameStart + nameLength + extraLength + commentLength;
    if (offset > cdEnd) {
      throw new Error('无效的 ZIP 文件：中央目录条目越界');
    }

    const filename = decoder.decode(bytes.subarray(nameStart, nameStart + nameLength));

    if (localHeaderOffset + 30 > cdOffset || view.getUint32(localHeaderOffset, true) !== LH_SIGNATURE) {
      throw new Error(`无效的 ZIP 条目：${filename}`);
    }

    const lhNameLength = view.getUint16(localHeaderOffset + 26, true);
    const lhExtraLength = view.getUint16(localHeaderOffset + 28, true);
    const dataStart = localHeaderOffset + 30 + lhNameLength + lhExtraLength;
    if (dataStart + compressedSize > cdOffset) {
      throw new Error(`无效的 ZIP 条目数据越界：${filename}`);
    }

    const kind = entryKind(filename);
    if (kind) {
      entriesByKind[kind].push({
        filename,
        compressionMethod,
        expectedCrc,
        compressed: bytes.subarray(dataStart, dataStart + compressedSize),
        uncompressedSize
      });
    }
  }

  const entries = new Map<string, Uint8Array>();
  let remainingTotalBytes = MAX_TOTAL_BYTES;
  for (const entry of entriesByKind.core) {
    if (entry.uncompressedSize > MAX_CORE_ENTRY_BYTES) {
      throw new PreviewTooLargeError(`核心结果文件 ${entry.filename} 体积超出浏览器在线预览上限，请直接下载完整 ZIP 查看`);
    }
    if (entry.uncompressedSize > remainingTotalBytes) {
      throw new PreviewTooLargeError('解析结果解压体积超出浏览器在线预览上限，请直接下载完整 ZIP 查看');
    }
    entries.set(entry.filename, await extractEntry(entry));
    remainingTotalBytes -= entry.uncompressedSize;
  }

  let skippedImages = 0;
  for (const entry of entriesByKind.image) {
    if (entry.uncompressedSize > Math.min(remainingTotalBytes, MAX_IMAGE_ENTRY_BYTES)) {
      skippedImages += 1;
      continue;
    }
    try {
      entries.set(entry.filename, await extractEntry(entry));
    } catch {
      skippedImages += 1;
      continue;
    }
    remainingTotalBytes -= entry.uncompressedSize;
  }
  if (skippedImages > 0) console.warn(`ZIP 已跳过 ${skippedImages} 张超出预览预算或损坏的图片`);

  return entries;
}

export async function parseZipArtifacts(buffer: ArrayBuffer): Promise<FileResult> {
  const entries = await unzipFiles(buffer);
  const decoder = new TextDecoder('utf-8');
  const artifact: FileResult = {};
  const images: Record<string, string> = {};

  for (const [path, data] of entries) {
    const normalized = path.replace(/^\/+/, '');
    const basename = normalized.split('/').pop() ?? normalized;

    if (basename === 'full.md') {
      artifact.md_content = decoder.decode(data);
    } else if (basename === 'layout.json') {
      artifact.middle_json = decoder.decode(data);
    } else if (basename.endsWith('_content_list.json')) {
      artifact.content_list = decoder.decode(data);
    } else if (basename.endsWith('_model.json')) {
      artifact.model_output = decoder.decode(data);
    } else {
      const ext = basename.split('.').pop()?.toLowerCase() ?? '';
      const mime = imageMimeTypes[ext];
      if (mime) {
        const dataUrl = bytesToDataUrl(data, mime);
        images[basename] = dataUrl;
        images[normalized] = dataUrl;
      }
    }
  }

  if (
    artifact.md_content === undefined &&
    artifact.middle_json === undefined &&
    artifact.content_list === undefined &&
    artifact.model_output === undefined
  ) {
    throw new Error('ZIP 归档缺少 OCR 产物');
  }

  if (Object.keys(images).length > 0) {
    artifact.images = images;
  }

  return artifact;
}
