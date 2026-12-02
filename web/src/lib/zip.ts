import type { FileResult } from './types';

const EOCD_SIGNATURE = 0x06054b50;
const CD_SIGNATURE = 0x02014b50;
const LH_SIGNATURE = 0x04034b50;
const MAX_ENTRY_BYTES = 32 * 1024 * 1024;
const MAX_TOTAL_BYTES = 64 * 1024 * 1024;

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

function isNeededEntry(path: string): boolean {
  const normalized = path.replace(/^\/+/, '');
  if (!normalized || normalized.endsWith('/')) return false;
  const basename = normalized.split('/').pop() ?? normalized;
  if (
    basename === 'full.md' ||
    basename === 'layout.json' ||
    basename.endsWith('_content_list.json') ||
    basename.endsWith('_model.json')
  ) {
    return true;
  }
  const inImagesDir = normalized.startsWith('images/') || normalized.includes('/images/');
  if (!inImagesDir) return false;
  const ext = basename.split('.').pop()?.toLowerCase() ?? '';
  return Boolean(imageMimeTypes[ext]);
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
  totalBytes: number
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
      if (entryBytes > MAX_ENTRY_BYTES) {
        await reader.cancel();
        throw new Error(`ZIP 条目解压体积超过上限：${filename}`);
      }
      if (totalBytes + entryBytes > MAX_TOTAL_BYTES) {
        await reader.cancel();
        throw new Error('ZIP 归档总解压体积超过上限');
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
  const cdEnd = cdOffset + cdSize;
  if (cdEnd > eocdOffset) {
    throw new Error('无效的 ZIP 文件：中央目录范围越界');
  }

  const decoder = new TextDecoder('utf-8');
  const entries = new Map<string, Uint8Array>();
  let totalOutputBytes = 0;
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

    if (!isNeededEntry(filename)) continue;

    if (uncompressedSize > MAX_ENTRY_BYTES) {
      throw new Error(`ZIP 条目声明解压体积超过上限：${filename}`);
    }
    if (totalOutputBytes + uncompressedSize > MAX_TOTAL_BYTES) {
      throw new Error('ZIP 归档总解压体积超过上限');
    }

    const compressedSlice = bytes.subarray(dataStart, dataStart + compressedSize);
    let output: Uint8Array;

    if (compressionMethod === 0) {
      if (compressedSize > MAX_ENTRY_BYTES) {
        throw new Error(`ZIP 条目解压体积超过上限：${filename}`);
      }
      if (totalOutputBytes + compressedSize > MAX_TOTAL_BYTES) {
        throw new Error('ZIP 归档总解压体积超过上限');
      }
      output = compressedSlice.slice();
    } else if (compressionMethod === 8) {
      output = await decompressDeflateRaw(compressedSlice, filename, totalOutputBytes);
    } else {
      throw new Error(`不支持的 ZIP 压缩算法 (${compressionMethod})：${filename}`);
    }

    if (output.byteLength !== uncompressedSize) {
      throw new Error(`ZIP 条目长度校验失败：${filename}`);
    }
    if (crc32(output) !== expectedCrc) {
      throw new Error(`ZIP 条目 CRC-32 校验失败：${filename}`);
    }

    totalOutputBytes += output.byteLength;
    entries.set(filename, output);
  }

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
