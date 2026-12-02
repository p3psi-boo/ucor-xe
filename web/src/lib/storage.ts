import type { SubmitOptions, TaskRecord, TaskResult, ThemePreference } from './types';

const TASKS_KEY = 'ucor-xe.tasks.v1';
const OPTIONS_KEY = 'ucor-xe.options.v1';
const THEME_KEY = 'ucor-xe.theme.v1';
const TOKEN_KEY = 'ucor-xe.api-token.v1';
const DB_NAME = 'ucor-xe-webui';
const DB_VERSION = 2;

export const defaultOptions: SubmitOptions = {
  formula: true,
  table: true,
  allPages: true,
  startPage: 1,
  endPage: null
};

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const database = request.result;
      if (!database.objectStoreNames.contains('files')) {
        database.createObjectStore('files');
      }
      if (!database.objectStoreNames.contains('results')) {
        database.createObjectStore('results');
      }
      if (!database.objectStoreNames.contains('zips')) {
        database.createObjectStore('zips');
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function put(storeName: string, key: IDBValidKey, value: unknown): Promise<void> {
  const database = await openDatabase();
  await new Promise<void>((resolve, reject) => {
    const transaction = database.transaction(storeName, 'readwrite');
    transaction.objectStore(storeName).put(value, key);
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error);
  });
  database.close();
}

async function get<T>(storeName: string, key: IDBValidKey): Promise<T | undefined> {
  const database = await openDatabase();
  const value = await new Promise<T | undefined>((resolve, reject) => {
    const request = database.transaction(storeName).objectStore(storeName).get(key);
    request.onsuccess = () => resolve(request.result as T | undefined);
    request.onerror = () => reject(request.error);
  });
  database.close();
  return value;
}

async function del(storeName: string, key: IDBValidKey): Promise<void> {
  const database = await openDatabase();
  await new Promise<void>((resolve, reject) => {
    const transaction = database.transaction(storeName, 'readwrite');
    transaction.objectStore(storeName).delete(key);
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error);
  });
  database.close();
}

export function loadToken(): string {
  try {
    return sessionStorage.getItem(TOKEN_KEY) ?? '';
  } catch {
    return '';
  }
}

export function saveToken(token: string): void {
  try {
    const trimmed = token.trim();
    if (trimmed) {
      sessionStorage.setItem(TOKEN_KEY, trimmed);
    } else {
      sessionStorage.removeItem(TOKEN_KEY);
    }
  } catch {
  }
}

export function clearToken(): void {
  try {
    sessionStorage.removeItem(TOKEN_KEY);
  } catch {
  }
}

export function loadTasks(): TaskRecord[] {
  try {
    return JSON.parse(localStorage.getItem(TASKS_KEY) ?? '[]') as TaskRecord[];
  } catch {
    return [];
  }
}

export function saveTasks(tasks: TaskRecord[]): void {
  try {
    localStorage.setItem(TASKS_KEY, JSON.stringify(tasks));
  } catch {
    throw new Error('本地存储已满，请清理已完成的本地记录');
  }
}

export function loadOptions(): SubmitOptions {
  try {
    const raw = JSON.parse(localStorage.getItem(OPTIONS_KEY) ?? 'null') as Partial<SubmitOptions> | null;
    if (!raw || typeof raw !== 'object') return { ...defaultOptions };
    return {
      formula: raw.formula !== false,
      table: raw.table !== false,
      allPages: raw.allPages !== false,
      startPage: typeof raw.startPage === 'number' && raw.startPage >= 1 ? Math.floor(raw.startPage) : 1,
      endPage: typeof raw.endPage === 'number' && raw.endPage >= 1 ? Math.floor(raw.endPage) : null
    };
  } catch {
    return { ...defaultOptions };
  }
}

export function saveOptions(options: SubmitOptions): void {
  try {
    localStorage.setItem(OPTIONS_KEY, JSON.stringify(options));
  } catch {
  }
}

export function loadTheme(): ThemePreference {
  const value = localStorage.getItem(THEME_KEY);
  if (value === 'light' || value === 'dark' || value === 'system') return value;
  return 'system';
}

export function saveTheme(theme: ThemePreference): void {
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
  }
}

export function resolvedTheme(theme: ThemePreference): 'light' | 'dark' {
  if (theme === 'light' || theme === 'dark') return theme;
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export function applyTheme(theme: ThemePreference): void {
  const resolved = resolvedTheme(theme);
  document.documentElement.dataset.theme = resolved;
  document.querySelector('meta[name="theme-color"]')?.setAttribute(
    'content',
    resolved === 'dark' ? '#121412' : '#f6f6f3'
  );
}

export async function saveFiles(taskId: string, dataIds: string[], files: File[]): Promise<void> {
  await Promise.all(files.map((file, index) => put('files', `${taskId}:${dataIds[index]}`, file)));
}

export function loadFile(taskId: string, dataId: string): Promise<File | undefined> {
  return get<File>('files', `${taskId}:${dataId}`);
}

export function saveResult(taskId: string, result: TaskResult): Promise<void> {
  return put('results', taskId, result);
}

export function loadResult(taskId: string): Promise<TaskResult | undefined> {
  return get<TaskResult>('results', taskId);
}

export function saveZip(taskId: string, dataId: string, blob: Blob): Promise<void> {
  return put('zips', `${taskId}:${dataId}`, blob);
}

export function loadZip(taskId: string, dataId: string): Promise<Blob | undefined> {
  return get<Blob>('zips', `${taskId}:${dataId}`);
}

export async function deleteTaskAssets(taskId: string, dataIds: string[], fileCount = 0): Promise<void> {
  const keys = new Set<string>(dataIds.filter(Boolean));
  for (let index = 0; index < fileCount; index += 1) {
    keys.add(String(index));
  }
  await Promise.all([
    ...Array.from(keys, (key) => del('files', `${taskId}:${key}`)),
    ...Array.from(keys, (key) => del('zips', `${taskId}:${key}`)),
    del('results', taskId)
  ]);
}
