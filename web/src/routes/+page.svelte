<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import {
    Archive,
    ArrowLeft,
    BookOpen,
    Check,
    ChevronRight,
    CircleAlert,
    Clipboard,
    Clock3,
    Download,
    File as FileIcon,
    FileCheck2,
    FileText,
    Inbox,
    Keyboard,
    KeyRound,
    Layers3,
    ListTree,
    LoaderCircle,
    Minus,
    Moon,
    PanelLeftClose,
    Plus,
    RefreshCw,
    RotateCcw,
    Settings2,
    Sun,
    Trash2,
    Upload,
    X,
    ZoomIn,
    ZoomOut
  } from '@lucide/svelte';
  import DocumentOutline from '$lib/DocumentOutline.svelte';
  import ImageViewer from '$lib/ImageViewer.svelte';
  import InteractiveMarkdown from '$lib/InteractiveMarkdown.svelte';
  import JsonTree from '$lib/JsonTree.svelte';
  import OpenApiDocs from '$lib/OpenApiDocs.svelte';
  import {
    AuthError,
    BatchExpiredError,
    UploadError,
    downloadResultZip,
    getBatchExtractResults,
    getHealth,
    headResultZip,
    requestBatchUploadUrls,
    uploadFileToUrl
  } from '$lib/api';
  import { isEditableTarget, isRenderableBbox } from '$lib/bbox';
  import {
    acceptedExtensions,
    expandArtifact,
    fileStateText,
    formatDate,
    formatDuration,
    formatSize,
    isOptionsChanged,
    mergeBatchResults,
    optionsSummary,
    statusText,
    supportedFilePattern,
    terminalFileStates,
    terminalStates,
    withBatchStates
  } from '$lib/format';
  import { copyTextCompat, documentOutline, downloadBlob, downloadUrl, interactiveBlocks, layoutPages, safeDownloadName } from '$lib/interactive-markdown';
  import {
    applyTheme,
    clearToken,
    defaultOptions,
    deleteTaskAssets,
    loadFile,
    loadOptions,
    loadResult,
    loadTasks,
    loadTheme,
    loadToken,
    loadZip,
    saveFiles,
    saveOptions,
    saveResult,
    saveTasks,
    saveTheme,
    saveToken,
    saveZip
  } from '$lib/storage';
  import type {
    BatchFileStatus,
    ExtractResultItem,
    HealthStatus,
    SubmitOptions,
    TaskRecord,
    TaskResult,
    ThemePreference,
    Toast
  } from '$lib/types';
  import { MAX_PREVIEW_ZIP_BYTES, PreviewTooLargeError, parseZipArtifacts } from '$lib/zip';

  const MAX_PREVIEW_PDF_BYTES = 64 * 1024 * 1024;
  const MAX_UPLOAD_RETRIES = 2;
  const UPLOAD_RETRY_DELAYS_MS = [1000, 2000];
  const IN_PROGRESS_POLL_DELAYS_MS = [1000, 1500, 2000, 3000];

  type View = 'new' | 'tasks' | 'api' | 'detail';
  type ResultTab = 'markdown' | 'json';
  type ImageFit = 'contain' | 'width' | 'actual';

  let view = $state<View>('new');
  let tasks = $state<TaskRecord[]>([]);
  let health = $state<HealthStatus | null>(null);
  let files = $state<File[]>([]);
  let options = $state<SubmitOptions>({ ...defaultOptions });
  let settingsOpen = $state(false);
  let dragging = $state(false);
  let submitting = $state(false);
  let refreshing = $state(false);
  let error = $state('');
  let notices = $state<string[]>([]);
  let selectedTaskId = $state('');
  let selectedFileIndex = $state(0);
  let result = $state<TaskResult | null>(null);
  let resultLoading = $state(false);
  let resultError = $state('');
  let resultTab = $state<ResultTab>('markdown');
  let originalFile = $state<File | null>(null);
  let originalUrl = $state('');
  let originalPdfData = $state<Uint8Array | null>(null);
  let originalPreviewSkippedReason = $state('');
  let hasCachedZip = $state(false);
  let copied = $state(false);
  let zipDownloading = $state(false);
  let fileInput = $state<HTMLInputElement>();
  let selectedBlockIndex = $state<number | null>(null);
  let showBoxes = $state(true);
  let outlineOpen = $state(true);
  let sourceZoom = $state(1);
  let imageFit = $state<ImageFit>('contain');
  let pdfPage = $state(1);
  let pdfPages = $state(0);
  let pdfJumpSeq = 0;
  let pdfJumpRequest = $state<{ page: number; seq: number } | null>(null);
  let paramsOpen = $state(false);
  let shortcutsOpen = $state(false);
  let tokenModalOpen = $state(false);
  let tokenInput = $state('');
  let hasToken = $state(false);
  let tokenPromptedOnce = $state(false);
  let theme = $state<ThemePreference>('system');
  let toasts = $state<Toast[]>([]);
  let optionsReady = $state(false);
  let toastSeq = 0;
  let loadTaskSeq = 0;
  let loadOriginalSeq = 0;
  let artifactErrors = $state<Record<string, { message: string; tooLarge: boolean }>>({});

  function taskDataId(task: TaskRecord | null, index: number): string {
    return task?.data_ids?.[index] ?? task?.file_states?.[index]?.data_id ?? '';
  }

  function setArtifactError(taskId: string, dataId: string, message: string, tooLarge = false): void {
    const key = `${taskId}:${dataId}`;
    if (message) {
      artifactErrors = { ...artifactErrors, [key]: { message, tooLarge } };
    } else if (key in artifactErrors) {
      const next = { ...artifactErrors };
      delete next[key];
      artifactErrors = next;
    }
  }

  const activeTasks = $derived(tasks.filter((task) => !terminalStates.includes(task.status)));
  const completedTasks = $derived(
    tasks.filter((task) => task.status === 'completed' || task.status === 'partial')
  );
  const failedTasks = $derived(tasks.filter((task) => task.status === 'failed' || task.status === 'expired'));
  const selectedTask = $derived(tasks.find((task) => task.task_id === selectedTaskId) ?? null);
  const artifactNames = $derived(
    selectedTask?.original_names.length
      ? selectedTask.original_names
      : selectedTask?.file_names ?? []
  );
  const selectedArtifactName = $derived(artifactNames[selectedFileIndex] ?? artifactNames[0] ?? '');
  const selectedDataId = $derived(taskDataId(selectedTask, selectedFileIndex));
  const selectedFileState = $derived.by<BatchFileStatus | undefined>(() => {
    if (!selectedTask) return undefined;
    if (selectedDataId) {
      return (
        selectedTask.file_states.find((item) => item.data_id === selectedDataId) ??
        selectedTask.file_states[selectedFileIndex]
      );
    }
    return selectedTask.file_states[selectedFileIndex];
  });
  const selectedArtifact = $derived(
    result && selectedDataId ? result.results[selectedDataId] : undefined
  );
  const selectedArtifactError = $derived(
    selectedTaskId && selectedDataId ? artifactErrors[`${selectedTaskId}:${selectedDataId}`] ?? null : null
  );
  const resultBlocks = $derived(selectedArtifact ? interactiveBlocks(selectedArtifact) : []);
  const selectedLayoutPages = $derived(selectedArtifact ? layoutPages(selectedArtifact) : []);
  const degradedPages = $derived(selectedLayoutPages.filter((page) => page.status === 'degraded'));
  const recoveredPages = $derived(selectedLayoutPages.filter((page) => page.status === 'recovered'));
  const hasAnyBbox = $derived(resultBlocks.some((block) => isRenderableBbox(block.bbox)));
  const outlineEntries = $derived(documentOutline(resultBlocks, selectedLayoutPages));
  const visibleTasks = $derived(
    [...tasks].sort(
      (left, right) => new Date(right.created_at).getTime() - new Date(left.created_at).getTime()
    )
  );
  const prettyJson = $derived(JSON.stringify(expandArtifact(selectedArtifact), null, 2));
  const optionsDirty = $derived(isOptionsChanged(options));
  const maxBatchFiles = $derived(health?.max_batch_files ?? 50);
  const maxFileBytes = $derived(health?.max_file_bytes ?? 209715200);
  const maxPages = $derived(health ? health.max_pages : null);
  const canDownloadZip = $derived(
    Boolean(
      selectedTask &&
        (hasCachedZip ||
          (selectedTask.status !== 'expired' &&
            selectedFileState?.full_zip_url &&
            !selectedFileState?.remoteZipExpired))
    )
  );
  const isPdfOriginal = $derived(
    Boolean(originalFile && (originalFile.type === 'application/pdf' || /\.pdf$/i.test(originalFile.name)))
  );
  const resolvedDark = $derived(
    theme === 'dark' ||
      (theme === 'system' &&
        typeof window !== 'undefined' &&
        window.matchMedia('(prefers-color-scheme: dark)').matches)
  );

  function persist(next: TaskRecord[]): void {
    tasks = next;
    try {
      saveTasks(next);
    } catch (caught) {
      pushToast(caught instanceof Error ? caught.message : '无法保存本地记录', 'error');
    }
  }

  function pushToast(message: string, kind: Toast['kind'] = 'error'): void {
    const id = ++toastSeq;
    toasts = [...toasts, { id, kind, message }];
    window.setTimeout(() => dismissToast(id), kind === 'error' ? 8000 : 4000);
  }

  function dismissToast(id: number): void {
    toasts = toasts.filter((toast) => toast.id !== id);
  }

  function reportError(message: string): void {
    error = message;
    pushToast(message, 'error');
  }

  function handleAuthFailure(message?: string): void {
    clearToken();
    hasToken = false;
    tokenInput = '';
    tokenModalOpen = true;
    if (message) {
      reportError(message);
    }
  }

  function openTokenModal(): void {
    tokenInput = loadToken();
    tokenModalOpen = true;
  }

  function submitToken(): void {
    const trimmed = tokenInput.trim();
    if (!trimmed) {
      pushToast('请输入有效的 Bearer Token', 'error');
      return;
    }
    saveToken(trimmed);
    hasToken = true;
    tokenModalOpen = false;
    error = '';
    pushToast('API 凭证已保存（仅当前会话有效）', 'success');
    void refreshTasks();
  }

  function removeStoredToken(): void {
    clearToken();
    tokenInput = '';
    hasToken = false;
    tokenModalOpen = false;
    pushToast('已清除当前会话凭证', 'info');
  }

  function updateRoute(nextView: View, taskId = '', replace = false): void {
    view = nextView;
    selectedTaskId = taskId;
    const url = new URL(window.location.href);
    url.search = '';
    if (nextView === 'tasks') url.searchParams.set('view', 'tasks');
    if (nextView === 'api') url.searchParams.set('view', 'api');
    if (nextView === 'detail') url.searchParams.set('task', taskId);
    history[replace ? 'replaceState' : 'pushState']({}, '', url);
  }

  async function readRoute(): Promise<void> {
    const url = new URL(window.location.href);
    const taskId = url.searchParams.get('task');
    if (taskId) {
      view = 'detail';
      selectedTaskId = taskId;
      selectedFileIndex = 0;
      await loadSelectedTask();
    } else {
      const requestedView = url.searchParams.get('view');
      view = requestedView === 'tasks' || requestedView === 'api' ? requestedView : 'new';
      selectedTaskId = '';
    }
  }

  async function refreshHealth(): Promise<void> {
    try {
      const next = await getHealth();
      health = next;
      if (next.auth_required && !hasToken && !tokenPromptedOnce) {
        tokenPromptedOnce = true;
        tokenModalOpen = true;
      }
    } catch {
      health = null;
    }
  }

  async function hydrateDoneFiles(
    record: TaskRecord,
    existingResult?: TaskResult,
    onlyDataId?: string
  ): Promise<void> {
    const current: TaskResult = existingResult
      ? { ...existingResult, results: { ...existingResult.results } }
      : { backend: record.backend, version: 'v4', results: {} };
    let changed = false;

    for (let index = 0; index < record.file_states.length; index += 1) {
      const item = record.file_states[index];
      const dataId = item.data_id ?? record.data_ids?.[index] ?? '';
      if (!dataId || (record.status !== 'expired' && item.state !== 'done')) continue;
      if (onlyDataId ? onlyDataId !== dataId : current.results[dataId]) continue;

      setArtifactError(record.task_id, dataId, '');
      try {
        const cachedBlob = await loadZip(record.task_id, dataId).catch(() => undefined);
        if (cachedBlob) {
          if (cachedBlob.size > MAX_PREVIEW_ZIP_BYTES) {
            throw new PreviewTooLargeError();
          }
          try {
            current.results[dataId] = await parseZipArtifacts(await cachedBlob.arrayBuffer());
            changed = true;
            continue;
          } catch (caught) {
            if (caught instanceof PreviewTooLargeError || record.status === 'expired' || !item.full_zip_url) {
              throw caught;
            }
          }
        }

        if (record.status !== 'expired' && item.full_zip_url &&
            tasks.some((task) => task.task_id === record.task_id && task.status !== 'expired')) {
          if (item.remoteZipExpired) {
            throw new BatchExpiredError('服务端结果已过期或已清理，无法下载远端压缩包');
          }
          const netBlob = await downloadResultZip(item.full_zip_url);
          if (!tasks.some((task) => task.task_id === record.task_id)) return;
          const saved = await saveZip(record.task_id, dataId, netBlob)
            .then(() => true)
            .catch(() => false);
          if (selectedTaskId === record.task_id && selectedDataId === dataId) {
            hasCachedZip = saved;
          }
          current.results[dataId] = await parseZipArtifacts(await netBlob.arrayBuffer());
          changed = true;
        }
      } catch (caught) {
        if (caught instanceof BatchExpiredError && item.full_zip_url) {
          markRemoteZipExpired(record.task_id, dataId, item.full_zip_url);
        }
        setArtifactError(
          record.task_id,
          dataId,
          caught instanceof Error ? caught.message : '结果压缩包读取或解析失败',
          caught instanceof PreviewTooLargeError
        );
      }
    }

    if (changed && tasks.some((task) => task.task_id === record.task_id)) {
      if (selectedTaskId === record.task_id) {
        current.results = { ...result?.results, ...current.results };
        result = current;
      }
      await saveResult(record.task_id, current).catch(() => undefined);
    }
  }

  async function refreshTasks(): Promise<void> {
    if (refreshing || activeTasks.length === 0) return;
    refreshing = true;
    try {
      const updates = new Map<string, { fileStates: ExtractResultItem[] } | { error: unknown }>();
      await Promise.all(activeTasks.map(async ({ task_id }) => {
        try {
          updates.set(task_id, { fileStates: await getBatchExtractResults(task_id) });
        } catch (caught) {
          updates.set(task_id, { error: caught });
        }
      }));
      let hydrateTarget: { taskId: string; dataId: string } | null = null;
      const next = tasks.map((current): TaskRecord => {
        const update = updates.get(current.task_id);
        if (!update || current.status === 'expired') return current;
        if ('error' in update) {
          if (update.error instanceof AuthError) {
            handleAuthFailure(update.error.message);
          }
          if (update.error instanceof BatchExpiredError) {
            if (view === 'detail' && selectedTaskId === current.task_id && selectedDataId) {
              hydrateTarget = { taskId: current.task_id, dataId: selectedDataId };
            }
            return { ...current, status: 'expired', error: update.error.message };
          }
          return current;
        }
        const merged = mergeBatchResults(current, update.fileStates);
        if (view === 'detail' && selectedTaskId === current.task_id && selectedDataId) {
          const targetState = merged.file_states.find((item) => item.data_id === selectedDataId);
          const errKey = `${current.task_id}:${selectedDataId}`;
          if (
            targetState?.state === 'done' &&
            !result?.results?.[selectedDataId] &&
            !(errKey in artifactErrors)
          ) {
            hydrateTarget = { taskId: current.task_id, dataId: selectedDataId };
          }
        }
        return merged;
      });
      if (next.some((task, index) => task !== tasks[index])) persist(next);

      if (hydrateTarget) {
        const target: { taskId: string; dataId: string } = hydrateTarget;
        const cached = await loadResult(target.taskId).catch(() => undefined);
        const current = tasks.find((task) => task.task_id === target.taskId);
        if (current) await hydrateDoneFiles(current, cached, target.dataId);
      }
    } finally {
      refreshing = false;
    }
  }

  async function refresh(): Promise<void> {
    await Promise.all([refreshHealth(), refreshTasks()]);
  }

  async function addFiles(nextFiles: File[]): Promise<void> {
    error = '';
    const messages: string[] = [];
    const supported: File[] = [];
    for (const file of nextFiles) {
      if (!supportedFilePattern.test(file.name)) {
        messages.push(`${file.name}：不支持的格式`);
      } else if (file.size > maxFileBytes) {
        messages.push(`${file.name}：超过单文件 ${formatSize(maxFileBytes)} 上限`);
      } else {
        supported.push(file);
      }
    }

    const merged = [...files, ...supported];
    const unique: File[] = [];
    const duplicates: string[] = [];
    for (const file of merged) {
      if (unique.some((other) => other.name === file.name && other.size === file.size)) {
        duplicates.push(file.name);
      } else {
        unique.push(file);
      }
    }
    if (duplicates.length) {
      messages.push(`已跳过重复文件：${[...new Set(duplicates)].join('、')}`);
    }
    if (unique.length > maxBatchFiles) {
      const dropped = unique.slice(maxBatchFiles);
      messages.push(
        `单批最多 ${maxBatchFiles} 个文件，已忽略：${dropped.map((file) => file.name).join('、')}`
      );
      files = unique.slice(0, maxBatchFiles);
    } else {
      files = unique;
    }

    notices = messages;
  }

  function onFileChange(event: Event): void {
    const target = event.currentTarget as HTMLInputElement;
    void addFiles(Array.from(target.files ?? []));
    target.value = '';
  }

  function onDrop(event: DragEvent): void {
    event.preventDefault();
    dragging = false;
    void addFiles(Array.from(event.dataTransfer?.files ?? []));
  }

  function removeFile(index: number): void {
    files = files.filter((_, fileIndex) => fileIndex !== index);
  }

  function setAllPages(all: boolean): void {
    options = all
      ? { ...options, allPages: true, startPage: 1, endPage: null }
      : {
          ...options,
          allPages: false,
          startPage: Math.max(1, options.startPage),
          endPage: options.endPage ?? (maxPages !== null ? Math.min(maxPages, 10) : 10)
        };
  }

  function sleepMs(ms: number): Promise<void> {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  async function uploadFileWithRecovery(
    batchId: string,
    uploadUrl: string,
    file: File,
    dataId: string
  ): Promise<{ ok: boolean; serverItem?: ExtractResultItem; error?: string }> {
    for (let attempt = 0; attempt <= MAX_UPLOAD_RETRIES; attempt += 1) {
      try {
        await uploadFileToUrl(uploadUrl, file);
        return { ok: true };
      } catch (caught) {
        if (!(caught instanceof UploadError) || !caught.retryable) {
          return {
            ok: false,
            error: caught instanceof Error ? caught.message : '文件上传失败'
          };
        }

        const isConflict = caught.inProgress || caught.status === 409;
        const maxPolls = isConflict ? IN_PROGRESS_POLL_DELAYS_MS.length : 0;
        for (let poll = 0; poll <= maxPolls; poll += 1) {
          let serverItem: ExtractResultItem | undefined;
          try {
            const batchItems = await getBatchExtractResults(batchId);
            serverItem = batchItems.find((item) => item.data_id === dataId);
          } catch (checkError) {
            if (checkError instanceof AuthError || checkError instanceof BatchExpiredError) {
              throw checkError;
            }
          }

          if (serverItem && serverItem.state !== 'waiting-file') {
            return { ok: serverItem.state !== 'failed', serverItem };
          }

          if (poll < maxPolls) {
            await sleepMs(IN_PROGRESS_POLL_DELAYS_MS[poll]);
          }
        }

        if (attempt >= MAX_UPLOAD_RETRIES) {
          return { ok: false, error: caught.message };
        }

        if (!isConflict) {
          await sleepMs(UPLOAD_RETRY_DELAYS_MS[attempt] ?? 2000);
        }
      }
    }
    return { ok: false, error: '文件上传失败' };
  }

  async function submitFilesBatch(submittedFiles: File[], snapshot: SubmitOptions): Promise<void> {
    if (health?.auth_required && !hasToken) {
      tokenModalOpen = true;
      pushToast('请先输入 Bearer Token', 'info');
      return;
    }

    submitting = true;
    error = '';
    try {
      const { batch_id, file_urls, data_ids } = await requestBatchUploadUrls(submittedFiles, snapshot);
      const initialStates: BatchFileStatus[] = submittedFiles.map((file, index) => ({
        file_name: file.name,
        state: 'waiting-file',
        err_msg: '',
        data_id: data_ids[index]
      }));

      const record: TaskRecord = {
        task_id: batch_id,
        status: 'pending',
        backend: health?.backend ?? 'ucor-xe',
        file_names: submittedFiles.map((file) => file.name),
        original_names: submittedFiles.map((file) => file.name),
        sizes: submittedFiles.map((file) => file.size),
        data_ids,
        file_states: initialStates,
        created_at: new Date().toISOString(),
        completed_at: null,
        error: null,
        options: { ...snapshot }
      };

      try {
        await saveFiles(batch_id, data_ids, submittedFiles);
      } catch {
        pushToast('原文件本地缓存失败（可能超出浏览器存储配额），不影响继续上传解析', 'info');
      }
      persist([record, ...tasks.filter((task) => task.task_id !== batch_id)]);
      files = [];
      notices = [];
      await openTask(batch_id);

      let uploadedCount = 0;
      let lastUploadError = '';
      for (let index = 0; index < submittedFiles.length; index += 1) {
        const uploadUrl = file_urls[index];
        const dataId = data_ids[index];
        let uploadError: string | undefined;
        let recoveredItem: ExtractResultItem | undefined;
        if (!uploadUrl) {
          uploadError = '服务端未分配上传地址';
          lastUploadError = uploadError;
        } else {
          const outcome = await uploadFileWithRecovery(
            batch_id,
            uploadUrl,
            submittedFiles[index],
            dataId
          );
          if (outcome.serverItem) {
            recoveredItem = outcome.serverItem;
          }
          if (outcome.ok) {
            uploadedCount += 1;
          } else if (!outcome.serverItem) {
            uploadError = outcome.error ?? '文件上传失败';
            lastUploadError = uploadError;
          }
        }
        persist(
          tasks.map((item) =>
            item.task_id === batch_id && item.status !== 'expired'
              ? withBatchStates(
                  item,
                  item.file_states.map((file) => {
                    if (file.data_id !== dataId) return file;
                    if (recoveredItem) {
                      return recoveredItem;
                    }
                    if (file.state === 'waiting-file') {
                      return {
                        ...file,
                        state: uploadError === undefined ? 'pending' : 'failed',
                        err_msg: uploadError ?? '',
                        localUploadError: uploadError
                      };
                    }
                    return file;
                  })
                )
              : item
          )
        );
        if (
          recoveredItem?.state === 'done' &&
          selectedTaskId === batch_id &&
          selectedDataId === dataId
        ) {
          const currentTask = tasks.find((item) => item.task_id === batch_id);
          if (currentTask) {
            const cached = await loadResult(batch_id).catch(() => undefined);
            await hydrateDoneFiles(currentTask, cached ?? result ?? undefined, dataId);
          }
        }
      }

      if (uploadedCount > 0) {
        void refreshTasks();
      } else {
        pushToast(
          submittedFiles.length === 1 && lastUploadError
            ? lastUploadError
            : '所有文件上传均失败，请检查文件大小或网络后重试',
          'error'
        );
      }
    } catch (caught) {
      if (caught instanceof AuthError) {
        handleAuthFailure(caught.message);
      } else {
        reportError(caught instanceof Error ? caught.message : '提交失败');
      }
    } finally {
      submitting = false;
    }
  }

  async function createTask(): Promise<void> {
    if (files.length === 0 || submitting) return;
    await submitFilesBatch([...files], { ...options });
  }

  async function openTask(taskId: string): Promise<void> {
    updateRoute('detail', taskId);
    selectedFileIndex = 0;
    selectedBlockIndex = null;
    resultTab = 'markdown';
    resultError = '';
    paramsOpen = false;
    sourceZoom = 1;
    imageFit = 'contain';
    error = '';
    await loadSelectedTask();
  }

  async function loadSelectedTask(): Promise<void> {
    const targetTaskId = selectedTaskId;
    if (!targetTaskId) return;
    const requestSeq = ++loadTaskSeq;
    resultLoading = true;
    resultError = '';
    result = null;
    const cached = await loadResult(targetTaskId).catch(() => undefined);
    if (requestSeq !== loadTaskSeq || selectedTaskId !== targetTaskId) return;
    result ??= cached ?? null;

    const currentTask = tasks.find((task) => task.task_id === targetTaskId);
    const targetDataId = taskDataId(currentTask ?? null, selectedFileIndex);
    if (currentTask && targetDataId) {
      await hydrateDoneFiles(currentTask, result ?? undefined, targetDataId);
    }

    if (requestSeq === loadTaskSeq && selectedTaskId === targetTaskId) {
      resultLoading = false;
    }
  }

  async function retrySelectedArtifact(): Promise<void> {
    const targetTask = selectedTask;
    const targetTaskId = selectedTaskId;
    const targetDataId = selectedDataId;
    if (!targetTask || !targetTaskId || !targetDataId) return;
    const requestSeq = ++loadTaskSeq;
    resultLoading = true;
    await hydrateDoneFiles(targetTask, result ?? undefined, targetDataId);
    if (requestSeq !== loadTaskSeq || selectedTaskId !== targetTaskId) return;
    resultLoading = false;
  }

  function selectFile(index: number): void {
    selectedFileIndex = index;
    selectedBlockIndex = null;
    sourceZoom = 1;
    const targetTask = selectedTask;
    const targetDataId = taskDataId(targetTask, index);
    if (!targetTask || !targetDataId) return;
    const targetState =
      targetTask.file_states.find((item) => item.data_id === targetDataId) ??
      targetTask.file_states[index];
    const hasArtifact = Boolean(result?.results?.[targetDataId]);
    const hasError = `${targetTask.task_id}:${targetDataId}` in artifactErrors;
    if (
      !hasArtifact &&
      !hasError &&
      (targetTask.status === 'expired' || targetState?.state === 'done')
    ) {
      void retrySelectedArtifact();
    }
  }

  async function loadOriginal(taskId: string, dataId: string): Promise<void> {
    const requestSeq = ++loadOriginalSeq;
    if (originalUrl) URL.revokeObjectURL(originalUrl);
    originalFile = null;
    originalUrl = '';
    originalPdfData = null;
    originalPreviewSkippedReason = '';
    hasCachedZip = false;
    pdfPage = 1;
    pdfPages = 0;
    pdfJumpRequest = null;
    if (!dataId) return;
    const [loaded, cachedZip] = await Promise.all([
      loadFile(taskId, dataId).catch(() => undefined),
      loadZip(taskId, dataId).catch(() => undefined)
    ]);
    if (requestSeq !== loadOriginalSeq || selectedTaskId !== taskId || selectedDataId !== dataId) {
      return;
    }
    hasCachedZip = Boolean(cachedZip);
    originalFile = loaded ?? null;
    if (!loaded) return;
    if (loaded.type === 'application/pdf' || /\.pdf$/i.test(loaded.name)) {
      if (loaded.size > MAX_PREVIEW_PDF_BYTES) {
        originalPreviewSkippedReason = `原 PDF 文件较大（${formatSize(loaded.size)}，超过 64 MB 预览上限），已跳过浏览器内嵌预览，不影响右侧 OCR 结果查看与下载`;
        return;
      }
      const buffer = await loaded.arrayBuffer().catch(() => null);
      if (!buffer || requestSeq !== loadOriginalSeq || selectedTaskId !== taskId || selectedDataId !== dataId) {
        return;
      }
      originalPdfData = new Uint8Array(buffer);
    } else {
      originalUrl = URL.createObjectURL(loaded);
    }
  }

  async function copyResult(): Promise<void> {
    const content = resultTab === 'markdown' ? selectedArtifact?.md_content ?? '' : prettyJson;
    copied = await copyTextCompat(content);
    window.setTimeout(() => (copied = false), 1600);
  }

  function exportMarkdown(): void {
    if (!selectedArtifact?.md_content) return;
    downloadBlob(
      selectedArtifact.md_content,
      'text/markdown;charset=utf-8',
      safeDownloadName(selectedArtifactName, 'md')
    );
  }

  function markRemoteZipExpired(taskId: string, dataId: string, fullZipUrl?: string): void {
    persist(
      tasks.map((task) => {
        if (task.task_id !== taskId) return task;
        let changed = false;
        const nextStates = task.file_states.map((file, idx) => {
          const itemDataId = file.data_id ?? task.data_ids?.[idx] ?? '';
          const sameTarget =
            itemDataId === dataId || Boolean(fullZipUrl && file.full_zip_url === fullZipUrl);
          if (sameTarget && !file.remoteZipExpired) {
            changed = true;
            return { ...file, remoteZipExpired: true };
          }
          return file;
        });
        return changed ? { ...task, file_states: nextStates } : task;
      })
    );
  }

  async function exportZip(): Promise<void> {
    const targetTask = selectedTask;
    const targetTaskId = selectedTaskId;
    const targetDataId = selectedDataId;
    const targetFileName = selectedArtifactName;
    const targetZipUrl = selectedFileState?.full_zip_url ?? '';
    const remoteExpired = Boolean(selectedFileState?.remoteZipExpired);
    if (!targetTaskId || !targetDataId || zipDownloading) return;
    zipDownloading = true;
    try {
      const cachedBlob = await loadZip(targetTaskId, targetDataId).catch(() => undefined);
      if (cachedBlob) {
        if (selectedTaskId === targetTaskId && selectedDataId === targetDataId) {
          hasCachedZip = true;
        }
        downloadBlob(cachedBlob, 'application/zip', safeDownloadName(targetFileName, 'zip'));
        return;
      }

      if (targetTask?.status === 'expired' || remoteExpired) {
        pushToast('服务端结果已过期或已清理，且本地无缓存，无法下载 ZIP', 'error');
        return;
      }

      if (!targetZipUrl) {
        pushToast('当前文件暂无可下载的 ZIP 压缩包', 'error');
        return;
      }

      const resolvedUrl = await headResultZip(targetZipUrl);
      downloadUrl(resolvedUrl, safeDownloadName(targetFileName, 'zip'));
    } catch (caught) {
      if (caught instanceof BatchExpiredError) {
        markRemoteZipExpired(targetTaskId, targetDataId, targetZipUrl);
        pushToast(caught.message, 'error');
        return;
      }
      pushToast(caught instanceof Error ? caught.message : 'ZIP 下载失败', 'error');
    } finally {
      zipDownloading = false;
    }
  }

  function selectBlock(index: number | null): void {
    if (selectedBlockIndex !== index) pdfJumpRequest = null;
    selectedBlockIndex = index;
    if (index !== null && resultTab !== 'markdown') resultTab = 'markdown';
  }

  function jumpToPage(pageNumber: number): void {
    pdfJumpRequest = { page: pageNumber, seq: ++pdfJumpSeq };
  }

  function handleOutlineJump(index: number, page: number): void {
    if (index >= 0) {
      selectBlock(index);
      return;
    }
    jumpToPage(page + 1);
  }

  function moveBlock(delta: number): void {
    const count = resultBlocks.length;
    if (!count) return;
    const current = selectedBlockIndex ?? (delta > 0 ? -1 : count);
    const next = current + delta;
    if (next < 0 || next >= count) return;
    selectBlock(next);
  }

  function moveFile(delta: number): void {
    if (artifactNames.length < 2) return;
    const next = selectedFileIndex + delta;
    if (next < 0 || next >= artifactNames.length) return;
    void selectFile(next);
  }

  async function retryTask(task: TaskRecord): Promise<void> {
    const recovered: File[] = [];
    for (let index = 0; index < task.original_names.length; index += 1) {
      const dataId = taskDataId(task, index) || String(index);
      const file = await loadFile(task.task_id, dataId);
      if (!file) {
        reportError('本地原文件不可用，无法重新提交，请重新选择文件上传。');
        return;
      }
      recovered.push(file);
    }
    await submitFilesBatch(recovered, task.options ?? { ...defaultOptions });
  }

  async function removeLocalRecord(task: TaskRecord): Promise<void> {
    if (
      !window.confirm(
        `确定移除本地记录「${task.original_names[0] ?? task.file_names[0]}」？仅清理当前浏览器中的原文件与缓存结果。`
      )
    ) {
      return;
    }
    const dataIds = task.data_ids ?? task.file_states.map((item) => item.data_id ?? '').filter(Boolean);
    await deleteTaskAssets(
      task.task_id,
      dataIds,
      Math.max(task.original_names.length, task.file_names.length, 1)
    );
    persist(tasks.filter((item) => item.task_id !== task.task_id));
    if (selectedTaskId === task.task_id) updateRoute('tasks');
    pushToast('已移除本地记录', 'info');
  }

  async function clearCompleted(): Promise<void> {
    const removable = tasks.filter(
      (task) => task.status === 'completed' || task.status === 'partial' || task.status === 'expired'
    );
    if (!removable.length) return;
    if (!window.confirm(`确定清理 ${removable.length} 条已完成或已清理的本地记录？`)) return;
    await Promise.all(
      removable.map((task) => {
        const dataIds = task.data_ids ?? task.file_states.map((item) => item.data_id ?? '').filter(Boolean);
        return deleteTaskAssets(
          task.task_id,
          dataIds,
          Math.max(task.original_names.length, task.file_names.length, 1)
        );
      })
    );
    persist(
      tasks.filter(
        (task) => task.status !== 'completed' && task.status !== 'partial' && task.status !== 'expired'
      )
    );
    if (
      selectedTask &&
      (selectedTask.status === 'completed' ||
        selectedTask.status === 'partial' ||
        selectedTask.status === 'expired')
    ) {
      updateRoute('tasks');
    }
    pushToast('已清理本地记录', 'info');
  }

  function cycleTheme(): void {
    theme = theme === 'light' ? 'dark' : theme === 'dark' ? 'system' : 'light';
    saveTheme(theme);
    applyTheme(theme);
  }

  function themeLabel(value: ThemePreference): string {
    return { light: '浅色', dark: '深色', system: '跟随系统' }[value];
  }

  function fileProgressText(item?: BatchFileStatus): string {
    const progress = item?.extract_progress;
    if (!progress || !progress.total_pages) return '';
    const base = `${progress.extracted_pages} / ${progress.total_pages} 页`;
    if (progress.phase === 'packaging') {
      return `${base} · 正在打包结果`;
    }
    if (progress.phase === 'parsing' && progress.current_segment) {
      const segPages = progress.segment_pages ? `（本段 ${progress.segment_pages} 页）` : '';
      return `${base} · 第 ${progress.current_segment} 段${segPages}`;
    }
    return base;
  }

  function onGlobalKey(event: KeyboardEvent): void {
    if (event.key === '?' && !event.metaKey && !event.ctrlKey && !event.altKey && !isEditableTarget(event.target)) {
      event.preventDefault();
      shortcutsOpen = !shortcutsOpen;
      return;
    }
    if (event.key === 'Escape') {
      if (tokenModalOpen) {
        tokenModalOpen = false;
        return;
      }
      if (shortcutsOpen) {
        shortcutsOpen = false;
        return;
      }
      if (settingsOpen) {
        settingsOpen = false;
        return;
      }
      if (selectedBlockIndex !== null) {
        selectBlock(null);
        return;
      }
    }
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      if (view !== 'api') {
        updateRoute('api');
        window.setTimeout(() => document.getElementById('api-search-input')?.focus(), 50);
      } else {
        document.getElementById('api-search-input')?.focus();
      }
      return;
    }
    if (isEditableTarget(event.target) || event.metaKey || event.ctrlKey || event.altKey) return;
    if (view !== 'detail') return;
    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      moveFile(-1);
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      moveFile(1);
    } else if (event.key === 'j' || event.key === 'J') {
      event.preventDefault();
      moveBlock(1);
    } else if (event.key === 'k' || event.key === 'K') {
      event.preventDefault();
      moveBlock(-1);
    }
  }

  $effect(() => {
    if (!optionsReady) return;
    saveOptions(options);
  });

  $effect(() => {
    const taskId = selectedTaskId;
    const dataId = selectedDataId;
    untrack(() => { void loadOriginal(taskId, dataId); });
  });

  onMount(() => {
    tasks = loadTasks();
    options = loadOptions();
    theme = loadTheme();
    hasToken = loadToken().length > 0;
    applyTheme(theme);
    optionsReady = true;
    void readRoute();
    void refresh();
    const poller = window.setInterval(() => {
      if (activeTasks.length > 0) {
        void refreshTasks();
      }
    }, 2000);
    const healthPoller = window.setInterval(() => void refreshHealth(), 5000);
    const onPopState = () => void readRoute();
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const onScheme = () => applyTheme(theme);
    window.addEventListener('popstate', onPopState);
    window.addEventListener('keydown', onGlobalKey);
    media.addEventListener('change', onScheme);
    return () => {
      window.clearInterval(poller);
      window.clearInterval(healthPoller);
      window.removeEventListener('popstate', onPopState);
      window.removeEventListener('keydown', onGlobalKey);
      media.removeEventListener('change', onScheme);
      ++loadOriginalSeq;
      if (originalUrl) URL.revokeObjectURL(originalUrl);
    };
  });
</script>

<svelte:head>
  <title>ucor-xe · 文档解析</title>
</svelte:head>

<div class="shell" class:detail-mode={view === 'detail'}>
  <aside class="sidebar">
    <button class="brand" onclick={() => updateRoute('new')} aria-label="返回新解析">
      <span class="brand-mark"><span></span><span></span><span></span></span>
      <strong>ucor-xe</strong>
    </button>

    <nav aria-label="主导航">
      <button class:active={view === 'new'} onclick={() => updateRoute('new')}>
        <Plus size={18} strokeWidth={1.8} />
        <span>新解析</span>
      </button>
      <button class:active={view === 'tasks'} onclick={() => updateRoute('tasks')}>
        <Layers3 size={18} strokeWidth={1.8} />
        <span>任务</span>
        {#if activeTasks.length}<em>{activeTasks.length}</em>{/if}
      </button>
      <button class:active={view === 'api'} onclick={() => updateRoute('api')}>
        <BookOpen size={18} strokeWidth={1.8} />
        <span>API 文档</span>
      </button>
    </nav>

    <div class="recent-label">最近完成</div>
    <div class="recent-list">
      {#each completedTasks.slice(0, 5) as task (task.task_id)}
        <button class="recent-item" onclick={() => openTask(task.task_id)} title={task.original_names.join('、')}>
          <FileCheck2 size={14} />
          <span>{task.original_names[0] ?? task.file_names[0]}</span>
        </button>
      {:else}
        <p>暂无记录</p>
      {/each}
      {#if completedTasks.length > 5}
        <button class="recent-more" onclick={() => updateRoute('tasks')}>查看全部 {completedTasks.length} 条</button>
      {/if}
    </div>

    <div class="sidebar-tools">
      <button class="theme-toggle" onclick={cycleTheme} aria-label={`外观：${themeLabel(theme)}`}>
        {#if resolvedDark}<Moon size={15} />{:else}<Sun size={15} />{/if}
        <span>{themeLabel(theme)}</span>
      </button>
      {#if health?.auth_required || hasToken}
        <button class="theme-toggle" onclick={openTokenModal} aria-label="配置 API 凭证">
          <KeyRound size={15} />
          <span>{hasToken ? '已配置凭证' : '输入凭证'}</span>
        </button>
      {/if}
    </div>

    <div class="service-chip" class:offline={!health || !health.ready}>
      <span class="signal"></span>
      <div>
        <strong>{!health ? '连接中断' : health.ready ? '服务就绪' : '初始化中'}</strong>
        {#if health}
          <small class="service-model" title={health.device}>{health.model} · {health.backend}</small>
          <small class="service-metrics">
            <span><b>排队</b><em>{health.queued_tasks}</em></span>
            <span><b>解析</b><em>{health.processing_tasks}</em></span>
            <span><b>待传</b><em>{health.waiting_upload_tasks}</em></span>
            <span><b>完成</b><em>{health.completed_tasks}</em></span>
            <span><b>失败</b><em>{health.failed_tasks}</em></span>
          </small>
          <div class="service-limits">
            <span>{health.auth_required ? 'Bearer 鉴权' : '免鉴权'}</span>
            <span>{health.max_batch_files} 文件/批</span>
            <span>{formatSize(health.max_file_bytes)}</span>
            <span>{health.max_pages === null ? '不限页数（自动分段）' : `${health.max_pages} 页`}</span>
            <span>保留 {formatDuration(health.task_ttl_sec)}</span>
          </div>
        {:else}
          <small>等待 /health 响应</small>
        {/if}
      </div>
    </div>
  </aside>

  <main>
    {#if view === 'new'}
      <section class="new-view">
        <div class="new-content">
          <div
            class="dropzone"
            role="group"
            aria-label="文件上传区域"
            class:dragging
            class:has-files={files.length > 0}
            ondragover={(event) => { event.preventDefault(); dragging = true; }}
            ondragleave={() => (dragging = false)}
            ondrop={onDrop}
          >
            <button
              class="settings-button"
              class:dirty={optionsDirty}
              onclick={() => (settingsOpen = !settingsOpen)}
              aria-label={optionsDirty ? `解析设置，当前：${optionsSummary(options)}` : '解析设置'}
            >
              <Settings2 size={16} />
              {#if optionsDirty}<i class="settings-dot"></i>{/if}
            </button>
            {#if optionsDirty && !settingsOpen}
              <p class="settings-hint">{optionsSummary(options)}</p>
            {/if}

            {#if files.length === 0}
              <button class="drop-empty" onclick={() => fileInput?.click()}>
                <span class="drop-icon"><Upload size={22} strokeWidth={1.8} /></span>
                <strong>拖入文件，或点击选择</strong>
                <small>PDF · PNG · JPG · WEBP · BMP · GIF · JP2，单批最多 {maxBatchFiles} 个</small>
                <p class="drop-hint">
                  上传后自动解析为 Markdown、布局 JSON 与表格 CSV，并支持下载原始 ZIP 产物。单文件上限 {formatSize(maxFileBytes)}；支持上传任意页数 PDF，无需手动拆分，后台会按系统资源自动分段解析。
                </p>
              </button>
            {:else}
              <div class="file-selection">
                <div class="file-list">
                  {#each files as file, index (`${file.name}-${file.size}`)}
                    <div class="file-row">
                      <span class="file-kind">{file.name.split('.').pop()?.slice(0, 4).toUpperCase()}</span>
                      <div><strong>{file.name}</strong><small>{formatSize(file.size)}</small></div>
                      <button onclick={() => removeFile(index)} aria-label={`移除 ${file.name}`}><X size={15} /></button>
                    </div>
                  {/each}
                </div>
                <div class="selection-actions">
                  <button class="ghost" onclick={() => fileInput?.click()}><Plus size={15} />继续添加</button>
                  <button class="primary" disabled={submitting} onclick={createTask}>
                    {#if submitting}<LoaderCircle class="spin" size={16} />提交中{:else}开始解析{/if}
                  </button>
                </div>
              </div>
            {/if}

            <input bind:this={fileInput} class="visually-hidden" type="file" multiple accept={acceptedExtensions} onchange={onFileChange} />

            {#if settingsOpen}
              <div class="settings-panel">
                <div class="settings-title"><span>解析参数</span><button onclick={() => (settingsOpen = false)} aria-label="关闭"><X size={15} /></button></div>
                <label class="toggle">
                  <span>全部页</span>
                  <input type="checkbox" checked={options.allPages} onchange={(event) => setAllPages((event.currentTarget as HTMLInputElement).checked)} />
                  <i></i>
                </label>
                {#if !options.allPages}
                  <div class="page-range">
                    <label>起始页（从 1 开始）
                      <input
                        type="number"
                        min="1"
                        max={maxPages ?? undefined}
                        value={options.startPage}
                        oninput={(event) => {
                          const val = Math.max(1, Math.floor(Number((event.currentTarget as HTMLInputElement).value) || 1));
                          options.startPage = val;
                          if (options.endPage !== null && options.endPage < val) {
                            options.endPage = val;
                          }
                        }}
                      />
                    </label>
                    <label>结束页（留空到末尾）
                      <input
                        type="number"
                        min={options.startPage}
                        placeholder="末尾"
                        value={options.endPage ?? ''}
                        oninput={(event) => {
                          const raw = (event.currentTarget as HTMLInputElement).value.trim();
                          options.endPage = raw === '' ? null : Math.max(options.startPage, Math.floor(Number(raw) || options.startPage));
                        }}
                      />
                    </label>
                  </div>
                {/if}
                <p class="settings-note">页码从 1 开始（1-based）。留空结束页表示解析到末尾；支持上传任意页数 PDF，无需手动拆分，后台会按系统资源自动分段解析。</p>
                <label class="toggle"><span>公式识别</span><input type="checkbox" bind:checked={options.formula} /><i></i></label>
                <label class="toggle"><span>表格识别</span><input type="checkbox" bind:checked={options.table} /><i></i></label>
              </div>
            {/if}
          </div>

          {#if notices.length}
            <div class="inline-error" role="alert">
              <CircleAlert size={15} />
              <ul>{#each notices as notice}<li>{notice}</li>{/each}</ul>
            </div>
          {/if}
          {#if error}<div class="inline-error" role="alert"><CircleAlert size={15} />{error}</div>{/if}
        </div>
      </section>
    {:else if view === 'tasks'}
      <section class="tasks-view">
        <header class="page-head">
          <div>
            <h1>任务</h1>
            <p>{activeTasks.length} 进行中 · {completedTasks.length} 已完成 · {failedTasks.length} 失败/已清理</p>
          </div>
          <div class="head-actions">
            <button class="ghost refresh" class:spinning={refreshing} onclick={refresh} aria-label="刷新"><RefreshCw size={15} /></button>
            <button
              class="ghost"
              disabled={!completedTasks.length && !tasks.some((task) => task.status === 'expired')}
              onclick={() => void clearCompleted()}
            >清理本地记录</button>
            <button class="primary compact" onclick={() => updateRoute('new')}><Plus size={16} />新解析</button>
          </div>
        </header>

        <div class="task-table">
          {#each visibleTasks as task (task.task_id)}
            <div class="task-row">
              <button class="task-main" onclick={() => openTask(task.task_id)}>
                <span class="task-file">
                  <i><FileText size={17} /></i>
                  <span>
                    <strong>{task.original_names[0] ?? task.file_names[0]}</strong>
                    <small>
                      {task.original_names.length > 1 ? `${task.original_names.length} 个文件 · ` : ''}{formatDate(task.created_at)} · {formatSize(task.sizes.reduce((sum, size) => sum + size, 0))}
                      {#if task.options}<span> · {optionsSummary(task.options)}</span>{/if}
                    </small>
                    {#if (task.status === 'failed' || task.status === 'expired') && task.error}
                      <small class="task-error-inline">{task.error}</small>
                    {/if}
                  </span>
                </span>
                <span class="task-status">
                  <i class={`status ${task.status}`}><b></b>{statusText(task.status)}</i>
                  {#if task.file_states.length === 1 && fileProgressText(task.file_states[0]) && !terminalStates.includes(task.status)}
                    <small class="queued">{fileProgressText(task.file_states[0])}</small>
                  {:else if task.file_states.length > 1}
                    <small class="queued">
                      {task.file_states.filter((item) => item.state === 'done').length}/{task.file_states.length} 完成
                    </small>
                  {/if}
                </span>
                <span class="row-arrow"><ChevronRight size={16} /></span>
              </button>
              <div class="task-actions">
                {#if task.status === 'failed' || task.status === 'expired' || task.status === 'partial'}
                  <button type="button" title="重新提交" aria-label="重新提交" onclick={() => void retryTask(task)}><RotateCcw size={14} /></button>
                {/if}
                <button type="button" title="移除本地记录" aria-label="移除本地记录" onclick={() => void removeLocalRecord(task)}><Trash2 size={14} /></button>
              </div>
            </div>
          {:else}
            <div class="empty-tasks"><Inbox size={28} /><strong>还没有任务</strong><span>上传文档后会出现在这里</span></div>
          {/each}
        </div>
      </section>
    {:else if view === 'api'}
      <OpenApiDocs />
    {:else}
      <section class="detail-view">
        <header class="detail-header">
          <button class="back" onclick={() => updateRoute('tasks')} aria-label="返回任务列表"><ArrowLeft size={17} /></button>
          <div class="detail-title">
            <strong>{selectedArtifactName || selectedTask?.original_names[0] || '解析任务'}</strong>
            {#if selectedTask?.options}
              <button class="params-toggle" onclick={() => (paramsOpen = !paramsOpen)} aria-expanded={paramsOpen}>
                {paramsOpen ? '收起参数' : '查看参数'}
              </button>
            {/if}
          </div>
          {#if selectedTask?.status === 'expired'}
            <i
              class={`status ${selectedArtifact ? (degradedPages.length ? 'partial' : 'completed') : 'expired'}`}
              title={degradedPages.length ? degradedPages.map((p) => `第 ${p.page_idx + 1} 页${p.warning ? `：${p.warning}` : ''}`).join('；') : undefined}
            >
              <b></b>{selectedArtifact ? (degradedPages.length ? `已完成 · 含 ${degradedPages.length} 页异常` : '已完成') : '已过期'}
            </i>
          {:else if selectedFileState}
            <i
              class={`status ${selectedFileState.state === 'done' ? (degradedPages.length ? 'partial' : 'completed') : selectedFileState.state === 'failed' ? 'failed' : selectedFileState.state === 'running' || selectedFileState.state === 'converting' ? 'processing' : 'pending'}`}
              title={selectedFileState.state === 'done' && degradedPages.length
                ? degradedPages.map((p) => `第 ${p.page_idx + 1} 页${p.warning ? `：${p.warning}` : ''}`).join('；')
                : selectedFileState.state === 'done' && recoveredPages.length
                  ? `第 ${recoveredPages.map((p) => p.page_idx + 1).join('、')} 页已通过重试恢复`
                  : undefined}
            >
              <b></b>{selectedFileState.state === 'done' && degradedPages.length
                ? `已完成 · 含 ${degradedPages.length} 页异常`
                : fileStateText(selectedFileState.state)}
              {#if fileProgressText(selectedFileState)}
                ({fileProgressText(selectedFileState)})
              {/if}
            </i>
          {:else if selectedTask}
            <i class={`status ${selectedTask.status}`}><b></b>{statusText(selectedTask.status)}</i>
          {/if}
          <div class="detail-spacer"></div>
          {#if selectedTask && (selectedTask.status === 'failed' || selectedTask.status === 'expired' || selectedTask.status === 'partial')}
            <button class="ghost compact" onclick={() => void retryTask(selectedTask)}><RotateCcw size={14} />重新提交</button>
          {/if}
          {#if selectedTask}
            <button class="ghost compact" onclick={() => void removeLocalRecord(selectedTask)}><Trash2 size={14} />移除本地记录</button>
          {/if}
          {#if artifactNames.length > 1}
            <select class="file-switcher" value={selectedFileIndex} onchange={(event) => selectFile(Number((event.currentTarget as HTMLSelectElement).value))}>
              {#each artifactNames as name, index}
                {@const itemState = selectedTask?.file_states?.[index]}
                <option value={index}>{name}{itemState ? ` (${fileStateText(itemState.state)})` : ''}</option>
              {/each}
            </select>
          {/if}
        </header>
        {#if paramsOpen && selectedTask?.options}
          <div class="params-bar">{optionsSummary(selectedTask.options)}</div>
        {/if}

        <div class="viewer">
          <section class="source-pane">
            <div class="pane-bar">
              <span>原文件</span>
              <div class="source-tools">
                {#if isPdfOriginal && pdfPages}
                  <small>第 {pdfPage} / {pdfPages} 页</small>
                {/if}
                {#if originalUrl && !isPdfOriginal}
                  <button class:active={imageFit === 'contain'} onclick={() => (imageFit = 'contain')}>适应</button>
                  <button class:active={imageFit === 'width'} onclick={() => (imageFit = 'width')}>宽度</button>
                  <button class:active={imageFit === 'actual'} onclick={() => { imageFit = 'actual'; sourceZoom = 1; }}>100%</button>
                {/if}
                {#if originalPdfData || originalUrl}
                  {#if hasAnyBbox}
                    <button
                      class:active={showBoxes}
                      aria-pressed={showBoxes}
                      onclick={() => (showBoxes = !showBoxes)}
                      title={showBoxes ? '隐藏标注框' : '显示标注框'}
                    >
                      {showBoxes ? '隐藏标注框' : '显示标注框'}
                    </button>
                  {/if}
                  <button aria-label="缩小" onclick={() => (sourceZoom = Math.max(0.25, sourceZoom / 1.25))}><ZoomOut size={14} /></button>
                  <button aria-label="放大" onclick={() => (sourceZoom = Math.min(4, sourceZoom * 1.25))}><ZoomIn size={14} /></button>
                  <button aria-label="重置缩放" onclick={() => (sourceZoom = 1)}><Minus size={14} /></button>
                {/if}
                <small>{originalFile ? formatSize(originalFile.size) : '仅保存在当前浏览器'}</small>
              </div>
            </div>
            <div class="source-stage">
              {#if originalPdfData && isPdfOriginal}
                {#await import('$lib/PdfViewer.svelte')}
                  <div class="source-empty"><LoaderCircle class="spin" size={26} /><strong>正在加载 PDF 预览</strong></div>
                {:then module}
                  {@const PdfViewer = module.default}
                  <PdfViewer
                    data={originalPdfData}
                    blocks={resultBlocks}
                    selectedIndex={selectedBlockIndex}
                    {showBoxes}
                    zoom={sourceZoom}
                    jumpRequest={pdfJumpRequest}
                    onSelectBlock={selectBlock}
                    onPageChange={(page, total) => { pdfPage = page; pdfPages = total; }}
                  />
                {:catch}
                  <div class="source-empty"><CircleAlert size={26} /><strong>PDF 预览加载失败</strong></div>
                {/await}
              {:else if originalUrl}
                <ImageViewer
                  url={originalUrl}
                  alt={originalFile?.name ?? '原始文档'}
                  blocks={resultBlocks}
                  selectedIndex={selectedBlockIndex}
                  {showBoxes}
                  fit={imageFit}
                  zoom={sourceZoom}
                  onSelectBlock={selectBlock}
                />
              {:else if originalPreviewSkippedReason}
                <div class="source-empty"><FileIcon size={32} /><strong>已跳过超大 PDF 预览</strong><span>{originalPreviewSkippedReason}</span></div>
              {:else}
                <div class="source-empty"><FileIcon size={32} /><strong>原文件不可用</strong><span>此任务不是在当前浏览器提交，或浏览器存储已清理。</span></div>
              {/if}
            </div>
          </section>

          <section class="result-pane">
            <div class="pane-bar result-bar">
              <div class="result-tabs" role="tablist" aria-label="结果格式">
                <button
                  id="tab-markdown"
                  role="tab"
                  aria-selected={resultTab === 'markdown'}
                  aria-controls="panel-result"
                  class:active={resultTab === 'markdown'}
                  onclick={() => (resultTab = 'markdown')}
                >Markdown</button>
                <button
                  id="tab-json"
                  role="tab"
                  aria-selected={resultTab === 'json'}
                  aria-controls="panel-result"
                  class:active={resultTab === 'json'}
                  onclick={() => (resultTab = 'json')}
                >JSON</button>
              </div>
              <div class="result-actions">
                {#if resultTab === 'markdown' && outlineEntries.length}
                  <button
                    class="copy"
                    aria-pressed={outlineOpen}
                    onclick={() => (outlineOpen = !outlineOpen)}
                    title="目录"
                  >
                    <ListTree size={15} />目录
                  </button>
                {/if}
                <button
                  class="copy"
                  disabled={zipDownloading || !canDownloadZip}
                  onclick={exportZip}
                  title={!canDownloadZip && (selectedTask?.status === 'expired' || selectedFileState?.remoteZipExpired) ? '服务端已过期且本地无缓存' : '下载 ZIP 原档'}
                >
                  <Archive size={15} />
                  下载 ZIP
                </button>
                <button class="copy" disabled={!selectedArtifact?.md_content} onclick={exportMarkdown} title="下载 Markdown 文件">
                  <Download size={15} />
                  导出 Markdown
                </button>
                <button class="copy" disabled={!selectedArtifact} onclick={copyResult}>
                  <span class="copy-icons" class:copied>
                    <Clipboard size={15} class="icon-clip" />
                    <Check size={15} class="icon-check" />
                  </span>
                  {copied ? '已复制' : '复制'}
                </button>
              </div>
            </div>
            <div
              class="result-body"
              class:no-outline={!outlineOpen || resultTab !== 'markdown' || !outlineEntries.length}
              id="panel-result"
              role="tabpanel"
              aria-labelledby={resultTab === 'markdown' ? 'tab-markdown' : 'tab-json'}
            >
              {#if outlineOpen && resultTab === 'markdown' && outlineEntries.length}
                <DocumentOutline entries={outlineEntries} selectedIndex={selectedBlockIndex} onJump={handleOutlineJump} />
              {/if}
              <div class="result-scroll">
                {#if resultLoading}
                  <div class="result-state"><LoaderCircle class="spin" size={26} /><strong>正在读取结果</strong></div>
                {:else if selectedArtifact && resultTab === 'markdown'}
                  {#if degradedPages.length > 0}
                    <div class="page-alert degraded" role="alert">
                      <CircleAlert size={15} />
                      <div class="page-alert-body">
                        <strong>以下页面解析异常，建议点击页号核对原文：</strong>
                        <div class="page-jump-list">
                          {#each degradedPages as page (page.page_idx)}
                            <button
                              type="button"
                              class="page-jump-chip"
                              title={page.warning || undefined}
                              onclick={() => jumpToPage(page.page_idx + 1)}
                            >
                              第 {page.page_idx + 1} 页{page.warning ? ` · ${page.warning}` : ''}
                            </button>
                          {/each}
                        </div>
                      </div>
                    </div>
                  {/if}
                  {#if recoveredPages.length > 0}
                    <div class="page-alert recovered" role="status">
                      <span>第 {recoveredPages.map((p) => p.page_idx + 1).join('、')} 页已通过重试恢复</span>
                    </div>
                  {/if}
                  {#key `${selectedDataId}-${selectedFileIndex}`}
                    <InteractiveMarkdown artifact={selectedArtifact} filename={selectedArtifactName} bind:selectedIndex={() => selectedBlockIndex, selectBlock} />
                  {/key}
                {:else if selectedArtifact && resultTab === 'json'}
                  <JsonTree value={expandArtifact(selectedArtifact)} filename={`${selectedArtifactName}.json`} />
                {:else if selectedArtifactError?.tooLarge}
                  <div class="result-state">
                    <Archive size={28} />
                    <strong>解析已完成，结果体积较大</strong>
                    <span>{selectedArtifactError.message}</span>
                    {#if canDownloadZip}
                      <button class="primary compact" onclick={exportZip}>
                        <Archive size={15} />下载完整 ZIP
                      </button>
                    {:else}
                      <span>服务端已过期且本地无缓存</span>
                    {/if}
                  </div>
                {:else if selectedArtifactError || resultError}
                  <div class="result-state failed-art">
                    <CircleAlert size={28} />
                    <strong>结果读取失败</strong>
                    <span>{selectedArtifactError?.message || resultError}</span>
                    {#if selectedFileState?.state === 'done' && selectedFileState?.full_zip_url}
                      <button class="ghost compact" onclick={() => void retrySelectedArtifact()}>
                        <RotateCcw size={14} />重试
                      </button>
                    {/if}
                  </div>
                {:else if selectedFileState?.state === 'failed'}
                  <div class="result-state failed-art">
                    <CircleAlert size={28} />
                    <strong>解析失败</strong>
                    <span>{selectedFileState.err_msg || '未知错误'}{selectedFileState.err_code != null ? ` (${selectedFileState.err_code})` : ''}</span>
                  </div>
                {:else if selectedTask?.status === 'expired'}
                  <div class="result-state failed-art">
                    <CircleAlert size={28} />
                    <strong>服务端已清理/已过期</strong>
                    <span>{selectedTask.error || '当前文件未在本地缓存结果'}</span>
                  </div>
                {:else if selectedFileState && !terminalFileStates.includes(selectedFileState.state)}
                  {#if selectedFileState.state === 'waiting-file' || selectedFileState.state === 'pending'}
                    <div class="result-state"><Clock3 size={28} /><strong>{fileStateText(selectedFileState.state)}</strong><span>等待调度解析</span></div>
                  {:else}
                    <div class="result-state processing-art">
                      <span class="scanner"></span>
                      <LoaderCircle class="spin" size={28} />
                      <strong>{fileStateText(selectedFileState.state)}</strong>
                      <span>{fileProgressText(selectedFileState) || '完成后会自动显示结果'}</span>
                    </div>
                  {/if}
                {:else}
                  <div class="result-state"><PanelLeftClose size={28} /><strong>等待解析结果</strong></div>
                {/if}
              </div>
            </div>
          </section>
        </div>
      </section>
    {/if}
  </main>
</div>

<div class="toast-host" aria-live="polite" aria-relevant="additions">
  {#each toasts as toast (toast.id)}
    <div class={`app-toast ${toast.kind}`} role="status">
      {#if toast.kind === 'error'}<CircleAlert size={15} />{:else}<Check size={15} />{/if}
      <span>{toast.message}</span>
      <button type="button" aria-label="关闭提示" onclick={() => dismissToast(toast.id)}><X size={14} /></button>
    </div>
  {/each}
</div>

{#if tokenModalOpen}
  <div class="shortcut-overlay">
    <button class="shortcut-backdrop" type="button" aria-label="关闭凭证设置" onclick={() => (tokenModalOpen = false)}></button>
    <div class="shortcut-panel token-panel" role="dialog" aria-modal="true" aria-labelledby="token-title" tabindex="-1">
      <div class="settings-title">
        <span id="token-title"><KeyRound size={16} /> API 访问凭证</span>
        <button onclick={() => (tokenModalOpen = false)} aria-label="关闭"><X size={15} /></button>
      </div>
      <p class="token-desc">服务端已开启鉴权（Bearer Token）。凭证仅保存在当前浏览器标签页的 sessionStorage 中，关闭标签页后自动失效。</p>
      <form onsubmit={(event) => { event.preventDefault(); submitToken(); }}>
        <input
          class="token-input"
          type="password"
          bind:value={tokenInput}
          placeholder="输入 Bearer Token"
          aria-label="Bearer Token"
          autocomplete="off"
        />
        <div class="token-actions">
          {#if hasToken}
            <button type="button" class="ghost compact" onclick={removeStoredToken}>清除凭证</button>
          {/if}
          <button type="button" class="ghost compact" onclick={() => (tokenModalOpen = false)}>取消</button>
          <button type="submit" class="primary compact">保存凭证</button>
        </div>
      </form>
    </div>
  </div>
{/if}

{#if shortcutsOpen}
  <div class="shortcut-overlay">
    <button class="shortcut-backdrop" type="button" aria-label="关闭快捷键" onclick={() => (shortcutsOpen = false)}></button>
    <div class="shortcut-panel" role="dialog" aria-modal="true" aria-labelledby="shortcut-title" tabindex="-1">
      <div class="settings-title">
        <span id="shortcut-title"><Keyboard size={16} /> 快捷键</span>
        <button onclick={() => (shortcutsOpen = false)} aria-label="关闭"><X size={15} /></button>
      </div>
      <dl class="shortcut-list">
        <div><dt>← / →</dt><dd>切换文件</dd></div>
        <div><dt>J / K</dt><dd>下一块 / 上一块</dd></div>
        <div><dt>Esc</dt><dd>取消选中</dd></div>
        <div><dt>⌘K / Ctrl+K</dt><dd>搜索 API</dd></div>
        <div><dt>?</dt><dd>显示快捷键</dd></div>
      </dl>
    </div>
  </div>
{/if}
