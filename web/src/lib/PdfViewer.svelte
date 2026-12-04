<script lang="ts">
  import { onMount, tick, untrack } from 'svelte';
  import { CircleAlert, File as FileIcon, LoaderCircle } from '@lucide/svelte';
  import { isRenderableBbox, prefersReducedMotion } from '$lib/bbox';
  import PdfPage from '$lib/PdfPage.svelte';
  import { getDocument, MAX_PREVIEW_PDF_PAGES, type PDFDocumentProxy } from '$lib/pdf';
  import type { ContentListItem } from '$lib/types';

  let {
    data,
    blocks = [],
    selectedIndex = null,
    showBoxes = true,
    zoom = 1,
    jumpRequest = null,
    onSelectBlock,
    onPageChange
  }: {
    data: Uint8Array;
    blocks?: ContentListItem[];
    selectedIndex?: number | null;
    showBoxes?: boolean;
    zoom?: number;
    jumpRequest?: { page: number; seq: number } | null;
    onSelectBlock?: (index: number) => void;
    onPageChange?: (page: number, total: number) => void;
  } = $props();

  let root = $state<HTMLDivElement>();
  let pdf = $state<PDFDocumentProxy | null>(null);
  let pageCount = $state(0);
  let currentPage = 1;
  let metrics = $state<{ width: number; height: number }[]>([]);
  let loadError = $state('');
  let skippedReason = $state('');
  let loading = $state(true);
  let containerWidth = $state(640);
  let lastJumpSeq: number | undefined;
  let lastSelectedIndex: number | null = null;
  let pendingScroll: { page: number } | { index: number } | null = null;

  const cssWidth = $derived(Math.max(240, containerWidth - 32));
  const blocksByPage = $derived.by(() => {
    const map = new Map<number, { block: ContentListItem; index: number }[]>();
    blocks.forEach((block, index) => {
      const page = (block.page_idx ?? 0) + 1;
      const list = map.get(page);
      if (list) {
        list.push({ block, index });
      } else {
        map.set(page, [{ block, index }]);
      }
    });
    return map;
  });

  function pageSize(index: number): { width: number; height: number; scale: number } {
    const metric = metrics[index];
    if (!metric) return { width: cssWidth, height: Math.round(cssWidth * 1.3), scale: 1 };
    const scale = (cssWidth / metric.width) * zoom;
    return { width: metric.width * scale, height: metric.height * scale, scale };
  }

  onMount(() => {
    const observer = new ResizeObserver((entries) => {
      const next = Math.floor(entries[0]?.contentRect.width ?? 640);
      if (next > 0) containerWidth = next;
    });
    if (root) observer.observe(root);
    return () => observer.disconnect();
  });

  $effect(() => {
    const source = data;
    let cancelled = false;
    let task: ReturnType<typeof getDocument> | undefined;
    loading = true;
    loadError = '';
    skippedReason = '';
    pdf = null;
    pageCount = 0;
    metrics = [];
    void (async () => {
      try {
        task = getDocument({ data: source.slice() });
        const doc = await task.promise;
        if (cancelled) return;
        const count = doc.numPages;
        if (count > MAX_PREVIEW_PDF_PAGES) {
          skippedReason = `原 PDF 共 ${count} 页，超过浏览器内嵌预览上限（${MAX_PREVIEW_PDF_PAGES} 页），已跳过预览以保持页面流畅，不影响右侧 OCR 结果查看与下载`;
          void doc.destroy().catch(() => undefined);
          return;
        }
        const nextMetrics: { width: number; height: number }[] = [];
        for (let pageNumber = 1; pageNumber <= count; pageNumber += 1) {
          const page = await doc.getPage(pageNumber);
          const viewport = page.getViewport({ scale: 1 });
          nextMetrics.push({ width: viewport.width, height: viewport.height });
        }
        if (cancelled) return;
        pdf = doc;
        pageCount = count;
        currentPage = 1;
        metrics = nextMetrics;
        untrack(() => onPageChange?.(1, count));
      } catch (caught) {
        if (!cancelled) loadError = caught instanceof Error ? caught.message : 'PDF 无法预览';
      } finally {
        if (!cancelled) loading = false;
      }
    })();
    return () => {
      cancelled = true;
      void task?.destroy().catch((caught: unknown) => console.error('PDF 预览关闭失败', caught));
    };
  });

  $effect(() => {
    const jump = jumpRequest;
    const index = selectedIndex;
    if (jump && jump.seq !== lastJumpSeq) {
      lastJumpSeq = jump.seq;
      pendingScroll = { page: jump.page };
    } else if (index !== lastSelectedIndex) {
      pendingScroll = index === null ? null : { index };
    }
    lastSelectedIndex = index;

    const request = pendingScroll;
    const host = root;
    if (!request || !host || loading || !pageCount) return;
    const block = 'index' in request ? blocks[request.index] : undefined;
    if ('index' in request && !block) return;
    const page = 'page' in request ? request.page : (block?.page_idx ?? 0) + 1;
    const bboxIndex = 'index' in request && showBoxes && isRenderableBbox(block?.bbox)
      ? request.index
      : null;

    let cancelled = false;
    let observer: MutationObserver | undefined;
    const seq = jump?.seq;
    const isCurrent = () => !cancelled && pendingScroll === request &&
      jumpRequest?.seq === seq && selectedIndex === index;
    void tick().then(() => {
      if (!isCurrent()) return;
      const pageNode = host.querySelector(`[data-page="${page}"]`);
      if (!pageNode) return;
      const behavior = prefersReducedMotion() ? 'auto' : 'smooth';
      if (bboxIndex === null) {
        pageNode.scrollIntoView({ block: 'page' in request ? 'start' : 'center', behavior });
        pendingScroll = null;
        return;
      }

      const scrollToBbox = () => {
        if (!isCurrent()) return false;
        const target = pageNode.querySelector(`[data-bbox-index="${bboxIndex}"]`);
        if (!target) return false;
        target.scrollIntoView({ block: 'center', behavior });
        pendingScroll = null;
        observer?.disconnect();
        return true;
      };
      if (scrollToBbox()) return;
      observer = new MutationObserver(scrollToBbox);
      observer.observe(pageNode, { childList: true, subtree: true });
      pageNode.scrollIntoView({ block: 'center', behavior });
    });
    return () => {
      cancelled = true;
      observer?.disconnect();
    };
  });

  function onScroll(): void {
    if (!root || !pageCount) return;
    const pages = Array.from(root.querySelectorAll<HTMLElement>('[data-page]'));
    if (!pages.length) return;
    const rootRect = root.getBoundingClientRect();
    const mid = rootRect.top + root.clientHeight / 2;
    let bestPage = currentPage;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (const node of pages) {
      const rect = node.getBoundingClientRect();
      const top = rect.top;
      const bottom = rect.bottom;
      const distance =
        mid >= top && mid <= bottom ? 0 : Math.min(Math.abs(mid - top), Math.abs(mid - bottom));
      const page = Number(node.dataset.page) || 1;
      if (distance < bestDistance) {
        bestDistance = distance;
        bestPage = page;
      } else if (distance === bestDistance && page === currentPage) {
        bestPage = currentPage;
      }
    }
    currentPage = bestPage;
    onPageChange?.(bestPage, pageCount);
  }
</script>

<div class="pdf-viewer" bind:this={root} onscroll={onScroll}>
  {#if loading}
    <div class="source-empty"><LoaderCircle class="spin" size={26} /><strong>正在渲染 PDF</strong></div>
  {:else if skippedReason}
    <div class="source-empty"><FileIcon size={26} /><strong>已跳过超大 PDF 预览</strong><span>{skippedReason}</span></div>
  {:else if loadError}
    <div class="source-empty"><CircleAlert size={26} /><strong>无法预览 PDF</strong><span>{loadError}</span></div>
  {:else if pdf}
    {#each metrics as _, index}
      {@const size = pageSize(index)}
      <PdfPage
        {pdf}
        pageNumber={index + 1}
        width={size.width}
        height={size.height}
        scale={size.scale}
        pageBlocks={blocksByPage.get(index + 1) ?? []}
        {selectedIndex}
        {showBoxes}
        {onSelectBlock}
      />
    {/each}
  {/if}
</div>
