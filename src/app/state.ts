// 应用共享状态与编排: 导入/合成 -> WebGL2 分割对正 -> Worker 判别拟合 -> 导出/报告。
import './styles.css';
import { buildSeals } from '../core/synth/seals';
import { synthesizeDataset } from '../core/synth/simulate';
import { computeColorStats } from '../core/segment/segment';
import { GlSealPipeline } from '../webgl/glPipeline';
import type { WorkerResultDTO } from '../worker/pipeline.worker';
import type { KnifeFeature, Affine, SealTruth } from '../core/types';

export type Route = 'import' | 'align' | 'knife' | 'export';
export type Decision = 'keep' | 'remove';

export interface Photo {
  id: string;
  name: string;
  w: number; h: number;
  rgba: Uint8ClampedArray;
  thumb: string;
  source: 'file' | 'synth';
}
export interface Alignment { id: string; T: Affine; iou: number; }

interface AppState {
  route: Route;
  photos: Photo[];
  seals: SealTruth[];
  selectedSealId: string;
  pasteId: string;
  paperId: string;
  count: number;
  sizeMm: number;
  truthSeal: SealTruth | null;
  busy: string | null;
  busyPct: number;
  error: string | null;
  gl: GlSealPipeline | null;
  glCanvas: HTMLCanvasElement | null;
  segDone: boolean;
  alignments: Alignment[] | null;
  canon: Uint8Array[] | null;
  C: number;
  worker: Worker | null;
  dto: WorkerResultDTO | null;
  workerReady: boolean;
  overrides: Record<string, Decision>;
  angleGate: number;
  persistenceGate: number;
  fill: string;
  selFeatureId: string | null;
  report: any | null;
  reportTried: boolean;
  toast: string | null;
  latestReq: number;
}

export const state: AppState = {
  route: 'import',
  photos: [],
  seals: buildSeals(),
  selectedSealId: 'zhu-square-a',
  pasteId: 'zhusha',
  paperId: 'shengxuan',
  count: 5,
  sizeMm: 30,
  truthSeal: null,
  busy: null,
  busyPct: 0,
  error: null,
  gl: null,
  glCanvas: null,
  segDone: false,
  alignments: null,
  canon: null,
  C: 1024,
  worker: null,
  dto: null,
  workerReady: false,
  overrides: {},
  angleGate: 122,
  persistenceGate: 0.5,
  fill: '#b3382c',
  selFeatureId: null,
  report: null,
  reportTried: false,
  toast: null,
  latestReq: 0,
};

let toastTimer: number | undefined;
export function toast(msg: string): void {
  state.toast = msg;
  emit();
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => { state.toast = null; emit(); }, 2600);
}

type Listener = () => void;
const listeners = new Set<Listener>();
export function subscribe(fn: Listener): () => void { listeners.add(fn); return () => listeners.delete(fn); }
export function emit(): void { for (const l of listeners) l(); }

export function go(route: Route): void {
  state.route = route;
  if (location.hash !== `#/${route}`) location.hash = `#/${route}`;
  emit();
}

const tick = (ms = 30) => new Promise(r => setTimeout(r, ms));

export function rgbaThumb(rgba: Uint8ClampedArray, w: number, h: number, size = 180): string {
  const src = document.createElement('canvas');
  src.width = w; src.height = h;
  const sctx = src.getContext('2d')!;
  sctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
  const dst = document.createElement('canvas');
  dst.width = size; dst.height = size;
  const dctx = dst.getContext('2d')!;
  dctx.drawImage(src, 0, 0, size, size);
  return dst.toDataURL('image/jpeg', 0.82);
}

export async function loadFiles(fileList: FileList | File[]): Promise<void> {
  const files = Array.from(fileList).filter(f => f.type.startsWith('image/'));
  if (!files.length) { toast('请选择图片文件'); return; }
  state.busy = `读取 ${files.length} 张照片…`; state.busyPct = 0; state.error = null; emit();
  try {
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      const bmp = await createImageBitmap(f);
      const maxD = 1600;
      let w = bmp.width, h = bmp.height;
      if (Math.max(w, h) > maxD) { const q = maxD / Math.max(w, h); w = Math.round(w * q); h = Math.round(h * q); }
      const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
      const ctx = cv.getContext('2d', { willReadFrequently: true })!;
      ctx.drawImage(bmp, 0, 0, w, h);
      const img = ctx.getImageData(0, 0, w, h);
      const id = `file-${Date.now()}-${i}`;
      state.photos.push({ id, name: f.name, w, h, rgba: img.data, thumb: rgbaThumb(img.data, w, h), source: 'file' });
      bmp.close();
      state.busyPct = (i + 1) / files.length; emit();
      await tick(10);
    }
    resetPipeline();
    toast(`已导入 ${files.length} 张照片`);
  } catch (e) {
    state.error = '图片读取失败: ' + String(e);
  } finally {
    state.busy = null; emit();
  }
}

export async function generateSynth(): Promise<void> {
  const seal = state.seals.find(s => s.id === state.selectedSealId) ?? state.seals[0];
  state.busy = `合成「${seal.name}」${state.count} 张钤印照片…`; state.busyPct = 0; state.error = null; emit();
  try {
    await tick(20);
    const ds = synthesizeDataset(seal, state.pasteId, state.paperId, state.count, 20261203, { photoP: 1400, renderR: 1100 });
    const photos: Photo[] = [];
    for (let i = 0; i < ds.photos.length; i++) {
      const p = ds.photos[i].photo;
      photos.push({
        id: p.id, name: p.name, w: p.width, h: p.height, rgba: p.data as Uint8ClampedArray,
        thumb: rgbaThumb(p.data as Uint8ClampedArray, p.width, p.height), source: 'synth',
      });
      state.busyPct = (i + 1) / ds.photos.length; emit(); await tick(5);
    }
    state.photos = photos;
    state.truthSeal = seal;
    state.sizeMm = seal.widthMm;
    resetPipeline();
    toast(`已合成 ${photos.length} 张带真值样张（${seal.name}）`);
  } catch (e) {
    state.error = '合成失败: ' + String(e);
  } finally {
    state.busy = null; emit();
  }
}

function resetPipeline(): void {
  if (state.gl) { try { state.gl.dispose(); } catch { /* noop */ } }
  state.gl = null; state.glCanvas = null;
  state.segDone = false; state.alignments = null; state.canon = null;
  state.dto = null; state.workerReady = false; state.overrides = {};
  if (state.worker) { state.worker.terminate(); state.worker = null; }
}

export function removePhoto(id: string): void {
  state.photos = state.photos.filter(p => p.id !== id);
  resetPipeline();
  emit();
}

export async function runSegmentation(): Promise<void> {
  if (!state.photos.length) { toast('请先导入或合成照片'); return; }
  state.busy = 'WebGL2 印面分割中…'; state.busyPct = 0; state.error = null; emit();
  try {
    await tick(40);
    const canvas = document.createElement('canvas');
    state.glCanvas = canvas;
    const gl = new GlSealPipeline(canvas);
    state.gl = gl;
    for (let i = 0; i < state.photos.length; i++) {
      const p = state.photos[i];
      const stats = computeColorStats(p.rgba, p.w, p.h);
      gl.segment(p.id, p.rgba, p.w, p.h, stats, 1400);
      state.busyPct = (i + 1) / state.photos.length; emit();
      await tick(10);
    }
    state.segDone = true;
    toast('分割完成，可进入印面对正');
  } catch (e) {
    state.error = 'WebGL2 分割失败（需要支持 WebGL2 的浏览器）: ' + String(e);
  } finally {
    state.busy = null; emit();
  }
}

export async function runAlignment(): Promise<void> {
  if (!state.gl || !state.segDone) { toast('请先完成分割'); return; }
  state.busy = 'WebGL2 多图对正与共识融合…'; state.busyPct = 0.3; state.error = null; emit();
  try {
    await tick(40);
    const aligns = state.gl.alignAll();
    state.alignments = aligns;
    state.busyPct = 0.7; emit(); await tick(20);
    const C = state.C;
    const canon: Uint8Array[] = [];
    for (let i = 0; i < state.photos.length; i++) {
      canon.push(state.gl.warpCanonical(i, aligns[i].T, C));
      state.busyPct = 0.7 + 0.3 * (i + 1) / state.photos.length; emit();
      await tick(5);
    }
    state.canon = canon;
    state.busyPct = 1;
    toast(`对正完成（${aligns.length} 张，平均 IoU ${(aligns.reduce((s, a) => s + a.iou, 0) / aligns.length * 100).toFixed(0)}%）`);
  } catch (e) {
    state.error = '对正失败: ' + String(e);
  } finally {
    state.busy = null; emit();
  }
}

export function ensureWorker(): Worker {
  if (state.worker) return state.worker;
  const w = new Worker(new URL('../worker/pipeline.worker.ts', import.meta.url), { type: 'module' });
  w.onmessage = (ev: MessageEvent<WorkerResultDTO | { type: 'error'; message: string }>) => {
    const msg = ev.data as WorkerResultDTO;
    if ((msg as any).type === 'error') { state.error = (msg as any).message; emit(); return; }
    if (msg.type === 'result') {
      if (msg.reqId != null && msg.reqId !== state.latestReq) return;
      state.dto = msg; state.workerReady = true;
      emit();
    }
  };
  w.onerror = (e) => { state.error = 'Worker 错误: ' + (e.message || String(e)); emit(); };
  state.worker = w;
  return w;
}

export function workerInit(): void {
  if (!state.canon) { toast('请先完成对正'); return; }
  const w = ensureWorker();
  state.error = null;
  w.postMessage({
    type: 'init',
    C: state.C,
    sizeMmW: state.sizeMm,
    sizeMmH: state.sizeMm,
    fill: state.fill,
    photos: state.canon.map((prob, i) => ({ id: state.photos[i].id, prob })),
  });
}

export function workerUpdate(patch: Partial<{ overrides: Record<string, Decision>; angleGate: number; persistenceGate: number; fill: string }>): void {
  if (!state.worker || !state.dto) return;
  Object.assign(state, patch);
  const reqId = ++state.latestReq;
  state.worker.postMessage({
    type: 'update', reqId,
    overrides: state.overrides,
    angleGate: state.angleGate,
    persistenceGate: state.persistenceGate,
    fill: state.fill,
  });
}

export function setFeatureDecision(f: KnifeFeature, dec: Decision): void {
  state.overrides = { ...state.overrides, [f.id]: dec };
  state.selFeatureId = f.id;
  workerUpdate({});
}

export async function fetchReport(): Promise<void> {
  if (state.reportTried) return;
  state.reportTried = true;
  try {
    const res = await fetch(`${import.meta.env.BASE_URL}benchmark-report.json`);
    if (res.ok) state.report = await res.json();
  } catch { /* 报告可选 */ }
  emit();
}

export function downloadText(filename: string, text: string, mime = 'text/plain'): void {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export async function exportPng(svg: string, wMm: number, hMm: number, pxPerMm = 48): Promise<void> {
  const w = Math.round(wMm * pxPerMm), h = Math.round(hMm * pxPerMm);
  const svg64 = btoa(unescape(encodeURIComponent(svg)));
  const img = new Image();
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve(); img.onerror = reject;
    img.src = `data:image/svg+xml;base64,${svg64}`;
  });
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d')!;
  ctx.fillStyle = '#fffdf7'; ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0, w, h);
  cv.toBlob(blob => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `yinbian-seal-${w}x${h}.png`; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }, 'image/png');
}

// 供 puppeteer / 控制台自检
(window as any).__YINBIAN__ = { state, subscribe, go, generateSynth, runSegmentation, runAlignment, workerInit };
