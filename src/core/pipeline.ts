// CPU 全流程编排 (Node 评测用; 浏览器中分割/对正由 WebGL2 完成, 判别+拟合同样调用 analyzeSeal)。
import type { PhotoInput, PipelineResult, AlignedMask } from './types';
import { segmentPhoto } from './segment/segment';
import { alignPhotos, warpAllCanonical } from './align/align';
import { analyzeSeal, type AnalyzeOptions } from './knife/analyze';

export interface CpuPipelineOptions extends Omit<AnalyzeOptions, 'C' | 'sizeMmW' | 'sizeMmH'> {
  C?: number;
  sizeMmW: number;
  sizeMmH: number;
  maxSegDim?: number;
  /** 只使用前 K 张 (2 张条件) */
  limitPhotos?: number;
}

export interface CpuPipelineOutput extends PipelineResult {
  segmentationIoU?: number[];
  alignIou: number[];
}

export function runCpuPipeline(photos: PhotoInput[], opts: CpuPipelineOptions): CpuPipelineOutput {
  const t0 = performance.now();
  const C = opts.C ?? 1024;
  const list = opts.limitPhotos ? photos.slice(0, opts.limitPhotos) : photos;
  const timing: Record<string, number> = {};

  const tSeg = performance.now();
  const segs = list.map(p => segmentPhoto(p, opts.maxSegDim ?? 1500));
  timing.segmentMs = performance.now() - tSeg;

  const tAlign = performance.now();
  const alignIn = segs.map(s => ({ id: /* photo id */ '', prob: s.prob, width: s.width, height: s.height }));
  // 保留 photo id
  alignIn.forEach((a, i) => { a.id = list[i].id; });
  const aligned = alignPhotos(alignIn, C);
  timing.alignMs = performance.now() - tAlign;

  const tWarp = performance.now();
  const canonProbs = warpAllCanonical(alignIn, aligned.results, C);
  const alignedMasks: AlignedMask[] = canonProbs.map((prob, i) => ({ photoId: list[i].id, prob }));
  timing.warpMs = performance.now() - tWarp;

  const tAnalyze = performance.now();
  const result = analyzeSeal(alignedMasks, {
    C,
    sizeMmW: opts.sizeMmW,
    sizeMmH: opts.sizeMmH,
    modeOverride: opts.modeOverride,
    persistenceGate: opts.persistenceGate,
    angleGate: opts.angleGate,
    fitTolPx: opts.fitTolPx,
    overrides: opts.overrides,
    fill: opts.fill,
  });
  timing.analyzeMs = performance.now() - tAnalyze;
  timing.totalMs = performance.now() - t0;
  result.timingMs = timing;

  return { ...result, alignIou: aligned.results.map(r => r.iou) };
}
