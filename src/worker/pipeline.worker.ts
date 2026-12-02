// Web Worker: 刀味/虚斑判别 + 曲线拟合 (重 CPU 部分, 不阻塞 UI)。
// 主线程把 WebGL2 对正后的 C×C 概率蒙版 (Uint8) 传入; Worker 内转 Float32,
// 用与 Node 评测完全相同的 SealAnalyzer 完成融合/判别/修复/Bezier 拟合, 回传可渲染 DTO。
import { SealAnalyzer } from '../core/knife/analyze';
import type { KnifeFeature, PipelineResult, Pt } from '../core/types';

export interface WorkerPhoto { id: string; prob: Uint8Array; }
export interface WorkerInit {
  type: 'init';
  C: number;
  sizeMmW: number;
  sizeMmH: number;
  photos: WorkerPhoto[];
  fill?: string;
}
export interface WorkerUpdate {
  type: 'update';
  overrides?: Record<string, 'keep' | 'remove'>;
  angleGate?: number;
  persistenceGate?: number;
  fill?: string;
  reqId?: number;
}
export type WorkerIn = WorkerInit | WorkerUpdate;

export interface PathMeta { id: string; role: 'outer' | 'inner'; anchorCount: number; corners: Pt[]; }
export interface WorkerResultDTO {
  type: 'result';
  reqId?: number;
  svg: string;
  features: KnifeFeature[];
  nodeStats: PipelineResult['nodeStats'];
  mode: 'zhu' | 'bai' | 'unknown';
  sizeMmW: number;
  sizeMmH: number;
  pathMeta: PathMeta[];
}

let analyzer: SealAnalyzer | null = null;
let baseOpts: { C: number; sizeMmW: number; sizeMmH: number; fill: string };

function toDTO(res: PipelineResult, reqId?: number): WorkerResultDTO {
  return {
    type: 'result',
    reqId,
    svg: res.svg,
    features: res.features,
    nodeStats: res.nodeStats,
    mode: res.mode,
    sizeMmW: res.sealMm.w,
    sizeMmH: res.sealMm.h,
    pathMeta: res.paths.map(p => ({ id: p.id, role: p.role, anchorCount: p.anchorCount, corners: p.corners })),
  };
}

self.onmessage = (ev: MessageEvent<WorkerIn>) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      baseOpts = { C: msg.C, sizeMmW: msg.sizeMmW, sizeMmH: msg.sizeMmH, fill: msg.fill ?? '#b3382c' };
      const aligned = msg.photos.map(p => {
        const f = new Float32Array(p.prob.length);
        for (let i = 0; i < f.length; i++) f[i] = p.prob[i] / 255;
        return { photoId: p.id, prob: f };
      });
      analyzer = new SealAnalyzer(aligned, {
        C: baseOpts.C,
        sizeMmW: baseOpts.sizeMmW,
        sizeMmH: baseOpts.sizeMmH,
        fill: baseOpts.fill,
      });
      const res = analyzer.render();
      (self as unknown as Worker).postMessage(toDTO(res));
    } else if (msg.type === 'update' && analyzer) {
      if (msg.overrides) analyzer.opts.overrides = msg.overrides;
      if (msg.angleGate != null) analyzer.opts.angleGate = msg.angleGate;
      if (msg.persistenceGate != null) analyzer.opts.persistenceGate = msg.persistenceGate;
      if (msg.fill) { analyzer.opts.fill = msg.fill; }
      const res = analyzer.render();
      (self as unknown as Worker).postMessage(toDTO(res, msg.reqId));
    }
  } catch (err) {
    (self as unknown as Worker).postMessage({ type: 'error', message: String(err && (err as Error).stack || err) });
  }
};
