// 真值评测: 输出矢量 vs 合成真值印面。
// 先做一次全局相似配准 (消除管线规范帧与设计帧之间任意的朝向/缩放约定),
// 再用栅格距离变换计算双向平均/95 分位偏差 (mm), 以及缺口保留率/尖角保留率/虚斑误留率/节点压缩率。
import type { PipelineResult, SealTruth, ArtifactEvent, MetricReport, Pt, Affine } from './types';
import { applyAffine } from './geometry';
import { rasterizeSeal } from './synth/texture';
import { tracePixelContours } from './vector/contour';
import { detectCorners } from './vector/corners';

const clamp = (v: number, a: number, b: number) => v < a ? a : v > b ? b : v;

/** 真值印面轮廓 (高分辨率栅格 -> 追踪 -> mm) */
export function truthContoursMm(seal: SealTruth, RT = 2048): Pt[][] {
  return truthPixelLoops(seal, RT).map(l => {
    const sx = seal.widthMm / RT, sy = seal.heightMm / RT;
    return l.map(([x, y]) => [x * sx, y * sy] as Pt);
  });
}

/** 真值印面的 RT 像素坐标环 (供像素尺度的尖角检测) */
export function truthPixelLoops(seal: SealTruth, RT = 2048): Pt[][] {
  const cov = rasterizeSeal(seal, RT, 2);
  const mask = new Uint8Array(RT * RT);
  for (let i = 0; i < cov.length; i++) mask[i] = cov[i] > 0.5 ? 1 : 0;
  return tracePixelContours(mask, RT, RT).map(l => l.pts);
}

/** 真值尖角 (mm 坐标 + 夹角), 在像素环上检测后换算。
 *  用较严格的参数只取"主设计转折"(90° 字口/框角、深缺口尖), 避开光栅阶梯与缺口口部小折。 */
export function truthCornersMm(seal: SealTruth, RT = 2048): Array<{ xMm: number; yMm: number; angleDeg: number }> {
  const sx = seal.widthMm / RT, sy = seal.heightMm / RT;
  const out: Array<{ xMm: number; yMm: number; angleDeg: number }> = [];
  for (const loop of truthPixelLoops(seal, RT)) {
    for (const c of detectCorners(loop, 108, [8, 14, 22], 12)) {
      out.push({ xMm: c.point[0] * sx, yMm: c.point[1] * sy, angleDeg: c.angleDeg });
    }
  }
  return out;
}

/** 密集折线采样点 (所有输出路径) */
function outputSamplesMm(result: PipelineResult): Pt[] {
  const out: Pt[] = [];
  for (const p of result.paths) for (const q of p.samples) out.push(q);
  return out;
}

function centroid(pts: Pt[]): Pt {
  let x = 0, y = 0;
  for (const p of pts) { x += p[0]; y += p[1]; }
  return [x / pts.length, y / pts.length];
}
function rmsRadius(pts: Pt[], c: Pt): number {
  let s = 0;
  for (const p of pts) s += (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2;
  return Math.sqrt(s / pts.length) || 1;
}

/** 空间网格最近点距离 (用于配准评分) */
class PointGrid {
  cell: number;
  map = new Map<string, Pt[]>();
  constructor(pts: Pt[], cell = 0.1) {
    this.cell = cell;
    for (const p of pts) {
      const k = `${(p[0] / cell) | 0},${(p[1] / cell) | 0}`;
      let arr = this.map.get(k);
      if (!arr) { arr = []; this.map.set(k, arr); }
      arr.push(p);
    }
  }
  nearestDist(p: Pt, maxR = 0.6): number {
    const cx = (p[0] / this.cell) | 0, cy = (p[1] / this.cell) | 0;
    let best = maxR;
    const rad = Math.ceil(maxR / this.cell);
    for (let gy = cy - rad; gy <= cy + rad; gy++) {
      for (let gx = cx - rad; gx <= cx + rad; gx++) {
        const arr = this.map.get(`${gx},${gy}`);
        if (!arr) continue;
        for (const q of arr) {
          const d = Math.hypot(q[0] - p[0], q[1] - p[1]);
          if (d < best) best = d;
        }
      }
    }
    return best;
  }
}

/** 基于真值轮廓距离变换的最佳相似配准 (outputMm -> truthMm)。
 *  粗网格 (全朝向×尺度) + 多起点坐标下降 (theta/scale/tx/ty 逐步缩步),
 *  不依赖密度加权质心, 避免不同环采样密度导致的枢轴偏差。 */
export function fitSimilarity(outPts: Pt[], truLoops: Pt[][], wMm: number, hMm: number): Affine {
  const EG = 1400;
  const cell = Math.max(wMm, hMm) / EG;
  const tMask = new Uint8Array(EG * EG);
  for (const loop of truLoops) drawSegments(tMask, EG, wMm, hMm, loop, true);
  const dt = chamferDT(tMask, EG);
  const oc = centroid(outPts);
  const tc = centroid(truLoops.flat());
  const sample = outPts.length > 2000 ? outPts.filter((_, i) => i % Math.ceil(outPts.length / 2000) === 0) : outPts;

  // 参数化变换: 先把输出质心 oc 映射到真值质心 tc, 再绕 (tc) 旋转/缩放, 最后加平移 (tx,ty)
  const scoreParams = (thetaDeg: number, scale: number, tx: number, ty: number): number => {
    const th = thetaDeg * Math.PI / 180, cs = Math.cos(th), sn = Math.sin(th);
    let sum = 0;
    for (const p of sample) {
      const dx = p[0] - oc[0], dy = p[1] - oc[1];
      const x = tc[0] + tx + scale * (cs * dx - sn * dy);
      const y = tc[1] + ty + scale * (sn * dx + cs * dy);
      const gx = x / cell, gy = y / cell;
      if (gx < 0 || gy < 0 || gx >= EG - 1 || gy >= EG - 1) { sum += 1.0; continue; }
      const ix = gx | 0, iy = gy | 0, fx = gx - ix, fy = gy - iy;
      const dCell =
        dt[iy * EG + ix] * (1 - fx) * (1 - fy) +
        dt[iy * EG + ix + 1] * fx * (1 - fy) +
        dt[(iy + 1) * EG + ix] * (1 - fx) * fy +
        dt[(iy + 1) * EG + ix + 1] * fx * fy;
      sum += dCell * cell;
    }
    return sum / sample.length;
  };

  // 粗搜: theta 6° 步长, scale 0.95..1.05; 记录最优若干起点
  const coarse: Array<{ th: number; sc: number; v: number }> = [];
  for (let th = 0; th < 360; th += 4) {
    for (let sc = 0.95; sc <= 1.0501; sc += 0.025) {
      coarse.push({ th, sc, v: scoreParams(th, sc, 0, 0) });
    }
  }
  coarse.sort((a, b) => a.v - b.v);
  const starts = coarse.slice(0, 4);

  let best = { th: 0, sc: 1, tx: 0, ty: 0, v: Infinity };
  const descend = (start: { th: number; sc: number }) => {
    let cur = { th: start.th, sc: start.sc, tx: 0, ty: 0 };
    let curV = scoreParams(cur.th, cur.sc, cur.tx, cur.ty);
    const schedules = [
      { dTh: 1.0, dSc: 0.01, dT: 0.25 },
      { dTh: 0.25, dSc: 0.003, dT: 0.08 },
      { dTh: 0.06, dSc: 0.001, dT: 0.02 },
    ];
    for (const sch of schedules) {
      let improved = true, guard = 0;
      while (improved && guard++ < 12) {
        improved = false;
        const trials: Array<[keyof typeof cur, number]> = [
          ['th', cur.th - sch.dTh], ['th', cur.th + sch.dTh],
          ['sc', cur.sc * (1 - sch.dSc)], ['sc', cur.sc * (1 + sch.dSc)],
          ['tx', cur.tx - sch.dT], ['tx', cur.tx + sch.dT],
          ['ty', cur.ty - sch.dT], ['ty', cur.ty + sch.dT],
        ];
        for (const [key, val] of trials) {
          const cand = { ...cur, [key]: val };
          const v = scoreParams(cand.th, cand.sc, cand.tx, cand.ty);
          if (v < curV - 1e-5) { cur = cand; curV = v; improved = true; }
        }
      }
    }
    if (curV < best.v) best = { ...cur, v: curV };
  };
  for (const s of starts) descend(s);

  const th = best.th * Math.PI / 180, cs = Math.cos(th), sn = Math.sin(th);
  // 由参数化反解 Affine: S(p) = tc + t + L(p - oc), L = sc R
  return {
    a: best.sc * cs, b: -best.sc * sn,
    c: tc[0] + best.tx - best.sc * (cs * oc[0] - sn * oc[1]),
    d: best.sc * sn, e: best.sc * cs,
    f: tc[1] + best.ty - best.sc * (sn * oc[0] + cs * oc[1]),
  };
}

/** 在栅格上画折线 */
function drawSegments(mask: Uint8Array, EG: number, wMm: number, hMm: number, pts: Pt[], closed: boolean): void {
  const cx = EG / wMm, cy = EG / hMm; // mm -> grid
  const n = pts.length;
  const count = closed ? n : n - 1;
  for (let i = 0; i < count; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    let x0 = a[0] * cx, y0 = a[1] * cy, x1 = b[0] * cx, y1 = b[1] * cy;
    const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0)));
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const x = Math.round(x0 + (x1 - x0) * t), y = Math.round(y0 + (y1 - y0) * t);
      if (x >= 0 && y >= 0 && x < EG && y < EG) mask[y * EG + x] = 1;
    }
  }
}

/** 倒角距离变换 (3-4 权重两遍) */
function chamferDT(mask: Uint8Array, EG: number): Float32Array {
  const INF = 1e9;
  const d = new Float32Array(EG * EG).fill(INF);
  for (let i = 0; i < mask.length; i++) if (mask[i]) d[i] = 0;
  const W1 = 1, W2 = Math.SQRT2;
  for (let y = 0; y < EG; y++) {
    for (let x = 0; x < EG; x++) {
      const i = y * EG + x;
      let v = d[i];
      if (x > 0) v = Math.min(v, d[i - 1] + W1);
      if (y > 0) {
        v = Math.min(v, d[i - EG] + W1);
        if (x > 0) v = Math.min(v, d[i - EG - 1] + W2);
        if (x < EG - 1) v = Math.min(v, d[i - EG + 1] + W2);
      }
      d[i] = v;
    }
  }
  for (let y = EG - 1; y >= 0; y--) {
    for (let x = EG - 1; x >= 0; x--) {
      const i = y * EG + x;
      let v = d[i];
      if (x < EG - 1) v = Math.min(v, d[i + 1] + W1);
      if (y < EG - 1) {
        v = Math.min(v, d[i + EG] + W1);
        if (x < EG - 1) v = Math.min(v, d[i + EG + 1] + W2);
        if (x > 0) v = Math.min(v, d[i + EG - 1] + W2);
      }
      d[i] = v;
    }
  }
  return d;
}

function statsFrom(values: number[]): { avg: number; p95: number; max: number } {
  if (!values.length) return { avg: 99, p95: 99, max: 99 };
  values.sort((a, b) => a - b);
  const avg = values.reduce((s, v) => s + v, 0) / values.length;
  const p95 = values[Math.min(values.length - 1, Math.floor(0.95 * values.length))];
  return { avg, p95, max: values[values.length - 1] };
}

export interface Evaluation {
  report: MetricReport;
  align: Affine;
  transformedOutputSamples: Pt[];
  truthLoopsMm: Pt[][];
}

export function evaluate(
  result: PipelineResult,
  seal: SealTruth,
  artifacts: ArtifactEvent[],
  meta: { pasteId: string; paperId: string; photoCount: number },
): Evaluation {
  const wMm = seal.widthMm, hMm = seal.heightMm;
  const truLoops = truthContoursMm(seal);
  const truPts = truLoops.flat();
  // 真值尖角直接从高分辨率真值像素轮廓检测 (笔画相交形成的转折), 再换算到 mm
  const truthCorners = truthCornersMm(seal);
  const outPts = outputSamplesMm(result);

  // 全局相似配准 output -> truth (DT 优化)
  const align = fitSimilarity(outPts, truLoops, wMm, hMm);
  const outAligned = outPts.map(p => applyAffine(align, p[0], p[1]));

  // 栅格双向偏差
  const EG = 1700;
  const cellMm = Math.max(wMm, hMm) / EG;
  const tMask = new Uint8Array(EG * EG);
  const oMask = new Uint8Array(EG * EG);
  for (const loop of truLoops) drawSegments(tMask, EG, wMm, hMm, loop, true);
  // 输出按路径环绘制 (samples 是密集折线, 直接连)
  for (const p of result.paths) {
    const transformed = p.samples.map(q => applyAffine(align, q[0], q[1]));
    drawSegments(oMask, EG, wMm, hMm, transformed, false);
  }
  const dtT = chamferDT(tMask, EG);
  const dtO = chamferDT(oMask, EG);
  const dOut: number[] = [], dTru: number[] = [];
  for (let i = 0; i < EG * EG; i++) {
    if (oMask[i]) dOut.push(dtT[i] * cellMm);
    if (tMask[i]) dTru.push(dtO[i] * cellMm);
  }
  const sOut = statsFrom(dOut), sTru = statsFrom(dTru);
  const avgDev = (sOut.avg + sTru.avg) / 2;
  const p95 = Math.max(sOut.p95, sTru.p95);
  const maxDev = Math.max(sOut.max, sTru.max);

  // ---- 缺口保留率 ----
  const gridOut = new PointGrid(outAligned, 0.06);
  let notchKept = 0;
  const notchDetail: Array<{ id: string; kept: boolean; reason: string }> = [];
  for (const n of seal.notches) {
    const apex: Pt = [n.apexXMm, n.apexYMm];
    const near = gridOut.nearestDist(apex, 0.3);
    // 输出在缺口窗口内沿法向的最大侵入深度
    const m1 = n.mouth1Mm, m2 = n.mouth2Mm;
    const tx = m2[0] - m1[0], ty = m2[1] - m1[1];
    const tl = Math.hypot(tx, ty) || 1;
    const tU: Pt = [tx / tl, ty / tl];
    const mx = (m1[0] + m2[0]) / 2, my = (m1[1] + m2[1]) / 2;
    let nU: Pt = [n.apexXMm - mx, n.apexYMm - my];
    const nl = Math.hypot(nU[0], nU[1]) || 1; nU = [nU[0] / nl, nU[1] / nl];
    let maxDepth = -99;
    const win = n.widthMm * 0.75 + 0.08;
    for (const q of outAligned) {
      const dx = q[0] - mx, dy = q[1] - my;
      const along = dx * tU[0] + dy * tU[1];
      if (Math.abs(along) > win) continue;
      const dep = dx * nU[0] + dy * nU[1];
      if (dep > maxDepth) maxDepth = dep;
    }
    const locTol = Math.max(0.12, n.widthMm * 0.55);
    const kept = near <= locTol && maxDepth >= n.depthMm * 0.45;
    if (kept) notchKept++;
    notchDetail.push({ id: n.id, kept, reason: `near=${near.toFixed(3)} locTol=${locTol.toFixed(3)} depthOut=${maxDepth.toFixed(3)} depthTruth=${n.depthMm.toFixed(3)}` });
  }
  const notchRetention = seal.notches.length ? notchKept / seal.notches.length : 1;

  // ---- 尖角保留率 (沿输出曲线按弧长窗估计转角, 检验 90° 转折没有被拟合成圆角) ----
  const outPathAligned: Pt[][] = result.paths.map(p => p.samples.map(q => applyAffine(align, q[0], q[1]) as Pt));
  let cornerKept = 0;
  for (const c of truthCorners) {
    const c0: Pt = [c.xMm, c.yMm];
    let bestPath = -1, bestIdx = -1, bd = Infinity;
    outPathAligned.forEach((arr, pi) => {
      for (let i = 0; i < arr.length; i++) {
        const d = Math.hypot(arr[i][0] - c0[0], arr[i][1] - c0[1]);
        if (d < bd) { bd = d; bestPath = pi; bestIdx = i; }
      }
    });
    if (bd > 0.22 || bestPath < 0) continue;
    const arr = outPathAligned[bestPath];
    // 沿弧长向两侧各取 ~0.12mm 的点
    const windowMm = 0.12;
    let iA = bestIdx, acc = 0;
    while (iA > 0 && acc < windowMm) { acc += Math.hypot(arr[iA][0] - arr[iA - 1][0], arr[iA][1] - arr[iA - 1][1]); iA--; }
    let iB = bestIdx, accB = 0;
    while (iB < arr.length - 1 && accB < windowMm) { accB += Math.hypot(arr[iB][0] - arr[iB + 1][0], arr[iB][1] - arr[iB + 1][1]); iB++; }
    if (iA === bestIdx || iB === bestIdx) continue;
    const ang = angleAt(arr[iA], arr[bestIdx], arr[iB]);
    if (ang <= c.angleDeg + 35 && ang <= 150) cornerKept++;
  }
  const cornerRetention = truthCorners.length ? cornerKept / truthCorners.length : 1;

  // ---- 虚斑误留率: 边缘类 artifact 区域内是否有未匹配真值缺口的保留刀味特征 ----
  const keptNotchFeatures = result.features.filter(f => f.kind === 'notch' && f.decision === 'keep');
  const keptFeatAligned = keptNotchFeatures.map(f => ({ f, p: applyAffine(align, f.xMm, f.yMm) as Pt }));
  const truthApexes = seal.notches.map(n => [n.apexXMm, n.apexYMm] as Pt);
  const edgeArtifacts = artifacts.filter(a => a.edgeAdjacent);
  let falseKept = 0;
  const leakDetail: string[] = [];
  for (const a of edgeArtifacts) {
    const zone: Pt = [a.xMm, a.yMm];
    let leaked = false;
    for (const { f, p } of keptFeatAligned) {
      const dArt = Math.hypot(p[0] - zone[0], p[1] - zone[1]);
      if (dArt > a.radiusMm + 0.25) continue;
      const matchedTruth = truthApexes.some(t => Math.hypot(p[0] - t[0], p[1] - t[1]) <= 0.25);
      if (!matchedTruth) { leaked = true; break; }
    }
    if (leaked) { falseKept++; leakDetail.push(a.id); }
  }
  const artifactFalseRate = edgeArtifacts.length ? falseKept / edgeArtifacts.length : 0;

  // ---- 节点压缩 ----
  const nodeReduction = result.nodeStats.reductionRatio;

  const failures: string[] = [];
  if (avgDev > 0.05) failures.push(`平均偏差 ${avgDev.toFixed(3)}mm > 0.05`);
  if (notchRetention < 0.95) failures.push(`缺口保留率 ${(notchRetention * 100).toFixed(1)}% < 95%`);
  if (artifactFalseRate > 0.05) failures.push(`虚斑误留率 ${(artifactFalseRate * 100).toFixed(1)}% > 5%`);
  if (nodeReduction < 0.9) failures.push(`节点压缩 ${(nodeReduction * 100).toFixed(1)}% < 90%`);

  const report: MetricReport = {
    sealId: seal.id, sealName: seal.name, mode: seal.mode,
    pasteId: meta.pasteId, paperId: meta.paperId, photoCount: meta.photoCount,
    avgDeviationMm: avgDev, p95DeviationMm: p95, maxDeviationMm: maxDev,
    notchTotal: seal.notches.length, notchRetained: notchKept, notchRetention,
    cornerTotal: truthCorners.length, cornerKept, cornerRetention,
    artifactEdgeTotal: edgeArtifacts.length, artifactFalseKept: falseKept, artifactFalseRate,
    pixelTraceNodes: result.nodeStats.pixelTraceNodes,
    exportedAnchorNodes: result.nodeStats.exportedAnchorNodes,
    nodeReduction,
    passed: failures.length === 0,
    failures,
  };
  return { report, align, transformedOutputSamples: outAligned, truthLoopsMm: truLoops };
}

function angleAt(a: Pt, b: Pt, c: Pt): number {
  const v1: Pt = [a[0] - b[0], a[1] - b[1]], v2: Pt = [c[0] - b[0], c[1] - b[1]];
  const l1 = Math.hypot(v1[0], v1[1]), l2 = Math.hypot(v2[0], v2[1]);
  if (l1 < 1e-6 || l2 < 1e-6) return 180;
  let cs = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2);
  cs = clamp(cs, -1, 1);
  return Math.acos(cs) * 180 / Math.PI;
}
