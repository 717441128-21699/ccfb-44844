// 刀味 / 虚斑判别 + 矢量拟合核心 (纯 TS, 可在 Web Worker 与 Node 评测中同构运行)。
//
// 判别原理:
//  - 刀刻残破/转折在每一张照片的同一规范位置出现 -> 跨照片重现率高, 切边直、尖角锐、颗粒低;
//  - 印泥不匀/纸纤维造成的虚斑/毛边每张不同 -> 中位数融合后消失或重现率低, 形态圆整/颗粒粗;
//  - 只有 1~2 张时重现率证据弱 -> 改用虚斑的颗粒形状 (直边度/尖角逐点/微粗糙) 判定。
import type { AlignedMask, KnifeFeature, FittedPath, PipelineResult, Pt } from '../types';
import { tracePixelContours, type ContourLoop } from '../vector/contour';
import { detectCorners } from '../vector/corners';
import { fitLoop, buildSvgDocument } from '../vector/bezier';
import { connectedComponents } from '../imageutil';

export interface AnalyzeOptions {
  C: number;
  sizeMmW: number;
  sizeMmH: number;
  modeOverride?: 'auto' | 'zhu' | 'bai';
  /** 重现率保留门限 (默认按照片数自适应) */
  persistenceGate?: number;
  /** 尖角检测角度门限 (度) */
  angleGate?: number;
  /** 拟合像素容差 */
  fitTolPx?: number;
  /** 特征决策覆盖 (UI 手动 toggle) */
  overrides?: Record<string, 'keep' | 'remove'>;
  /** SVG 填充色 */
  fill?: string;
}

export function sampleProb(p: Float32Array, x: number, y: number): number {
  const C = Math.round(Math.sqrt(p.length));
  if (x < 0) x = 0; if (y < 0) y = 0;
  if (x > C - 1.001) x = C - 1.001; if (y > C - 1.001) y = C - 1.001;
  const x0 = x | 0, y0 = y | 0;
  const tx = x - x0, ty = y - y0;
  const v00 = p[y0 * C + x0], v10 = p[y0 * C + x0 + 1];
  const v01 = p[(y0 + 1) * C + x0], v11 = p[(y0 + 1) * C + x0 + 1];
  return v00 * (1 - tx) * (1 - ty) + v10 * tx * (1 - ty) + v01 * (1 - tx) * ty + v11 * tx * ty;
}

/** 多图中位数融合 (N=2 时为均值), 得到稳定印面概率 */
export function fuseMedian(aligned: AlignedMask[], C: number): Float32Array {
  const n = aligned.length;
  const out = new Float32Array(C * C);
  if (n === 1) return aligned[0].prob.slice();
  const tmp = new Float32Array(n);
  for (let i = 0; i < C * C; i++) {
    for (let k = 0; k < n; k++) tmp[k] = aligned[k].prob[i];
    tmp.sort();
    out[i] = n % 2 ? tmp[(n - 1) >> 1] : (tmp[n / 2 - 1] + tmp[n / 2]) / 2;
  }
  return out;
}

interface RawNotch {
  feature: KnifeFeature;
  loopIndex: number;
  anchorIndex: number; // 在原始环 pts 中的下标
  win: number;         // 跨度半宽 (点)
  apex: Pt;
  kept: boolean;
}

interface RawHole {
  feature: KnifeFeature;
  loopIndex: number;
  kept: boolean;
}

const MIN_COMP_AREA = 42;     // 小于此面积的前景碎点 (C²) 视为颗粒噪声
const BIG_HOLE_AREA = 260;    // 大于此面积的内孔才可能是字口/框内口

function median(values: number[]): number {
  const s = values.slice().sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) >> 1] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
}

export class SealAnalyzer {
  C: number;
  /** 相对 C=1024 的像素尺度 (所有像素窗口随规范分辨率缩放) */
  rs: number;
  opts: Required<Omit<AnalyzeOptions, 'overrides' | 'modeOverride' | 'fill'>> & {
    modeOverride: 'auto' | 'zhu' | 'bai'; overrides: Record<string, 'keep' | 'remove'>; fill: string;
  };
  fused: Float32Array;
  binary: Uint8Array;
  loops: ContourLoop[];
  rawLoopPoints = 0;
  notches: RawNotch[] = [];
  holes: RawHole[] = [];
  blobFeatures: KnifeFeature[] = [];
  mode: 'zhu' | 'bai';
  private featureSeq = 0;

  constructor(public aligned: AlignedMask[], opts: AnalyzeOptions) {
    this.C = opts.C;
    this.rs = opts.C / 1024;
    this.opts = {
      C: opts.C,
      sizeMmW: opts.sizeMmW,
      sizeMmH: opts.sizeMmH,
      persistenceGate: opts.persistenceGate ?? (aligned.length >= 4 ? 0.5 : 0.34),
      // angleAt 约定: 直线=180°, 90° 字口转折≈90°, 锐缺口 apex 更小; 故阈值取 122° 以保住正常转折
      angleGate: opts.angleGate ?? 122,
      fitTolPx: opts.fitTolPx ?? 0.8 * this.rs,
      modeOverride: opts.modeOverride ?? 'auto',
      overrides: opts.overrides ?? {},
      fill: opts.fill ?? '#b3382c',
    };
    this.fused = fuseMedian(aligned, this.C);
    this.binary = new Uint8Array(this.C * this.C);
    for (let i = 0; i < this.C * this.C; i++) this.binary[i] = this.fused[i] >= 0.5 ? 1 : 0;

    // 去除极小前景碎点
    const cc = connectedComponents(this.binary, this.C, this.C, 1);
    for (const comp of cc.comps) {
      if (comp.area < MIN_COMP_AREA) {
        for (let i = 0; i < this.C * this.C; i++) {
          if (cc.labels[i] === comp.id) this.binary[i] = 0;
        }
        this.blobFeatures.push({
          id: `B${++this.featureSeq}`, kind: 'blob',
          xMm: comp.cx * this.opts.sizeMmW / this.C,
          yMm: comp.cy * this.opts.sizeMmH / this.C,
          depthMm: 0, widthMm: Math.sqrt(comp.area) * this.opts.sizeMmW / this.C,
          apexAngleDeg: 180, persistence: 0, straightness: 0, graininess: 0.9, roundness: 0.9,
          knifeScore: -1, decision: 'remove',
          reason: `孤立碎墨点 (面积 ${comp.area}px²), 每张照片随机出现`,
        });
      }
    }

    this.loops = tracePixelContours(this.binary, this.C, this.C);
    for (const l of this.loops) this.rawLoopPoints += l.pts.length;

    // 模式判定: 白文是红底(高着墨密度 + 大挖空), 朱文只有线条/边框(低密度)。
    // 不能用最大外环面积——朱文的外框环外缘同样铺满整个规范正方形。
    let inkCount = 0;
    for (let i = 0; i < this.C * this.C; i++) if (this.binary[i]) inkCount++;
    const inkDensity = inkCount / (this.C * this.C);
    this.mode = this.opts.modeOverride !== 'auto' ? this.opts.modeOverride
      : inkDensity > 0.4 ? 'bai' : 'zhu';

    this.extractFeatures();
  }

  private nextId(prefix: string): string { return `${prefix}${++this.featureSeq}`; }

  /** 在特征点沿法向扫描各照片, 计算缺口重现率与深度 */
  private persistenceAt(apex: Pt, nIn: Pt, tangent: Pt, halfW: number, depthRefPx: number): { persistence: number; medDepthPx: number } {
    const K = this.aligned.length;
    const depths: number[] = [];
    let hits = 0;
    for (const am of this.aligned) {
      const P = am.prob;
      const D_LO = Math.round(-46 * this.rs), D_HI = Math.round(14 * this.rs);
      const cross = (tanOff: number): number => {
        // 沿 nIn 方向扫描, 找外->内 0.5 crossing (亚像素插值)
        let prevD = D_LO;
        let prevV = sampleProb(P, apex[0] + nIn[0] * D_LO + tangent[0] * tanOff, apex[1] + nIn[1] * D_LO + tangent[1] * tanOff);
        for (let d = D_LO + 1; d <= D_HI; d++) {
          const v = sampleProb(P, apex[0] + nIn[0] * d + tangent[0] * tanOff, apex[1] + nIn[1] * d + tangent[1] * tanOff);
          if (prevV < 0.5 && v >= 0.5) {
            const t = (0.5 - prevV) / (v - prevV || 1e-6);
            return prevD + t * (d - prevD);
          }
          prevD = d; prevV = v;
        }
        return D_LO;
      };
      const cCenter = cross(0);
      const cM1 = cross(-halfW);
      const cM2 = cross(halfW);
      const depth = cCenter - (cM1 + cM2) / 2; // 沿内法向, 缺口口部 crossing 更靠外(负) -> 深度为正
      depths.push(depth);
      if (depth >= Math.max(2.0, depthRefPx * 0.35)) hits++;
    }
    return { persistence: hits / K, medDepthPx: median(depths) };
  }

  private extractFeatures(): void {
    const C = this.C;
    const sx = this.opts.sizeMmW / C, sy = this.opts.sizeMmH / C;

    this.loops.forEach((loop, li) => {
      const pts = loop.pts;
      const n = pts.length;
      const cscales = [5, 9, 14].map(k => Math.max(2, Math.round(k * this.rs)));
      const cminSep = Math.max(4, Math.round(7 * this.rs));
      const corners = detectCorners(pts, this.opts.angleGate, cscales, cminSep);

      if (loop.role === 'inner') {
        // 内孔环: 字口 / 框内口 /  counters / 露白虚斑
        const area = Math.abs(loop.area);
        const peri = loopArc(pts);
        const circularity = peri > 0 ? 4 * Math.PI * area / (peri * peri) : 1;
        const cc = corners.length;
        const centerProb = this.aligned.map(a => sampleProb(a.prob, loop.cx, loop.cy));
        const persistence = centerProb.filter(v => v < 0.5).length / this.aligned.length;
        const big = area >= BIG_HOLE_AREA;
        const angular = cc >= 2;
        const keepDefault = big && (persistence >= 0.5 || angular);
        const id = this.nextId('H');
        const feat: KnifeFeature = {
          id, kind: 'hole',
          xMm: loop.cx * sx, yMm: loop.cy * sy,
          depthMm: Math.sqrt(area) * sx, widthMm: Math.sqrt(area) * sx,
          apexAngleDeg: cc ? Math.min(...corners.map(c => c.angleDeg)) : 180,
          persistence, straightness: angular ? 0.8 : 0.3,
          graininess: clamp01(1 - circularity * 0.7), roundness: clamp01(circularity),
          knifeScore: keepDefault ? 0.8 : 0.2,
          decision: keepDefault ? 'keep' : 'remove',
          reason: keepDefault
            ? `稳定内孔/字口 (面积 ${Math.round(area)}px², ${cc} 个尖角, 重现 ${(persistence * 100) | 0}%) -> 作为白文/字口保留`
            : `小型圆整露白虚斑 (面积 ${Math.round(area)}px², 圆度 ${circularity.toFixed(2)}) -> 填掉`,
          segmentPx: pts,
        };
        this.holes.push({ feature: feat, loopIndex: li, kept: keepDefault });
        return;
      }

      // 外环: 逐个尖角判定凹缺口 vs 凸转角
      for (const ac of corners) {
        const i = ac.index;
        const win = Math.max(6, Math.round(10 * this.rs));
        const iS = (i - win + n) % n, iE = (i + win) % n;
        const pS = pts[iS], pE = pts[iE], apex = pts[i];
        const chordMid: Pt = [(pS[0] + pE[0]) / 2, (pS[1] + pE[1]) / 2];
        // 内法向: 外环内侧 = 环重心方向
        let nIn: Pt = [loop.cx - apex[0], loop.cy - apex[1]];
        const nl = Math.hypot(nIn[0], nIn[1]) || 1; nIn = [nIn[0] / nl, nIn[1] / nl];
        const tangent: Pt = [pE[0] - pS[0], pE[1] - pS[1]];
        const tl = Math.hypot(tangent[0], tangent[1]) || 1;
        const tU: Pt = [tangent[0] / tl, tangent[1] / tl];
        const dev: Pt = [apex[0] - chordMid[0], apex[1] - chordMid[1]];
        const inwardShift = dev[0] * nIn[0] + dev[1] * nIn[1];
        const depthPx = Math.abs(inwardShift);
        // 直边度: 两翼点到 apex->端点直线的平均偏差
        const flankPts: Pt[] = [];
        for (let d = 1; d <= win; d++) flankPts.push(pts[(i - d + n) % n], pts[(i + d) % n]);
        let devSum = 0;
        for (const p of flankPts) {
          devSum += distToLine(p, apex, pS) + distToLine(p, apex, pE);
        }
        const straightness = clamp01(1 - devSum / (flankPts.length * 2 * (win * 0.9 + 1) * 0.5));
        // 微粗糙 (短窗转角能量)
        let roughSum = 0, roughN = 0;
        for (let d = -6; d <= 6; d++) {
          const j = (i + d + n) % n;
          const a = pts[(j - 2 + n) % n], b = pts[j], c = pts[(j + 2) % n];
          roughSum += angleAt(a, b, c); roughN++;
        }
        const graininess = clamp01((roughSum / roughN - 18) / 40);
        const roundness = clamp01((ac.angleDeg - 55) / 110 + (1 - straightness) * 0.55);

        if (inwardShift <= 1.2) {
          // 凸尖角 = 字口/框角转折, 始终作为锚点保留 (不进入可删特征列表)
          continue;
        }
        // 凹入 = 刀刻残破缺口候选
        const pers = this.persistenceAt(apex, nIn, tU, 10, depthPx);
        const persistence = pers.persistence;
        const knifeScore = clamp01(
          0.42 * persistence + 0.24 * straightness + 0.16 * (1 - roundness) + 0.18 * (1 - graininess),
        );
        const shapeKnife = straightness >= 0.6 && ac.angleDeg <= 108 && graininess <= 0.62 && depthPx >= 2.2;
        const gate = this.opts.persistenceGate;
        let keep: boolean;
        let reason: string;
        if (persistence >= gate) {
          keep = true;
          reason = `跨 ${this.aligned.length} 张重现率 ${(persistence * 100) | 0}% (门限 ${(gate * 100) | 0}%), 锐角 ${ac.angleDeg | 0}° 直边 ${straightness.toFixed(2)} -> 刀刻残破`;
        } else if (this.aligned.length <= 2 && shapeKnife) {
          keep = true;
          reason = `仅 ${this.aligned.length} 张: 按颗粒形状判定 — 直切边 ${straightness.toFixed(2)}、尖角 ${ac.angleDeg | 0}°、颗粒低 ${graininess.toFixed(2)} -> 刀刻缺口`;
        } else if (knifeScore >= 0.62 && shapeKnife) {
          keep = true;
          reason = `综合刀味分 ${knifeScore.toFixed(2)} (重现 ${(persistence * 100) | 0}%/直边 ${straightness.toFixed(2)}) -> 刀刻`;
        } else {
          keep = false;
          reason = `重现率低 ${(persistence * 100) | 0}% 且形态圆/颗粒粗 (圆整 ${roundness.toFixed(2)}/颗粒 ${graininess.toFixed(2)}) -> 印泥虚斑或纸纤维毛边`;
        }
        const id = this.nextId('N');
        const feat: KnifeFeature = {
          id, kind: 'notch',
          xMm: apex[0] * sx, yMm: apex[1] * sy,
          depthMm: depthPx * sx, widthMm: tl * win * 2 * sx,
          apexAngleDeg: ac.angleDeg, persistence, straightness, graininess, roundness,
          knifeScore, decision: keep ? 'keep' : 'remove', reason,
          segmentPx: [pS, ...this.spanPoints(pts, iS, iE), pE],
        };
        this.notches.push({ feature: feat, loopIndex: li, anchorIndex: i, win, apex, kept: keep });
      }
    });
  }

  private spanPoints(pts: Pt[], iS: number, iE: number): Pt[] {
    const n = pts.length, out: Pt[] = [];
    if (iE >= iS) for (let i = iS; i <= iE; i++) out.push(pts[i]);
    else { for (let i = iS; i < n; i++) out.push(pts[i]); for (let i = 0; i <= iE; i++) out.push(pts[i]); }
    return out;
  }

  /** 应用手动覆盖 + 生成最终矢量结果 */
  render(): PipelineResult {
    const C = this.C;
    const sx = this.opts.sizeMmW / C, sy = this.opts.sizeMmH / C;
    const overrides = this.opts.overrides;

    // 汇总特征当前决策
    const features: KnifeFeature[] = [];
    for (const rn of this.notches) {
      const dec = overrides[rn.feature.id] ?? rn.feature.decision;
      rn.kept = dec === 'keep';
      features.push({ ...rn.feature, decision: dec });
    }
    for (const rh of this.holes) {
      const dec = overrides[rh.feature.id] ?? rh.feature.decision;
      rh.kept = dec === 'keep';
      features.push({ ...rh.feature, decision: dec });
    }
    features.push(...this.blobFeatures.map(f => ({ ...f, decision: overrides[f.id] ?? f.decision })));

    const paths: FittedPath[] = [];
    let pixelNodes = this.rawLoopPoints;
    let anchorTotal = 0, coordPairsTotal = 0;
    const svgLoops: ReturnType<typeof fitLoop>[] = [];

    this.loops.forEach((loop, li) => {
      const isInner = loop.role === 'inner';
      const holeRec = this.holes.find(h => h.loopIndex === li);
      if (isInner && holeRec && !holeRec.kept) return; // 判为虚斑的内孔 -> 丢弃环 (SVG evenodd 中即填实)

      // 对判为 remove 的缺口做跨度拉直 (用弦替换缺口段)
      let pts = loop.pts;
      const removals = this.notches.filter(n => n.loopIndex === li && !n.kept);
      if (removals.length) pts = straightenSpans(pts, removals.map(r => ({ anchor: r.anchorIndex, win: r.win })));

      // 重新检测尖角
      const cscales = [5, 9, 14].map(k => Math.max(2, Math.round(k * this.rs)));
      const corners = detectCorners(pts, this.opts.angleGate, cscales, Math.max(4, Math.round(7 * this.rs)));
      const angleOf = new Map<number, number>();
      const anchorSet = new Set<number>();
      for (const c of corners) { anchorSet.add(c.index); angleOf.set(c.index, c.angleDeg); }
      // 强制保留的刀刻缺口顶点为锚点 (最近点)
      for (const rn of this.notches) {
        if (rn.loopIndex !== li || !rn.kept) continue;
        let best = -1, bd = Infinity;
        for (let i = 0; i < pts.length; i++) {
          const d = Math.hypot(pts[i][0] - rn.apex[0], pts[i][1] - rn.apex[1]);
          if (d < bd) { bd = d; best = i; }
        }
        if (best >= 0 && bd < 6 * this.rs) { anchorSet.add(best); angleOf.set(best, rn.feature.apexAngleDeg); }
      }
      // 内孔环的尖角也强制保留
      if (isInner && holeRec?.kept) {
        for (const c of corners) { anchorSet.add(c.index); angleOf.set(c.index, c.angleDeg); }
      }
      const anchors = Array.from(anchorSet).sort((a, b) => a - b);
      const fit = fitLoop(pts, anchors, sx, sy, angleOf, this.opts.fitTolPx);
      svgLoops.push(fit);
      anchorTotal += fit.anchorCount;
      coordPairsTotal += fit.coordinateCount / 2;
      paths.push({
        id: `path-${li}`,
        role: isInner ? 'inner' : 'outer',
        d: fit.dMm,
        anchorCount: fit.anchorCount,
        coordinateCount: fit.coordinateCount,
        samples: fit.samplesMm,
        corners: fit.sharpCornersMm,
      });
    });

    const svg = buildSvgDocument(svgLoops, this.opts.sizeMmW, this.opts.sizeMmH, this.opts.fill);
    const reduction = pixelNodes > 0 ? 1 - anchorTotal / pixelNodes : 0;

    return {
      sealMm: { w: this.opts.sizeMmW, h: this.opts.sizeMmH },
      canonicalSize: C,
      mode: this.mode,
      aligned: this.aligned,
      fused: this.fused,
      features,
      paths,
      svg,
      nodeStats: {
        pixelTraceNodes: pixelNodes,
        exportedAnchorNodes: anchorTotal,
        exportedCoordinateNodes: Math.round(coordPairsTotal),
        reductionRatio: reduction,
      },
      timingMs: {},
    };
  }
}

function clamp01(v: number): number { return v < 0 ? 0 : v > 1 ? 1 : v; }
function distToLine(p: Pt, a: Pt, b: Pt): number {
  const vx = b[0] - a[0], vy = b[1] - a[1];
  const L2 = vx * vx + vy * vy || 1e-9;
  let t = ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / L2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy));
}
function angleAt(a: Pt, b: Pt, c: Pt): number {
  const v1: Pt = [a[0] - b[0], a[1] - b[1]], v2: Pt = [c[0] - b[0], c[1] - b[1]];
  const l1 = Math.hypot(v1[0], v1[1]), l2 = Math.hypot(v2[0], v2[1]);
  if (l1 < 1e-6 || l2 < 1e-6) return 180;
  let cs = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2);
  cs = Math.max(-1, Math.min(1, cs));
  return Math.acos(cs) * 180 / Math.PI;
}
function loopArc(pts: Pt[]): number {
  let L = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[(i + 1) % pts.length];
    L += Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  return L;
}

/** 把多个 cyclic 跨度区间用弦替换 (删除缺口内部点) */
function straightenSpans(pts: Pt[], removals: Array<{ anchor: number; win: number }>): Pt[] {
  const n = pts.length;
  // 合并区间 (用起点/终点集合标记跳过)
  const skip = new Uint8Array(n);
  const keepEnd = new Map<number, number>(); // start -> end (保留两端)
  const intervals: Array<[number, number]> = [];
  for (const r of removals) {
    const s = (r.anchor - r.win + n) % n;
    const e = (r.anchor + r.win) % n;
    intervals.push([s, e]);
  }
  // 简化: 逐个标记, 区间内除端点外跳过
  for (const [s, e] of intervals) {
    if (s <= e) {
      for (let i = s + 1; i < e; i++) skip[i] = 1;
      keepEnd.set(s, e);
    } else {
      for (let i = s + 1; i < n; i++) skip[i] = 1;
      for (let i = 1; i < e; i++) skip[i] = 1;
      keepEnd.set(s, e);
    }
  }
  // 处理 wrap 区间起点在高位、终点在低位时的输出顺序: 直接按原序遍历,
  // 遇到 skip 跳过; 区间端点 s/e 本身保留 -> 弦由相邻保留点自然形成。
  const out: Pt[] = [];
  for (let i = 0; i < n; i++) {
    if (!skip[i]) out.push(pts[i]);
  }
  return out;
}

/** 便捷函数: 一次完成融合+判别+拟合 (Node 评测 / 简单调用) */
export function analyzeSeal(aligned: AlignedMask[], opts: AnalyzeOptions): PipelineResult {
  const an = new SealAnalyzer(aligned, opts);
  return an.render();
}
