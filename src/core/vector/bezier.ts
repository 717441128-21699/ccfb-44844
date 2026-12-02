// 角点保持的贝塞尔拟合: 以检测到的尖角为分段锚点 (锚点处不强制 C1 连续 -> 尖角不被圆掉),
// 每段用弦长参数最小二乘拟合三次贝塞尔, 误差超限时自适应细分; 近直段输出直线。
import type { Pt, FittedPath } from '../types';

interface Cmd {
  type: 'L' | 'C';
  p: Pt;        // 终点
  c1?: Pt; c2?: Pt;
}

function bezierPoint(p0: Pt, c1: Pt, c2: Pt, p3: Pt, t: number): Pt {
  const mt = 1 - t;
  const b0 = mt * mt * mt, b1 = 3 * mt * mt * t, b2 = 3 * mt * t * t, b3 = t * t * t;
  return [
    b0 * p0[0] + b1 * c1[0] + b2 * c2[0] + b3 * p3[0],
    b0 * p0[1] + b1 * c1[1] + b2 * c2[1] + b3 * p3[1],
  ];
}

function distToChord(p: Pt, a: Pt, b: Pt): number {
  const vx = b[0] - a[0], vy = b[1] - a[1];
  const L2 = vx * vx + vy * vy || 1e-9;
  let t = ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / L2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy));
}

/** 拟合单段点列 (含首尾), 返回命令序列 (不含起始 M) */
function fitSegment(points: Pt[], tolPx: number, depth = 0): Cmd[] {
  const p0 = points[0];
  const p3 = points[points.length - 1];
  const chordLen = Math.hypot(p3[0] - p0[0], p3[1] - p0[1]);
  if (points.length < 3 || chordLen < 1.5) return [{ type: 'L', p: p3 }];

  let maxChordDev = 0;
  for (const p of points) maxChordDev = Math.max(maxChordDev, distToChord(p, p0, p3));
  if (maxChordDev < 0.42) return [{ type: 'L', p: p3 }];

  // 弦长参数
  const t: number[] = [0];
  let total = 0;
  for (let i = 1; i < points.length; i++) {
    total += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
    t.push(total);
  }
  for (let i = 0; i < t.length; i++) t[i] = total > 0 ? t[i] / total : i / (t.length - 1);

  // 端点切向
  const head = points[Math.min(3, points.length - 1)];
  let u0: Pt = [head[0] - p0[0], head[1] - p0[1]];
  if (Math.hypot(u0[0], u0[1]) < 1e-6) u0 = [p3[0] - p0[0], p3[1] - p0[1]];
  const l0 = Math.hypot(u0[0], u0[1]) || 1; u0 = [u0[0] / l0, u0[1] / l0];
  const tail = points[Math.max(0, points.length - 4)];
  let u1: Pt = [p3[0] - tail[0], p3[1] - tail[1]];
  if (Math.hypot(u1[0], u1[1]) < 1e-6) u1 = [p3[0] - p0[0], p3[1] - p0[1]];
  const l1 = Math.hypot(u1[0], u1[1]) || 1; u1 = [u1[0] / l1, u1[1] / l1];

  // 最小二乘求手柄长度 α, β: Y = α*u0*b1 - β*u1*b2
  let sxx = 0, sxy = 0, syy = 0, tx = 0, ty = 0;
  for (let i = 0; i < points.length; i++) {
    const tt = t[i], mt = 1 - tt;
    const b0 = mt ** 3, b1 = 3 * mt * mt * tt, b2 = 3 * mt * tt * tt, b3 = tt ** 3;
    const baseX = p0[0] * (b0 + b1) + p3[0] * (b2 + b3);
    const baseY = p0[1] * (b0 + b1) + p3[1] * (b2 + b3);
    const Yx = points[i][0] - baseX, Yy = points[i][1] - baseY;
    const ax = u0[0] * b1, ay = u0[1] * b1;       // α 基
    const bx = -u1[0] * b2, by = -u1[1] * b2;     // β 基
    sxx += ax * ax + ay * ay;
    sxy += ax * bx + ay * by;
    syy += bx * bx + by * by;
    tx += Yx * ax + Yy * ay;
    ty += Yx * bx + Yy * by;
  }
  const det = sxx * syy - sxy * sxy;
  let alpha = 0, beta = 0;
  if (Math.abs(det) > 1e-9) {
    alpha = (tx * syy - ty * sxy) / det;
    beta = (sxx * ty - sxy * tx) / det; // 注意: 解 [sxx sxy; sxy syy][α;β]=[tx;ty]
    // 修正: 第二式右端为 ty, 逆矩阵: β = (sxx*ty - sxy*tx)/det
    beta = (sxx * ty - sxy * tx) / det;
  }
  const maxHandle = chordLen * 1.6;
  alpha = Math.max(0, Math.min(maxHandle, alpha));
  beta = Math.max(0, Math.min(maxHandle, beta));

  const c1: Pt = [p0[0] + u0[0] * alpha, p0[1] + u0[1] * alpha];
  const c2: Pt = [p3[0] - u1[0] * beta, p3[1] - u1[1] * beta];

  // 误差检查 (用参数 t)
  let maxErr = 0, worst = 0;
  for (let i = 0; i < points.length; i++) {
    const q = bezierPoint(p0, c1, c2, p3, t[i]);
    const e = Math.hypot(q[0] - points[i][0], q[1] - points[i][1]);
    if (e > maxErr) { maxErr = e; worst = i; }
  }
  if (maxErr > tolPx && depth < 4 && points.length > 6) {
    const mid = Math.max(2, Math.min(points.length - 3, worst));
    const left = fitSegment(points.slice(0, mid + 1), tolPx, depth + 1);
    const right = fitSegment(points.slice(mid), tolPx, depth + 1);
    return left.concat(right);
  }
  return [{ type: 'C', p: p3, c1, c2 }];
}

function flattenCmd(start: Pt, cmd: Cmd, steps: number): Pt[] {
  const out: Pt[] = [];
  if (cmd.type === 'L') {
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      out.push([start[0] + (cmd.p[0] - start[0]) * t, start[1] + (cmd.p[1] - start[1]) * t]);
    }
  } else {
    for (let i = 1; i <= steps; i++) {
      out.push(bezierPoint(start, cmd.c1!, cmd.c2!, cmd.p, i / steps));
    }
  }
  return out;
}

export interface LoopFitResult {
  dMm: string;
  dPx: string;
  anchorPointsMm: Pt[];
  sharpCornersMm: Pt[];
  samplesMm: Pt[];
  anchorCount: number;
  coordinateCount: number;
  anchorIndices: number[];
}

const r3 = (v: number) => Math.round(v * 1000) / 1000;

/**
 * @param loopPx 闭合环点列 (像素)
 * @param anchors 锚点在 loopPx 中的下标 (尖角/强制保留缺口顶点)
 * @param angleOf 可选: 锚点下标 -> 夹角(度), 用于统计尖角
 */
export function fitLoop(
  loopPx: Pt[], anchors: number[], scaleX: number, scaleY: number,
  angleOf?: Map<number, number>, tolPx = 0.8,
): LoopFitResult {
  const n = loopPx.length;
  let anc = Array.from(new Set(anchors.filter(i => i >= 0 && i < n))).sort((a, b) => a - b);
  if (anc.length === 0) anc = [0];
  // 保证环闭合分段: 最后一个锚点到第一个锚点 (绕回)
  const cmds: Cmd[] = [];
  const segBoundaries: number[] = []; // 每个命令段起点在 loop 的下标
  for (let j = 0; j < anc.length; j++) {
    const a = anc[j];
    const b = anc[(j + 1) % anc.length];
    const segPts: Pt[] = [];
    if (b > a) {
      for (let i = a; i <= b; i++) segPts.push(loopPx[i]);
    } else {
      for (let i = a; i < n; i++) segPts.push(loopPx[i]);
      for (let i = 0; i <= b; i++) segPts.push(loopPx[i]);
    }
    segBoundaries.push(a);
    const fitted = fitSegment(segPts, tolPx);
    cmds.push(...fitted);
  }

  // 组装像素 path
  const startPx = loopPx[anc[0]];
  let dPx = `M ${r3(startPx[0])} ${r3(startPx[1])}`;
  let dMm = `M ${r3(startPx[0] * scaleX)} ${r3(startPx[1] * scaleY)}`;
  let cur = startPx;
  let curMm: Pt = [startPx[0] * scaleX, startPx[1] * scaleY];
  let coordinateCount = 2;
  const anchorPointsMm: Pt[] = [curMm];
  const sharpCornersMm: Pt[] = [];
  const samplesMm: Pt[] = [[curMm[0], curMm[1]]];
  const startAngle = angleOf?.get(anc[0]);
  if (startAngle != null && startAngle <= 42) sharpCornersMm.push([curMm[0], curMm[1]]);

  for (const cmd of cmds) {
    const endMm: Pt = [cmd.p[0] * scaleX, cmd.p[1] * scaleY];
    if (cmd.type === 'L') {
      dPx += ` L ${r3(cmd.p[0])} ${r3(cmd.p[1])}`;
      dMm += ` L ${r3(endMm[0])} ${r3(endMm[1])}`;
      coordinateCount += 2;
      const lineLenPx = Math.hypot(cmd.p[0] - cur[0], cmd.p[1] - cur[1]);
      const steps = Math.max(2, Math.min(60, Math.round(lineLenPx / 1.5)));
      const flat = flattenCmd(cur, cmd, steps);
      for (const q of flat) samplesMm.push([q[0] * scaleX, q[1] * scaleY]);
    } else {
      const c1Mm: Pt = [cmd.c1![0] * scaleX, cmd.c1![1] * scaleY];
      const c2Mm: Pt = [cmd.c2![0] * scaleX, cmd.c2![1] * scaleY];
      dPx += ` C ${r3(cmd.c1![0])} ${r3(cmd.c1![1])} ${r3(cmd.c2![0])} ${r3(cmd.c2![1])} ${r3(cmd.p[0])} ${r3(cmd.p[1])}`;
      dMm += ` C ${r3(c1Mm[0])} ${r3(c1Mm[1])} ${r3(c2Mm[0])} ${r3(c2Mm[1])} ${r3(endMm[0])} ${r3(endMm[1])}`;
      coordinateCount += 6;
      const steps = Math.max(10, Math.min(60, Math.round(Math.hypot(cmd.p[0] - cur[0], cmd.p[1] - cur[1]) / 3)));
      const flat = flattenCmd(cur, cmd, steps);
      for (const q of flat) samplesMm.push([q[0] * scaleX, q[1] * scaleY]);
    }
    anchorPointsMm.push(endMm);
    cur = cmd.p; curMm = endMm;
  }
  dPx += ' Z';
  dMm += ' Z';

  // 锚点角度映射: 命令段终点可能是自适应细分点而非原始锚点; 尖角只按原始锚点收集
  for (let j = 1; j < anc.length; j++) {
    const p = loopPx[anc[j]];
    const pm: Pt = [p[0] * scaleX, p[1] * scaleY];
    const ang = angleOf?.get(anc[j]);
    if (ang != null && ang <= 42) sharpCornersMm.push(pm);
  }

  const anchorCount = 1 + cmds.length; // M 起点 + 每个命令终点
  return {
    dMm, dPx, anchorPointsMm, sharpCornersMm, samplesMm,
    anchorCount, coordinateCount, anchorIndices: anc,
  };
}

/** 把多个环的 dMm 拼成一个 SVG 文档。
 *  所有环作为同一条 <path> 的子路径 + fill-rule="evenodd":
 *  外环填充、内孔(白文字口/框内口/字 counters)挖空、嵌套的红色岛再次填充, 拓扑自动正确。 */
export function buildSvgDocument(loops: LoopFitResult[], wMm: number, hMm: number, fill = '#b03028'): string {
  const d = loops.map(l => l.dMm).join(' ');
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${r3(wMm)}mm" height="${r3(hMm)}mm" viewBox="0 0 ${r3(wMm)} ${r3(hMm)}">
  <title>篆刻矢量印面</title>
  <path d="${d}" fill="${fill}" fill-rule="evenodd"/>
</svg>`;
}
