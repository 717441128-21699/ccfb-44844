// 基础几何 / 变换 / 距离工具 —— 全部为同构纯 TS, 浏览器 Worker 与 Node 评测共用。

export type Pt = [number, number];

/** 仿射变换 (行主序 3x2): x' = a*x + b*y + c ; y' = d*x + e*y + f */
export interface Affine {
  a: number; b: number; c: number;
  d: number; e: number; f: number;
}

export const IDENTITY: Affine = { a: 1, b: 0, c: 0, d: 0, e: 1, f: 0 };

export function applyAffine(m: Affine, x: number, y: number): Pt {
  return [m.a * x + m.b * y + m.c, m.d * x + m.e * y + m.f];
}

export function invertAffine(m: Affine): Affine {
  const det = m.a * m.e - m.b * m.d;
  const inv = 1 / det;
  const a = m.e * inv;
  const b = -m.b * inv;
  const d = -m.d * inv;
  const e = m.a * inv;
  const c = -(a * m.c + b * m.f);
  const f = -(d * m.c + e * m.f);
  return { a, b, c, d, e, f };
}

/** 相似变换: 绕 (cx,cy) 旋转 angleRad 再缩放 s, 最后平移 (tx,ty)。 */
export function similarity(
  cx: number, cy: number, angleRad: number, s: number, tx: number, ty: number,
): Affine {
  const ca = Math.cos(angleRad) * s;
  const sa = Math.sin(angleRad) * s;
  return {
    a: ca, b: -sa,
    c: tx + cx - (ca * cx - sa * cy),
    d: sa, e: ca,
    f: ty + cy - (sa * cx + ca * cy),
  };
}

/** 由 3 组对应点求仿射 (src -> dst)。 */
export function affineFromTriples(s: [Pt, Pt, Pt], dst: [Pt, Pt, Pt]): Affine {
  // 解 [a b c; d e f] 使 M * [x y 1]^T = [x' y']^T
  const [s0, s1, s2] = s;
  const [d0, d1, d2] = dst;
  const M = [
    [s0[0], s0[1], 1],
    [s1[0], s1[1], 1],
    [s2[0], s2[1], 1],
  ];
  const solve = (rhs: number[]): number[] => {
    const A = M.map((row, i) => [row[0], row[1], row[2], rhs[i]]);
    for (let col = 0; col < 3; col++) {
      let piv = col;
      for (let r = col + 1; r < 3; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
      [A[col], A[piv]] = [A[piv], A[col]];
      const pv = A[col][col] || 1e-12;
      for (let k = col; k < 4; k++) A[col][k] /= pv;
      for (let r = 0; r < 3; r++) {
        if (r === col) continue;
        const fac = A[r][col];
        for (let k = col; k < 4; k++) A[r][k] -= fac * A[col][k];
      }
    }
    return [A[0][3], A[1][3], A[2][3]];
  };
  const [a, b, c] = solve([d0[0], d1[0], d2[0]]);
  const [d, e, f] = solve([d0[1], d1[1], d2[1]]);
  return { a, b, c, d, e, f };
}

/** 由 4 组对应点 (四边形) 最小二乘求仿射。 */
export function affineFromCorrespondences(src: Pt[], dst: Pt[]): Affine {
  // 正规方程: (M^T M) p = M^T y, M 每行 [x,y,1]; 对 x'/y' 分别求解
  const n = src.length;
  const X = [0, 0, 0, 0, 0, 0, 0, 0, 0]; // 3x3 展平
  const rhsX = [0, 0, 0], rhsY = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const [x, y] = src[i];
    const v = [x, y, 1];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) X[r * 3 + c] += v[r] * v[c];
      rhsX[r] += v[r] * dst[i][0];
      rhsY[r] += v[r] * dst[i][1];
    }
  }
  const solve3 = (rhs: number[]): number[] => {
    const A = [
      [X[0], X[1], X[2], rhs[0]],
      [X[3], X[4], X[5], rhs[1]],
      [X[6], X[7], X[8], rhs[2]],
    ];
    for (let col = 0; col < 3; col++) {
      let piv = col;
      for (let r = col + 1; r < 3; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
      [A[col], A[piv]] = [A[piv], A[col]];
      const pv = A[col][col] || 1e-12;
      for (let k = col; k < 4; k++) A[col][k] /= pv;
      for (let r = 0; r < 3; r++) {
        if (r === col) continue;
        const fac = A[r][col];
        for (let k = col; k < 4; k++) A[r][k] -= fac * A[col][k];
      }
    }
    return [A[0][3], A[1][3], A[2][3]];
  };
  const cx = solve3(rhsX);
  const cy = solve3(rhsY);
  return { a: cx[0], b: cx[1], c: cx[2], d: cy[0], e: cy[1], f: cy[2] };
}

export function dist(a: Pt, b: Pt): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

export function polylineLength(pts: Pt[], closed = false): number {
  let L = 0;
  for (let i = 1; i < pts.length; i++) L += dist(pts[i - 1], pts[i]);
  if (closed && pts.length > 2) L += dist(pts[pts.length - 1], pts[0]);
  return L;
}

/** 点到线段距离 */
export function pointSegDist(p: Pt, a: Pt, b: Pt): number {
  const vx = b[0] - a[0], vy = b[1] - a[1];
  const wx = p[0] - a[0], wy = p[1] - a[1];
  const len2 = vx * vx + vy * vy;
  let t = len2 > 0 ? (wx * vx + wy * vy) / len2 : 0;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy));
}

/** Ramer–Douglas–Peucker 简化 (保留顺序)。 */
export function rdp(points: Pt[], epsilon: number, closed = false): Pt[] {
  if (points.length < 3) return points.slice();
  if (closed) {
    // 找距弦最远点作为分裂起点, 拆成开放链
    let idx = 0, maxD = -1;
    const a = points[0], b = points[points.length - 1];
    for (let i = 1; i < points.length - 1; i++) {
      const d = pointSegDist(points[i], a, b);
      if (d > maxD) { maxD = d; idx = i; }
    }
    const part1 = rdpOpen(points.slice(0, idx + 1), epsilon);
    const part2 = rdpOpen(points.slice(idx), epsilon);
    return part1.slice(0, -1).concat(part2);
  }
  return rdpOpen(points, epsilon);
}

function rdpOpen(points: Pt[], epsilon: number): Pt[] {
  if (points.length < 3) return points.slice();
  const keep = new Uint8Array(points.length);
  keep[0] = keep[points.length - 1] = 1;
  const stack: Array<[number, number]> = [[0, points.length - 1]];
  while (stack.length) {
    const [s, e] = stack.pop()!;
    let idx = -1, maxD = epsilon;
    for (let i = s + 1; i < e; i++) {
      const d = pointSegDist(points[i], points[s], points[e]);
      if (d > maxD) { maxD = d; idx = i; }
    }
    if (idx >= 0) {
      keep[idx] = 1;
      stack.push([s, idx], [idx, e]);
    }
  }
  const out: Pt[] = [];
  for (let i = 0; i < points.length; i++) if (keep[i]) out.push(points[i]);
  return out;
}

/** 沿弧长重采样折线为 n 个等距点 (闭合环含首尾? 不重复)。 */
export function resamplePolyline(pts: Pt[], n: number, closed = false): Pt[] {
  if (pts.length < 2) return pts.slice();
  const segLen: number[] = [];
  let total = 0;
  const count = pts.length - 1 + (closed ? 1 : 0);
  for (let i = 0; i < count; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    const l = dist(a, b);
    segLen.push(l);
    total += l;
  }
  if (total <= 1e-9) return pts.slice();
  const out: Pt[] = [];
  for (let k = 0; k < n; k++) {
    const target = (k / (closed ? n : Math.max(1, n - 1))) * total;
    let acc = 0;
    let i = 0;
    while (i < segLen.length - 1 && acc + segLen[i] < target) { acc += segLen[i]; i++; }
    const t = segLen[i] > 1e-9 ? (target - acc) / segLen[i] : 0;
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
  }
  return out;
}

/** 多边形面积 (鞋带, 带符号; y 向下坐标系下符号取决于绕向)。 */
export function polygonArea(pts: Pt[]): number {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[(i + 1) % pts.length];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return a / 2;
}

/** 点在多边形内 (射线法)。 */
export function pointInPolygon(p: Pt, poly: Pt[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if (((yi > p[1]) !== (yj > p[1])) && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

/** 两个方向向量的夹角 (度, 0..180)。 */
export function angleBetweenDeg(a: Pt, b: Pt): number {
  const la = Math.hypot(a[0], a[1]), lb = Math.hypot(b[0], b[1]);
  if (la < 1e-9 || lb < 1e-9) return 0;
  let c = (a[0] * b[0] + a[1] * b[1]) / (la * lb);
  c = Math.max(-1, Math.min(1, c));
  return (Math.acos(c) * 180) / Math.PI;
}

/** 确定性 PRNG */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rng: () => number): number {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
