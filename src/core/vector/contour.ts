// 从二值蒙版提取闭合轮廓环。
// 做法: 收集每个前景像素暴露的单位边界边 (无向), 建立顶点->边邻接,
// 从任一边出发沿端点行走, 每个顶点选未使用的邻边 (对角接触处取最直延续),
// 得到有序闭合环; 再按包含关系判定 outer / inner。
import type { Pt } from '../types';

export interface ContourLoop {
  pts: Pt[];          // 有序顶点 (像素网格角点, 不重复首点)
  area: number;       // 鞋带面积 (y 向下, 带符号)
  cx: number; cy: number;
  role: 'outer' | 'inner';
  parent?: number;
}

const vkey = (x: number, y: number) => y * 200000 + x;

interface UEdge { a: Pt; b: Pt; used: boolean; }

export function tracePixelContours(mask: Uint8Array, W: number, H: number): ContourLoop[] {
  const edges: UEdge[] = [];
  const adj = new Map<number, number[]>(); // 顶点 key -> 边索引
  const addEdge = (ax: number, ay: number, bx: number, by: number) => {
    const idx = edges.length;
    edges.push({ a: [ax, ay], b: [bx, by], used: false });
    const ka = vkey(ax, ay), kb = vkey(bx, by);
    let la = adj.get(ka); if (!la) { la = []; adj.set(ka, la); }
    la.push(idx);
    let lb = adj.get(kb); if (!lb) { lb = []; adj.set(kb, lb); }
    lb.push(idx);
  };
  const fg = (x: number, y: number) => x >= 0 && y >= 0 && x < W && y < H && mask[y * W + x] === 1;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (!fg(x, y)) continue;
      if (!fg(x, y - 1)) addEdge(x, y, x + 1, y);       // 上边
      if (!fg(x, y + 1)) addEdge(x, y + 1, x + 1, y + 1); // 下边
      if (!fg(x - 1, y)) addEdge(x, y, x, y + 1);       // 左边
      if (!fg(x + 1, y)) addEdge(x + 1, y, x + 1, y + 1); // 右边
    }
  }

  const loops: Pt[][] = [];
  for (let e0 = 0; e0 < edges.length; e0++) {
    if (edges[e0].used) continue;
    const loop: Pt[] = [];
    // 起始: 从 e0.a 走向 e0.b
    const start = edges[e0].a;
    let prev: Pt = start;
    let cur: Pt = edges[e0].b;
    edges[e0].used = true;
    loop.push(prev);
    let guard = 0;
    while (guard++ < edges.length * 2 + 16) {
      loop.push(cur);
      const ck = vkey(cur[0], cur[1]);
      const cand = adj.get(ck) ?? [];
      let nextEdge = -1;
      let nextVertex: Pt | null = null;
      let bestDot = -Infinity;
      const inDir: Pt = [cur[0] - prev[0], cur[1] - prev[1]];
      for (const ei of cand) {
        if (edges[ei].used) continue;
        const e = edges[ei];
        const other: Pt = e.a[0] === cur[0] && e.a[1] === cur[1] ? e.b : e.a;
        const d: Pt = [other[0] - cur[0], other[1] - cur[1]];
        const dot = inDir[0] * d[0] + inDir[1] * d[1]; // 单位轴向量
        if (dot > bestDot) { bestDot = dot; nextEdge = ei; nextVertex = other; }
      }
      if (nextEdge < 0 || !nextVertex) break;
      edges[nextEdge].used = true;
      prev = cur;
      cur = nextVertex;
      if (cur[0] === start[0] && cur[1] === start[1]) break; // 回到起点, 环闭合
    }
    // 去掉末尾与首点重复
    if (loop.length > 1) {
      const last = loop[loop.length - 1];
      if (last[0] === loop[0][0] && last[1] === loop[0][1]) loop.pop();
    }
    if (loop.length >= 3) loops.push(loop);
  }

  const result: ContourLoop[] = loops.map(pts => {
    let area = 0, cx = 0, cy = 0;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i], q = pts[(i + 1) % pts.length];
      area += p[0] * q[1] - q[0] * p[1];
      cx += p[0]; cy += p[1];
    }
    return { pts, area: area / 2, cx: cx / pts.length, cy: cy / pts.length, role: 'outer' };
  });

  // 包含关系 -> inner
  const byAreaDesc = result.slice().sort((a, b) => Math.abs(b.area) - Math.abs(a.area));
  for (let i = 0; i < result.length; i++) {
    const l = result[i];
    for (const big of byAreaDesc) {
      if (big === l || Math.abs(big.area) <= Math.abs(l.area)) continue;
      if (pointInPoly([l.cx, l.cy], big.pts)) {
        l.role = 'inner';
        l.parent = result.indexOf(big);
        break;
      }
    }
  }
  return result;
}

export function pointInPoly(p: Pt, poly: Pt[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if (((yi > p[1]) !== (yj > p[1])) && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export function loopArcLength(pts: Pt[]): number {
  let L = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[(i + 1) % pts.length];
    L += Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  return L;
}
