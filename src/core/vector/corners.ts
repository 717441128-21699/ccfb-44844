// 尖角检测: 多尺度弦转角 + 非极大抑制, 保证刀刻转折/字口尖角成为拟合锚点而不被圆掉。
import type { Pt } from '../types';

export interface CornerAnchor {
  index: number;      // 在环点序列中的下标
  point: Pt;
  angleDeg: number;  // 两弦夹角 (越小越尖)
  strength: number;   // 0..1
}

/**
 * 检测环上的硬角锚点。
 * @param angleThresh 最大可接受的两弦夹角 (度); 例如 32 -> 夹角<=32° 视为尖角
 * @param scales 弦窗半径 (点)
 */
export function detectCorners(
  pts: Pt[], angleThresh = 34, scales: number[] = [5, 9, 14], minSep = 7,
): CornerAnchor[] {
  const n = pts.length;
  if (n < 8) return [];
  const turn = new Float32Array(n); // 每点最小弦夹角 (越尖越小)
  for (let i = 0; i < n; i++) {
    let best = 180;
    for (const k of scales) {
      if (n < k * 2 + 2) continue;
      const p0 = pts[(i - k + n) % n];
      const p1 = pts[i];
      const p2 = pts[(i + k) % n];
      const v1: Pt = [p0[0] - p1[0], p0[1] - p1[1]];
      const v2: Pt = [p2[0] - p1[0], p2[1] - p1[1]];
      const l1 = Math.hypot(v1[0], v1[1]), l2 = Math.hypot(v2[0], v2[1]);
      if (l1 < 0.5 || l2 < 0.5) continue;
      let c = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2);
      c = Math.max(-1, Math.min(1, c));
      const ang = Math.acos(c) * 180 / Math.PI;
      if (ang < best) best = ang;
    }
    turn[i] = best;
  }
  // 候选: 夹角低于阈值且为局部极小 (最尖)
  const cand: CornerAnchor[] = [];
  for (let i = 0; i < n; i++) {
    if (turn[i] > angleThresh) continue;
    let isMin = true;
    for (let d = 1; d <= 4; d++) {
      if (turn[(i - d + n) % n] < turn[i] || turn[(i + d) % n] < turn[i]) { isMin = false; break; }
    }
    if (!isMin) continue;
    cand.push({
      index: i, point: pts[i], angleDeg: turn[i],
      strength: Math.max(0, Math.min(1, (angleThresh - turn[i]) / angleThresh)),
    });
  }
  // 非极大抑制 (按强度/尖锐度, 空间最小间隔)
  cand.sort((a, b) => a.angleDeg - b.angleDeg);
  const kept: CornerAnchor[] = [];
  for (const c of cand) {
    let tooClose = false;
    for (const k of kept) {
      let di = Math.abs(c.index - k.index);
      di = Math.min(di, n - di);
      if (di < minSep) { tooClose = true; break; }
    }
    if (!tooClose) kept.push(c);
  }
  kept.sort((a, b) => a.index - b.index);
  return kept;
}

/** 计算某点处沿环的局部切向 (用前后窗) */
export function localTangent(pts: Pt[], i: number, k = 4): Pt {
  const n = pts.length;
  const a = pts[(i - k + n) % n];
  const b = pts[(i + k) % n];
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const L = Math.hypot(dx, dy) || 1;
  return [dx / L, dy / L];
}
