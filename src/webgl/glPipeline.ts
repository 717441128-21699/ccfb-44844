// WebGL2 印面分割 + 多张对正的 GPU 实现。
// - 分割: 片元着色器计算红/纸对抗色度 rc 与 5x5 颗粒能量, 与 CPU segment.ts 同一公式;
// - 对正: 候选相似变换的 warp + IoU 评分、最终规范帧 warp 全部在 WebGL2 中完成
//   (搜索策略与 core/align/align.ts 一致: 四边形初值 -> 4 朝向粗搜 -> 细搜 -> 亚像素精修)。
import type { ColorStats } from '../core/segment/segment';
import { estimateQuadT } from '../core/align/align';
import type { Affine, Pt } from '../core/types';

const VERT = `#version 300 es
in vec2 aPos;
out vec2 vUv;
void main(){ vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;

// 分割: 输入照片纹理 (RGBA, 顶下行序), 输出 R=印泥概率 0..1, G=颗粒/40
const FRAG_SEG = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 outColor;
uniform sampler2D uImg;
uniform vec2 uRes;
uniform float uTred;
float rcAt(vec2 uv){ vec4 c = texture(uImg, uv); return c.r*255.0 - (c.g*255.0 + c.b*255.0)/2.0; }
void main(){
  vec2 px = 1.0 / uRes;
  float rc = rcAt(vUv);
  float sum = 0.0; float sum2 = 0.0; int n = 0;
  for (int y=-2; y<=2; y++){
    for (int x=-2; x<=2; x++){
      float v = rcAt(vUv + vec2(float(x), float(y)) * px);
      sum += v; sum2 += v*v; n++;
    }
  }
  float mean = sum / float(n);
  float var = max(0.0, sum2 / float(n) - mean*mean);
  float grain = sqrt(var);
  float pColor = smoothstep(uTred - 10.0, uTred + 14.0, rc);
  float gN = clamp((grain - 5.0) / 15.0, 0.0, 1.0);
  float p = 0.86*pColor + 0.10*gN + 0.12*pColor*gN;
  if (rc < uTred - 14.0) p *= 0.35;
  p = clamp(p, 0.0, 1.0);
  outColor = vec4(p, clamp(grain/40.0,0.0,1.0), 0.0, 1.0);
}`;

// warp 概率纹理到规范帧; 输出 R=warp 后概率
const FRAG_WARP = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 outColor;
uniform sampler2D uProb;
uniform mat3 uInv;   // 规范归一化坐标 -> 照片归一化坐标 (仿射逆, 齐次)
uniform vec2 uSrcRes;
void main(){
  // vUv 为目标(规范)顶下行序坐标 (0,0 左上)
  vec3 c = vec3(vUv.x, vUv.y, 1.0);
  vec3 p = uInv * c;
  vec2 srcUv = vec2(p.x, p.y);
  if (srcUv.x < 0.0 || srcUv.y < 0.0 || srcUv.x > 1.0 || srcUv.y > 1.0) { outColor = vec4(0.0); return; }
  float pr = texture(uProb, srcUv).r;
  outColor = vec4(pr, pr, pr, 1.0);
}`;

// IoU 评分: warp 移动蒙版 vs 共识; R=交集指示(计数用), G=并集指示
const FRAG_SCORE = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 outColor;
uniform sampler2D uProb;
uniform sampler2D uCons;
uniform mat3 uInv;
void main(){
  vec3 c = vec3(vUv.x, vUv.y, 1.0);
  vec3 p = uInv * c;
  float m = 0.0;
  if (p.x >= 0.0 && p.y >= 0.0 && p.x <= 1.0 && p.y <= 1.0) {
    m = step(0.5, texture(uProb, p.xy).r);
  }
  float cb = step(0.5, texture(uCons, vUv).r);
  outColor = vec4(m * cb, max(m, cb), 0.0, 1.0);
}`;

function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type)!;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error('Shader compile error: ' + gl.getShaderInfoLog(sh));
  }
  return sh;
}
function program(gl: WebGL2RenderingContext, vs: string, fs: string): WebGLProgram {
  const p = gl.createProgram()!;
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('Program link: ' + gl.getProgramInfoLog(p));
  return p;
}

/** Affine (顶下行序归一化坐标) -> 3x3 mat3 (列主序, 与 GLSL mat3 乘法约定一致) */
function affineToMat3(m: Affine): number[] {
  // 我们的仿射: x' = a x + b y + c ; y' = d x + e y + f ; 齐次向量 [x,y,1]
  // GLSL mat3 列主序: mat3(a,d,0, b,e,0, c,f,1) 使 mat*[x,y,1] = [a x+b y+c, d x+e y+f, 1]
  return [m.a, m.d, 0, m.b, m.e, 0, m.c, m.f, 1];
}
function invertAffine(m: Affine): Affine {
  const det = m.a * m.e - m.b * m.d;
  const ia = m.e / det, ib = -m.b / det, id = -m.d / det, ie = m.a / det;
  return { a: ia, b: ib, c: -(ia * m.c + ib * m.f), d: id, e: ie, f: -(id * m.c + ie * m.f) };
}
function decompose(m: Affine): { theta: number; s: number; tx: number; ty: number } {
  const s = Math.hypot(m.a, m.b);
  const theta = Math.atan2(m.d, m.a);
  const mx = m.a * 0.5 + m.b * 0.5 + m.c;
  const my = m.d * 0.5 + m.e * 0.5 + m.f;
  return { theta, s, tx: mx - 0.5, ty: my - 0.5 };
}
function buildT(theta: number, s: number, tx: number, ty: number): Affine {
  const ca = Math.cos(theta) * s, sa = Math.sin(theta) * s;
  return {
    a: ca, b: -sa,
    c: 0.5 + tx - (ca * 0.5 - sa * 0.5),
    d: sa, e: ca,
    f: 0.5 + ty - (sa * 0.5 + ca * 0.5),
  };
}

export interface GlSegmentResult {
  prob: Uint8Array; // 顶下行序 W*H, 0..255
  width: number; height: number;
  stats: ColorStats;
}

interface PhotoGpu {
  id: string;
  w: number; h: number;
  imgTex: WebGLTexture;
  probTex: WebGLTexture;
  probW: number; probH: number;
  prob: Float32Array; // CPU 侧概率 (用于四边形初值)
}

export class GlSealPipeline {
  gl: WebGL2RenderingContext;
  private pSeg: WebGLProgram;
  private pWarp: WebGLProgram;
  private pScore: WebGLProgram;
  private vao: WebGLVertexArrayObject;
  private fbo: WebGLFramebuffer;
  private photos: PhotoGpu[] = [];
  private consTex: WebGLTexture | null = null;

  constructor(public canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: false, alpha: false });
    if (!gl) throw new Error('当前浏览器不支持 WebGL2');
    this.gl = gl;
    this.pSeg = program(gl, VERT, FRAG_SEG);
    this.pWarp = program(gl, VERT, FRAG_WARP);
    this.pScore = program(gl, VERT, FRAG_SCORE);
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(this.pSeg, 'aPos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    // 三个程序的 aPos location 可能不同, 绘制前分别绑定
    this.fbo = gl.createFramebuffer()!;
  }

  private bindPos(prog: WebGLProgram): void {
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    const loc = gl.getAttribLocation(prog, 'aPos');
    if (loc >= 0) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    }
  }

  private makeTex(w: number, h: number, internal = 0x8058 /*RGBA8*/): WebGLTexture {
    const gl = this.gl;
    const t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  private renderToTex(tex: WebGLTexture, w: number, h: number, draw: () => void): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.viewport(0, 0, w, h);
    draw();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  /** 读取 R 通道; readPixels 原始行序即上传/着色所用的顶下行序 (不做翻转) */
  private readR(tex: WebGLTexture, w: number, h: number): Uint8Array {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const raw = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, raw);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const out = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) out[i] = raw[i * 4];
    return out;
  }

  /** 读取完整 RGBA (顶下行序) */
  private readRGBA(tex: WebGLTexture, w: number, h: number): Uint8Array {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const raw = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, raw);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return raw;
  }

  /** 导入并分割一张照片。source 为顶下行序 RGBA。stats 由主线程廉价统计后传入。 */
  segment(id: string, rgba: Uint8ClampedArray | Uint8Array, w: number, h: number, stats: ColorStats, maxDim = 1400): GlSegmentResult {
    const gl = this.gl;
    // 过大时先在 CPU 侧双线性缩到 maxDim (保持 WebGL 每像素处理)
    let data = rgba, W = w, H = h;
    if (Math.max(W, H) > maxDim) {
      const q = maxDim / Math.max(W, H);
      const nW = Math.round(W * q), nH = Math.round(H * q);
      data = resizeRgba(data, W, H, nW, nH);
      W = nW; H = nH;
    }
    const imgTex = this.makeTex(W, H);
    gl.bindTexture(gl.TEXTURE_2D, imgTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    const probTex = this.makeTex(W, H);
    this.renderToTex(probTex, W, H, () => {
      gl.useProgram(this.pSeg);
      this.bindPos(this.pSeg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, imgTex);
      gl.uniform1i(gl.getUniformLocation(this.pSeg, 'uImg'), 0);
      gl.uniform2f(gl.getUniformLocation(this.pSeg, 'uRes'), W, H);
      gl.uniform1f(gl.getUniformLocation(this.pSeg, 'uTred'), stats.tRed);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    });
    const probByte = this.readR(probTex, W, H);
    const prob = new Float32Array(W * H);
    for (let i = 0; i < prob.length; i++) prob[i] = probByte[i] / 255;
    this.photos.push({ id, w: W, h: H, imgTex, probTex, probW: W, probH: H, prob });
    return { prob: probByte, width: W, height: H, stats };
  }

  /** 对所有已分割照片做 WebGL 对正, 返回每张照片的归一化变换 T (顶下行序) */
  alignAll(): Array<{ id: string; T: Affine; iou: number }> {
    const gl = this.gl;
    const N = this.photos.length;
    // 四边形初值 (CPU, 用读回概率)
    const inits = this.photos.map(p => estimateQuadT(p.prob, p.probW, p.probH).T);
    // 初始共识: 参考 = 概率质量最大者
    const masses = this.photos.map(p => p.prob.reduce((s, v) => s + v, 0));
    const ref = masses.indexOf(Math.max(...masses));
    const RES = 128;
    const consTex = this.makeTex(RES, RES);
    const warpInto = (p: PhotoGpu, T: Affine, tex: WebGLTexture, res: number) => {
      const inv = invertAffine(T);
      this.renderToTex(tex, res, res, () => {
        gl.useProgram(this.pWarp);
        this.bindPos(this.pWarp);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, p.probTex);
        gl.uniform1i(gl.getUniformLocation(this.pWarp, 'uProb'), 0);
        gl.uniformMatrix3fv(gl.getUniformLocation(this.pWarp, 'uInv'), false, new Float32Array(affineToMat3(inv)));
        gl.uniform2f(gl.getUniformLocation(this.pWarp, 'uSrcRes'), p.probW, p.probH);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      });
    };
    const score = (p: PhotoGpu, T: Affine, cons: WebGLTexture): number => {
      const scoreTex = this.makeTex(RES, RES);
      const inv = invertAffine(T);
      this.renderToTex(scoreTex, RES, RES, () => {
        gl.useProgram(this.pScore);
        this.bindPos(this.pScore);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, p.probTex);
        gl.uniform1i(gl.getUniformLocation(this.pScore, 'uProb'), 0);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, cons);
        gl.uniform1i(gl.getUniformLocation(this.pScore, 'uCons'), 1);
        gl.uniformMatrix3fv(gl.getUniformLocation(this.pScore, 'uInv'), false, new Float32Array(affineToMat3(inv)));
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      });
      const px = this.readRGBA(scoreTex, RES, RES);
      gl.deleteTexture(scoreTex);
      let inter = 0, union = 0;
      for (let i = 0; i < RES * RES; i++) {
        if (px[i * 4] > 127) inter++;
        if (px[i * 4 + 1] > 127) union++;
      }
      return union ? inter / union : 0;
    };
    // 共识纹理 (CPU 中位数 -> 上传)
    const buildConsensus = (Ts: Affine[]): WebGLTexture => {
      const maps: Float32Array[] = this.photos.map((p, i) => {
        const t = this.makeTex(RES, RES);
        warpInto(p, Ts[i], t, RES);
        const b = this.readR(t, RES, RES);
        gl.deleteTexture(t);
        const f = new Float32Array(RES * RES);
        for (let k = 0; k < f.length; k++) f[k] = b[k] / 255;
        return f;
      });
      const med = new Uint8Array(RES * RES * 4);
      const tmp = new Float32Array(N);
      for (let i = 0; i < RES * RES; i++) {
        for (let k = 0; k < N; k++) tmp[k] = maps[k][i];
        tmp.sort();
        const v = N % 2 ? tmp[(N - 1) >> 1] : (tmp[N / 2 - 1] + tmp[N / 2]) / 2;
        const b = Math.round(v * 255);
        med[i * 4] = b; med[i * 4 + 1] = b; med[i * 4 + 2] = b; med[i * 4 + 3] = 255;
      }
      const tex = this.makeTex(RES, RES);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, RES, RES, 0, gl.RGBA, gl.UNSIGNED_BYTE, med);
      return tex;
    };

    let Ts = inits.slice();
    let cons = buildConsensus(Ts);
    this.consTex = cons;

    // 粗搜 (4 朝向 + 角/尺度) + 平移, 两轮
    const search = (i: number, coarse: boolean): { T: Affine; iou: number } => {
      const p = this.photos[i];
      const base = decompose(Ts[i]);
      let bestT = Ts[i];
      let bestS = score(p, bestT, cons);
      const tryT = (th: number, sc: number, tx: number, ty: number) => {
        const T = buildT(th, sc, tx, ty);
        const v = score(p, T, cons);
        if (v > bestS) { bestS = v; bestT = T; }
      };
      if (coarse) {
        for (let k = 0; k < 4; k++) {
          const rot = k * Math.PI / 2;
          const th0 = base.theta + rot;
          const rtx = Math.cos(rot) * base.tx - Math.sin(rot) * base.ty;
          const rty = Math.sin(rot) * base.tx + Math.cos(rot) * base.ty;
          for (let da = -6; da <= 6.001; da += 2)
            for (let ds = -8; ds <= 8.001; ds += 4)
              tryT(th0 + da * Math.PI / 180, base.s * (1 + ds / 100), rtx, rty);
        }
        const b = decompose(bestT);
        for (let dx = -0.03; dx <= 0.0301; dx += 0.01)
          for (let dy = -0.03; dy <= 0.0301; dy += 0.01)
            tryT(b.theta, b.s, b.tx + dx, b.ty + dy);
      }
      const b0 = decompose(bestT);
      for (let da = -1.5; da <= 1.501; da += 0.5)
        for (let ds = -2; ds <= 2.001; ds += 0.5)
          tryT(b0.theta + da * Math.PI / 180, b0.s * (1 + ds / 100), b0.tx, b0.ty);
      const b1 = decompose(bestT);
      for (let dx = -0.006; dx <= 0.0061; dx += 0.002)
        for (let dy = -0.006; dy <= 0.0061; dy += 0.002)
          tryT(b1.theta, b1.s, b1.tx + dx, b1.ty + dy);
      return { T: bestT, iou: bestS };
    };

    for (let round = 0; round < 2; round++) {
      for (let i = 0; i < N; i++) {
        const r = search(i, round === 0);
        Ts[i] = r.T;
      }
      gl.deleteTexture(cons);
      cons = buildConsensus(Ts);
      this.consTex = cons;
    }
    // 亚像素精修 (小步长)
    for (let i = 0; i < N; i++) {
      const p = this.photos[i];
      let b = decompose(Ts[i]);
      let bestT = Ts[i]; let bestS = score(p, bestT, cons);
      const tryT = (th: number, sc: number, tx: number, ty: number) => {
        const T = buildT(th, sc, tx, ty);
        const v = score(p, T, cons);
        if (v > bestS) { bestS = v; bestT = T; b = { theta: th, s: sc, tx, ty }; }
      };
      for (const step of [0.12, 0.05]) {
        for (const d of [-1, 0, 1]) tryT(b.theta + d * step * Math.PI / 180, b.s, b.tx, b.ty);
        for (const d of [-1, 0, 1]) tryT(b.theta, b.s * (1 + d * step / 100), b.tx, b.ty);
        for (const d of [-1, 0, 1]) tryT(b.theta, b.s, b.tx + d * 0.0008, b.ty);
        for (const d of [-1, 0, 1]) tryT(b.theta, b.s, b.tx, b.ty + d * 0.0008);
      }
      Ts[i] = bestT;
    }
    return this.photos.map((p, i) => ({ id: p.id, T: Ts[i], iou: score(p, Ts[i], cons) }));
  }

  /** 把某张照片的概率按 T warp 到 C×C 规范帧, 返回顶下行序 Uint8 (0..255) */
  warpCanonical(index: number, T: Affine, C: number): Uint8Array {
    const gl = this.gl;
    const p = this.photos[index];
    const tex = this.makeTex(C, C);
    const inv = invertAffine(T);
    this.renderToTex(tex, C, C, () => {
      gl.useProgram(this.pWarp);
      this.bindPos(this.pWarp);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, p.probTex);
      gl.uniform1i(gl.getUniformLocation(this.pWarp, 'uProb'), 0);
      gl.uniformMatrix3fv(gl.getUniformLocation(this.pWarp, 'uInv'), false, new Float32Array(affineToMat3(inv)));
      gl.uniform2f(gl.getUniformLocation(this.pWarp, 'uSrcRes'), p.probW, p.probH);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    });
    const out = this.readR(tex, C, C);
    gl.deleteTexture(tex);
    return out;
  }

  dispose(): void {
    const gl = this.gl;
    for (const p of this.photos) { gl.deleteTexture(p.imgTex); gl.deleteTexture(p.probTex); }
    if (this.consTex) gl.deleteTexture(this.consTex);
    gl.deleteFramebuffer(this.fbo);
    gl.deleteProgram(this.pSeg); gl.deleteProgram(this.pWarp); gl.deleteProgram(this.pScore);
    this.photos = [];
  }
}

/** 双线性缩放 RGBA (与 core imageutil 同约定) */
function resizeRgba(src: Uint8ClampedArray | Uint8Array, sw: number, sh: number, dw: number, dh: number): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(dw * dh * 4);
  const sx = sw / dw, sy = sh / dh;
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const fx = (x + 0.5) * sx - 0.5, fy = (y + 0.5) * sy - 0.5;
      const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
      const xa = Math.min(sw - 1, Math.max(0, x0)), xb = Math.min(sw - 1, Math.max(0, x0 + 1));
      const ya = Math.min(sh - 1, Math.max(0, y0)), yb = Math.min(sh - 1, Math.max(0, y0 + 1));
      const i00 = (ya * sw + xa) * 4, i10 = (ya * sw + xb) * 4, i01 = (yb * sw + xa) * 4, i11 = (yb * sw + xb) * 4;
      const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
      const o = (y * dw + x) * 4;
      for (let c = 0; c < 4; c++) {
        dst[o + c] = src[i00 + c] * w00 + src[i10 + c] * w10 + src[i01 + c] * w01 + src[i11 + c] * w11;
      }
    }
  }
  return dst;
}

export type { Pt };
