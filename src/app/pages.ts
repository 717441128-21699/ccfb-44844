// 四个页面的渲染与事件绑定: 照片导入 / 印面对正 / 刀味判别 / 矢量导出。
import {
  state, go, toast, loadFiles, generateSynth, removePhoto, runSegmentation,
  runAlignment, ensureWorker, workerInit, workerUpdate, setFeatureDecision,
  fetchReport, downloadText, exportPng,
} from './state';
import type { Route } from './state';
import type { KnifeFeature } from '../core/types';

const $ = <T extends HTMLElement = HTMLElement>(root: ParentNode, sel: string): T => root.querySelector(sel) as T;
const esc = (s: string) => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!));

function busyBar(): string {
  if (!state.busy) return '';
  return `<div class="status-line"><span class="spinner"></span><span>${esc(state.busy)}</span></div>
    <div class="progress"><i style="width:${Math.round(state.busyPct * 100)}%"></i></div>`;
}
function errBox(): string { return state.error ? `<div class="err-box">${esc(state.error)}</div>` : ''; }

/* ================= 1. 导入页 ================= */
export function renderImport(root: HTMLElement): void {
  const sealOpts = state.seals.map(s => `<option value="${s.id}" ${s.id === state.selectedSealId ? 'selected' : ''}>${s.name}（${s.mode === 'zhu' ? '朱文' : '白文'} · ${s.widthMm}mm）</option>`).join('');
  const pasteOpts = [['zhusha', '朱砂（正红）'], ['zhubiao', '朱磦（橘红·近纸色）'], ['laozhu', '老朱砂（暗红）']]
    .map(([id, n]) => `<option value="${id}" ${id === state.pasteId ? 'selected' : ''}>${n}</option>`).join('');
  const paperOpts = [['shengxuan', '生宣（纤维粗·洇边强）'], ['shuxuan', '熟宣（细腻）'], ['maobian', '毛边纸（黄·纤维）']]
    .map(([id, n]) => `<option value="${id}" ${id === state.paperId ? 'selected' : ''}>${n}</option>`).join('');

  root.innerHTML = `
    <h1 class="page-title">① 照片导入</h1>
    <p class="page-sub">导入同一方印的多张钤印照片（建议 3–5 张，2 张也可处理）；或直接合成带真值的样张用于验证。每张照片会先在 WebGL2 中完成印泥/纸张分割。</p>
    ${errBox()}${busyBar()}
    <div class="grid-2">
      <div class="card">
        <h2>导入钤印照片</h2>
        <div class="dropzone" id="dropzone">
          <div class="big">🖼️</div>
          <div><b>点击选择</b> 或把多张照片拖到这里</div>
          <div class="hint" style="margin-top:6px">支持 PNG / JPG / WebP；照片中印面大小、方向可不同</div>
          <input class="hidden-file" type="file" id="fileInput" accept="image/*" multiple />
        </div>
        <div class="row" style="margin-top:14px">
          <button class="btn" id="pickBtn">选择照片</button>
          <button class="btn ghost" id="toAlignBtn" ${state.segDone ? '' : 'disabled'}>分割完成，去对正 →</button>
        </div>
      </div>
      <div class="card">
        <h2>合成带真值样张（自检用）</h2>
        <div class="field"><label>印面（6 方带真值：朱文/白文、不同残破程度）</label>
          <select id="sealSel">${sealOpts}</select></div>
        <div class="grid-2" style="gap:10px">
          <div class="field"><label>印泥</label><select id="pasteSel">${pasteOpts}</select></div>
          <div class="field"><label>纸张</label><select id="paperSel">${paperOpts}</select></div>
        </div>
        <div class="field"><label>每张数据集照片数</label>
          <select id="countSel"><option value="5" ${state.count === 5 ? 'selected' : ''}>5 张（验收条件）</option>
          <option value="2" ${state.count === 2 ? 'selected' : ''}>2 张（弱证据条件）</option></select></div>
        <button class="btn jade" id="synthBtn" ${state.busy ? 'disabled' : ''}>🧪 合成并导入样张</button>
        <p class="hint" style="margin-top:10px">合成器按选定印泥/纸张模拟积墨、露白、纤维洇边、虚斑与毛边，并记录真值轮廓与每个虚斑位置，供评测对照。</p>
      </div>
    </div>
    <div class="card">
      <h2>照片清单（${state.photos.length}）</h2>
      ${state.photos.length === 0 ? '<p class="hint">尚未导入照片。</p>' : `<div class="photo-grid">
        ${state.photos.map((p, i) => `
          <div class="photo-cell">
            <span class="badge ${state.segDone ? 'ok' : ''}">${state.segDone ? '已分割' : '待分割'}</span>
            <button class="rm" data-rm="${p.id}" title="移除">×</button>
            <img src="${p.thumb}" alt="${esc(p.name)}" />
            <div class="meta" title="${esc(p.name)}">${i + 1}. ${esc(p.name)} <br/>${p.w}×${p.h} · ${p.source === 'synth' ? '合成' : '文件'}</div>
          </div>`).join('')}
      </div>`}
      <div class="row" style="margin-top:16px">
        <button class="btn" id="segBtn" ${state.photos.length && !state.busy ? '' : 'disabled'}>⚡ 开始 WebGL2 分割</button>
        <span class="hint">分割在 GPU 片元着色器中完成（红/纸色度 + 颗粒能量 + 自适应阈值）</span>
      </div>
    </div>`;

  const dz = $<HTMLDivElement>(root, '#dropzone');
  const fi = $<HTMLInputElement>(root, '#fileInput');
  $<HTMLButtonElement>(root, '#pickBtn').onclick = () => fi.click();
  dz.onclick = e => { if ((e.target as HTMLElement).tagName !== 'BUTTON') fi.click(); };
  fi.onchange = () => { if (fi.files) loadFiles(fi.files); fi.value = ''; };
  dz.ondragover = e => { e.preventDefault(); dz.classList.add('drag'); };
  dz.ondragleave = () => dz.classList.remove('drag');
  dz.ondrop = e => { e.preventDefault(); dz.classList.remove('drag'); if (e.dataTransfer?.files) loadFiles(e.dataTransfer.files); };
  $<HTMLSelectElement>(root, '#sealSel').onchange = e => { state.selectedSealId = (e.target as HTMLSelectElement).value; };
  $<HTMLSelectElement>(root, '#pasteSel').onchange = e => { state.pasteId = (e.target as HTMLSelectElement).value; };
  $<HTMLSelectElement>(root, '#paperSel').onchange = e => { state.paperId = (e.target as HTMLSelectElement).value; };
  $<HTMLSelectElement>(root, '#countSel').onchange = e => { state.count = Number((e.target as HTMLSelectElement).value); };
  $<HTMLButtonElement>(root, '#synthBtn').onclick = () => generateSynth();
  $<HTMLButtonElement>(root, '#segBtn').onclick = () => runSegmentation();
  $<HTMLButtonElement>(root, '#toAlignBtn').onclick = () => go('align');
  root.querySelectorAll<HTMLButtonElement>('[data-rm]').forEach(b => {
    b.onclick = e => { e.stopPropagation(); removePhoto(b.dataset.rm!); };
  });
}

/* ================= 2. 对正页 ================= */
const PHOTO_COLORS = ['#b3382c', '#2e6f9e', '#2e7d52', '#b08a2e', '#7a4fa3', '#c25e1e'];

export function renderAlign(root: HTMLElement): void {
  root.innerHTML = `
    <h1 class="page-title">② 印面对正</h1>
    <p class="page-sub">WebGL2 对每张照片估计印面四边形初值，再以多图中位数共识为目标做 4 朝向粗搜、细搜与亚像素精修，把大小、方向不一的印面对正到同一规范坐标。</p>
    ${errBox()}${busyBar()}
    ${state.photos.length === 0 ? `<div class="card"><p>还没有照片。</p><button class="btn" id="goImport">去导入 / 合成</button></div>` : `
    <div class="grid-2">
      <div class="card">
        <h2>对正叠加预览（${state.photos.length} 张着色叠合）</h2>
        <canvas class="stage-canvas" id="composite" width="900" height="900"></canvas>
        <div class="row" style="margin-top:12px">
          <button class="btn" id="alignBtn" ${state.segDone && !state.busy ? '' : 'disabled'}>🎯 执行 WebGL2 多图对正</button>
          <button class="btn ghost" id="toKnifeBtn" ${state.alignments ? '' : 'disabled'}>对正完成，去刀味判别 →</button>
        </div>
        ${!state.segDone ? '<p class="hint" style="margin-top:8px">请先在导入页完成 WebGL2 分割。</p>' : ''}
      </div>
      <div class="card">
        <h2>每张照片的变换与重合度</h2>
        ${state.alignments ? `<div class="report-table-wrap" style="max-height:420px">
          <table class="data"><thead><tr><th>照片</th><th>旋转°</th><th>尺度</th><th>IoU</th></tr></thead>
          <tbody>${state.alignments.map((a, i) => {
            const th = (Math.atan2(a.T.d, a.T.a) * 180 / Math.PI);
            const sc = Math.hypot(a.T.a, a.T.b);
            return `<tr><td><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${PHOTO_COLORS[i % PHOTO_COLORS.length]};margin-right:6px"></span>${esc(state.photos[i]?.name ?? a.id).slice(0, 26)}</td>
              <td>${th.toFixed(1)}</td><td>${sc.toFixed(3)}</td>
              <td><b style="color:${a.iou > 0.9 ? 'var(--jade)' : 'var(--gold)'}">${(a.iou * 100).toFixed(1)}%</b></td></tr>`;
          }).join('')}</tbody></table></div>
        <p class="hint" style="margin-top:10px">IoU 为该照片 warp 后与中位数共识的二值重合度；刀刻残破在所有照片同一位置，虚斑/毛边每张不同，共识融合后被抑制。</p>`
        : `<p class="hint">尚未对正。点击左侧按钮，GPU 将完成候选变换评分（warp + IoU 归约）。</p>`}
      </div>
    </div>`}`;

  const goImp = $<HTMLButtonElement>(root, '#goImport');
  if (goImp) goImp.onclick = () => go('import');
  const ab = $<HTMLButtonElement>(root, '#alignBtn');
  if (ab) ab.onclick = () => runAlignment();
  const tk = $<HTMLButtonElement>(root, '#toKnifeBtn');
  if (tk) tk.onclick = () => { workerInit(); go('knife'); };

  const cv = $<HTMLCanvasElement>(root, '#composite');
  if (cv && state.canon) drawComposite(cv, state.canon);
  else if (cv) drawEmptyComposite(cv);
}

function drawEmptyComposite(cv: HTMLCanvasElement): void {
  const ctx = cv.getContext('2d')!;
  ctx.fillStyle = '#efe6d2'; ctx.fillRect(0, 0, 900, 900);
  ctx.fillStyle = '#a99a7d'; ctx.font = '20px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('对正后在此显示多图叠合', 450, 460);
}

function drawComposite(cv: HTMLCanvasElement, canon: Uint8Array[]): void {
  const C = state.C;
  const off = document.createElement('canvas'); off.width = C; off.height = C;
  const octx = off.getContext('2d')!;
  const img = octx.createImageData(C, C);
  // 纸色底
  for (let i = 0; i < C * C; i++) { img.data[i * 4] = 247; img.data[i * 4 + 1] = 241; img.data[i * 4 + 2] = 227; img.data[i * 4 + 3] = 255; }
  // 逐照片着色叠合 (alpha 累加)
  for (let k = 0; k < canon.length; k++) {
    const col = hexToRgb(PHOTO_COLORS[k % PHOTO_COLORS.length]);
    const mask = canon[k];
    for (let i = 0; i < C * C; i++) {
      const a = mask[i] / 255 * 0.34;
      if (a <= 0.01) continue;
      const o = i * 4;
      img.data[o] = img.data[o] * (1 - a) + col[0] * a;
      img.data[o + 1] = img.data[o + 1] * (1 - a) + col[1] * a;
      img.data[o + 2] = img.data[o + 2] * (1 - a) + col[2] * a;
    }
  }
  octx.putImageData(img, 0, 0);
  const ctx = cv.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.clearRect(0, 0, 900, 900);
  ctx.drawImage(off, 0, 0, 900, 900);
}
function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/* ================= 3. 刀味判别页 ================= */
const KIND_LABEL: Record<KnifeFeature['kind'], string> = {
  notch: '刀刻缺口', corner: '刀刻转角', blob: '碎墨点', hole: '内孔/字口', hair: '纤维毛边', bump: '边缘圆鼓',
};

export function renderKnife(root: HTMLElement): void {
  if (state.canon && !state.dto && !state.workerReady) {
    // 首次进入自动启动 Worker
    setTimeout(() => workerInit(), 60);
  }
  const dto = state.dto;
  const kept = dto?.features.filter(f => f.decision === 'keep').length ?? 0;
  const removed = dto?.features.length ? dto.features.length - kept : 0;
  root.innerHTML = `
    <h1 class="page-title">③ 刀味判别</h1>
    <p class="page-sub">Web Worker 中完成多图中位数融合、跨照片重现率与颗粒形状判别：同一位置反复出现、切边直、尖角锐的保留为刀味；每张不同、圆整颗粒粗的判为印泥虚斑/纸纤维。尖角作为贝塞尔拟合锚点，不被圆掉。</p>
    ${errBox()}${busyBar()}
    <div class="stat-chips">
      <div class="chip"><b>${dto ? (dto.nodeStats.reductionRatio * 100).toFixed(1) + '%' : '—'}</b>曲线节点压缩（vs 逐像素描边）</div>
      <div class="chip"><b>${dto?.nodeStats.exportedAnchorNodes ?? '—'}</b>导出锚点 / 逐像素 ${dto?.nodeStats.pixelTraceNodes ?? '—'}</div>
      <div class="chip"><b style="color:var(--vermilion)">${kept}</b>保留刀味特征</div>
      <div class="chip"><b style="color:#8a8070">${removed}</b>剔除虚斑/杂孔</div>
      <div class="chip">印面类型 <span class="pill ${dto?.mode === 'bai' ? 'bai' : 'zhu'}">${dto ? (dto.mode === 'bai' ? '白文（红底白字）' : dto.mode === 'zhu' ? '朱文（红线）' : '自动') : '判别中'}</span></div>
    </div>
    <div class="knife-layout">
      <div class="card">
        <h2>矢量印面预览（贝塞尔，尖角保留）</h2>
        <div class="svg-stage"><div class="svg-wrap" id="svgWrap">
          ${dto ? dto.svg : '<div style="padding:80px 0;text-align:center;color:var(--ink-soft)"><span class="spinner" style="display:inline-block;vertical-align:middle"></span> Worker 正在融合判别与拟合…</div>'}
          ${dto ? markerOverlay(dto.features) : ''}
        </div></div>
        <div class="row" style="margin-top:12px">
          <span class="hint">标记：<b style="color:var(--vermilion)">红</b>=保留刀味缺口 · <b style="color:#8a8070">灰</b>=判虚斑 · 点击标记可定位</span>
        </div>
        <div class="row" style="margin-top:10px">
          <span class="hint">印泥色：</span>
          ${[['#b3382c', '朱砂红'], ['#22201c', '墨黑'], ['#9a6b1f', '泥金']].map(([c, n]) =>
            `<button class="btn small ghost fill-swatch" data-fill="${c}" style="${state.fill === c ? 'outline:2px solid var(--vermilion);outline-offset:2px' : ''}">${n}</button>`).join('')}
        </div>
      </div>
      <div class="card">
        <h2>判别参数与特征清单</h2>
        <div class="field">
          <label>尖角灵敏度（夹角上限，度）：<b id="angleVal">${state.angleGate}</b></label>
          <input type="range" id="angleRange" min="80" max="150" step="2" value="${state.angleGate}" />
          <span class="hint">越小只保留越尖的转折；90° 字口转折约为 90。调整后松开鼠标重新拟合。</span>
        </div>
        <div class="field">
          <label>跨照片重现率门限：<b id="persVal">${state.persistenceGate.toFixed(2)}</b></label>
          <input type="range" id="persRange" min="0.2" max="0.8" step="0.02" value="${state.persistenceGate}" />
          <span class="hint">5 张时建议 0.5；只有 2 张时自动改用颗粒形状判定。</span>
        </div>
        <div class="feature-list" id="featureList">
          ${dto ? dto.features.map(f => featureItem(f)).join('') : '<p class="hint">等待分析结果…</p>'}
        </div>
        <div class="row" style="margin-top:12px">
          <button class="btn" id="toExportBtn" ${dto ? '' : 'disabled'}>进入矢量导出 →</button>
        </div>
      </div>
    </div>`;

  // 滑块: input 只更新标签, change(松开) 才提交 Worker
  const ar = $<HTMLInputElement>(root, '#angleRange');
  if (ar) {
    ar.oninput = () => { $<HTMLElement>(root, '#angleVal').textContent = ar.value; };
    ar.onchange = () => { state.angleGate = Number(ar.value); workerUpdate({}); };
  }
  const pr = $<HTMLInputElement>(root, '#persRange');
  if (pr) {
    pr.oninput = () => { $<HTMLElement>(root, '#persVal').textContent = Number(pr.value).toFixed(2); };
    pr.onchange = () => { state.persistenceGate = Number(pr.value); workerUpdate({}); };
  }
  root.querySelectorAll<HTMLButtonElement>('.fill-swatch').forEach(b => {
    b.onclick = () => workerUpdate({ fill: b.dataset.fill! });
  });
  root.querySelectorAll<HTMLButtonElement>('[data-decide]').forEach(b => {
    b.onclick = () => {
      const id = b.dataset.fid!;
      const f = state.dto?.features.find(x => x.id === id);
      if (!f) return;
      const next = b.dataset.decide as 'keep' | 'remove';
      setFeatureDecision(f, next);
    };
  });
  root.querySelectorAll<HTMLElement>('.feature-item').forEach(it => {
    it.onclick = e => {
      if ((e.target as HTMLElement).closest('button')) return;
      state.selFeatureId = it.dataset.fid ?? null;
      root.querySelectorAll('.feature-item').forEach(x => x.classList.toggle('sel', x === it));
      const mk = root.querySelector(`[data-mk="${it.dataset.fid}"]`);
      mk?.scrollIntoView({ block: 'center', behavior: 'smooth' });
    };
  });
  root.querySelectorAll<SVGElement>('[data-mk]').forEach(mk => {
    mk.addEventListener('click', () => {
      const id = mk.getAttribute('data-mk')!;
      state.selFeatureId = id;
      const it = root.querySelector(`.feature-item[data-fid="${id}"]`);
      it?.scrollIntoView({ block: 'center', behavior: 'smooth' });
      root.querySelectorAll<HTMLElement>('.feature-item').forEach(x => x.classList.toggle('sel', x.dataset.fid === id));
    });
  });
  const te = $<HTMLButtonElement>(root, '#toExportBtn');
  if (te) te.onclick = () => go('export');
}

function markerOverlay(features: KnifeFeature[]): string {
  const W = state.sizeMm, C = state.C, k = W / C;
  const items = features.map(f => {
    const color = f.decision === 'keep' ? '#b3382c' : '#7d7466';
    let poly = '';
    if (f.segmentPx && f.segmentPx.length > 1) {
      const pts = f.segmentPx.map(p => `${(p[0] * k).toFixed(2)},${(p[1] * k).toFixed(2)}`).join(' ');
      poly = `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="0.14" opacity="0.9" data-mk="${f.id}" class="mk"/>`;
    }
    const r = f.kind === 'hole' ? 0.28 : 0.2;
    return `${poly}<circle cx="${f.xMm.toFixed(2)}" cy="${f.yMm.toFixed(2)}" r="${r}" fill="${color}" fill-opacity="0.75" stroke="#fff8ee" stroke-width="0.05" data-mk="${f.id}" class="mk"/>`;
  }).join('');
  return `<svg class="marker-overlay" viewBox="0 0 ${W} ${W}" preserveAspectRatio="none">${items}</svg>`;
}

function featureItem(f: KnifeFeature): string {
  const dec = state.overrides[f.id] ?? f.decision;
  const pct = (v: number) => Math.round(v * 100);
  return `<div class="feature-item ${dec}" data-fid="${f.id}">
    <div class="feature-head">
      <span class="pill ${f.kind === 'notch' ? 'zhu' : 'bai'}">${KIND_LABEL[f.kind] ?? f.kind}</span>
      <span>${f.id}</span>
      <button class="switch ${dec}" data-decide="${dec === 'keep' ? 'remove' : 'keep'}" data-fid="${f.id}">${dec === 'keep' ? '保留 ✓（点击剔除）' : '剔除（点击保留）'}</button>
    </div>
    <div class="feature-reason">${esc(f.reason)}</div>
    <div class="scorebars">
      <span>重现</span><span class="bar"><i style="width:${pct(f.persistence)}%"></i></span><span>${pct(f.persistence)}%</span>
      <span>直边</span><span class="bar"><i style="width:${pct(f.straightness)}%"></i></span><span>${pct(f.straightness)}%</span>
      <span>颗粒低</span><span class="bar"><i style="width:${pct(1 - f.graininess)}%"></i></span><span>${pct(1 - f.graininess)}%</span>
    </div>
  </div>`;
}

/* ================= 4. 导出页 ================= */
export function renderExport(root: HTMLElement): void {
  fetchReport();
  const dto = state.dto;
  const rep = state.report;
  const k5 = rep?.headline?.k5;
  const k2 = rep?.twoPhoto?.k2;
  root.innerHTML = `
    <h1 class="page-title">④ 矢量导出与真值评测</h1>
    <p class="page-sub">输出毫米坐标的平滑贝塞尔 SVG（尖角为独立锚点，不被圆化），可直接用于印谱排版与文创雕刻；同时提供合成真值矩阵的量化验收报告。</p>
    ${errBox()}
    <div class="grid-2">
      <div class="card export-preview">
        <h2 style="justify-content:flex-start">最终矢量印面</h2>
        <div class="svg-stage">${dto ? dto.svg : '<p class="hint" style="padding:60px 0">尚未生成矢量，请先完成刀味判别。</p>'}</div>
        <div class="row" style="justify-content:center;margin-top:14px">
          <div class="field" style="margin:0;width:150px"><label>印面边长 (mm)</label>
            <input type="number" id="sizeMmInput" min="10" max="120" step="0.5" value="${state.sizeMm}" /></div>
          <button class="btn ghost" id="applySize">应用尺寸并重算</button>
        </div>
        <div class="row" style="justify-content:center;margin-top:12px">
          <button class="btn" id="dlSvg" ${dto ? '' : 'disabled'}>⬇ 下载 SVG（贝塞尔）</button>
          <button class="btn jade" id="dlPng" ${dto ? '' : 'disabled'}>⬇ 下载高清 PNG（48 px/mm）</button>
          <button class="btn ghost" id="dlJson" ${dto ? '' : 'disabled'}>⬇ 导出特征/节点 JSON</button>
        </div>
      </div>
      <div>
        <div class="card">
          <h2>验收指标（合成真值矩阵 · 5 张）</h2>
          ${k5 ? verdictCards(k5, rep.headline.pass) : `<p class="hint">正在加载评测报告…（运行 <code>npm run benchmark</code> 生成 reports/benchmark-report.json）</p>`}
        </div>
        <div class="card">
          <h2>两张照片条件</h2>
          ${k2 ? `<div class="metric-grid">
            <div class="metric-card ${k2.cornerRetention >= 0.9 ? 'pass' : 'fail'}"><div class="v">${(k2.cornerRetention * 100).toFixed(0)}%</div><div class="l">尖角保留率</div></div>
            <div class="metric-card ${k2.minNodeReduction >= 0.9 ? 'pass' : 'fail'}"><div class="v">${(k2.minNodeReduction * 100).toFixed(1)}%</div><div class="l">最低节点压缩</div></div>
            <div class="metric-card"><div class="v">${k2.avgDeviationMmMean.toFixed(3)}</div><div class="l">平均偏差 mm</div></div>
            <div class="metric-card"><div class="v">${(k2.notchRetention * 100).toFixed(0)}%</div><div class="l">缺口保留</div></div>
          </div>` : '<p class="hint">—</p>'}
          <p class="hint" style="margin-top:10px">两张照片时重现率证据减弱，判别切换到虚斑颗粒形状（直边度/尖角/微粗糙）；尖角仍作为硬锚点拟合。</p>
        </div>
      </div>
    </div>
    <div class="card">
      <h2>逐组评测明细（${rep?.k5Reports?.length ?? 0} 组 5 张 + ${rep?.k2Reports?.length ?? 0} 组 2 张）</h2>
      ${rep ? reportTables(rep) : '<p class="hint">评测报告将在 benchmark 运行后显示；也可查看 <code>reports/benchmark-report.md</code> 与 <code>reports/overlays/</code> 对照图。</p>'}
    </div>
    <div class="card">
      <h2>工程与复现</h2>
      <p class="kv">技术栈：TypeScript + Vite；印面分割与多张对正使用 <b>WebGL2</b> 片元着色器/GPU warp-IoU；刀味/虚斑判别与贝塞尔拟合在 <b>Web Worker</b> 中运行；其余为 TypeScript。</p>
      <p class="kv" style="margin-top:8px">复现合成数据与量化验收：<code>npm install</code> → <code>npm run gen-data</code>（生成 samples/ 照片与真值）→ <code>npm run benchmark</code>（全量 6 印面 × 3 印泥 × 3 纸张矩阵 + 2 张条件，输出 reports/benchmark-report.md/json 与叠加对照图）；界面开发：<code>npm run dev</code>；构建：<code>npm run build</code>。</p>
    </div>`;

  const sizeInput = $<HTMLInputElement>(root, '#sizeMmInput');
  $<HTMLButtonElement>(root, '#applySize').onclick = () => {
    const v = Number(sizeInput.value);
    if (v >= 10 && v <= 120) { state.sizeMm = v; workerInit(); toast(`已按 ${v}mm 重新生成毫米坐标`); }
    else toast('尺寸需在 10–120 mm 之间');
  };
  $<HTMLButtonElement>(root, '#dlSvg').onclick = () => {
    if (dto) downloadText(`yinbian-${state.truthSeal?.id ?? 'seal'}-${state.sizeMm}mm.svg`, dto.svg, 'image/svg+xml');
  };
  $<HTMLButtonElement>(root, '#dlPng').onclick = () => {
    if (dto) exportPng(dto.svg, dto.sizeMmW, dto.sizeMmH, 48);
  };
  $<HTMLButtonElement>(root, '#dlJson').onclick = () => {
    if (dto) downloadText(`yinbian-features.json`, JSON.stringify({
      sealMm: { w: dto.sizeMmW, h: dto.sizeMmH }, mode: dto.mode, nodeStats: dto.nodeStats,
      features: dto.features, paths: dto.pathMeta,
    }, null, 2), 'application/json');
  };
}

function verdictCards(k5: any, pass: boolean): string {
  const cards: Array<[string, string, boolean, string]> = [
    [`${k5.avgDeviationMmMean.toFixed(3)}`, '平均轮廓偏差 mm（要求 ≤ 0.05）', k5.avgDeviationMmMean <= 0.05, `最差单方 ${k5.avgDeviationWorst.toFixed(3)}`],
    [`${(k5.notchRetention * 100).toFixed(1)}%`, `刀刻缺口保留（${k5.notchKept}/${k5.notchTotal}，要求 ≥95%）`, k5.notchRetention >= 0.95, '跨印面/印泥/纸张汇总'],
    [`${(k5.artifactFalseRate * 100).toFixed(2)}%`, `虚斑误留率（${k5.artifactFalseKept}/${k5.artifactEdgeTotal}，要求 ≤5%）`, k5.artifactFalseRate <= 0.05, '边缘虚斑区域统计'],
    [`${(k5.minNodeReduction * 100).toFixed(1)}%`, '最低曲线节点压缩（要求 ≥90%）', k5.minNodeReduction >= 0.9, '对比逐像素描边'],
    [`${(k5.cornerRetention * 100).toFixed(0)}%`, `尖角转折保留（${k5.cornerKept}/${k5.cornerTotal}）`, k5.cornerRetention >= 0.9, '90° 转折不圆化'],
    [`${k5.passCount}/${k5.datasets}`, '单组全项通过', pass, pass ? '🎉 总验收通过' : '部分组未达标，见明细'],
  ];
  return `<div class="metric-grid">${cards.map(([v, l, ok, sub]) => `
    <div class="metric-card ${ok ? 'pass' : 'fail'}"><div class="v">${v}</div><div class="l">${l}</div><div class="hint">${sub}</div></div>`).join('')}</div>
    <div class="err-box" style="display:${pass ? 'none' : 'block'};background:#eaf4ee;border-color:#b9d8c6;color:var(--jade)">
      注：偏差/保留率按合成真值的最佳相似配准后统计；界面内可用特征开关人工复核。</div>`;
}

function reportTables(rep: any): string {
  const row5 = (r: any) => `<tr>
    <td>${esc(r.sealName)}</td><td>${r.pasteId}/${r.paperId}</td>
    <td>${r.avgDeviationMm.toFixed(3)}</td><td>${r.p95DeviationMm.toFixed(3)}</td>
    <td>${(r.notchRetention * 100).toFixed(0)}%</td><td>${(r.cornerRetention * 100).toFixed(0)}%</td>
    <td>${(r.artifactFalseRate * 100).toFixed(1)}%</td><td>${(r.nodeReduction * 100).toFixed(1)}%</td>
    <td class="${r.passed ? 'tag-pass' : 'tag-fail'}">${r.passed ? 'PASS' : 'FAIL'}</td></tr>`;
  const row2 = (r: any) => `<tr>
    <td>${esc(r.sealName)}</td><td>${r.pasteId}/${r.paperId}</td>
    <td>${r.avgDeviationMm.toFixed(3)}</td><td>${(r.notchRetention * 100).toFixed(0)}%</td>
    <td>${(r.cornerRetention * 100).toFixed(0)}%</td><td>${(r.nodeReduction * 100).toFixed(1)}%</td>
    <td class="${r.nodeReduction >= 0.9 && r.cornerRetention >= 0.9 ? 'tag-pass' : 'tag-fail'}">OK</td></tr>`;
  return `
  <h3 style="font-family:var(--serif);margin:6px 0 8px">5 张照片矩阵（${rep.k5Reports.length} 组）</h3>
  <div class="report-table-wrap"><table class="data"><thead><tr>
    <th>印面</th><th>印泥/纸</th><th>偏差mm</th><th>p95</th><th>缺口</th><th>尖角</th><th>虚斑误留</th><th>节点压缩</th><th>结果</th>
  </tr></thead><tbody>${rep.k5Reports.map(row5).join('')}</tbody></table></div>
  <h3 style="font-family:var(--serif);margin:18px 0 8px">2 张照片条件（${rep.k2Reports.length} 组）</h3>
  <div class="report-table-wrap"><table class="data"><thead><tr>
    <th>印面</th><th>印泥/纸</th><th>偏差mm</th><th>缺口</th><th>尖角</th><th>节点压缩</th><th>结果</th>
  </tr></thead><tbody>${rep.k2Reports.map(row2).join('')}</tbody></table></div>`;
}

export const PAGE_RENDERERS: Record<Route, (root: HTMLElement) => void> = {
  import: renderImport,
  align: renderAlign,
  knife: renderKnife,
  export: renderExport,
};
