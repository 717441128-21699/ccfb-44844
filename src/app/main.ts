// 应用入口: 顶栏步骤导航 + hash 路由 + 全局状态渲染。
import { state, subscribe, fetchReport } from './state';
import { PAGE_RENDERERS } from './pages';
import type { Route } from './state';

const ROUTES: Route[] = ['import', 'align', 'knife', 'export'];
const STEPS: Array<{ route: Route; num: string; label: string }> = [
  { route: 'import', num: '1', label: '照片导入' },
  { route: 'align', num: '2', label: '印面对正' },
  { route: 'knife', num: '3', label: '刀味判别' },
  { route: 'export', num: '4', label: '矢量导出' },
];

const app = document.getElementById('app')!;

function shell(): string {
  return `
  <header class="app-header">
    <div class="header-inner">
      <a class="brand" href="#/import">
        <span class="seal-logo">印</span>
        <span><h1>印辨 · 刀味矢量</h1><small>多钤印照片 → 干净贝塞尔印面 · WebGL2 + Web Worker</small></span>
      </a>
      <nav class="stepper">
        ${STEPS.map(s => `
          <button class="step-btn" data-route="${s.route}">
            <span class="num">${s.num}</span>${s.label}
          </button>`).join('')}
      </nav>
    </div>
  </header>
  <main id="view"></main>
  <div class="toast" id="toast"></div>`;
}

function currentRoute(): Route {
  const h = location.hash.replace(/^#\//, '') as Route;
  return ROUTES.includes(h) ? h : 'import';
}

function render(): void {
  if (!app.querySelector('.app-header')) app.innerHTML = shell();
  state.route = currentRoute();
  // 步骤高亮 / 完成态
  const order: Route[] = ['import', 'align', 'knife', 'export'];
  const reached: Record<Route, boolean> = {
    import: state.photos.length > 0,
    align: state.segDone,
    knife: !!state.alignments,
    export: !!state.dto,
  };
  const curIdx = order.indexOf(state.route);
  app.querySelectorAll<HTMLButtonElement>('.step-btn').forEach(btn => {
    const r = btn.dataset.route as Route;
    btn.classList.toggle('active', r === state.route);
    btn.classList.toggle('done', reached[r] || order.indexOf(r) < curIdx);
  });
  const view = document.getElementById('view')!;
  PAGE_RENDERERS[state.route](view);
  // toast
  const toastEl = document.getElementById('toast');
  if (toastEl) {
    toastEl.textContent = state.toast ?? '';
    toastEl.classList.toggle('show', !!state.toast);
  }
  // 全局忙碌遮罩提示 (非阻塞条已在页内; 这里仅锁定可感知状态)
  document.body.style.cursor = state.busy ? 'progress' : '';
}

app.addEventListener('click', e => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('.step-btn');
  if (btn?.dataset.route) { location.hash = `#/${btn.dataset.route}`; }
});
window.addEventListener('hashchange', render);
subscribe(render);

// 启动
if (!location.hash) location.hash = '#/import';
render();

// 预取评测报告 (导出页也会触发)
fetchReport();
