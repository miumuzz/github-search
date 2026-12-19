const queryEl = document.getElementById('query');
const extraEl = document.getElementById('extra');
const useAiEl = document.getElementById('use-ai');
const form = document.getElementById('search-form');
const submitBtn = document.getElementById('submit');
const loadingEl = document.getElementById('loading');
const loadingText = document.getElementById('loading-text');
const summaryEl = document.getElementById('summary');
const resultsEl = document.getElementById('results');
const statusEl = document.getElementById('status');
const similarRepoEl = document.getElementById('similar-repo');
const similarBtn = document.getElementById('similar-btn');
const settingsOpenBtn = document.getElementById('settings-open');
const settingsModal = document.getElementById('settings-modal');
const settingsCloseBtn = document.getElementById('settings-close');
const settingsCancelBtn = document.getElementById('settings-cancel');
const settingsForm = document.getElementById('settings-form');
const settingsSaveBtn = document.getElementById('settings-save');
const settingsClearBtn = document.getElementById('settings-clear');
const settingsErrorEl = document.getElementById('settings-error');
const llmBaseEl = document.getElementById('llm-base');
const llmKeyEl = document.getElementById('llm-key');
const llmModelEl = document.getElementById('llm-model');
const llmKeyHint = document.getElementById('llm-key-hint');
const llmFetchModelsBtn = document.getElementById('llm-fetch-models');
const llmModelSelect = document.getElementById('llm-model-select');
const llmModelHint = document.getElementById('llm-model-hint');
const MODEL_HINT_DEFAULT = '模型名会随服务商更新；可点「获取模型列表」按你的 key 查询可用模型。';
const embeddingBaseEl = document.getElementById('embedding-base');
const embeddingKeyEl = document.getElementById('embedding-key');
const embeddingModelEl = document.getElementById('embedding-model');
const embeddingKeyHint = document.getElementById('embedding-key-hint');
const githubTokenEl = document.getElementById('github-token');
const githubTokenHint = document.getElementById('github-token-hint');
const settingsClearEmbeddingBtn = document.getElementById('settings-clear-embedding');
const settingsClearTokenBtn = document.getElementById('settings-clear-token');
const sortModeEl = document.getElementById('sort-mode');
const themeToggleEl = document.getElementById('theme-toggle');

let loadingTimer = null;
let loadingStart = 0;
let lastStatus = null;
let settingsInitial = null;

function applyTheme(theme) {
  const mode = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', mode);
  if (themeToggleEl) {
    themeToggleEl.textContent = mode === 'dark' ? '☀ 浅色模式' : '🌙 暗夜模式';
    themeToggleEl.title = mode === 'dark' ? '切换到浅色模式' : '切换到暗夜模式';
  }
}

function toggleTheme() {
  const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  applyTheme(next);
  try { localStorage.setItem('github_search_theme', next); } catch (err) {}
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function fmtNumber(n) {
  n = Number(n) || 0;
  if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
  if (n >= 1000) return (n / 1000).toFixed(1) + 'k';
  return String(n);
}

function safeGithubUrl(url) {
  return typeof url === 'string' && url.startsWith('https://github.com/') ? url : null;
}

async function loadStatus() {
  try {
    const res = await fetch('/api/status');
    const s = await res.json();
    lastStatus = s;
    const bits = [];
    bits.push(s.llm_configured ? ('AI 聊天：' + s.model) : 'AI 聊天：未配置（规则模式）');
    bits.push(s.embedding_configured ? ('语义检索：' + s.embedding_model) : '语义检索：未配置');
    bits.push(s.github_token ? 'GitHub Token：已配置' : 'GitHub Token：未配置（匿名限流）');
    statusEl.textContent = bits.join(' · ');
    statusEl.title = 'AI 聊天：理解需求和验收候选；未配置时用规则模式。\n语义检索：embedding 语义匹配；未配置时只用关键词/规则匹配。\nGitHub Token：提高 GitHub API 搜索额度；未配置时匿名限流，但仍能搜索。';
    statusEl.classList.toggle('warn', !s.llm_configured);
    if (!s.llm_configured) {
      useAiEl.checked = false;
      useAiEl.disabled = true;
    } else {
      const wasDisabled = useAiEl.disabled;
      useAiEl.disabled = false;
      if (wasDisabled) useAiEl.checked = true;
    }
    if (sortModeEl && Array.isArray(s.sort_modes) && s.sort_modes.length) {
      let savedSort = null;
      try { savedSort = localStorage.getItem('github_search_sort'); } catch (err) {}
      if (savedSort === 'balanced') savedSort = 'relevance';
      if (savedSort === 'recent') savedSort = 'updated';
      const current = savedSort || sortModeEl.value;
      sortModeEl.replaceChildren();
      for (const mode of s.sort_modes) {
        sortModeEl.appendChild(new Option(mode.label, mode.id));
      }
      const ids = s.sort_modes.map((mode) => mode.id);
      if (ids.includes(current)) {
        sortModeEl.value = current;
      } else if (ids.includes('relevance')) {
        sortModeEl.value = 'relevance';
      } else {
        sortModeEl.selectedIndex = 0;
      }
    }
    return s;
  } catch (err) {
    statusEl.textContent = '无法读取配置：' + err.message;
    statusEl.classList.add('warn');
    return null;
  }
}

async function postJson(url, payload) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const text = await res.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch (err) {
    throw new Error('服务端返回异常：' + text.slice(0, 200));
  }
  if (!res.ok) {
    if (res.status === 404 && data.error === 'not found') {
      throw new Error('这个服务还是旧版本，或你打开的不是新启动的地址。请重启 python app.py，并使用启动时显示的端口（例如 8766）。');
    }
    throw new Error(data.error || ('HTTP ' + res.status));
  }
  return data;
}

function showSettingsError(message) {
  if (!message) {
    settingsErrorEl.textContent = '';
    settingsErrorEl.classList.add('hidden');
    return;
  }
  settingsErrorEl.textContent = message;
  settingsErrorEl.classList.remove('hidden');
}

async function openSettings() {
  if (!lastStatus) await loadStatus();
  const s = lastStatus || {};
  llmBaseEl.value = s.llm_base_url || '';
  llmModelEl.value = s.llm_model || s.model || '';
  llmKeyEl.value = '';
  llmModelSelect.replaceChildren();
  llmModelSelect.classList.add('hidden');
  llmModelHint.textContent = MODEL_HINT_DEFAULT;
  if (s.llm_api_key_set) {
    llmKeyEl.placeholder = '已保存 Key，留空表示不修改';
    llmKeyHint.textContent = '已设置 API Key（不会回显）';
  } else {
    llmKeyEl.placeholder = '粘贴 API Key';
    llmKeyHint.textContent = '尚未设置';
  }
  embeddingBaseEl.value = s.embedding_base_url || '';
  embeddingModelEl.value = s.embedding_model || '';
  embeddingKeyEl.value = '';
  if (s.embedding_api_key_set) {
    embeddingKeyEl.placeholder = '已设置 Key，留空表示不修改';
    embeddingKeyHint.textContent = '已设置 API Key（不会回显；也可能复用聊天配置）';
  } else {
    embeddingKeyEl.placeholder = '留空则复用聊天模型的 API Key';
    embeddingKeyHint.textContent = '尚未设置（可留空复用聊天配置）';
  }
  githubTokenEl.value = '';
  if (s.github_token) {
    githubTokenEl.placeholder = '已设置 Token，留空不修改';
    githubTokenHint.textContent = '已设置 Token（不会回显）';
  } else {
    githubTokenEl.placeholder = '粘贴 Token；留空不修改';
    githubTokenHint.textContent = '未设置（匿名限流）';
  }
  settingsInitial = {
    llmBase: llmBaseEl.value,
    llmModel: llmModelEl.value,
    embeddingBase: embeddingBaseEl.value,
    embeddingModel: embeddingModelEl.value,
  };
  showSettingsError('');
  settingsModal.classList.remove('hidden');
  document.body.classList.add('modal-open');
  setTimeout(() => {
    if (!llmBaseEl.value) llmBaseEl.focus();
    else if (!s.llm_configured) llmKeyEl.focus();
  }, 30);
}

function closeSettings() {
  settingsModal.classList.add('hidden');
  document.body.classList.remove('modal-open');
}

async function saveSettings(event) {
  event.preventDefault();
  showSettingsError('');
  const init = settingsInitial || {};
  const base = llmBaseEl.value.trim();
  const key = llmKeyEl.value.trim();
  const model = llmModelEl.value.trim();
  const embBase = embeddingBaseEl.value.trim();
  const embKey = embeddingKeyEl.value.trim();
  const embModel = embeddingModelEl.value.trim();
  const token = githubTokenEl.value.trim();
  const chatChanged = base !== (init.llmBase || '') || model !== (init.llmModel || '') || key !== '';
  const embedChanged = embBase !== (init.embeddingBase || '') || embModel !== (init.embeddingModel || '') || embKey !== '';
  const tokenChanged = token !== '';
  if (!chatChanged && !embedChanged && !tokenChanged) {
    showSettingsError('没有修改任何设置');
    return;
  }
  if (chatChanged) {
    if (!base) {
      showSettingsError('请填写 AI 聊天模型接口地址（Base URL）');
      llmBaseEl.focus();
      return;
    }
    if (!model) {
      showSettingsError('请填写 AI 模型名称');
      llmModelEl.focus();
      return;
    }
    if (!key && !(lastStatus && lastStatus.llm_api_key_set)) {
      showSettingsError('请填写 AI 聊天 API Key');
      llmKeyEl.focus();
      return;
    }
  }
  if (embedChanged && !embModel) {
    showSettingsError('请填写语义模型名称（Embedding Model）');
    embeddingModelEl.focus();
    return;
  }
  settingsSaveBtn.disabled = true;
  try {
    await postJson('/api/settings', {
      configure_llm: chatChanged,
      llm_base_url: base,
      llm_api_key: key,
      llm_model: model,
      configure_embedding: embedChanged,
      embedding_base_url: embBase,
      embedding_api_key: embKey,
      embedding_model: embModel,
      configure_github_token: tokenChanged,
      github_token: token,
    });
    closeSettings();
    await loadStatus();
    if (chatChanged) {
      useAiEl.disabled = false;
      useAiEl.checked = true;
    }
  } catch (err) {
    showSettingsError(err.message);
  } finally {
    settingsSaveBtn.disabled = false;
  }
}

async function fetchModels() {
  showSettingsError('');
  const base = llmBaseEl.value.trim();
  const key = llmKeyEl.value.trim();
  if (!base) {
    showSettingsError('请先填写接口地址（Base URL）');
    llmBaseEl.focus();
    return;
  }
  if (!key && !(lastStatus && lastStatus.llm_api_key_set)) {
    showSettingsError('请先填写 API Key');
    llmKeyEl.focus();
    return;
  }
  llmFetchModelsBtn.disabled = true;
  const originalText = llmFetchModelsBtn.textContent;
  llmFetchModelsBtn.textContent = '获取中…';
  try {
    const data = await postJson('/api/models', {
      llm_base_url: base,
      llm_api_key: key,
    });
    const models = Array.isArray(data.models) ? data.models : [];
    llmModelSelect.replaceChildren();
    const placeholder = new Option('从列表中选择模型（共 ' + models.length + ' 个）', '');
    llmModelSelect.appendChild(placeholder);
    for (const model of models) {
      const id = model.id || '';
      if (!id) continue;
      const name = model.name && model.name !== id ? ' — ' + model.name : '';
      llmModelSelect.appendChild(new Option(id + name, id));
    }
    if (models.length) {
      llmModelSelect.classList.remove('hidden');
      llmModelHint.textContent = '已获取 ' + models.length + ' 个模型；可从下拉框选择，或直接填写模型名。';
      if (!llmModelEl.value.trim()) llmModelEl.value = models[0].id || '';
    } else {
      llmModelSelect.classList.add('hidden');
      llmModelHint.textContent = '接口返回了空的模型列表；请手动填写模型名。';
    }
  } catch (err) {
    llmModelSelect.classList.add('hidden');
    showSettingsError(err.message);
  } finally {
    llmFetchModelsBtn.disabled = false;
    llmFetchModelsBtn.textContent = originalText;
  }
}

async function clearSettings(payload, confirmText) {
  if (!window.confirm(confirmText)) return;
  const buttons = [settingsClearBtn, settingsClearEmbeddingBtn, settingsClearTokenBtn];
  for (const button of buttons) {
    if (button) button.disabled = true;
  }
  try {
    await postJson('/api/settings', payload);
    closeSettings();
    await loadStatus();
  } catch (err) {
    showSettingsError(err.message);
  } finally {
    for (const button of buttons) {
      if (button) button.disabled = false;
    }
  }
}

function setLoading(on) {
  loadingEl.classList.toggle('hidden', !on);
  submitBtn.disabled = on;
  similarBtn.disabled = on;
  if (on) {
    loadingStart = Date.now();
    loadingText.textContent = '检索中…';
    loadingTimer = setInterval(() => {
      const seconds = Math.floor((Date.now() - loadingStart) / 1000);
      let text = '检索中… 已等待 ' + seconds + 's';
      if (seconds > 12) text += '（匿名限流：两次搜索之间约隔 6.5 秒）';
      loadingText.textContent = text;
    }, 500);
  } else {
    clearInterval(loadingTimer);
    loadingTimer = null;
  }
}

function addBanner(container, text, className) {
  const node = el('div', 'banner' + (className ? ' ' + className : ''), text);
  container.appendChild(node);
}

function renderProfile(profile) {
  const details = el('details', 'profile');
  const sourceLabel = profile.source === 'llm'
    ? 'AI 生成'
    : (profile.source === 'seed' ? '种子仓库' : '规则 / 内置词表');
  const summary = el('summary', '', '查询画像（' + sourceLabel + '）');
  details.appendChild(summary);

  const grid = el('dl', 'profile-grid');
  const addRow = (label, value) => {
    if (!value || (Array.isArray(value) && !value.length)) return;
    grid.appendChild(el('dt', '', label));
    const dd = el('dd');
    if (Array.isArray(value)) {
      const chips = el('div', 'kv-chips');
      for (const item of value) chips.appendChild(el('span', 'kv', String(item)));
      dd.appendChild(chips);
    } else {
      dd.textContent = value;
    }
    grid.appendChild(dd);
  };

  addRow('意图', profile.intent);
  addRow('能力点', profile.capabilities || []);
  addRow('约束', profile.constraints || []);
  addRow('排除', profile.exclude || []);
  addRow('关键词', profile.keywords || []);
  addRow('GitHub 查询', profile.github_queries || []);
  details.appendChild(grid);
  return details;
}

function renderLanes(stats) {
  if (!stats || !stats.lanes || !stats.lanes.length) return null;
  const details = el('details', 'profile');
  details.appendChild(el('summary', '', '检索路径（' + stats.lanes.length + ' 条）'));
  const chips = el('div', 'kv-chips');
  for (const lane of stats.lanes) {
    chips.appendChild(el('span', 'kv', lane.label || lane.query || ''));
  }
  details.appendChild(chips);
  return details;
}

function renderAi(result) {
  const ai = result.ai;
  if (!ai) return null;
  const box = el('div', 'ai-box');
  const head = el('div', 'ai-head');
  const labels = { match: 'AI 判定：匹配', maybe: 'AI 判定：可能匹配', reject: 'AI 判定：不匹配' };
  head.appendChild(el('span', 'verdict ' + ai.verdict, labels[ai.verdict] || ('AI 判定：' + ai.verdict)));
  head.appendChild(el('span', '', 'AI 推荐分：' + ai.score));
  box.appendChild(head);
  if (ai.reason) box.appendChild(el('div', '', ai.reason));
  if (ai.evidence) {
    box.appendChild(el('blockquote', '', ai.evidence));
    if (!ai.evidence_verified) {
      box.appendChild(el('div', 'unverified', '该引用未在抓取的 README/描述中找到原文，请谨慎对待。'));
    }
  }
  return box;
}

function renderCard(result, mode) {
  const card = el('article', 'card');
  const cardMode = mode === 'similar' ? 'similar' : 'search';

  const head = el('div', 'card-head');
  head.appendChild(el('span', 'rank', '#' + result.rank));
  const url = safeGithubUrl(result.html_url);
  if (url) {
    const link = el('a', 'repo', result.full_name);
    link.href = url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    head.appendChild(link);
  } else {
    head.appendChild(el('span', 'repo', result.full_name));
  }
  const relevance = Number(result.relevance_score !== undefined && result.relevance_score !== null
    ? result.relevance_score
    : result.score) || 0;
  const scoreClass = relevance >= 70 ? 'high' : (relevance >= 45 ? 'mid' : 'low');
  const scoreLabel = cardMode === 'similar' ? '相似度 ' : '匹配度 ';
  head.appendChild(el('span', 'score ' + scoreClass, scoreLabel + relevance.toFixed(1)));
  const verdictLabels = { strong: '强匹配', solid: '较匹配', weak: '弱匹配', low: '低置信' };
  if (result.verdict) {
    head.appendChild(el('span', 'verdict ' + result.verdict, verdictLabels[result.verdict] || result.verdict));
  }
  card.appendChild(head);

  if (result.description) card.appendChild(el('p', 'desc', result.description));

  const meta = el('div', 'meta');
  meta.appendChild(el('span', '', '★ ' + fmtNumber(result.stars)));
  if (result.forks) meta.appendChild(el('span', '', 'Fork ' + fmtNumber(result.forks)));
  if (result.language) meta.appendChild(el('span', '', result.language));
  if (result.license) meta.appendChild(el('span', '', result.license));
  else meta.appendChild(el('span', 'nolicense', '无许可证'));
  if (result.pushed_at) meta.appendChild(el('span', '', '更新 ' + result.pushed_at.slice(0, 10)));
  if (result.archived) meta.appendChild(el('span', 'archived', '已归档'));
  const skipFlags = new Set(['已归档', '无许可证', '无开源许可证']);
  for (const flag of result.flags || []) {
    if (!skipFlags.has(flag)) meta.appendChild(el('span', 'flag', flag));
  }
  if (result.ai) {
    const labels = { match: 'AI 匹配', maybe: 'AI 可能', reject: 'AI 不匹配' };
    meta.appendChild(el('span', 'verdict ' + result.ai.verdict, labels[result.ai.verdict] || 'AI'));
  }
  card.appendChild(meta);

  if (result.dimensions) {
    const dimensionLabels = cardMode === 'similar'
      ? { topic: 'topic', keyword: '关键词', mention: '提及', relevance: '相关', freshness: '新鲜', docs: '文档', license: '许可', popularity: '热度', rrf: '多路' }
      : { match: '词面', relevance: '相关', semantic: '语义', freshness: '新鲜', docs: '文档', license: '许可', popularity: '热度', rrf: '多路' };
    const dims = el('div', 'dims');
    for (const [key, label] of Object.entries(dimensionLabels)) {
      if (result.dimensions[key] !== undefined) {
        dims.appendChild(el('span', '', label + ' ' + Math.round(Number(result.dimensions[key]))));
      }
    }
    card.appendChild(dims);
  }

  if (result.reasons && result.reasons.length) {
    const ul = el('ul', 'reasons');
    for (const reason of result.reasons) ul.appendChild(el('li', '', reason));
    card.appendChild(ul);
  }

  const aiBox = renderAi(result);
  if (aiBox) card.appendChild(aiBox);

  if (result.evidence && result.evidence.length) {
    card.appendChild(el('div', 'evidence-title', 'README 证据'));
    const box = el('div', 'evidence');
    for (const line of result.evidence) box.appendChild(el('blockquote', '', line));
    card.appendChild(box);
  }

  if (result.readme_excerpt) {
    const details = el('details', 'readme');
    details.appendChild(el('summary', '', '查看 README 摘录'));
    details.appendChild(el('div', '', result.readme_excerpt));
    card.appendChild(details);
  }

  if (result.matched_queries && result.matched_queries.length) {
    card.appendChild(el('div', 'matched', '命中路径：' + result.matched_queries.join('；')));
  }
  return card;
}

function showError(message) {
  summaryEl.replaceChildren();
  summaryEl.classList.remove('hidden');
  addBanner(summaryEl, message, 'error');
}

function renderResult(data) {
  summaryEl.replaceChildren();
  summaryEl.classList.remove('hidden');
  resultsEl.replaceChildren();

  const stats = data.stats || {};
  const mode = data.mode === 'similar' ? 'similar' : 'search';

  if (mode === 'similar' && data.seed) {
    const seed = data.seed;
    summaryEl.appendChild(el('div', 'summary-line',
      '相似于 ' + seed.full_name + ' · 候选 ' + (stats.candidates || 0) +
      ' · 抓到 README ' + (stats.readme_fetched || 0) +
      ' · 用时 ' + ((stats.elapsed_ms || 0) / 1000).toFixed(1) + 's' +
      (stats.sort_label ? ' · 排序：' + stats.sort_label : '')));
    const box = el('div', 'seed-box');
    box.appendChild(el('div', '', seed.description || '（无描述）'));
    const seedMeta = el('div', 'seed-meta');
    if (seed.stars !== undefined) seedMeta.appendChild(el('span', 'kv', '★ ' + fmtNumber(seed.stars)));
    if (seed.language) seedMeta.appendChild(el('span', 'kv', seed.language));
    if (seed.license) seedMeta.appendChild(el('span', 'kv', seed.license));
    for (const topic of seed.topics || []) seedMeta.appendChild(el('span', 'kv', topic));
    box.appendChild(seedMeta);
    summaryEl.appendChild(box);
  } else {
    summaryEl.appendChild(el('div', 'summary-line',
      '查询「' + data.query + '」 · 候选 ' + (stats.candidates || 0) +
      ' · 抓到 README ' + (stats.readme_fetched || 0) +
      ' · 用时 ' + ((stats.elapsed_ms || 0) / 1000).toFixed(1) + 's' +
      ' · AI 验收：' + (stats.ai_used ? '已执行' : '未执行') +
      (stats.sort_label ? ' · 排序：' + stats.sort_label : '')));
  }

  for (const warning of data.warnings || []) addBanner(summaryEl, warning);
  const lanesEl = renderLanes(stats);
  if (lanesEl) summaryEl.appendChild(lanesEl);
  if (data.profile) summaryEl.appendChild(renderProfile(data.profile));

  if (!data.results || !data.results.length) {
    const emptyText = mode === 'similar'
      ? '没有找到相似仓库。可能是种子仓库太新/太小众，或者 GitHub 限流；换一个种子或在非匿名时段再试。'
      : '没有结果。可以看看上面的提示，换个说法或补充英文关键词再试。';
    resultsEl.appendChild(el('div', 'empty', emptyText));
    return;
  }
  for (const result of data.results) resultsEl.appendChild(renderCard(result, mode));
}

async function doSearch() {
  const query = queryEl.value.trim();
  if (!query) {
    queryEl.focus();
    return;
  }
  setLoading(true);
  summaryEl.replaceChildren();
  summaryEl.classList.add('hidden');
  resultsEl.replaceChildren();

  try {
    const res = await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query: query,
        use_ai: useAiEl.checked,
        extra_keywords: extraEl.value,
        sort: sortModeEl.value,
      }),
    });
    const text = await res.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch (err) {
      throw new Error('服务端返回异常：' + text.slice(0, 200));
    }
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    renderResult(data);
  } catch (err) {
    showError('检索失败：' + err.message);
  } finally {
    setLoading(false);
  }
}

async function doSimilar() {
  const repo = similarRepoEl.value.trim();
  if (!repo) {
    similarRepoEl.focus();
    return;
  }
  setLoading(true);
  summaryEl.replaceChildren();
  summaryEl.classList.add('hidden');
  resultsEl.replaceChildren();
  try {
    const res = await fetch('/api/similar', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ repo: repo, sort: sortModeEl.value }),
    });
    const text = await res.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch (err) {
      throw new Error('服务端返回异常：' + text.slice(0, 200));
    }
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    renderResult(data);
  } catch (err) {
    showError('相似检索失败：' + err.message);
  } finally {
    setLoading(false);
  }
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  doSearch();
});

queryEl.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    doSearch();
  }
});

similarBtn.addEventListener('click', doSimilar);
similarRepoEl.addEventListener('keydown', (event) => {
  if (event.key === 'Enter') {
    event.preventDefault();
    doSimilar();
  }
});

settingsOpenBtn.addEventListener('click', openSettings);
settingsCloseBtn.addEventListener('click', closeSettings);
settingsCancelBtn.addEventListener('click', closeSettings);
settingsForm.addEventListener('submit', saveSettings);
settingsClearBtn.addEventListener('click', () => clearSettings(
  { clear_llm: true },
  '确定清除 AI 聊天模型配置吗？清除后搜索退回规则模式（词面匹配）。'
));
settingsClearEmbeddingBtn.addEventListener('click', () => clearSettings(
  { clear_embedding: true },
  '确定清除语义检索（Embedding）配置吗？'
));
settingsClearTokenBtn.addEventListener('click', () => clearSettings(
  { clear_github_token: true },
  '确定清除 GitHub Token 吗？清除后 GitHub 搜索退回匿名限流。'
));
llmFetchModelsBtn.addEventListener('click', fetchModels);
llmModelSelect.addEventListener('change', () => {
  if (llmModelSelect.value) llmModelEl.value = llmModelSelect.value;
});
themeToggleEl.addEventListener('click', toggleTheme);
sortModeEl.addEventListener('change', () => {
  try { localStorage.setItem('github_search_sort', sortModeEl.value); } catch (err) {}
});
applyTheme(document.documentElement.getAttribute('data-theme'));
for (const backdrop of document.querySelectorAll('[data-close-settings]')) {
  backdrop.addEventListener('click', closeSettings);
}
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !settingsModal.classList.contains('hidden')) {
    closeSettings();
  }
});

loadStatus();
