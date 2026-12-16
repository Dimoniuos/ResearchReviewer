const connection = document.querySelector('#connection');
const messages = document.querySelector('#messages');
const example = document.querySelector('#example');
const exampleButton = document.querySelector('#example-button');
const form = document.querySelector('#claim-form');
const claimInput = document.querySelector('#claim');
const submitButton = document.querySelector('#submit-button');
const newChat = document.querySelector('#new-chat');
const modeField = document.querySelector('#mode-field');
const modeSelect = document.querySelector('#mode-select');
const localServer = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
const recordedDemo = new URLSearchParams(location.search).get('demo') === '1';
const dprClaim = 'В таблице 2 статьи Dense Passage Retrieval для Natural Questions в top-20 Single DPR показал 78,4%, а BM25 — 59,1%. Разница составляет 19,3 процентного пункта.';

let demoClaim = '';

async function loadStatus() {
  try {
    const response = await fetch('/api/status');
    if (!response.ok) throw new Error('Status unavailable');
    const status = await response.json();
    const needsModel = status.selectMode && !status.live;
    connection.textContent = status.demo ? 'Деморежим' : status.live ? 'Корпус RAG и цитирования' : needsModel ? 'Модель не настроена' : 'Пайплайн настроен';
    connection.dataset.mode = status.demo ? 'demo' : needsModel ? 'error' : 'configured';
    demoClaim = status.live ? dprClaim : (status.example ?? '');
    example.hidden = !demoClaim;
    modeField.hidden = !status.selectMode;
    if (status.mode) modeSelect.value = status.mode;
    if (status.live) {
      document.querySelector('#example-description').textContent = 'Пример проверяет данные из таблицы статьи и пересчитывает разницу через MCP.';
    }
    return true;
  } catch {
    connection.textContent = localServer ? 'Локальный сервер недоступен' : 'Сервис недоступен';
    connection.dataset.mode = 'error';
    return false;
  }
}

function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

function addMessage(role, text) {
  const message = makeElement('article', `message message-${role}`, '');
  message.append(
    makeElement('h2', 'message-label', role === 'user' ? 'Вы' : 'ResearchReviewer'),
    makeElement('p', 'message-body', text),
  );
  messages.append(message);
  return message;
}

function sourceLink(url) {
  if (url === '/demo-source.txt') return url;
  try {
    const parsed = new URL(url);
    return ['https:', 'http:'].includes(parsed.protocol) ? parsed.href : null;
  } catch {
    return null;
  }
}

function showSources(message, sources) {
  if (sources.length === 0) return;
  const list = makeElement('ul', 'source-list', '');
  for (const source of sources) {
    const item = makeElement('li', 'source', '');
    const href = sourceLink(source.url);
    if (href) {
      const link = makeElement('a', 'source-link', source.title);
      link.href = href;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      item.append(link);
    } else {
      item.append(makeElement('strong', 'source-title', source.title));
    }
    if (source.excerpt) {
      const details = makeElement('details', 'source-details', '');
      details.append(makeElement('summary', '', 'Фрагмент страницы'), makeElement('p', 'source-excerpt', source.excerpt));
      item.append(details);
    }
    list.append(item);
  }
  message.append(makeElement('h3', 'sources-heading', 'Источники'), list);
}

function showMetrics(message, metrics) {
  if (!metrics) return;
  const { preparation, answer, seconds, estimated_cost_rub: estimate } = metrics;
  const tokens = preparation.input_tokens + preparation.output_tokens + answer.input_tokens + answer.output_tokens;
  const duration = `${seconds.toLocaleString('ru-RU')} с`;
  const usage = preparation.usage_complete && answer.usage_complete ? ` · ${tokens.toLocaleString('ru-RU')} токенов` : '';
  const cost = typeof estimate === 'number' ? ` · ≈ ${estimate.toLocaleString('ru-RU', { maximumFractionDigits: 4 })} ₽` : '';
  message.append(makeElement('p', 'metrics', duration + usage + cost));
}

function showResult(result) {
  const message = addMessage('answer', result.answer);
  showSources(message, result.sources);
  showMetrics(message, result.metrics);
}

function showRecordedDemo() {
  connection.textContent = 'Записанный пример';
  connection.dataset.mode = 'demo';
  const demoLink = document.querySelector('#demo-link');
  demoLink.textContent = 'Живая проверка';
  demoLink.href = '/';
  form.hidden = true;
  newChat.hidden = true;
  document.querySelector('#memory-button').hidden = true;
  document.querySelector('.introduction p').textContent = 'Готовый разбор таблицы DPR. Ответ подготовлен заранее, разница пересчитана через MCP.';
  addMessage('user', dprClaim);
  showResult({
    answer: 'Подтверждается\n\nТаблица 2 показывает, что Single DPR находит отрывок с ответом среди первых 20 результатов в 78,4% вопросов Natural Questions. Для BM25 этот показатель составляет 59,1%.\n\nРасчёт MCP · 78,4 − 59,1 = 19,3 процентного пункта.',
    sources: [{
      title: 'Dense Passage Retrieval for Open-Domain Question Answering · таблица 2, с. 5',
      url: 'https://arxiv.org/pdf/2004.04906v3#page=5',
      excerpt: 'The gap is especially large when k is small (e.g., 78.4% vs. 59.1% for top-20 accuracy on Natural Questions).',
    }],
  });
}

function showLatestMessage() {
  messages.lastElementChild?.scrollIntoView({ block: 'nearest' });
}

exampleButton.addEventListener('click', () => {
  claimInput.value = demoClaim;
  claimInput.focus();
});

newChat.addEventListener('click', () => {
  messages.replaceChildren();
  claimInput.value = '';
  claimInput.focus();
});

claimInput.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const claim = claimInput.value.trim();
  if (submitButton.disabled || !claim) return;

  submitButton.disabled = true;
  newChat.disabled = true;
  claimInput.value = '';
  addMessage('user', claim);
  const pending = addMessage('pending', 'Проверяем утверждение…');
  showLatestMessage();

  try {
    const payload = { claim };
    if (!modeField.hidden) payload.mode = modeSelect.value;
    const response = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) {
      const message = addMessage('error', result.error || 'Не удалось проверить утверждение. Попробуйте ещё раз.');
      if (Array.isArray(result.sources)) showSources(message, result.sources);
      if (!claimInput.value) claimInput.value = claim;
    } else {
      showResult(result);
    }
  } catch {
    if (!claimInput.value) claimInput.value = claim;
    const available = await loadStatus();
    const message = available
      ? 'Сервер доступен, но проверка не завершилась. Попробуйте снова.'
      : localServer ? 'Локальный сервер недоступен. Текст сохранён в поле ввода.'
        : 'Сервис недоступен. Текст сохранён в поле ввода.';
    addMessage('error', message);
  } finally {
    pending.remove();
    submitButton.disabled = false;
    newChat.disabled = false;
    showLatestMessage();
  }
});

const memoryDialog = document.querySelector('#memory-dialog');
const memoryForm = document.querySelector('#memory-form');
const memoryStatus = document.querySelector('#memory-status');
const memoryFields = document.querySelector('#memory-fields');
const memoryLanguage = document.querySelector('#memory-language');
const memoryDetail = document.querySelector('#memory-detail');
const memoryDelete = document.querySelector('#memory-delete');
const memoryConfirmation = document.querySelector('#memory-confirmation');
const memoryText = document.querySelector('#memory-confirmation-text');
const memoryConfirm = document.querySelector('#memory-confirm');
const memoryCancel = document.querySelector('#memory-cancel');
const memoryClose = document.querySelector('#memory-close');
let pendingPreferences;

function displayMemory(preferences) {
  memoryLanguage.value = preferences?.language ?? 'auto';
  memoryDetail.value = preferences?.detail ?? 'short';
  memoryDelete.hidden = !preferences;
  memoryFields.hidden = false;
  memoryConfirmation.hidden = true;
  memoryStatus.textContent = preferences ? 'Сохранённые настройки загружены.' : 'Сохранённых настроек пока нет.';
}

async function requestMemory(data) {
  const response = await fetch('/api/memory', data === undefined ? undefined : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result.preferences;
}

document.querySelector('#memory-button').addEventListener('click', async () => {
  memoryFields.hidden = true;
  memoryConfirmation.hidden = true;
  memoryStatus.textContent = 'Загружаем настройки…';
  memoryDialog.showModal();
  try {
    displayMemory(await requestMemory());
  } catch {
    memoryStatus.textContent = 'Память временно недоступна.';
  }
});

function confirmMemoryChange(preferences, message) {
  pendingPreferences = preferences;
  memoryText.textContent = message;
  memoryFields.hidden = true;
  memoryConfirmation.hidden = false;
  memoryConfirm.focus();
}

memoryForm.addEventListener('submit', (event) => {
  event.preventDefault();
  confirmMemoryChange({ language: memoryLanguage.value, detail: memoryDetail.value }, 'Сохранить настройки для будущих диалогов?');
});
memoryDelete.addEventListener('click', () => confirmMemoryChange(null, 'Удалить сохранённые настройки?'));
memoryClose.addEventListener('click', () => memoryDialog.close());
memoryCancel.addEventListener('click', () => {
  memoryConfirmation.hidden = true;
  memoryFields.hidden = false;
  memoryStatus.textContent = 'Изменение отменено.';
  memoryLanguage.focus();
});

memoryConfirm.addEventListener('click', async () => {
  memoryConfirm.disabled = true;
  memoryCancel.disabled = true;
  memoryClose.disabled = true;
  try {
    displayMemory(await requestMemory({ preferences: pendingPreferences, confirmed: true }));
    memoryStatus.textContent = pendingPreferences ? 'Настройки сохранены.' : 'Настройки удалены.';
    memoryLanguage.focus();
  } catch {
    memoryStatus.textContent = 'Не удалось изменить память. Попробуйте ещё раз.';
  } finally {
    memoryConfirm.disabled = false;
    memoryCancel.disabled = false;
    memoryClose.disabled = false;
  }
});

memoryDialog.addEventListener('cancel', (event) => {
  if (memoryConfirm.disabled) event.preventDefault();
});

if (recordedDemo) showRecordedDemo();
else loadStatus();
