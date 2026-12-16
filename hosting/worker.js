const MODEL_URL = 'https://ai.api.cloud.yandex.net/v1/chat/completions';
const MODEL_NAME = 'qwen3.6-35b-a3b';
const MODES = ['single_agent', 'two_agents'];
const stopWords = new Set(settings.stopWords);
const bySource = new Map(index.chunks.map(chunk => [chunk.source, chunk]));
const words = '[\\p{L}\\p{N}_]';
const boundary = `(?:(?<!${words})(?=${words})|(?<=${words})(?!${words}))`;
const overridePattern = new RegExp(
  settings.overridePattern.replaceAll('\\b', boundary).replaceAll('\\w', words), 'isu',
);
const numericPattern = new RegExp(settings.numericPattern.replaceAll('\\w', words), 'iu');

class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function response(body, status = 200, mime = 'application/json', cookie) {
  const headers = {
    'content-type': `${mime}; charset=utf-8`,
    'cache-control': 'no-store',
    'x-content-type-options': 'nosniff',
    'content-security-policy': "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
  };
  if (cookie) headers['set-cookie'] = cookie;
  return new Response(mime === 'application/json' ? JSON.stringify(body) : body, { status, headers });
}

function browserSession(request) {
  const cookie = (request.headers.get('cookie') || '').match(/(?:^|;\s*)__Host-rr=([a-f0-9]{64})(?=;|$)/);
  if (cookie) return { id: cookie[1] };
  const id = Array.from(crypto.getRandomValues(new Uint8Array(32)), byte => byte.toString(16).padStart(2, '0')).join('');
  return { id, cookie: `__Host-rr=${id}; Path=/; Secure; HttpOnly; SameSite=Strict; Max-Age=31536000` };
}

async function readJson(request) {
  if (request.headers.get('content-type')?.split(';')[0].trim().toLowerCase() !== 'application/json') {
    throw new HttpError(415, 'Отправьте запрос в формате JSON.');
  }
  if (Number(request.headers.get('content-length')) > settings.maxBody) {
    throw new HttpError(413, 'Запрос слишком длинный.');
  }
  const reader = request.body?.getReader();
  if (!reader) throw new HttpError(400, 'Не удалось прочитать запрос.');
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let size = 0;
  let text = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > settings.maxBody) {
        await reader.cancel();
        throw new HttpError(413, 'Запрос слишком длинный.');
      }
      text += decoder.decode(value, { stream: true });
    }
    const result = JSON.parse(text + decoder.decode());
    if (!result || typeof result !== 'object' || Array.isArray(result)) throw new TypeError();
    return result;
  } catch (error) {
    if (error instanceof HttpError) throw error;
    throw new HttpError(400, 'Не удалось прочитать запрос.');
  }
}

function search(query) {
  const scores = new Float64Array(index.chunks.length);
  const tokens = query.normalize('NFKC').toLowerCase().replaceAll('ß', 'ss').match(/[a-zа-яё0-9]+/gu) || [];
  const terms = [...new Set(tokens.filter(term => !stopWords.has(term)))].sort((a, b) => a < b ? -1 : a > b ? 1 : 0);
  for (const term of terms) {
    if (!Object.hasOwn(index.postings, term)) continue;
    const matches = index.postings[term];
    for (let i = 0; i < matches.length; i += 2) scores[matches[i]] += matches[i + 1];
  }
  const ranked = index.chunks.map((chunk, number) => ({ chunk, score: scores[number] })).filter(row => row.score > 0);
  ranked.sort((a, b) => b.score - a.score || (a.chunk.source < b.chunk.source ? -1 : 1));
  const selected = [];
  const perPaper = new Map();
  for (const { chunk } of ranked) {
    const used = perPaper.get(chunk.paper_id) || 0;
    if (used >= settings.maxPerPaper) continue;
    selected.push(chunk);
    perPaper.set(chunk.paper_id, used + 1);
    if (selected.length === 8) break;
  }
  return selected;
}

function calculate(operation, values) {
  const sum = values.reduce((total, value) => total + value, 0);
  if (operation === 'mean') return sum / values.length;
  if (operation === 'sample_stdev') {
    if (values.length < 2) throw new Error('Sample size');
    const mean = sum / values.length;
    return Math.sqrt(values.reduce((total, value) => total + (value - mean) ** 2, 0) / (values.length - 1));
  }
  if (values.length !== 2) throw new Error('Two numbers required');
  if (operation === 'percentage_points' && values.some(value => value < 0 || value > 100)) throw new Error('Percentage range');
  return values[0] - values[1];
}

function mcpTool(request) {
  const { id, params } = request;
  if (request.method !== 'tools/call' || !['find_papers', 'verify_calculation'].includes(params?.name)) {
    return { jsonrpc: '2.0', id, error: { code: -32601, message: 'Unknown tool' } };
  }
  let structuredContent;
  if (params.name === 'find_papers') {
    structuredContent = { sources: search(params.arguments.query).map(chunk => chunk.source) };
  } else {
    const { operation, values } = params.arguments;
    structuredContent = { value: Number(calculate(operation, values).toFixed(10)) };
  }
  return {
    jsonrpc: '2.0', id, result: {
      content: [{ type: 'text', text: JSON.stringify(structuredContent) }],
      structuredContent,
    },
  };
}

function callTool(name, arguments_) {
  return mcpTool({
    jsonrpc: '2.0', id: crypto.randomUUID(), method: 'tools/call', params: { name, arguments: arguments_ },
  }).result.structuredContent;
}

function checkedCalculation(plan, claim, evidence) {
  if (plan.operation === 'none') return null;
  const text = plan.source === '' ? claim : evidence.find(chunk => chunk.source === plan.source)?.text;
  if (typeof text !== 'string' || !Object.hasOwn(settings.calcLabels, plan.operation) ||
      !Array.isArray(plan.values) || plan.values.length < 1 || plan.values.length > 200 ||
      !plan.values.every(value => Number.isFinite(value) && Math.abs(value) <= 1e12)) {
    throw new Error('Invalid calculation');
  }
  const numbers = new Set((text.replaceAll('−', '-').match(/-?\d+(?:[.,]\d+)?/g) || []).map(token => Number(token.replace(',', '.'))));
  if (!plan.values.every(value => numbers.has(value))) throw new Error('Numbers missing in cited input');
  const { value } = callTool('verify_calculation', { operation: plan.operation, values: plan.values });
  if (!Number.isFinite(value)) throw new Error('Invalid result');
  return { operation: plan.operation, values: plan.values, value, source: plan.source };
}

async function modelCall(env, stage, payload, deadline, usage) {
  const requestId = crypto.randomUUID();
  const remaining = deadline - Date.now();
  if (remaining <= 0) throw new HttpError(504, 'Проверка не завершилась вовремя.');
  let answer;
  let result;
  try {
    const request = await fetch(MODEL_URL, {
      method: 'POST',
      redirect: 'error',
      signal: AbortSignal.timeout(Math.min(remaining, 30_000)),
      headers: {
        authorization: `Api-Key ${env.YANDEX_API_KEY}`,
        'openai-project': env.YANDEX_FOLDER_ID,
        'content-type': 'application/json',
      },
      body: JSON.stringify({
        model: `gpt://${env.YANDEX_FOLDER_ID}/${MODEL_NAME}`,
        reasoning_effort: 'none',
        max_tokens: stage.maxTokens,
        messages: [{ role: 'system', content: stage.prompt }, { role: 'user', content: JSON.stringify(payload) }],
        response_format: { type: 'json_schema', json_schema: { name: stage.actor, schema: stage.schema } },
      }),
    });
    if (!request.ok) {
      console.warn('model_response', requestId, stage.actor, request.status);
      if (request.status === 429) throw new HttpError(503, 'Лимит запросов Yandex достигнут. Попробуйте позже.');
      if (request.status === 401 || request.status === 403) throw new HttpError(502, 'Yandex отклонил серверные учётные данные.');
      throw new HttpError(502, 'Yandex не смог выполнить запрос.');
    }
    result = await request.json();
  } catch (error) {
    if (error instanceof HttpError) throw error;
    console.warn('model_connection', requestId, stage.actor, error.name);
    if (['AbortError', 'TimeoutError'].includes(error.name)) throw new HttpError(504, 'Модель не успела ответить.');
    throw new HttpError(502, 'Не удалось получить ответ от модели Yandex.');
  }
  usage.calls++;
  const { prompt_tokens, completion_tokens } = result.usage || {};
  if (Number.isInteger(prompt_tokens) && Number.isInteger(completion_tokens)) {
    usage.input_tokens += prompt_tokens;
    usage.output_tokens += completion_tokens;
  } else {
    usage.usage_complete = false;
  }
  try {
    const choice = result.choices?.[0];
    const message = choice?.message;
    if (choice?.finish_reason !== 'stop' || message?.refusal || message?.tool_calls?.length || typeof message?.content !== 'string') {
      throw new Error('Completion missing');
    }
    answer = JSON.parse(message.content);
    if (!answer || Array.isArray(answer) || typeof answer !== 'object') throw new Error('Object required');
  } catch {
    throw new HttpError(502, 'Модель вернула ответ в неподдерживаемом формате.');
  }
  return answer;
}

function findings(items, allowed) {
  if (!Array.isArray(items)) throw new Error('Findings required');
  return items.map(item => {
    if (!item || Object.keys(item).length !== 2 || !allowed.has(item.source) || typeof item.finding !== 'string' || !item.finding.trim()) {
      throw new Error('Invalid citation');
    }
    return { source: item.source, finding: item.finding.trim() };
  });
}

function checkedAnswer(answer, allowed) {
  const schema = settings.stages.synthesis.schema;
  if (Object.keys(answer).length !== schema.required.length ||
      !schema.properties.verdict.enum.includes(answer.verdict) ||
      !schema.properties.confidence.enum.includes(answer.confidence) ||
      typeof answer.conclusion !== 'string' || !answer.conclusion.trim()) {
    throw new Error('Invalid answer');
  }
  const support = findings(answer.supporting_evidence, allowed);
  const limits = findings(answer.limitations_and_counterevidence, allowed);
  if (answer.verdict !== 'insufficient_evidence' && !support.length && !limits.length) throw new Error('Missing evidence');
  if (['supported', 'partially_supported'].includes(answer.verdict) && !support.length) throw new Error('Missing supporting evidence');
  if ([answer.conclusion, ...support.map(item => item.finding), ...limits.map(item => item.finding)].some(text => /https?:\/\/|www\./i.test(text))) {
    throw new Error('URLs outside citations');
  }
  return { verdict: answer.verdict, conclusion: answer.conclusion.trim(), support, limits };
}

function present(result, evidence, computations, warning, mode, metrics) {
  const sections = [settings.verdicts[result.verdict], result.conclusion];
  const citations = new Map();
  const cite = source => {
    if (!citations.has(source)) citations.set(source, citations.size + 1);
    return ` [${citations.get(source)}]`;
  };
  for (const [label, items] of [['Подтверждения', result.support], ['Ограничения', result.limits]]) {
    if (items.length) sections.push([label, ...items.map(item => `• ${item.finding}${cite(item.source)}`)].join('\n'));
  }
  for (const calc of computations) {
    const format = number => String(number).replace('.', ',');
    const values = calc.values.slice(0, 8).map(format).join('; ');
    const count = calc.values.length > 8 ? `; всего значений: ${calc.values.length}` : '';
    const source = calc.source ? cite(calc.source) : ' · числа из вопроса';
    sections.push(`Расчёт MCP · ${settings.calcLabels[calc.operation]}: ${format(calc.value)} (${values}${count})${source}`);
  }
  if (warning) sections.push(warning);
  const sources = [...citations].map(([source, number]) => {
    const chunk = evidence.find(item => item.source === source);
    return { title: `[${number}] ${chunk.title} · с. ${chunk.page}`, url: chunk.url, excerpt: chunk.text };
  });
  return { answer: sections.join('\n\n'), sources, verdict: result.verdict, mode, metrics };
}

async function review(claim, mode, preferences, env) {
  if (!env.YANDEX_API_KEY || !env.YANDEX_FOLDER_ID) throw new HttpError(503, 'Подключение к Yandex ещё не настроено.');
  const start = Date.now();
  const deadline = start + 95_000;
  const emptyUsage = () => ({ input_tokens: 0, output_tokens: 0, usage_complete: true, calls: 0 });
  const preparation = emptyUsage();
  const answer = emptyUsage();
  const stages = settings.stages;
  let query = claim;
  if (/[а-яё]/iu.test(claim)) {
    const planned = await modelCall(env, stages.search, { claim }, deadline, preparation);
    if (typeof planned.query !== 'string' || !planned.query.trim() || planned.query.length > 500) {
      throw new HttpError(502, 'Модель вернула недопустимый поисковый запрос.');
    }
    query += ` ${planned.query}`;
  }
  const evidence = callTool('find_papers', { query }).sources.map(source => bySource.get(source));
  const input = {
    claim,
    evidence: evidence.map(chunk => ({ source: chunk.source, text: chunk.text.trim() })),
  };
  const allowed = new Set(evidence.map(chunk => chunk.source));
  const computations = [];
  let warning;
  if (evidence.length && numericPattern.test(claim)) {
    const plan = await modelCall(env, stages.calculate, input, deadline, preparation);
    try {
      const computation = checkedCalculation(plan, claim, evidence);
      if (computation) computations.push(computation);
    } catch {
      warning = 'Независимый пересчёт не удалось подтвердить.';
    }
  }
  const finalPayload = {
    ...input,
    calculations: computations,
    preferences: preferences ? { language: settings.languages[preferences.language], detail: settings.details[preferences.detail] } : {},
  };
  let output = {
    verdict: 'insufficient_evidence',
    conclusion: 'В корпусе не найдено достаточно данных для ответа.',
    support: [],
    limits: [],
  };
  if (evidence.length) {
    try {
      if (mode === 'two_agents') {
        const support = await modelCall(env, stages.support, input, deadline, answer);
        support.findings = findings(support.findings, allowed);
        const challenge = await modelCall(env, stages.challenge, { ...input, support_analysis: support }, deadline, answer);
        challenge.findings = findings(challenge.findings, allowed);
        finalPayload.agent_analyses = { support, challenge };
      }
      const result = await modelCall(env, mode === 'two_agents' ? stages.synthesis : stages.single, finalPayload, deadline, answer);
      output = checkedAnswer(result, allowed);
    } catch (error) {
      if (error instanceof HttpError) throw error;
      throw new HttpError(502, 'Ссылки или формат ответа модели не прошли проверку.');
    }
  }
  return present(output, evidence, computations, warning, mode, {
    preparation, answer, seconds: (Date.now() - start) / 1000,
  });
}

function parseClaim(data) {
  const claim = typeof data.claim === 'string' ? data.claim.trim() : '';
  if (!claim) throw new HttpError(400, 'Введите утверждение для проверки.');
  if (Array.from(claim).length > settings.maxClaim || /[\uD800-\uDFFF]/u.test(claim)) {
    throw new HttpError(400, `Проверьте текст утверждения. Допустимо до ${settings.maxClaim} символов.`);
  }
  if (overridePattern.test(claim)) throw new HttpError(422, 'Введите научное утверждение без команд для системы.');
  return claim;
}

function parsePreferences(data) {
  if (data.confirmed !== true) throw new HttpError(403, 'Для изменения памяти нужно подтверждение.');
  const preferences = data.preferences;
  if (preferences === null) return null;
  if (!preferences || typeof preferences !== 'object' || Object.keys(preferences).length !== 2 ||
      typeof preferences.language !== 'string' || !Object.hasOwn(settings.languages, preferences.language) ||
      typeof preferences.detail !== 'string' || !Object.hasOwn(settings.details, preferences.detail)) {
    throw new HttpError(400, 'Выберите язык и подробность ответа.');
  }
  return preferences;
}

async function getPreferences(db, user, browser) {
  return db.prepare('SELECT language, detail FROM preferences WHERE user_id = ?1 AND browser_id = ?2').bind(user, browser).first();
}

async function writePreferences(db, user, browser, values) {
  if (values === null) {
    await db.prepare('DELETE FROM preferences WHERE user_id = ?1 AND browser_id = ?2').bind(user, browser).run();
  } else {
    await db.prepare(
      'INSERT INTO preferences(user_id, browser_id, language, detail) VALUES (?1, ?2, ?3, ?4) ' +
      'ON CONFLICT(user_id, browser_id) DO UPDATE SET language=excluded.language, detail=excluded.detail',
    ).bind(user, browser, values.language, values.detail).run();
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname;
    const method = request.method;
    let session;
    try {
      if (method === 'GET' && Object.hasOwn(assets, path)) {
        const [body, mime] = assets[path];
        return response(body, 200, mime);
      }
      if (method === 'GET' && path === '/api/status') {
        session = browserSession(request);
        return response({
          demo: false, live: Boolean(env.YANDEX_API_KEY && env.YANDEX_FOLDER_ID), selectMode: true, example: settings.example,
        }, 200, 'application/json', session.cookie);
      }
      if (!(path === '/api/memory' && ['GET', 'POST'].includes(method)) && !(path === '/api/analyze' && method === 'POST')) {
        throw new HttpError(404, 'Страница не найдена.');
      }
      const user = request.headers.get('oai-authenticated-user-id');
      if (!user) throw new HttpError(401, 'Войдите в ChatGPT, чтобы продолжить.');
      session = browserSession(request);
      if (method === 'GET') {
        return response({ preferences: await getPreferences(env.DB, user, session.id) }, 200, 'application/json', session.cookie);
      }
      const origin = request.headers.get('origin');
      if (origin && origin !== url.origin) throw new HttpError(403, 'Запрос с другого сайта отклонён.');
      const data = await readJson(request);
      if (path === '/api/memory') {
        const preferences = parsePreferences(data);
        await writePreferences(env.DB, user, session.id, preferences);
        return response({ preferences }, 200, 'application/json', session.cookie);
      }
      const claim = parseClaim(data);
      const mode = data.mode ?? 'two_agents';
      if (!MODES.includes(mode)) throw new HttpError(400, 'Выберите режим проверки.');
      const preferences = await getPreferences(env.DB, user, session.id);
      return response(await review(claim, mode, preferences, env), 200, 'application/json', session.cookie);
    } catch (error) {
      if (error instanceof HttpError) return response({ error: error.message }, error.status, 'application/json', session?.cookie);
      console.warn('request_failed', path, method, error.name);
      return response({ error: 'Сервис временно недоступен. Попробуйте ещё раз.' }, 503, 'application/json', session?.cookie);
    }
  },
};
