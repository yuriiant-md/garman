"use strict";

// The demo page (#59): a thin client over the public API, the routes a curl or a later bot
// calls too. The model's text goes on the page as text only (textContent), never as HTML.
// The key lives in sessionStorage: gone when the tab is closed.

const API = Object.freeze({
  ask: "/ask/stream",
  confirm: "/confirm",
  contracts: "/contracts",
  jobs: "/jobs/",
});
const KEY_STORAGE = "garman.apiKey";
// a job no one has: the service checks the key first, so 404 means a known key, 401 a wrong one
const PROBE_JOB_ID = "0".repeat(32);
const JOB_POLL_MS = 1500;
const JOB_POLL_MAX = 400; // ten minutes of polling, then the farmer is asked to look later
const JOB_POLL_MISSES = 3; // network failures in a row a poll survives: a phone in a field
const KEY_CHARS = /^[\x21-\x7e]+$/; // printable ASCII: what make api-key gives
const CONTRACT_ID_MAX = 64; // ID_PATTERN of the service: [a-z0-9][a-z0-9_\-]{0,63}
const COMPOSER_MAX_PX = 200;
const TOUCH = window.matchMedia("(pointer: coarse)"); // a phone: Enter is a new line there
// a file name's Cyrillic in Latin letters (KMU 2010, simplified): "Договір 1" → "dohovir_1"
const LATIN = Object.freeze({
  а: "a", б: "b", в: "v", г: "h", ґ: "g", д: "d", е: "e", є: "ie", ж: "zh", з: "z", и: "y",
  і: "i", ї: "i", й: "i", к: "k", л: "l", м: "m", н: "n", о: "o", п: "p", р: "r", с: "s",
  т: "t", у: "u", ф: "f", х: "kh", ц: "ts", ч: "ch", ш: "sh", щ: "shch", ь: "", ю: "iu",
  я: "ia", ы: "y", э: "e", ё: "io", ъ: "", "'": "", "’": "",
});
const SECONDS_IN_MINUTE = 60;
const SECONDS_IN_HOUR = 3600;
const JOB_FINISHED = Object.freeze(new Set(["done", "failed", "lost"]));

// what each tool of the agent does, in the farmer's words (tools/*.yaml)
const TOOL_LABELS = Object.freeze({
  list_contracts: "Дивлюся полицю договорів",
  contract_outline: "Гортаю зміст договору",
  get_clause: "Читаю пункт договору",
  check_quotes: "Звіряю цитати з договором",
  search_corpus: "Шукаю в законах і судовій практиці",
  effective_price: "Рахую чисту ціну",
  penalty_risk: "Рахую ризик штрафу",
  compare_deals: "Порівнюю домовленість із договором",
  remember_fact: "Запам'ятовую факт про господарство",
  forget_fact: "Забуваю факт",
  save_reminder: "Ставлю нагадування",
});

// a run that ended short of an answer (StopReason), told in plain words
const STOP_NOTES = Object.freeze({
  max_steps: "Асистент зробив найбільше дозволених кроків, відповідь може бути неповна.",
  budget: "Запит дійшов до ліміту вартості, відповідь може бути неповна.",
  timeout: "Запит тривав задовго, відповідь може бути неповна.",
  error: "Модель відповіла так, що код не зміг це прийняти. Спробуйте спитати інакше.",
  unavailable: "Модель зараз недоступна, показано лише те, що встигли.",
});

const CITATION = /(\*\*[^*\n]+\*\*|п\.\s?\d+(?:\.\d+)*|ст\.\s?\d+(?:-\d+)?)/;
// the bullets are those src/agents/brief.py counts as points (BULLETS)
const LIST_ITEM = /^\s*(?:([-–*•])|(\d+)[.)])\s+(.*)$/;
// the line after which an answer's details begin (#62): the prompt writes it, the service's
// length check (src/agents/brief.py) stops there; the page folds what follows
const DETAILS_MARKER = "Детальніше:";
const DETAILS_LINE = new RegExp(`^[ \\t]*${DETAILS_MARKER}`, "m");
const DETAILS_LABEL = "Детальніше";

const byId = (id) => document.getElementById(id);

// --- signing in: the farmer's key opens the farmer's shelf

let keyInPage = ""; // sessionStorage may be blocked (a privacy mode): then the key lives here
// what the farmer has in flight; signing out aborts it, so no late 401 signs out the next one
let session = new AbortController();

function storedKey() {
  try {
    return sessionStorage.getItem(KEY_STORAGE) ?? keyInPage;
  } catch {
    return keyInPage;
  }
}

function keepKey(key) {
  keyInPage = key;
  try {
    if (key === "") {
      sessionStorage.removeItem(KEY_STORAGE);
    } else {
      sessionStorage.setItem(KEY_STORAGE, key);
    }
  } catch {
    // blocked: keyInPage serves this page
  }
}

// role=alert reads a change: the same words twice are cleared first
function say(element, text) {
  element.textContent = "";
  requestAnimationFrame(() => (element.textContent = text));
}

function headers(extra = {}) {
  return { "X-API-Key": storedKey(), ...extra };
}

function showScreen(signedIn) {
  byId("login").hidden = signedIn;
  byId("app").hidden = !signedIn;
  (signedIn ? byId("question") : byId("api-key")).focus();
}

// null when the service knows the key, else why not
async function keyProblem(key) {
  const reply = await fetch(API.jobs + PROBE_JOB_ID, { headers: { "X-API-Key": key } });
  if (reply.status === 404) {
    return null;
  }
  return problemOf(reply, { 401: "Ключ не підійшов." });
}

async function signIn(event) {
  event.preventDefault();
  const field = byId("api-key");
  const problem = byId("login-problem");
  const key = field.value.trim();
  if (key === "") {
    field.focus();
    return;
  }
  if (!KEY_CHARS.test(key)) { // a header holds no Cyrillic: fetch would throw on it
    say(problem, "У ключі лише латинські літери, цифри й знаки.");
    return;
  }
  byId("login-button").disabled = true;
  problem.textContent = "";
  try {
    const refused = await keyProblem(key);
    if (refused !== null) {
      say(problem, refused);
      field.select();
      return;
    }
    keepKey(key);
    field.value = "";
    showScreen(true);
  } catch (error) {
    say(problem, failureText(error));
  } finally {
    byId("login-button").disabled = false;
  }
}

// the next farmer at this screen sees neither the key, nor the answers, nor a draft
function signOut(reason = "") {
  session.abort();
  session = new AbortController();
  keepKey("");
  byId("thread").replaceChildren(byId("welcome"));
  byId("welcome").hidden = false;
  byId("question").value = "";
  byId("question").style.removeProperty("height");
  setAsking(false);
  announce("");
  say(byId("login-problem"), reason);
  showScreen(false);
}

// --- the service's refusals, in plain words

function duration(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) {
    return "хвилину";
  }
  if (seconds < SECONDS_IN_MINUTE) {
    return `${Math.ceil(seconds)} с`;
  }
  if (seconds < SECONDS_IN_HOUR) {
    return `${Math.ceil(seconds / SECONDS_IN_MINUTE)} хв`;
  }
  return `${Math.ceil(seconds / SECONDS_IN_HOUR)} год`;
}

async function detailOf(reply) {
  try {
    const body = await reply.json();
    if (typeof body.detail === "string") {
      return body.detail;
    }
    return typeof body.message === "string" ? body.message : "";
  } catch {
    return ""; // not JSON: a proxy's page, the status says enough
  }
}

async function problemOf(reply, own = {}) {
  const wait = duration(Number(reply.headers.get("Retry-After")));
  const detail = await detailOf(reply);
  if (own[reply.status]) {
    return own[reply.status];
  }
  switch (reply.status) {
    case 401:
      return "Ключ не підійшов. Увійдіть ще раз.";
    case 403:
      return "Цей ключ належить господарству, яке тут не обслуговується.";
    case 413:
      return "Завелике: файл договору чи питання більші, ніж приймає сервіс.";
    case 422: // a question the guardrails refused comes with its own words
      return /[а-яіїєґ]/i.test(detail) ? detail : "Сервіс не прийняв дані.";
    case 429:
      return detail.includes("budget")
        ? `Денний бюджет вичерпано. Знову можна через ${wait}.`
        : `Забагато запитів поспіль. Спробуйте через ${wait}.`;
    case 503:
      return `Сервіс зараз недоступний. Спробуйте через ${wait}.`;
    default:
      return /[а-яіїєґ]/i.test(detail)
        ? detail
        : "Сервіс не зміг відповісти. Спробуйте ще раз за хвилину.";
  }
}

// a refusal in plain words; a key the service no longer knows signs its farmer out
async function refusal(reply, signal, own = {}) {
  const text = await problemOf(reply, own);
  if (reply.status === 401 && !signal.aborted) {
    signOut(text);
  }
  return text;
}

// --- Server-Sent Events over fetch: EventSource can only GET and sends no X-API-Key

// the service broke the protocol: told apart from a lost connection
class BadReply extends Error {}

async function* serverEvents(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        const last = parseEvent(buffer); // an event the stream ended on, with no blank line
        if (last !== null) {
          yield last;
        }
        return;
      }
      buffer = (buffer + value).replace(/\r\n/g, "\n"); // a "\r" cut off is joined next time
      let end = buffer.indexOf("\n\n");
      while (end >= 0) {
        const parsed = parseEvent(buffer.slice(0, end));
        buffer = buffer.slice(end + 2);
        if (parsed !== null) {
          yield parsed;
        }
        end = buffer.indexOf("\n\n");
      }
    }
  } finally {
    reader.cancel().catch(() => {}); // already closed or broken: nothing more to free
  }
}

function parseEvent(block) {
  let name = "message";
  const data = [];
  for (const raw of block.split("\n")) {
    const line = raw.replace(/\r$/, "");
    if (line === "" || line.startsWith(":")) {
      continue; // a keep-alive comment
    }
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    const value = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
    if (field === "event") {
      name = value;
    } else if (field === "data") {
      data.push(value);
    }
  }
  if (data.length === 0) {
    return null;
  }
  try {
    return { name, data: JSON.parse(data.join("\n")) };
  } catch {
    throw new BadReply(`event ${name} is not JSON`);
  }
}

async function readJson(reply) {
  try {
    return await reply.json();
  } catch {
    throw new BadReply(`${reply.status} is not JSON`);
  }
}

// a failure of fetch or of the reply, in the farmer's words
function failureText(error) {
  return error instanceof BadReply
    ? "Сервіс надіслав відповідь, яку сторінка не змогла прочитати. Спробуйте ще раз."
    : "Немає зв'язку з сервісом. Спробуйте ще раз.";
}

// --- the answer as text: paragraphs, lists, bold and the citations marked, built from nodes

function renderAnswer(box, text) {
  const found = DETAILS_LINE.exec(text);
  const rest = found === null ? "" : text.slice(found.index + found[0].length);
  // no fold until something stands under the marker: a streamed answer may stop right at it
  if (rest.trim() === "") {
    box.replaceChildren(...blocksOf(found === null ? text : text.slice(0, found.index)));
    return;
  }
  // the answer is drawn anew with each streamed piece: a fold the farmer opened stays open
  const details = document.createElement("details");
  details.className = "turn__details";
  details.open = box.querySelector(".turn__details")?.open ?? false;
  const summary = document.createElement("summary");
  summary.className = "turn__more";
  summary.textContent = DETAILS_LABEL;
  details.append(summary, ...blocksOf(rest));
  box.replaceChildren(...blocksOf(text.slice(0, found.index)), details);
}

function blocksOf(text) {
  const blocks = [];
  let list = null;
  for (const line of text.split("\n")) {
    const item = line.match(LIST_ITEM);
    if (item) {
      const kind = item[2] ? "OL" : "UL";
      if (list === null || list.tagName !== kind) {
        list = document.createElement(kind.toLowerCase());
        blocks.push(list);
      }
      list.append(inline("li", item[3]));
      continue;
    }
    list = null;
    if (line.trim() !== "") {
      blocks.push(inline("p", line.replace(/^#+\s*/, "")));
    }
  }
  return blocks;
}

function inline(tag, text) {
  const element = document.createElement(tag);
  text.split(CITATION).forEach((part, index) => {
    if (part === "") {
      return;
    }
    if (index % 2 === 0) {
      element.append(part); // a string: appended as a text node
      return;
    }
    const bold = part.startsWith("**");
    const mark = document.createElement(bold ? "strong" : "span");
    mark.textContent = bold ? part.slice(2, -2) : part;
    if (!bold) {
      mark.className = "cite";
    }
    element.append(mark);
  });
  return element;
}

// --- the conversation

const FOLLOW_SLACK_PX = 160; // this close to the bottom, the thread follows what grows in it

// a change of the thread; the page scrolls with it unless the farmer scrolled up to read
function follow(change) {
  const page = document.scrollingElement;
  const atBottom = page.scrollHeight - page.scrollTop - page.clientHeight < FOLLOW_SLACK_PX;
  change();
  if (atBottom) {
    page.scrollTop = page.scrollHeight;
  }
}

// a new question or file is the farmer's own act: the page goes to it, the thread's end,
// at once (no animation for reduced motion, and follow() measures from there)
function addToThread(node) {
  byId("welcome").hidden = true;
  byId("thread").append(node);
  document.scrollingElement.scrollTop = document.scrollingElement.scrollHeight;
}

function fromTemplate(id) {
  return byId(id).content.firstElementChild.cloneNode(true);
}

// one question and what came of it; its steps fold into one line once the answer is there
class Turn {
  constructor(question, onDecision) {
    const node = fromTemplate("turn-template");
    const part = (name) => node.querySelector(`.turn__${name}`);
    this.parts = {
      steps: part("steps"),
      status: part("status"),
      log: part("log"),
      answer: part("answer"),
      confirm: part("confirm"),
      actions: part("actions"),
      problem: part("problem"),
      meta: part("meta"),
    };
    this.buttons = [...node.querySelectorAll("[data-approved]")];
    this.threadId = null;
    this.awaiting = [];
    part("question").textContent = question;
    for (const button of this.buttons) {
      button.addEventListener("click", () => onDecision(this, button.dataset.approved === "true"));
    }
    this.parts.status.addEventListener("click", (event) => {
      if (this.busy) {
        event.preventDefault(); // the log opens once the work is done
      }
    });
    addToThread(node);
  }

  get busy() {
    return this.parts.steps.classList.contains("is-busy");
  }

  log(text, kind = "step") {
    const line = document.createElement("li");
    line.className = `log-line log-line--${kind}`;
    line.textContent = text;
    follow(() => {
      this.parts.log.append(line);
      if (this.busy && kind !== "note") {
        this.parts.status.textContent = `${text}…`;
      }
    });
  }

  startBusy(text) {
    this.parts.steps.hidden = false;
    this.parts.steps.open = false;
    this.parts.steps.classList.add("is-busy");
    this.parts.status.setAttribute("aria-disabled", "true");
    this.parts.status.textContent = text;
  }

  stopBusy() {
    this.parts.steps.classList.remove("is-busy");
    this.parts.status.removeAttribute("aria-disabled");
    const lines = this.parts.log.childElementCount;
    this.parts.steps.hidden = lines === 0;
    this.parts.status.textContent = `Хід роботи · ${lines}`;
  }

  showAnswer(text, live) {
    follow(() => {
      renderAnswer(this.parts.answer, text);
      this.parts.answer.classList.toggle("turn__answer--live", live && text !== "");
    });
  }

  // the text so far stays, the cursor goes: a run that awaits the farmer has no answer yet
  settleAnswer() {
    this.parts.answer.classList.remove("turn__answer--live");
  }

  showProblem(text) {
    follow(() => {
      this.parts.problem.textContent = text;
      this.parts.problem.hidden = false;
    });
  }

  hideProblem() {
    this.parts.problem.textContent = "";
    this.parts.problem.hidden = true;
  }

  showMeta(text, title) {
    follow(() => {
      this.parts.meta.textContent = text;
      this.parts.meta.title = title;
    });
  }

  askDecision(actions) {
    this.awaiting = actions;
    const items = actions.map((action) => {
      const item = document.createElement("li");
      item.textContent = describeAction(action);
      return item;
    });
    follow(() => {
      this.parts.actions.replaceChildren(...items);
      this.buttons.forEach((button) => (button.disabled = false));
      this.parts.confirm.hidden = false;
    });
  }

  closeDecision(approved) {
    this.buttons.forEach((button) => (button.disabled = true));
    this.parts.confirm.hidden = true;
    this.log(approved ? "Ви сказали «так»" : "Ви сказали «ні»", "note");
  }
}

function describeAction(action) {
  const what = TOOL_LABELS[action.tool] ?? action.tool;
  const details = Object.entries(action.arguments)
    .map(([name, value]) => `${name}: ${typeof value === "string" ? value : JSON.stringify(value)}`)
    .join("; ");
  return details === "" ? what : `${what} (${details})`;
}

// "Читаю пункт договору ×2 · Шукаю в законах…": a tool called twice is told once
function stepLine(step) {
  const counts = new Map();
  for (const tool of step.tools) {
    counts.set(tool, (counts.get(tool) ?? 0) + 1);
  }
  return [...counts]
    .map(([tool, times]) => {
      const label = TOOL_LABELS[tool] ?? tool;
      return times > 1 ? `${label} ×${times}` : label;
    })
    .join(" · ");
}

function metaLine(done) {
  const time = `${done.latency_s.toFixed(1)} с`;
  return done.cached ? `${time} · з кешу` : `${time} · $${done.cost_usd.toFixed(4)}`;
}

// an AskResponse: of the stream's `done` or of /confirm
function finish(turn, done) {
  turn.threadId = done.thread_id;
  turn.hideProblem(); // a note of the part before /confirm is not about this one
  if (done.answer === null) {
    turn.settleAnswer();
  } else {
    turn.showAnswer(done.answer, false); // the checked answer wins over the streamed text
  }
  if (done.withdrawn) {
    turn.log("Відповідь не пройшла перевірку коду, її замінено", "warn");
  }
  if (STOP_NOTES[done.stop_reason]) {
    turn.showProblem(STOP_NOTES[done.stop_reason]);
  }
  if (done.awaiting.length > 0) {
    turn.askDecision(done.awaiting);
  }
  turn.showMeta(metaLine(done), done.trace_id ? `trace ${done.trace_id}` : "");
  announce(done.awaiting.length > 0 ? "Асистент чекає вашої згоди." : "Відповідь готова.");
}

// one short line for a screen reader, not every chunk of the answer
function announce(text) {
  byId("announce").textContent = text;
}

// --- asking

async function streamAnswer(turn, question, signal) {
  const reply = await fetch(API.ask, {
    method: "POST",
    headers: headers({ "Content-Type": "application/json", Accept: "text/event-stream" }),
    body: JSON.stringify({ question }),
    signal,
  });
  if (!reply.ok) {
    turn.showProblem(await refusal(reply, signal));
    return;
  }
  let text = "";
  let ended = false; // a `done` or an `error` came: else the stream broke off
  const starts = new Map(); // where each step's text begins in `text`
  for await (const { name, data } of serverEvents(reply.body)) {
    ended ||= name === "done" || name === "error";
    if (name === "token") {
      if (!starts.has(data.step)) {
        starts.set(data.step, text.length);
      }
      text += data.text;
      turn.showAnswer(text, true);
    } else if (name === "step" && data.tools.length > 0) {
      const start = starts.get(data.step) ?? text.length;
      const said = text.slice(start).trim(); // the model's words before its tools: a note
      text = text.slice(0, start);
      if (said !== "") {
        turn.log(said, "note");
      }
      turn.log(stepLine(data), "step");
      turn.showAnswer(text, true);
    } else if (name === "fallback") {
      text = text.slice(0, starts.get(data.step) ?? text.length);
      starts.delete(data.step);
      turn.log("Основна модель не відповіла, далі працює резервна", "warn");
      turn.showAnswer(text, true);
    } else if (name === "done") {
      finish(turn, data);
    } else if (name === "error") {
      turn.showAnswer(text, false);
      const wait = data.retry_after_s ? ` Спробуйте через ${duration(data.retry_after_s)}.` : "";
      turn.showProblem(`${data.message}${wait}`);
    }
  }
  if (!ended) {
    turn.showAnswer(text, false);
    turn.showProblem("Відповідь обірвалася на півдорозі. Спробуйте спитати ще раз.");
  }
}

let asking = false; // one question at a time: Enter submits past a disabled button

function setAsking(value) {
  asking = value;
  refreshSend();
}

function refreshSend() {
  byId("ask-button").disabled = asking || byId("question").value.trim() === "";
}

function fitComposer() {
  const box = byId("question");
  box.style.height = "auto"; // CSSOM, not a style attribute: the policy allows it
  box.style.height = `${Math.min(box.scrollHeight, COMPOSER_MAX_PX)}px`;
}

async function askQuestion(question) {
  if (asking || question === "") {
    return;
  }
  const { signal } = session;
  setAsking(true);
  const turn = new Turn(question, decide);
  turn.startBusy("Думаю…");
  try {
    await streamAnswer(turn, question, signal);
  } catch (error) {
    if (!signal.aborted) { // signed out: the turn is gone, nothing to tell
      turn.showProblem(failureText(error));
    }
  } finally {
    if (!signal.aborted) {
      turn.stopBusy();
      setAsking(false);
    }
  }
}

function ask(event) {
  event.preventDefault();
  const box = byId("question");
  const question = box.value.trim();
  if (asking || question === "") {
    return;
  }
  box.value = "";
  fitComposer();
  box.focus(); // the send button is disabled now: focus would drop to the page
  askQuestion(question);
}

async function decide(turn, approved) {
  const { signal } = session;
  const awaited = turn.awaiting;
  turn.closeDecision(approved);
  turn.hideProblem();
  turn.startBusy(approved ? "Виконую…" : "Закриваю питання…");
  try {
    const reply = await fetch(API.confirm, {
      method: "POST",
      headers: headers({ "Content-Type": "application/json" }),
      body: JSON.stringify({ thread_id: turn.threadId, approved }),
      signal,
    });
    if (reply.status === 409) {
      turn.showProblem("На це питання вже відповіли.");
      return;
    }
    if (!reply.ok) {
      turn.showProblem(await refusal(reply, signal));
      turn.askDecision(awaited); // nothing was done: the farmer may answer again
      return;
    }
    finish(turn, await readJson(reply));
  } catch (error) {
    if (!signal.aborted) {
      turn.showProblem(failureText(error));
      turn.askDecision(awaited);
    }
  } finally {
    turn.stopBusy();
  }
}

// --- a contract's upload and its job

// "Договір 2025.pdf" → "dohovir_2025", "syn_001.pdf" → "syn_001": the service's ID_PATTERN
function contractIdOf(fileName) {
  const slug = [...fileName.replace(/\.pdf$/i, "").toLowerCase()]
    .map((letter) => LATIN[letter] ?? letter)
    .join("")
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^[_-]+|[_-]+$/g, "")
    .slice(0, CONTRACT_ID_MAX);
  return slug === "" ? `contract_${Date.now().toString(36)}` : slug;
}

// a contract on its way to the shelf, in the thread
class FileCard {
  constructor(name) {
    this.node = fromTemplate("file-template");
    this.node.querySelector(".file__name").textContent = name;
    this.status = this.node.querySelector(".file__status");
    addToThread(this.node);
  }

  show(text, stage = "", state = "") {
    this.status.textContent = text;
    this.node.dataset.stage = stage;
    this.node.dataset.state = state;
  }

  showJob(job) {
    if (job.status === "done") {
      this.show(`На полиці як ${job.contract_id} · пунктів: ${job.clauses ?? "?"}`, "filed", "done");
      announce("Договір на полиці.");
    } else if (job.status === "failed" || job.status === "lost") {
      this.show(job.message ?? "Не вдалося прочитати договір.", job.stage, "failed");
    } else {
      this.show(job.stage === "received" ? "Отримано" : "Читаю договір…", job.stage);
    }
  }

  fail(text) {
    this.show(text, this.node.dataset.stage, "failed");
  }
}

// the job's next state; null when the network failed (a poll may try again)
async function jobNow(job, signal) {
  let reply;
  try {
    reply = await fetch(API.jobs + encodeURIComponent(job.job_id), { headers: headers(), signal });
  } catch {
    return null;
  }
  if (!reply.ok) {
    throw new Error(await refusal(reply, signal));
  }
  return readJson(reply);
}

async function pollJob(card, job, signal) {
  let current = job;
  let misses = 0;
  for (let polls = 0; polls < JOB_POLL_MAX && !JOB_FINISHED.has(current.status); polls += 1) {
    await new Promise((resolve) => setTimeout(resolve, JOB_POLL_MS));
    if (signal.aborted) {
      return; // signed out: the card is gone, the job goes on on the server
    }
    const next = await jobNow(current, signal);
    misses = next === null ? misses + 1 : 0;
    if (misses >= JOB_POLL_MISSES) {
      throw new TypeError("no connection");
    }
    if (next !== null) {
      current = next;
      card.showJob(current);
    }
  }
  if (!JOB_FINISHED.has(current.status)) {
    card.show("Ще читається. Загляньте згодом.", current.stage);
  }
}

async function uploadContract(file) {
  const { signal } = session;
  const card = new FileCard(file.name);
  card.show("Надсилаю…");
  const form = new FormData();
  form.append("contract_id", contractIdOf(file.name));
  form.append("file", file);
  try {
    const reply = await fetch(API.contracts, {
      method: "POST",
      headers: headers(),
      body: form,
      signal,
    });
    if (reply.status !== 202) {
      const own = {
        409: "Договір із такою назвою вже є на полиці.",
        415: "Потрібен PDF з текстом.",
      };
      card.fail(await refusal(reply, signal, own));
      return;
    }
    const job = await readJson(reply);
    card.showJob(job);
    await pollJob(card, job, signal);
  } catch (error) {
    if (signal.aborted) {
      return;
    }
    // a refusal of GET /jobs carries its words; a network or protocol failure is told as such
    const told = error instanceof TypeError || error instanceof BadReply;
    card.fail(told ? failureText(error) : error.message);
  }
}

function pickContract(event) {
  const [file] = event.currentTarget.files;
  event.currentTarget.value = ""; // the same file may be picked again after a failure
  if (file) {
    uploadContract(file);
  }
}

// --- wiring

// Enter sends, Shift+Enter is a new line; not mid-composition (keyCode 229: Safari's last key)
function sendOnEnter(event) {
  const typing = event.isComposing || event.keyCode === 229;
  if (event.key === "Enter" && !event.shiftKey && !typing && !TOUCH.matches) {
    event.preventDefault();
    byId("ask-form").requestSubmit();
  }
}

function useSample(event) {
  byId("question").focus(); // the chip goes away with the welcome
  askQuestion(event.currentTarget.textContent.trim());
}

function start() {
  byId("login-form").addEventListener("submit", signIn);
  byId("sign-out").addEventListener("click", () => signOut());
  byId("ask-form").addEventListener("submit", ask);
  byId("question").addEventListener("keydown", sendOnEnter);
  byId("question").addEventListener("input", () => {
    fitComposer();
    refreshSend();
  });
  byId("contract-file").addEventListener("change", pickContract);
  document.querySelectorAll("[data-sample]").forEach((chip) => {
    chip.addEventListener("click", useSample);
  });
  showScreen(storedKey() !== "");
}

document.addEventListener("DOMContentLoaded", start);
