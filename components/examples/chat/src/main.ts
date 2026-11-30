import { createLocalAIClient, type ModelSession, type RuntimeCapabilities } from "@ocno/oryn-sdk";

import { prepareChatContext, type ChatTranscriptMessage } from "./chat-context";
import {
  CHAT_MODELS,
  chatModelLimits,
  chatModelProgressLabel,
  parseChatModelChoice,
  requestChatModel,
  type ChatModelChoice,
} from "./chat-models";
import { ChatStorageConflict, openChatStorage, type Chat, type Turn } from "./chat-storage";
import { streamChat } from "./chat-stream";
import "./style.css";

const localAI = createLocalAIClient({ showOrynBrowserAlert: true });
const form = required<HTMLFormElement>("#chat-form");
const prompt = required<HTMLTextAreaElement>("#prompt");
const maxTokens = required<HTMLSelectElement>("#max-tokens");
const send = required<HTMLButtonElement>("#send");
const stop = required<HTMLButtonElement>("#stop");
const newChat = required<HTMLButtonElement>("#new-chat");
const deleteChat = required<HTMLButtonElement>("#delete-chat");
const deleteDialog = required<HTMLDialogElement>("#delete-dialog");
const title = required<HTMLElement>("#chat-title");
const list = required<HTMLElement>("#chat-list");
const status = required<HTMLElement>("#status");
const storageStatus = required<HTMLElement>("#storage-status");
const retryRuntime = required<HTMLButtonElement>("#retry-runtime");
const transcript = required<HTMLElement>("#transcript");
const conversations = required<HTMLElement>("#conversations");
const emptyChat = required<HTMLElement>("#empty-chat");
const model = required<HTMLSelectElement>("#model");
const customSetting = required<HTMLElement>("#custom-model-setting");
const customModel = required<HTMLInputElement>("#custom-model");
const modelError = required<HTMLElement>("#model-error");

const presetValues = new Set(CHAT_MODELS.map(({ value }) => value));
for (const { value, label } of CHAT_MODELS) model.add(new Option(label, value));
model.add(new Option("Other Hugging Face model", "custom"));

const chats = new Map<string, Chat>();
const revisions = new Map<string, string>();
const writes = new Map<string, Promise<boolean>>();
const deleting = new Set<string>();
const drafts = new Map<string, string>();
const jobs = new Map<string, AbortController>();
const sessions = new Map<ChatModelChoice, ModelSession>();
const cards = new Map<string, HTMLElement>();
const updates = typeof BroadcastChannel === "function" ? new BroadcastChannel("oryn-demo-chat") : undefined;
let sessionQueue = Promise.resolve();
let storage: Awaited<ReturnType<typeof openChatStorage>> | undefined;
let capabilities: RuntimeCapabilities | undefined;
let selectedId: string | undefined;
let deleteId: string | undefined;
let draftModel: ChatModelChoice = "auto";
let draftLength = 256;
let storageLoaded = false;
let leaving = false;

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const content = prompt.value.trim();
  const choice = selectedModel();
  const runtime = capabilities;
  if (!content || !choice || !runtime?.runtimeAvailable || !storageLoaded ||
    (selectedId && (jobs.has(selectedId) || deleting.has(selectedId)))) return;

  const chat = selectedChat() ?? createChat(choice, Number(maxTokens.value));
  chat.model = choice;
  chat.maxTokens = Number(maxTokens.value);
  drafts.delete("");
  drafts.delete(chat.id);
  void runChat(chat, content, runtime);
});

prompt.addEventListener("input", () => {
  drafts.set(selectedId ?? "", prompt.value);
  updateControls();
});
prompt.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  if (!send.disabled) form.requestSubmit();
});
required("#try-prompt").addEventListener("click", () => {
  prompt.value = "Explain how a KV cache works in two sentences.";
  prompt.dispatchEvent(new Event("input"));
  prompt.focus();
});
newChat.addEventListener("click", () => {
  if (!storageLoaded) return;
  const chat = createChat();
  void save(chat);
  render();
  prompt.focus();
});
stop.addEventListener("click", () => {
  if (selectedId) jobs.get(selectedId)?.abort();
});
deleteChat.addEventListener("click", () => {
  deleteId = selectedId;
  if (!deleteId) return;
  deleteDialog.returnValue = "";
  deleteDialog.showModal();
});
deleteDialog.addEventListener("close", () => {
  if (deleteDialog.returnValue === "delete" && deleteId) void removeChat(deleteId);
});
model.addEventListener("change", () => {
  customSetting.hidden = model.value !== "custom";
  if (!customSetting.hidden) customModel.focus();
  applySettings();
});
customModel.addEventListener("input", updateControls);
customModel.addEventListener("change", applySettings);
customModel.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || !selectedModel()) return;
  applySettings();
  prompt.focus();
});
maxTokens.addEventListener("change", applySettings);
retryRuntime.addEventListener("click", () => void connectRuntime());

updates?.addEventListener("message", () => void loadChats());
window.addEventListener("pagehide", (event) => {
  for (const controller of jobs.values()) controller.abort();
  for (const choice of sessions.keys()) releaseSession(choice);
  if (event.persisted) return;
  leaving = true;
  updates?.close();
});

void openChatStorage().then(async (opened) => {
  storage = opened;
  await loadChats();
}).catch(showStorageError);
void connectRuntime();

async function connectRuntime(): Promise<void> {
  retryRuntime.hidden = true;
  status.textContent = "Connecting to Oryn…";
  try {
    capabilities = await localAI.getCapabilities();
    status.textContent = capabilities.runtimeAvailable
      ? "Runs locally in Oryn"
      : "localAI" in window
        ? "Oryn’s local AI runtime is unavailable."
        : "Open this demo in Oryn Browser to send messages.";
  } catch {
    capabilities = undefined;
    status.textContent = "Could not connect to Oryn’s local AI runtime.";
  }
  retryRuntime.hidden = Boolean(capabilities?.runtimeAvailable) || !("localAI" in window);
  updateControls();
}

async function loadChats(): Promise<void> {
  if (!storage || leaving) return;
  try {
    const records = await storage.list();
    const previous = selectedChat();
    const savedIds = new Set(records.map(({ id }) => id));
    for (const { revision, ...chat } of records) {
      if (jobs.has(chat.id) || writes.has(chat.id) || deleting.has(chat.id) ||
        revisions.get(chat.id) === revision) continue;
      for (const turn of chat.turns) {
        if (turn.state === "running") {
          turn.state = "cancelled";
          turn.status = "Reply interrupted.";
        }
      }
      chats.set(chat.id, chat);
      revisions.set(chat.id, revision);
    }
    for (const id of revisions.keys()) {
      if (savedIds.has(id) || writes.has(id) || deleting.has(id) || jobs.has(id)) continue;
      chats.delete(id);
      revisions.delete(id);
      drafts.delete(id);
    }
    if (!storageLoaded || (selectedId && !chats.has(selectedId))) selectedId = sortedChats()[0]?.id;
    const needsRender = !storageLoaded || previous !== selectedChat();
    storageLoaded = true;
    newChat.disabled = false;
    releaseUnusedSessions();
    if (needsRender) render();
    else renderList();
  } catch (error) {
    showStorageError(error);
  }
}

function save(chat: Chat): Promise<boolean> {
  if (!storage || leaving) return Promise.resolve(false);
  const snapshot = structuredClone(chat);
  const database = storage;
  const pending = (writes.get(chat.id) ?? Promise.resolve(true)).then(async () => {
    const revision = await database.save(snapshot, revisions.get(chat.id));
    revisions.set(chat.id, revision);
    if (!leaving) updates?.postMessage(null);
    return true;
  }).catch((error) => {
    showStorageError(error);
    return false;
  }).finally(() => {
    if (writes.get(chat.id) === pending) writes.delete(chat.id);
  });
  writes.set(chat.id, pending);
  return pending;
}

async function removeChat(id: string): Promise<void> {
  const chat = chats.get(id);
  if (!chat || !storage || deleting.has(id)) return;

  const controller = jobs.get(id);
  deleting.add(id);
  updateControls();
  controller?.abort();
  try {
    await writes.get(id);
    await storage.remove(id, revisions.get(id));
    chats.delete(id);
    revisions.delete(id);
    drafts.delete(id);
    if (selectedId === id) {
      selectedId = sortedChats()[0]?.id;
      render();
      if (selectedId) prompt.focus();
      else newChat.focus();
    } else {
      renderList();
    }
    updates?.postMessage(null);
  } catch (error) {
    showStorageError(error);
  } finally {
    deleting.delete(id);
    updateControls();
    releaseUnusedSessions();
  }
}

function showStorageError(error: unknown): void {
  storageStatus.hidden = false;
  storageStatus.textContent = error instanceof ChatStorageConflict
    ? "This chat changed in another tab. Reload the page to see the saved version."
    : "Chat history could not be saved or loaded. Check that browser storage is available.";
}

function createChat(choice: ChatModelChoice = "auto", length = 256): Chat {
  const chat: Chat = {
    id: crypto.randomUUID(),
    title: "New chat",
    updatedAt: Date.now(),
    model: choice,
    maxTokens: length,
    turns: [],
  };
  chats.set(chat.id, chat);
  selectedId = chat.id;
  return chat;
}

function selectedChat(): Chat | undefined {
  return selectedId ? chats.get(selectedId) : undefined;
}

function sortedChats(): Chat[] {
  return [...chats.values()].sort((a, b) => b.updatedAt - a.updatedAt);
}

function selectedModel(): ChatModelChoice | undefined {
  return parseChatModelChoice(model.value === "custom" ? customModel.value : model.value);
}

function applySettings(): void {
  const choice = selectedModel();
  const chat = selectedChat();
  if (chat && !jobs.has(chat.id) && !deleting.has(chat.id)) {
    if (choice) chat.model = choice;
    chat.maxTokens = Number(maxTokens.value);
    releaseUnusedSessions();
    void save(chat);
  } else if (!chat) {
    if (choice) draftModel = choice;
    draftLength = Number(maxTokens.value);
  }
  updateControls();
}

function updateControls(): void {
  const busy = selectedId !== undefined && jobs.has(selectedId);
  const removing = selectedId !== undefined && deleting.has(selectedId);
  const choice = selectedModel();
  send.disabled = !storageLoaded || !capabilities?.runtimeAvailable || busy || removing ||
    !choice || !prompt.value.trim();
  stop.hidden = !busy;
  model.disabled = busy || removing;
  customModel.disabled = busy || removing;
  maxTokens.disabled = busy || removing;
  deleteChat.hidden = !selectedId;
  deleteChat.disabled = removing;
  modelError.textContent = model.value === "custom" && !choice
    ? "Enter a repository as owner/model." : "";
}

function renderList(): void {
  const focused = document.activeElement instanceof HTMLElement ? document.activeElement.dataset.chatId : undefined;
  const items = sortedChats().map((chat) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chat-item";
    button.dataset.chatId = chat.id;
    button.textContent = chat.title;
    button.title = chat.title;
    if (selectedId === chat.id) button.setAttribute("aria-current", "true");
    button.addEventListener("click", () => {
      selectedId = chat.id;
      render();
    });
    return button;
  });
  if (items.length) {
    list.replaceChildren(...items);
    if (focused) items.find((item) => item.dataset.chatId === focused)?.focus({ preventScroll: true });
    return;
  }
  const placeholder = document.createElement("p");
  placeholder.className = "sidebar-empty";
  placeholder.textContent = "No saved chats yet.";
  list.replaceChildren(placeholder);
}

function render(): void {
  const chat = selectedChat();
  const choice = chat?.model ?? draftModel;
  title.textContent = chat?.title ?? "New chat";
  title.title = title.textContent;
  model.value = presetValues.has(choice) ? choice : "custom";
  customSetting.hidden = model.value !== "custom";
  customModel.value = customSetting.hidden ? "" : choice;
  maxTokens.value = String(chat?.maxTokens ?? draftLength);
  prompt.value = drafts.get(selectedId ?? "") ?? "";
  renderList();

  const turns = chat?.turns ?? [];
  emptyChat.hidden = turns.length > 0;
  cards.clear();
  conversations.replaceChildren(...turns.map((turn) => {
    const card = document.createElement("article");
    card.className = "conversation";
    card.dataset.chatJob = turn.id;
    card.innerHTML = `
      <p class="user" aria-label="You"></p>
      <p class="message-label"></p>
      <p class="assistant"></p>
      <p class="context-note" hidden>Earlier messages were condensed for this reply.</p>
      <p class="job-status" role="status"></p>
    `;
    required(".user", card).textContent = turn.question;
    cards.set(turn.id, card);
    renderTurn(turn);
    return card;
  }));
  updateControls();
  scrollToLatest();
}

function renderTurn(turn: Turn): void {
  const card = cards.get(turn.id);
  if (!card) return;
  card.dataset.state = turn.state;
  card.dataset.deltaCount = String(turn.deltas);
  if (turn.model) card.dataset.model = turn.model;
  required(".message-label", card).textContent = turn.model ?? "Local model";
  required(".assistant", card).textContent = turn.answer;
  required(".context-note", card).hidden = !turn.compacted;
  const progress = required(".job-status", card);
  progress.classList.toggle("visually-hidden", turn.state === "complete");
  if (progress.textContent !== turn.status) progress.textContent = turn.status;
}

function scrollToLatest(): void {
  transcript.scrollTop = transcript.scrollHeight;
}

function getSession(
  choice: ChatModelChoice,
  runtime: RuntimeCapabilities,
  signal: AbortSignal,
  onProgress: (label: string) => void,
): Promise<ModelSession> {
  const request = sessionQueue.then(async () => {
    signal.throwIfAborted();
    const existing = sessions.get(choice);
    if (existing) return existing;
    const session = await requestChatModel(localAI, runtime, choice, {
      signal,
      onProgress: (progress) => onProgress(chatModelProgressLabel(progress)),
    });
    sessions.set(choice, session);
    return session;
  });
  sessionQueue = request.then(() => undefined, () => undefined);
  return request;
}

function releaseSession(choice: ChatModelChoice): void {
  const session = sessions.get(choice);
  if (!session) return;
  sessions.delete(choice);
  void localAI.models.releaseSession(session.sessionId).catch(() => undefined);
}

function releaseUnusedSessions(): void {
  const selected = new Set(Array.from(chats.values(), ({ model }) => model));
  for (const choice of sessions.keys()) {
    if (!selected.has(choice)) releaseSession(choice);
  }
}

async function runChat(chat: Chat, content: string, runtime: RuntimeCapabilities): Promise<void> {
  const controller = new AbortController();
  const { signal } = controller;
  const turn: Turn = {
    id: crypto.randomUUID(),
    question: content,
    answer: "",
    state: "running",
    status: "Waiting for model…",
    deltas: 0,
  };
  const choice = chat.model;
  jobs.set(chat.id, controller);
  chat.turns.push(turn);
  chat.updatedAt = Date.now();
  if (chat.turns.length === 1) {
    const firstLine = Array.from(content.split("\n", 1)[0].trim());
    chat.title = firstLine.length > 56 ? `${firstLine.slice(0, 55).join("")}…` : firstLine.join("");
  }
  render();

  let lastSave = Date.now();
  let session: ModelSession | undefined;
  function update(label?: string): void {
    if (label) turn.status = label;
    const follow = transcript.scrollHeight - transcript.clientHeight - transcript.scrollTop < 72;
    renderTurn(turn);
    if (selectedId === chat.id && follow) scrollToLatest();
  }

  try {
    if (!await save(chat)) throw new Error("This message could not be saved.");
    signal.throwIfAborted();
    session = await getSession(choice, runtime, signal, update);
    turn.model = session.resolution.resolvedModel.repository;

    const limits = chatModelLimits(session);
    const outputTokens = Math.min(chat.maxTokens, limits.maxOutputTokens);
    const messages: ChatTranscriptMessage[] = [];
    for (const exchange of chat.turns) {
      if (exchange !== turn && exchange.state !== "complete") continue;
      messages.push({ id: exchange.id, role: "user", content: exchange.question });
      if (exchange !== turn) {
        messages.push({ id: `${exchange.id}-answer`, role: "assistant", content: exchange.answer });
      }
    }
    const current = session;
    const context = await prepareChatContext({
      messages,
      summary: chat.summary,
      contextLimit: limits.contextTokens,
      maxMessages: limits.maxMessages,
      maxOutputTokens: outputTokens,
      signal,
      summarize: async (summaryMessages, maxTokens, summarySignal) => {
        update("Condensing earlier messages locally…");
        return (await streamChat(localAI, current, {
          messages: summaryMessages, maxTokens, temperature: 0,
        }, { signal: summarySignal })).text;
      },
    });
    chat.summary = context.summary;
    turn.compacted = context.compacted;
    update("Starting local generation…");
    const result = await streamChat(localAI, session, {
      messages: context.messages,
      maxTokens: outputTokens,
      temperature: 0.7,
      topP: 0.9,
    }, {
      signal,
      onStatus: update,
      onText(delta) {
        turn.answer += delta;
        turn.deltas += 1;
        update();
        if (Date.now() - lastSave >= 1200 && !deleting.has(chat.id)) {
          lastSave = Date.now();
          void save(chat);
        }
      },
    });
    signal.throwIfAborted();
    if (!result.text.trim()) {
      throw new Error(result.finishReason === "length"
        ? "The model reached its response limit before answering. Try a longer response."
        : "The model returned an empty answer.");
    }
    turn.answer = result.text;
    turn.state = "complete";
    turn.status = "Chat complete.";
  } catch (error) {
    const code = error && typeof error === "object" && "code" in error ? error.code : undefined;
    const cancelled = signal.aborted || code === "REQUEST_ABORTED" || code === "JOB_CANCELLED";
    turn.state = cancelled ? "cancelled" : "failed";
    turn.status = cancelled ? "Chat cancelled." : `Chat failed: ${error instanceof Error ? error.message : "Unknown error"}`;
    if ((code === "SESSION_ACCESS_DENIED" || code === "SESSION_NOT_FOUND" || code === "MODEL_SESSION_NOT_FOUND") &&
      sessions.get(choice) === session) releaseSession(choice);
  } finally {
    jobs.delete(chat.id);
    update();
    updateControls();
    if (chats.has(chat.id) && !deleting.has(chat.id)) void save(chat);
    releaseUnusedSessions();
  }
}

function required<T extends HTMLElement = HTMLElement>(selector: string, root: ParentNode = document): T {
  const element = root.querySelector<T>(selector);
  if (!element) throw new Error(`Missing required element: ${selector}`);
  return element;
}
