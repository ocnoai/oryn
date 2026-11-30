import type { ChatSummary } from "./chat-context";
import type { ChatModelChoice } from "./chat-models";

export interface Turn {
  id: string;
  question: string;
  answer: string;
  state: "running" | "complete" | "cancelled" | "failed";
  status: string;
  deltas: number;
  model?: string;
  compacted?: boolean;
}

export interface Chat {
  id: string;
  updatedAt: number;
  title: string;
  model: ChatModelChoice;
  maxTokens: number;
  turns: Turn[];
  summary?: ChatSummary;
}

export interface StoredChat extends Chat {
  revision: string;
}

export class ChatStorageConflict extends Error {}

export async function openChatStorage() {
  const open = indexedDB.open("oryn-demo-chat", 1);
  open.onupgradeneeded = () => {
    open.result.createObjectStore("chats", { keyPath: "id" });
  };
  const database = await resultOf(open);
  database.onversionchange = () => database.close();

  return {
    async list(): Promise<StoredChat[]> {
      return resultOf(database.transaction("chats").objectStore("chats").getAll());
    },
    async save(chat: Chat, expected: string | undefined): Promise<string> {
      const revision = crypto.randomUUID();
      await update(chat.id, expected, (store) => store.put({ ...chat, revision }));
      return revision;
    },
    async remove(id: string, expected: string | undefined): Promise<void> {
      await update(id, expected, (store) => store.delete(id), true);
    },
  };

  function update(
    id: string,
    expected: string | undefined,
    write: (store: IDBObjectStore) => void,
    missingIsSuccess = false,
  ): Promise<void> {
    return new Promise((resolve, reject) => {
      const transaction = database.transaction("chats", "readwrite");
      const store = transaction.objectStore("chats");
      let conflict = false;
      transaction.oncomplete = () => resolve();
      transaction.onabort = () => reject(conflict ? new ChatStorageConflict() : transaction.error);
      const lookup = store.get(id);
      lookup.onsuccess = () => {
        const current = lookup.result as StoredChat | undefined;
        if (!current && missingIsSuccess) return;
        if (current?.revision !== expected) {
          conflict = true;
          transaction.abort();
        } else {
          write(store);
        }
      };
    });
  }
}

function resultOf<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}
