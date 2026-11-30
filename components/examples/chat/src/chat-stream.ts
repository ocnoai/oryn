import * as sdk from "@ocno/oryn-sdk";
import {
  invokeStream,
  LocalAIError,
  type LocalAIClient,
  type LocalAIEvent,
  type ModelSession,
} from "@ocno/oryn-sdk";
import type { ChatContextMessage } from "./chat-context";

interface ChatInput {
  messages: ChatContextMessage[];
  maxTokens?: number;
  temperature?: number;
  topP?: number;
}

interface ChatResponse {
  text: string;
  finishReason: "stop" | "length" | "unknown";
}

type ModernChatInvoker = (
  client: LocalAIClient,
  session: ModelSession,
  input: ChatInput & { thinking: boolean },
  options: { signal?: AbortSignal; onEvent(event: LocalAIEvent): void },
) => Promise<ChatResponse>;

// Older published SDK bundles expose the job stream but have no chat-v2 helper.
const invokeModernChat = Reflect.get(sdk, "invokeChat") as ModernChatInvoker | undefined;
export const supportsModernChat = typeof invokeModernChat === "function";

export async function streamChat(
  client: LocalAIClient,
  session: ModelSession,
  input: ChatInput,
  options: {
    signal?: AbortSignal;
    onText?: (delta: string) => void;
    onStatus?: (label: string) => void;
  } = {},
): Promise<ChatResponse> {
  const { signal } = options;
  const modern = session.taskProfile?.contract.id === "chat-v2";
  let legacyText = "";
  let publishedLength = 0;
  let lastStatus: string | undefined;

  function status(label: string): void {
    if (label === lastStatus || signal?.aborted) return;
    lastStatus = label;
    options.onStatus?.(label);
  }

  function onEvent(event: LocalAIEvent): void {
    switch (event.event) {
      case "job.output.delta": {
        if (signal?.aborted) break;
        if (event.data.channel === "reasoning") {
          status("Thinking locally…");
          break;
        }
        if (event.data.channel !== "text" || typeof event.data.delta !== "string") break;
        let delta = event.data.delta;
        if (!modern) {
          legacyText += delta;
          const answer = answerAfterLegacyReasoning(legacyText) ?? legacyText;
          delta = answer.slice(publishedLength);
          publishedLength = answer.length;
        }
        status(delta ? "Streaming locally…" : "Thinking locally…");
        if (delta) options.onText?.(delta);
        break;
      }
      case "job.queue.updated":
        status(`Queued · ${event.data.jobsAhead} ahead`);
        break;
      case "job.state":
        if (event.data.state === "queued") status("Queued…");
        if (event.data.state === "loading") status("Loading model…");
        if (event.data.state === "running" || event.data.state === "streaming") {
          status("Generating locally…");
        }
        break;
    }
  }

  if (signal?.aborted) throw cancelled();
  if (modern) {
    if (!invokeModernChat) {
      throw new LocalAIError({
        code: "MODEL_NOT_EXECUTABLE",
        message: "This demo SDK does not support the model's chat contract.",
      });
    }
    const response = await invokeModernChat(client, session, { ...input, thinking: false }, { signal, onEvent });
    if (signal?.aborted) throw cancelled();
    return response;
  }
  return streamLegacyChat(client, session, input, signal, onEvent);
}

async function streamLegacyChat(
  client: LocalAIClient,
  session: ModelSession,
  input: ChatInput,
  signal: AbortSignal | undefined,
  onEvent: (event: LocalAIEvent) => void,
): Promise<ChatResponse> {
  let jobId: string | undefined;
  const abort = () => {
    if (jobId) void client.cancel(jobId).catch(() => undefined);
  };
  // Some SDK versions start listening for abort after the job has been created.
  const abortableClient: LocalAIClient = {
    ...client,
    async invoke(request) {
      const job = await client.invoke(request);
      jobId = job.jobId;
      if (signal?.aborted) {
        abort();
        throw cancelled();
      }
      return job;
    },
  };

  signal?.addEventListener("abort", abort, { once: true });
  try {
    for await (const event of invokeStream(abortableClient, { sessionId: session.sessionId, input })) {
      onEvent(event);
      if (signal?.aborted || event.event === "job.cancelled") throw cancelled();
      if (event.event === "job.failed") throw new LocalAIError(event.data.error);
      if (event.event === "job.completed") {
        const { result } = event.data;
        const value = result.kind === "structured" ? result.value : undefined;
        if (typeof value === "object" && value && "text" in value && typeof value.text === "string") {
          return { text: answerAfterLegacyReasoning(value.text) ?? value.text, finishReason: "unknown" };
        }
      }
    }
    throw new LocalAIError({
      code: "RUNTIME_PROTOCOL_ERROR",
      message: "The local model did not return a valid chat response.",
    });
  } finally {
    signal?.removeEventListener("abort", abort);
  }
}

function cancelled(): LocalAIError {
  return new LocalAIError({ code: "REQUEST_ABORTED", message: "The Local AI job was cancelled." });
}

function answerAfterLegacyReasoning(text: string): string | undefined {
  let remainder = text.trimStart();
  let removedFrame = false;
  while (remainder) {
    const opener = /^<(think|analysis)>/i.exec(remainder);
    if (!opener) {
      const lower = remainder.toLowerCase();
      if ("<think>".startsWith(lower) || "<analysis>".startsWith(lower)) return "";
      return removedFrame ? remainder : undefined;
    }
    const afterOpener = remainder.slice(opener[0].length);
    const closing = new RegExp(`</${opener[1]}>`, "i").exec(afterOpener);
    if (!closing) return "";
    removedFrame = true;
    remainder = afterOpener.slice(closing.index + closing[0].length).trimStart();
  }
  return "";
}
