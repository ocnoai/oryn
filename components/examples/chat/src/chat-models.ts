import {
  LocalAIError,
  type LocalAIClient,
  type ModelRef,
  type ModelRequest,
  type ModelRequestOptions,
  type ModelRequestProgress,
  type ModelSession,
  type RuntimeCapabilities,
  type TaskContractRef,
} from "@ocno/oryn-sdk";
import * as sdk from "@ocno/oryn-sdk";

const supportsModernChat = typeof Reflect.get(sdk, "invokeChat") === "function";

const presets = [
  {
    value: "qwen",
    label: "Qwen 3.5 0.8B",
    repository: "Qwen/Qwen3.5-0.8B",
    revision: "2fc06364715b967f1860aea9cf38778875588b17",
  },
  {
    value: "qwen-native",
    label: "Qwen 2.5 0.5B",
    repository: "Qwen/Qwen2.5-0.5B-Instruct",
    revision: "7ae557604adf67be50417f59c2c2f167def9a775",
  },
  {
    value: "smollm",
    label: "SmolLM2 360M",
    repository: "HuggingFaceTB/SmolLM2-360M-Instruct",
    revision: "a10cc1512eabd3dde888204e902eca88bddb4951",
  },
  {
    value: "qwen-gguf",
    label: "Qwen 2.5 0.5B (GGUF)",
    repository: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    revision: "9217f5db79a29953eb74d5343926648285ec7e67",
  },
  {
    value: "gemma",
    label: "Gemma 3 1B",
    repository: "google/gemma-3-1b-it",
  },
] as const;

export const CHAT_MODELS = [
  { value: "auto", label: "Automatic" },
  ...presets.map(({ value, label }) => ({ value, label })),
];

export type ChatModelChoice = string;

export function parseChatModelChoice(value: unknown): ChatModelChoice | undefined {
  if (typeof value !== "string") return undefined;
  const choice = value.trim();
  if (CHAT_MODELS.some((model) => model.value === choice)) return choice;
  if (/^[a-z\d][a-z\d._-]{0,95}\/[a-z\d][a-z\d._-]{0,95}$/i.test(choice)) return choice;
  return undefined;
}

function preferredModel(choice: ChatModelChoice): ModelRef | undefined {
  if (choice === "auto") return undefined;
  const preset = presets.find((model) => model.value === choice);
  return {
    provider: "huggingface",
    repository: preset?.repository ?? choice,
    ...(preset && "revision" in preset ? { revision: preset.revision } : {}),
  };
}

function modelRole(choice: ChatModelChoice): string {
  // Saved Oryn preferences for one model should not override a different preset.
  if (!choice.includes("/")) return choice === "auto" ? "chat" : `chat-${choice}`;
  const repository = choice.toLowerCase();
  let hash = 2166136261;
  for (const character of repository) {
    hash = Math.imul(hash ^ character.charCodeAt(0), 16777619);
  }
  return `chat-${repository.replace(/[^a-z\d]+/g, "-").slice(0, 50)}-${(hash >>> 0).toString(36)}`;
}

function buildRequest(
  choice: ChatModelChoice,
  preferred: ModelRef | undefined,
  contract: TaskContractRef | undefined,
  certified: ModelRef[],
): ModelRequest {
  // Qwen 3.5's original checkpoint uses the vision-language adapter even for text-only chat.
  const visionChat = /^qwen\/qwen3\.5-/i.test(preferred?.repository ?? "");
  const requirements = {
    task: visionChat ? "image-text-to-text" : "text-generation",
    inputModalities: ["text" as const],
    outputModalities: ["text" as const],
    capabilities: { chat: true, streaming: true },
    ...(contract ? { contract, requiredFeatures: ["streaming"] } : {}),
  };
  const role = modelRole(choice);
  return preferred
    ? {
        role,
        preferredModel: preferred,
        requirements,
        ...(certified.length ? { certifiedModels: certified } : {}),
        substitution: { automatic: choice === "auto" ? "compatible" : "none" },
      }
    : { role, requirements, substitution: { automatic: "compatible" } };
}

function abortIfRequested(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new LocalAIError({ code: "REQUEST_ABORTED", message: "Model preparation was stopped." });
  }
}

export async function requestChatModel(
  client: LocalAIClient,
  capabilities: RuntimeCapabilities,
  choice: ChatModelChoice,
  options: ModelRequestOptions = {},
): Promise<ModelSession> {
  const selected = parseChatModelChoice(choice);
  if (!selected) throw new LocalAIError({ code: "MODEL_REFERENCE_INVALID", message: "Choose a chat model or enter a Hugging Face repository." });
  const preferred = preferredModel(selected);
  const certified = selected === "auto" ? [preferredModel("qwen-native")!, preferredModel("smollm")!] : [];
  const contracts: Array<TaskContractRef | undefined> = [];
  if (capabilities.features.taskProfiles) {
    contracts.push({ id: "chat-v1", revision: 1 });
    const advertised = (capabilities as RuntimeCapabilities & { taskContracts?: TaskContractRef[] }).taskContracts;
    if (supportsModernChat && advertised?.some(({ id, revision }) => id === "chat-v2" && revision === 1)) {
      const modern = { id: "chat-v2", revision: 1 };
      // Published GGUF installations already expose v1. Reuse that profile before reinspection.
      if (selected === "qwen-gguf") contracts.push(modern);
      else contracts.unshift(modern);
    }
  }
  contracts.push(undefined);

  let failure: unknown;
  for (const candidate of [preferred, ...certified]) {
    for (const negotiation of contracts) {
      abortIfRequested(options.signal);
      let resolving = true;
      let session: ModelSession;
      try {
        session = await client.models.request(buildRequest(selected, candidate, negotiation, certified), {
          signal: options.signal,
          onProgress(progress) {
            if (progress.stage !== "resolving") resolving = false;
            options.onProgress?.(progress);
          },
        });
      } catch (error) {
        abortIfRequested(options.signal);
        const compatibilityFailure = error instanceof LocalAIError && (
          error.code === "NO_EXECUTABLE_MODEL" || error.code === "MODEL_NOT_EXECUTABLE" ||
          (error.code === "MODEL_NOT_FOUND" && Boolean(candidate?.revision))
        );
        // Retry only during resolution so the page cannot reopen a dismissed approval.
        if (!resolving || !compatibilityFailure) throw error;
        failure = error;
        continue;
      }

      try {
        abortIfRequested(options.signal);
        validateChatSession(session, preferred);
        return session;
      } catch (error) {
        await client.models.releaseSession(session.sessionId).catch(() => undefined);
        throw error;
      }
    }
  }
  throw failure;
}

function validateChatSession(session: ModelSession, preferred?: ModelRef): void {
  const profile = session.taskProfile;
  const technical = session.capabilities?.capabilities;
  const ref = profile?.contract;
  if (
    (ref && (ref.revision !== 1 || (ref.id !== "chat-v1" && ref.id !== "chat-v2"))) ||
    (ref?.id === "chat-v2" && !supportsModernChat) ||
    profile?.features?.streaming === "unsupported" ||
    (profile?.features?.streaming !== "supported" && technical?.streaming !== true) ||
    (!ref && technical?.chat !== true)
  ) {
    throw new LocalAIError({ code: "MODEL_NOT_EXECUTABLE", message: "This model does not support streaming text chat in Oryn." });
  }

  const { resolvedModel, overriddenByUser } = session.resolution;
  if (preferred && !overriddenByUser && (
    resolvedModel.repository.toLowerCase() !== preferred.repository.toLowerCase() ||
    (preferred.revision && resolvedModel.revision !== preferred.revision)
  )) {
    throw new LocalAIError({ code: "MODEL_NOT_EXECUTABLE", message: `Oryn selected ${resolvedModel.repository} instead of ${preferred.repository}. Check the saved model preference in Oryn.` });
  }
}

export function chatModelLimits(session: ModelSession): {
  contextTokens?: number;
  maxMessages?: number;
  maxOutputTokens: number;
} {
  const profile = session.taskProfile;
  const modern = profile?.contract.id === "chat-v2";
  const parameter = profile?.parameters?.maxTokens;
  const fixed = parameter?.handling === "fixed" ? positiveInteger(parameter.default) : undefined;
  const maximum = outputMaximum(parameter?.valueSchema);
  return {
    contextTokens: positiveInteger(profile?.limits?.contextTokens) ?? positiveInteger(session.capabilities?.contextLength),
    maxMessages: positiveInteger(profile?.limits?.maxMessages),
    maxOutputTokens: Math.min(modern ? 8192 : 512, fixed ?? maximum ?? Infinity),
  };
}

function positiveInteger(value: unknown): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

function outputMaximum(schema: unknown): number | undefined {
  if (typeof schema !== "object" || schema === null) return undefined;
  const { maximum, allOf, const: constant } = schema as Record<string, unknown>;
  const candidates = [positiveInteger(maximum), positiveInteger(constant)];
  if (Array.isArray(allOf)) candidates.push(...allOf.map(outputMaximum));
  const bounds = candidates.filter((candidate): candidate is number => candidate !== undefined);
  return bounds.length ? Math.min(...bounds) : undefined;
}

export function chatModelProgressLabel(progress: ModelRequestProgress): string {
  switch (progress.stage) {
    case "resolving": return "Finding a local model…";
    case "awaiting-permission": return "Allow this model in Oryn to continue…";
    case "awaiting-model-choice": return "Choose a compatible model in Oryn…";
    case "downloading": return progress.totalBytes
      ? `Downloading model… ${Math.min(100, Math.round(progress.downloadedBytes / progress.totalBytes * 100))}%`
      : "Downloading model…";
    case "loading": return "Loading model…";
    case "ready": return "Model ready.";
  }
}
