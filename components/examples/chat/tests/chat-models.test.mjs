import assert from "node:assert/strict";
import { test } from "node:test";
import * as sdk from "@ocno/oryn-sdk";

import { chatModelLimits, parseChatModelChoice, requestChatModel } from "../src/chat-models.ts";

const { LocalAIError } = sdk;
const sdkHasV2 = typeof Reflect.get(sdk, "invokeChat") === "function";
const firstContract = { id: sdkHasV2 ? "chat-v2" : "chat-v1", revision: 1 };
const capabilities = {
  features: { taskProfiles: true, streaming: false },
  taskContracts: [{ id: "chat-v2", revision: 1 }],
};

function createSession(repository, revision, contract) {
  return {
    sessionId: "session_chat",
    resolution: { resolvedModel: { repository, revision } },
    capabilities: { capabilities: { chat: true, streaming: true } },
    ...(contract ? { taskProfile: { contract, features: { streaming: "supported" } } } : {}),
  };
}

test("uses the model's streaming support instead of the global Engine flag", async () => {
  const session = createSession("example/local", "main", firstContract);
  const client = { models: { async request(request) {
    assert.equal(request.role, "chat");
    assert.equal(request.preferredModel, undefined);
    assert.equal(request.requirements.capabilities.streaming, true);
    assert.deepEqual(request.requirements.contract, firstContract);
    return session;
  } } };
  assert.equal(await requestChatModel(client, capabilities, "auto"), session);
});

test("keeps chat v1 available when the runtime does not advertise chat v2", async () => {
  const client = { models: { async request(request) {
    assert.deepEqual(request.requirements.contract, { id: "chat-v1", revision: 1 });
    return createSession("example/legacy", "main", request.requirements.contract);
  } } };
  await requestChatModel(client, { features: capabilities.features }, "auto");
});

test("falls back to a legacy contract while keeping the selected revision", async () => {
  const attempts = [];
  const client = { models: { async request(request) {
    attempts.push(request);
    if (attempts.length === 1) {
      throw new LocalAIError({ code: "MODEL_NOT_FOUND", message: "Old installed profile" });
    }
    return createSession(request.preferredModel.repository, request.preferredModel.revision, request.requirements.contract);
  } } };
  await requestChatModel(client, capabilities, "qwen");
  assert.deepEqual(attempts.map(({ requirements }) => requirements.contract?.id),
    sdkHasV2 ? ["chat-v2", "chat-v1"] : ["chat-v1", undefined]);
  assert.deepEqual(attempts[0].preferredModel, attempts[1].preferredModel);
  assert.equal(attempts[1].preferredModel.repository, "Qwen/Qwen3.5-0.8B");
  assert.match(attempts[1].preferredModel.revision, /^[a-f\d]{40}$/);
  assert.equal(attempts[1].substitution.automatic, "none");
  assert.equal(attempts[0].requirements.task, "image-text-to-text");
  assert.deepEqual(attempts[0].requirements.inputModalities, ["text"]);
});

test("preserves the chosen model across compatibility fallback without retrying permission", async () => {
  let attempts = 0;
  const client = { models: { async request(request, options) {
    attempts++;
    assert.equal(request.preferredModel.repository, "google/gemma-3-1b-it");
    options.onProgress({ stage: "awaiting-permission" });
    throw new LocalAIError({ code: "MODEL_NOT_EXECUTABLE", message: "Could not load the approved model" });
  } } };
  await assert.rejects(requestChatModel(client, capabilities, "gemma"), /Could not load/);
  assert.equal(attempts, 1);
});

test("tries the installed GGUF chat profile before asking Oryn to re-inspect it", async () => {
  const client = { models: { async request(request) {
    assert.equal(request.requirements.contract.id, "chat-v1");
    return createSession(request.preferredModel.repository, request.preferredModel.revision, request.requirements.contract);
  } } };
  const session = await requestChatModel(client, capabilities, "qwen-gguf");
  assert.equal(session.resolution.resolvedModel.repository, "Qwen/Qwen2.5-0.5B-Instruct-GGUF");
});

test("keeps streaming requirements when using a reachable legacy model without a task contract", async () => {
  const attemptedContracts = [];
  const client = { models: { async request(request) {
    attemptedContracts.push(request.requirements.contract?.id);
    if (request.requirements.contract) {
      throw new LocalAIError({ code: "NO_EXECUTABLE_MODEL", message: "No matching task profile" });
    }
    assert.deepEqual(request.requirements.capabilities, { chat: true, streaming: true });
    return createSession("example/legacy", "main");
  } } };
  assert.equal((await requestChatModel(client, capabilities, "auto")).sessionId, "session_chat");
  assert.deepEqual(attemptedContracts, sdkHasV2 ? ["chat-v2", "chat-v1", undefined] : ["chat-v1", undefined]);
});

test("Automatic requests pinned small chat models if Oryn has no eligible catalog candidate", async () => {
  const attempts = [];
  const client = { models: { async request(request) {
    attempts.push(request);
    if (!request.preferredModel) {
      throw new LocalAIError({ code: "NO_EXECUTABLE_MODEL", message: "No eligible catalog candidate" });
    }
    assert.equal(request.substitution.automatic, "compatible");
    const { repository, revision } = request.preferredModel;
    if (repository.startsWith("Qwen/")) {
      throw new LocalAIError({ code: "MODEL_NOT_FOUND", message: "No metadata for Qwen" });
    }
    return createSession(repository, revision);
  } } };
  const session = await requestChatModel(client, { features: { taskProfiles: false } }, "auto");
  assert.deepEqual(attempts.map(({ preferredModel }) => preferredModel?.repository), [
    undefined, "Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
  ]);
  assert.equal(session.resolution.resolvedModel.revision, "a10cc1512eabd3dde888204e902eca88bddb4951");
  assert.deepEqual(attempts[1].certifiedModels.map(({ repository }) => repository), [
    "Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
  ]);
});

test("releases a session that a browser preference substitutes for an explicit selection", async () => {
  const session = createSession("example/different", "main");
  const released = [];
  const client = { models: {
    async request(request) {
      assert.equal(request.requirements.contract, undefined);
      assert.notEqual(request.role, "chat");
      return session;
    },
    async releaseSession(sessionId) { released.push(sessionId); },
  } };
  await assert.rejects(requestChatModel(client, { features: { taskProfiles: false } }, "example/requested"), /instead of example\/requested/);
  assert.deepEqual(released, [session.sessionId]);
});

test("validates local model choices and respects the negotiated token and message limits", () => {
  assert.equal(parseChatModelChoice(" Qwen/Qwen3.5-0.8B "), "Qwen/Qwen3.5-0.8B");
  assert.equal(parseChatModelChoice("https://huggingface.co/Qwen/Qwen3.5-0.8B"), undefined);
  assert.equal(parseChatModelChoice("example/../weights"), undefined);
  const session = createSession("example/local", "main", { id: "chat-v2", revision: 1 });
  session.taskProfile.limits = { contextTokens: 4096, maxMessages: 12 };
  session.taskProfile.parameters = { maxTokens: { valueSchema: { allOf: [{ maximum: 8192 }, { maximum: 768 }] } } };
  assert.deepEqual(chatModelLimits(session), { contextTokens: 4096, maxMessages: 12, maxOutputTokens: 768 });
  assert.equal(chatModelLimits(createSession("example/legacy", "main")).maxOutputTokens, 512);
});
