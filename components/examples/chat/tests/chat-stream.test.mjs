import assert from "node:assert/strict";
import { test } from "node:test";

import { streamChat, supportsModernChat } from "../src/chat-stream.ts";

const sessionId = "chat-session";
const jobId = "chat-job";
const legacySession = { sessionId };
const modernSession = { sessionId, taskProfile: { contract: { id: "chat-v2", revision: 1 }, parameters: {} } };
const input = { messages: [{ role: "user", content: "Say hello." }], maxTokens: 96 };

function testClient(invoke) {
  let listener;
  let sequence = 0;
  function emit(event, data, sourceJobId = jobId) {
    listener?.({ event, data, jobId: sourceJobId, sessionId, sequence: ++sequence, timestamp: 0 });
  }
  return {
    async invoke(request) {
      invoke(request, emit);
      return { state: "running", sessionId, jobId };
    },
    async cancel(id) {
      assert.equal(id, jobId);
      emit("job.cancelled", { reason: "website" });
    },
    subscribe(callback) {
      listener = callback;
      return () => { listener = undefined; };
    },
  };
}

test("legacy Qwen tags split across deltas do not blank or leak into the answer", async () => {
  const streamed = [];
  const client = testClient((request, emit) => {
    assert.deepEqual(request.input, input);
    emit("job.output.delta", { channel: "text", delta: "other job" }, "other-job");
    for (const delta of [" <thi", "nk>Reasoning İ", "</TH", "INK>\n", "Hello", "!"]) {
      emit("job.output.delta", { channel: "text", delta });
    }
    emit("job.completed", { result: { kind: "structured", value: { text: "<think>Reasoning İ</think>\nHello!" } } });
  });
  const response = await streamChat(client, legacySession, input, { onText: (delta) => streamed.push(delta) });
  assert.deepEqual(streamed, ["Hello", "!"]);
  assert.equal(response.text, "Hello!");
});

test("an unfinished legacy reasoning frame never becomes the answer", async () => {
  const text = "<analysis>Reasoning ended before the answer";
  const client = testClient((_request, emit) => {
    emit("job.output.delta", { channel: "text", delta: text });
    emit("job.completed", { result: { kind: "structured", value: { text } } });
  });
  const response = await streamChat(client, legacySession, input, {
    onText: () => assert.fail("Unfinished reasoning was displayed"),
  });
  assert.equal(response.text, "");
});

test("a completion-only peer still returns the full reply", async () => {
  const client = testClient((_request, emit) => {
    emit("job.completed", { result: { kind: "structured", value: { text: "Hello!" } } });
  });
  const response = await streamChat(client, legacySession, input, {
    onText: () => assert.fail("The peer did not send a delta"),
  });
  assert.equal(response.text, "Hello!");
});

test("modern jobs stream the answer channel and reconcile to the final result", { skip: !supportsModernChat }, async () => {
  const streamed = [];
  const statuses = [];
  const client = testClient((request, emit) => {
    assert.equal(request.input.thinking, false);
    emit("job.queue.updated", { jobsAhead: 2 });
    emit("job.output.delta", { channel: "reasoning", delta: "Model reasoning" });
    emit("job.output.delta", { channel: "text", delta: "Hello" });
    emit("job.completed", { result: { kind: "structured", value: {
      text: "Hello!",
      finishReason: "stop",
      usage: { inputTokens: null, outputTokens: null, reasoningTokens: null, answerTokens: null },
      metadata: { thinking: { requested: false, applied: true, effective: false, reason: "applied", source: "engine" } },
    } } });
  });
  const response = await streamChat(client, modernSession, input, {
    onText: (delta) => streamed.push(delta),
    onStatus: (status) => statuses.push(status),
  });
  assert.deepEqual(streamed, ["Hello"]);
  assert.deepEqual(statuses, ["Queued · 2 ahead", "Thinking locally…", "Streaming locally…"]);
  assert.equal(response.text, "Hello!");
});

test("a cancellation during streaming preserves the SDK cancellation code", async () => {
  const controller = new AbortController();
  const client = testClient((_request, emit) => {
    emit("job.output.delta", { channel: "text", delta: "Hello" });
  });
  await assert.rejects(streamChat(client, legacySession, input, {
    signal: controller.signal,
    onText: () => controller.abort(),
  }), { code: "REQUEST_ABORTED" });
});

test("legacy cancellation before job acknowledgement still cancels the created job", async () => {
  const controller = new AbortController();
  let cancelledJob;
  const client = testClient(() => controller.abort());
  const cancel = client.cancel;
  client.cancel = async (id) => {
    cancelledJob = id;
    await cancel(id);
  };

  await assert.rejects(streamChat(client, legacySession, input, {
    signal: controller.signal,
  }), { code: "REQUEST_ABORTED" });
  assert.equal(cancelledJob, jobId);
});
