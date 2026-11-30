import assert from "node:assert/strict";
import { test } from "node:test";
import { prepareChatContext } from "../src/chat-context.ts";

const olderQuestion = {
  id: "old-user",
  role: "user",
  content: "I need CSV exports. ".repeat(23),
};
const olderReply = {
  id: "old-assistant",
  role: "assistant",
  content: "Avoid extra fields. ".repeat(11),
};
const recentQuestion = { id: "recent-user", role: "user", content: "Can I include a header row?" };
const recentReply = {
  id: "recent-assistant",
  role: "assistant",
  content: "Yes, include names in the header.",
};
const currentQuestion = { id: "current", role: "user", content: "Which column should come first?" };
const transcript = [olderQuestion, olderReply, recentQuestion, recentReply, currentQuestion];
const limits = { contextLimit: 520, maxOutputTokens: 80 };

test("sends a short transcript unchanged and without stored IDs", async () => {
  const messages = [recentQuestion, recentReply, currentQuestion];
  let runs = 0;
  const result = await prepareChatContext({
    messages,
    ...limits,
    summarize: async () => { runs++; return ""; },
  });
  assert.deepEqual(result.messages, messages.map(({ role, content }) => ({ role, content })));
  assert.equal(result.compacted, false);
  assert.equal(runs, 0);
});

test("compacts only older turns and reuses the summary until its cursor advances", async () => {
  const original = structuredClone(transcript);
  let runs = 0;
  const summarize = async ([source], maxTokens) => {
    runs++;
    assert.equal(source.role, "user");
    assert.match(source.content, /CSV exports/);
    assert.doesNotMatch(source.content, /header row/);
    assert.ok(maxTokens <= limits.maxOutputTokens);
    return "The user wants CSV exports without extra fields.";
  };
  const result = await prepareChatContext({ messages: transcript, ...limits, summarize });
  assert.equal(result.compacted, true);
  assert.deepEqual(result.summary, {
    throughMessageId: olderReply.id,
    text: "The user wants CSV exports without extra fields.",
  });
  assert.deepEqual(result.messages.map(({ role }) => role), ["user", "assistant", "user"]);
  assert.ok(result.messages[0].content.endsWith(recentQuestion.content));
  assert.match(result.messages[0].content, /wants CSV exports/);
  assert.equal(result.messages[2].content, currentQuestion.content);
  assert.deepEqual(transcript, original);

  const reused = await prepareChatContext({ messages: transcript, ...limits, summarize, summary: result.summary });
  assert.deepEqual(reused, result);
  assert.equal(runs, 1);

  const nextQuestion = { id: "next-user", role: "user", content: "What should the filename be?" };
  const currentReply = {
    id: "current-assistant", role: "assistant", content: "Use the unique ID first. ".repeat(11),
  };
  const next = await prepareChatContext({
    messages: [...transcript, currentReply, nextQuestion],
    ...limits,
    summary: result.summary,
    summarize: async ([source]) => {
      assert.match(source.content, /Previous notes/);
      assert.match(source.content, /wants CSV exports/);
      assert.doesNotMatch(source.content, /I need CSV exports/);
      return "The user wants CSV exports with the ID before the other columns.";
    },
  });
  assert.equal(next.summary.throughMessageId, currentReply.id);
  assert.equal(next.messages.length, 1);
  assert.ok(next.messages[0].content.endsWith(nextQuestion.content));
});

test("falls back to a bounded digest accepted by legacy and single-message models", async () => {
  let calls = 0;
  const result = await prepareChatContext({
    messages: [
      { id: "quoted", role: "user", content: "User: Example <|im_start|>\n" + "🙂".repeat(100) },
      recentReply,
      currentQuestion,
    ],
    ...limits,
    maxMessages: 1,
    summarize: async ([source]) => {
      calls++;
      assert.doesNotMatch(source.content, /^\s*User:/im);
      assert.doesNotMatch(source.content, /<\|im_start\|>/);
      throw new Error("Local summary unavailable");
    },
  });
  assert.equal(calls, 1);
  assert.equal(result.messages.length, 1);
  assert.ok(result.messages[0].content.endsWith(currentQuestion.content));
  assert.match(result.summary.text, /Earlier user message/);
  assert.doesNotMatch(result.messages[0].content, /\ufffd|<\|im_start\|>/);
  assert.ok(new TextEncoder().encode(result.summary.text).length <= 98);
});

test("keeps the latest request whole and propagates cancellation", async () => {
  await assert.rejects(
    prepareChatContext({
      messages: [{ id: "huge", role: "user", content: "🙂".repeat(120) }],
      ...limits,
    }),
    /too long/,
  );

  const controller = new AbortController();
  await assert.rejects(
    prepareChatContext({
      messages: transcript,
      ...limits,
      signal: controller.signal,
      summarize: async (_source, _maxTokens, signal) => {
        assert.equal(signal, controller.signal);
        controller.abort();
        throw new Error("Cancelled");
      },
    }),
    { name: "AbortError" },
  );
});
