import test from "node:test";
import assert from "node:assert/strict";
import { compressAggressive } from "../../open-sse/services/compression/aggressive.ts";

const long = (n: number) => `message ${n} ` + "lorem ipsum dolor sit amet ".repeat(120);
const mk = (n: number) =>
  Array.from({ length: n }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: long(i) }));

test("aggressive keeps historical prefix byte-stable as conversation grows", () => {
  const a = compressAggressive(mk(12)).messages;
  const b = compressAggressive(mk(14)).messages;
  for (let i = 0; i < 10; i++) assert.deepEqual(a[i], b[i]);
});

test("progressiveAging opt-in still ages old turns", () => {
  const out = compressAggressive(mk(12), { progressiveAging: true }).messages;
  assert.ok(JSON.stringify(out[0]).includes("[COMPRESSED:aging"));
});

test("stacked skips engine disabled in config.engines even with explicit pipeline", async () => {
  const { applyStackedCompression } = await import(
    "../../open-sse/services/compression/strategySelector.ts"
  );
  const body = { messages: mk(12) };
  const r = applyStackedCompression(body, [{ engine: "aggressive" }], {
    config: { engines: { aggressive: { enabled: false } } },
  } as never);
  assert.equal(r.compressed, false);
  assert.deepEqual(r.body, body);
});

test("async stacked skips engine disabled in config.engines too", async () => {
  const { applyStackedCompressionAsync } = await import(
    "../../open-sse/services/compression/strategySelector.ts"
  );
  const body = { messages: mk(12) };
  const r = await applyStackedCompressionAsync(body, [{ engine: "aggressive" }], {
    config: { engines: { aggressive: { enabled: false } } },
  } as never);
  assert.equal(r.compressed, false);
  assert.deepEqual(r.body, body);
});

test("session-dedup leaves messages at/before last cache_control untouched", async () => {
  const { sessionDedupEngine } = await import(
    "../../open-sse/services/compression/engines/session-dedup/index.ts"
  );
  const blk = Array.from({ length: 20 }, (_, i) => `shared line number ${i} with padding text`).join("\n");
  const msgs: Array<Record<string, unknown>> = [
    { role: "user", content: [{ type: "text", text: blk }] },
    { role: "assistant", content: "ok" },
    { role: "user", content: [{ type: "text", text: blk, cache_control: { type: "ephemeral" } }] },
    { role: "assistant", content: "ok" },
    { role: "user", content: "next" },
  ];
  const r = sessionDedupEngine.apply({ messages: msgs }, { stepConfig: {} } as never);
  const out = (r.body as { messages: unknown[] }).messages;
  assert.deepEqual(out[2], msgs[2]);
  assert.deepEqual(out[0], msgs[0]);
});
