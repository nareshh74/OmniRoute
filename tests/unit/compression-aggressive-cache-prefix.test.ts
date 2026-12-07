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
