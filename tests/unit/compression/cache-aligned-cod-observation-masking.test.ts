import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  applyObservationMasking,
  compressAggressive,
  DEFAULT_OBSERVATION_MASKING_CONFIG,
} from "../../../open-sse/services/compression/aggressive.ts";
import {
  DEFAULT_CCR_CONFIG,
  DEFAULT_CODEX_RESPONSES_CONFIG,
  DEFAULT_COMPRESSION_CONFIG,
  DEFAULT_HEADROOM_CONFIG,
  DEFAULT_RTK_CONFIG,
  DEFAULT_SESSION_DEDUP_CONFIG,
} from "../../../open-sse/services/compression/types.ts";
import { DEFAULT_CONTEXT_BUDGET } from "../../../open-sse/services/compression/adaptiveCompression/types.ts";

describe("P1.2 epoch-stepped Observation Masking in aggressive.ts", () => {
  const bulkyOutput = Array.from({ length: 40 }, (_, i) => `line ${i + 1}: verbose build output payload ${"x".repeat(25)}`).join("\n")
    + "\nERROR: build failed with exit code 1";

  it("steps cutoff in epoch blocks so prefix stays cache-stable across turns", () => {
    const buildHistory = (extraTail: number) => {
      const msgs: Array<Record<string, unknown>> = [
        { role: "system", content: "System rules" },
        { role: "user", content: "Run build" },
        {
          role: "assistant",
          content: "Running build command now.",
          tool_calls: [{ id: "call_1", type: "function", function: { name: "bash", arguments: "{\"cmd\":\"npm test\"}" } }],
        },
        { role: "tool", tool_call_id: "call_1", content: bulkyOutput },
        { role: "assistant", content: "Investigating failure." },
        { role: "user", content: "Check logs" },
        { role: "assistant", content: "Inspecting logs." },
        { role: "user", content: "Summarize" },
      ];
      for (let i = 0; i < extraTail; i++) {
        msgs.push({ role: i % 2 === 0 ? "assistant" : "user", content: `followup turn ${i}` });
      }
      return msgs;
    };

    const r8 = applyObservationMasking(buildHistory(0), { enabled: true, recentWindow: 4, epochSize: 4, minChars: 400 });
    const r9 = applyObservationMasking(buildHistory(1), { enabled: true, recentWindow: 4, epochSize: 4, minChars: 400 });
    const r10 = applyObservationMasking(buildHistory(2), { enabled: true, recentWindow: 4, epochSize: 4, minChars: 400 });
    const r11 = applyObservationMasking(buildHistory(3), { enabled: true, recentWindow: 4, epochSize: 4, minChars: 400 });

    assert.equal(r8.cutoffIndex, 4);
    assert.equal(r9.cutoffIndex, 4);
    assert.equal(r10.cutoffIndex, 4);
    assert.equal(r11.cutoffIndex, 4);
    assert.deepEqual(r8.messages.slice(0, 4), r11.messages.slice(0, 4));
    assert.equal(r8.maskedCount, 1);

    const maskedTool = r8.messages[3].content as string;
    assert.match(maskedTool, /^\[Observation masked: bash \(41 lines, \d+ chars, sha256:[0-9a-f]{8}\)\]/);
    assert.ok(maskedTool.includes("ERROR: build failed with exit code 1"));
    assert.deepEqual(r8.messages[2], buildHistory(0)[2]);
  });

  it("masks stale Anthropic tool_result blocks while keeping recent window and assistant reasoning verbatim", () => {
    const msgs: Array<Record<string, unknown>> = [
      { role: "user", content: "Inspect repo" },
      {
        role: "assistant",
        content: [
          { type: "text", text: "Reading src/index.ts to trace startup." },
          { type: "tool_use", id: "tu_1", name: "read_file", input: { path: "src/index.ts" } },
        ],
      },
      {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "tu_1", content: `${bulkyOutput}\n[CCR retrieve hash=abcd1234 chars=1600]` }],
      },
      { role: "assistant", content: "Found startup handler." },
      { role: "user", content: "Next file" },
      {
        role: "assistant",
        content: [{ type: "tool_use", id: "tu_2", name: "read_file", input: { path: "src/app.ts" } }],
      },
      {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "tu_2", content: bulkyOutput }],
      },
      { role: "assistant", content: "Latest reasoning." },
    ];

    const res = compressAggressive(msgs, {
      observationMasking: { ...DEFAULT_OBSERVATION_MASKING_CONFIG, enabled: true, recentWindow: 4, epochSize: 4, minChars: 400 },
    });

    assert.ok(res.stats.techniquesUsed.includes("observationMasking"));
    assert.ok((res.stats.aggressive?.observationMaskingSavings ?? 0) > 0);
    assert.deepEqual(res.messages[1], msgs[1]);
    const oldBlock = (res.messages[2].content as Array<Record<string, unknown>>)[0];
    assert.match(String(oldBlock.content), /^\[Observation masked: read_file \(/);
    assert.ok(String(oldBlock.content).includes("[CCR retrieve hash=abcd1234 chars=1600]"));
    const recentBlock = (res.messages[6].content as Array<Record<string, unknown>>)[0];
    assert.ok(!String(recentBlock.content).startsWith("[Observation masked:"));
  });
});

describe("P0.1-P0.3 safe cache-aligned defaults", () => {
  it("enables lossless/cache-aligned engines, liveZone, contextBudget off", () => {
    assert.equal(DEFAULT_COMPRESSION_CONFIG.enabled, true);
    assert.equal(DEFAULT_COMPRESSION_CONFIG.preserveSystemPrompt, true);
    assert.equal(DEFAULT_COMPRESSION_CONFIG.preserveSystemPromptMode, "whenNoCache");
    assert.equal(DEFAULT_COMPRESSION_CONFIG.mcpDescriptionCompressionEnabled, true);
    assert.deepEqual(DEFAULT_COMPRESSION_CONFIG.liveZone, { enabled: true });

    for (const id of ["session-dedup", "ccr", "lite", "rtk", "headroom", "codex-responses"]) {
      assert.equal(DEFAULT_COMPRESSION_CONFIG.engines[id]?.enabled, true, `${id} should be enabled`);
    }
    for (const id of ["aggressive", "caveman", "ultra", "llmlingua", "omniglyph", "relevance"]) {
      assert.equal(DEFAULT_COMPRESSION_CONFIG.engines[id]?.enabled, false, `${id} should stay disabled by default`);
    }

    assert.deepEqual(DEFAULT_SESSION_DEDUP_CONFIG, { minBlockChars: 80, fuzzy: true });
    assert.equal(DEFAULT_CCR_CONFIG.minChars, 600);
    assert.equal(DEFAULT_HEADROOM_CONFIG.minRows, 5);
    assert.equal(DEFAULT_CODEX_RESPONSES_CONFIG.enabled, true);
    assert.equal(DEFAULT_RTK_CONFIG.enabled, true);
    assert.equal(DEFAULT_RTK_CONFIG.intensity, "standard");
    assert.equal(DEFAULT_RTK_CONFIG.enableGrouping, true);
    assert.equal(DEFAULT_RTK_CONFIG.groupingThreshold, 3);
    assert.equal(DEFAULT_RTK_CONFIG.enableRenderers, true);
    assert.equal(DEFAULT_RTK_CONFIG.rawOutputRetention, "failures");
    assert.equal(DEFAULT_RTK_CONFIG.rawOutputMaxBytes, 1_048_576);

    assert.equal(DEFAULT_CONTEXT_BUDGET.mode, "off");
    assert.equal(DEFAULT_CONTEXT_BUDGET.policy, "reserve-output");
    assert.equal(DEFAULT_CONTEXT_BUDGET.outputReserve, 4096);
    assert.equal(DEFAULT_CONTEXT_BUDGET.safetyMargin, 1024);

    assert.deepEqual(DEFAULT_COMPRESSION_CONFIG.outputStyles, [
      { id: "terse-prose", level: "full" },
      { id: "ponytail", level: "full" },
    ]);
    assert.equal(DEFAULT_COMPRESSION_CONFIG.cavemanOutputMode?.autoClarity, true);
  });
});
