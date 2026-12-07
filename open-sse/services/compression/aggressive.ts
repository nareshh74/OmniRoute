import { createHash } from "node:crypto";
import type {
  AggressiveConfig,
  CompressionStats,
  ObservationMaskingConfig,
  Summarizer,
} from "./types.ts";
import { DEFAULT_AGGRESSIVE_CONFIG, DEFAULT_OBSERVATION_MASKING_CONFIG } from "./types.ts";
import {
  compressToolResult,
  compressAnthropicToolResultBlock,
  isAnthropicToolResultBlock,
} from "./toolResultCompressor.ts";
import { applyAging } from "./progressiveAging.ts";
import { RuleBasedSummarizer } from "./summarizer.ts";
import { cavemanCompress } from "./caveman.ts";
import { applyLiteCompression } from "./lite.ts";
import { extractTextContent, replaceTextContent, type ChatMessageLike } from "./messageContent.ts";

const COMPRESSED_MARKER_RE = /^\[COMPRESSED:/;
const OBSERVATION_MASKED_RE = /^\[Observation masked:/;
const CCR_MARKER_RE = /\[CCR retrieve hash=[^\]]+\]/;
const DECISIVE_LINE_RE =
  /(error|exception|failed|failure|fatal|exit code|traceback|assert|passed|warning)/i;
const MAX_SNIPPET_CHARS = 160;

type ChatMessage = ChatMessageLike;

interface AggressiveCompressionResult {
  messages: ChatMessage[];
  stats: CompressionStats;
}

function setContent(msg: ChatMessage, newContent: string): ChatMessage {
  return replaceTextContent(msg, newContent) as ChatMessage;
}

function estimateTokens(text: string): number {
  return Math.ceil(text.length / 4);
}

function resolveEpochCutoff(totalMessages: number, recentWindow: number, epochSize: number): number {
  const safeRecent = Math.max(0, Math.floor(recentWindow));
  const eligible = totalMessages - safeRecent;
  if (eligible <= 0) return 0;
  const step = Math.max(1, Math.floor(epochSize));
  return Math.floor(eligible / step) * step;
}

function buildToolNameLookup(messages: ChatMessage[]): Map<string, string> {
  const map = new Map<string, string>();
  for (const msg of messages) {
    if (msg.role !== "assistant") continue;
    const toolCalls = msg.tool_calls;
    if (Array.isArray(toolCalls)) {
      for (const tc of toolCalls) {
        if (!tc || typeof tc !== "object") continue;
        const rec = tc as Record<string, unknown>;
        const id = typeof rec.id === "string" ? rec.id : "";
        const fn = rec.function as Record<string, unknown> | undefined;
        const name =
          typeof fn?.name === "string"
            ? fn.name
            : typeof rec.name === "string"
              ? rec.name
              : "";
        if (id && name) map.set(id, name);
      }
    }
    if (Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (!block || typeof block !== "object") continue;
        const rec = block as Record<string, unknown>;
        if (rec.type === "tool_use" && typeof rec.id === "string" && typeof rec.name === "string") {
          map.set(rec.id, rec.name);
        }
      }
    }
  }
  return map;
}

function pickDecisiveSnippet(text: string): string {
  const ccrMatch = text.match(CCR_MARKER_RE);
  if (ccrMatch) return ccrMatch[0];

  const nonEmpty = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  if (nonEmpty.length === 0) return "";

  const clip = (line: string) =>
    line.length > MAX_SNIPPET_CHARS ? `${line.slice(0, MAX_SNIPPET_CHARS)}...` : line;

  for (let i = nonEmpty.length - 1; i >= 0; i--) {
    if (DECISIVE_LINE_RE.test(nonEmpty[i])) return clip(nonEmpty[i]);
  }
  const first = clip(nonEmpty[0]);
  const last = clip(nonEmpty[nonEmpty.length - 1]);
  return first === last ? first : `${first} | ${last}`;
}

function formatMaskedObservation(toolName: string, text: string): string {
  const lines = text.split(/\r?\n/).length;
  const hash8 = createHash("sha256").update(text).digest("hex").slice(0, 8);
  const header = `[Observation masked: ${toolName} (${lines} lines, ${text.length} chars, sha256:${hash8})]`;
  const snippet = pickDecisiveSnippet(text);
  return snippet ? `${header}\n${snippet}` : header;
}

function extractAnthropicToolResultText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter(
      (part): part is { type?: string; text?: string } =>
        Boolean(part) && typeof part === "object" && typeof (part as { text?: unknown }).text === "string"
    )
    .map((part) => part.text ?? "")
    .join("\n");
}

export function applyObservationMasking(
  messages: ChatMessage[],
  config?: Partial<ObservationMaskingConfig>
): { messages: ChatMessage[]; saved: number; maskedCount: number; cutoffIndex: number } {
  const cfg: ObservationMaskingConfig = {
    ...DEFAULT_OBSERVATION_MASKING_CONFIG,
    ...(config ?? {}),
  };
  if (!cfg.enabled || messages.length === 0) {
    return { messages, saved: 0, maskedCount: 0, cutoffIndex: 0 };
  }

  const cutoffIndex = resolveEpochCutoff(messages.length, cfg.recentWindow, cfg.epochSize);
  if (cutoffIndex <= 0) {
    return { messages, saved: 0, maskedCount: 0, cutoffIndex: 0 };
  }

  const toolNames = buildToolNameLookup(messages);
  let saved = 0;
  let maskedCount = 0;

  const maskedMessages = messages.map((msg, idx) => {
    if (idx >= cutoffIndex || msg.role === "system" || msg.role === "assistant") return msg;

    if (msg.role === "tool" || msg.role === "function") {
      const text = extractTextContent(msg.content);
      if (
        !text ||
        text.length < cfg.minChars ||
        OBSERVATION_MASKED_RE.test(text) ||
        COMPRESSED_MARKER_RE.test(text)
      ) {
        return msg;
      }
      const toolCallId = typeof msg.tool_call_id === "string" ? msg.tool_call_id : "";
      const explicitName = typeof msg.name === "string" && msg.name ? msg.name : "";
      const toolName = explicitName || (toolCallId ? toolNames.get(toolCallId) : "") || "tool";
      const replacement = formatMaskedObservation(toolName, text);
      if (replacement.length >= text.length) return msg;
      saved += Math.max(0, estimateTokens(text) - estimateTokens(replacement));
      maskedCount += 1;
      return setContent(msg, replacement);
    }

    if (!Array.isArray(msg.content) || !msg.content.some(isAnthropicToolResultBlock)) return msg;

    let msgChanged = false;
    const nextContent = msg.content.map((part) => {
      if (!isAnthropicToolResultBlock(part)) return part;
      const block = part as Record<string, unknown>;
      const text = extractAnthropicToolResultText(block.content);
      if (
        !text ||
        text.length < cfg.minChars ||
        OBSERVATION_MASKED_RE.test(text) ||
        COMPRESSED_MARKER_RE.test(text)
      ) {
        return part;
      }
      const toolUseId = typeof block.tool_use_id === "string" ? block.tool_use_id : "";
      const toolName = (toolUseId ? toolNames.get(toolUseId) : "") || "tool_result";
      const replacement = formatMaskedObservation(toolName, text);
      if (replacement.length >= text.length) return part;
      saved += Math.max(0, estimateTokens(text) - estimateTokens(replacement));
      maskedCount += 1;
      msgChanged = true;
      return {
        ...block,
        content: typeof block.content === "string" ? replacement : [{ type: "text", text: replacement }],
      };
    });

    return msgChanged ? { ...msg, content: nextContent } : msg;
  });

  return { messages: maskedMessages, saved, maskedCount, cutoffIndex };
}

export function compressAggressive(
  messages: ChatMessage[],
  config?: Partial<AggressiveConfig>,
  stats?: CompressionStats
): AggressiveCompressionResult {
  const cfg: AggressiveConfig = {
    ...DEFAULT_AGGRESSIVE_CONFIG,
    ...config,
    thresholds: { ...DEFAULT_AGGRESSIVE_CONFIG.thresholds, ...(config?.thresholds ?? {}) },
    toolStrategies: {
      ...DEFAULT_AGGRESSIVE_CONFIG.toolStrategies,
      ...(config?.toolStrategies ?? {}),
    },
    observationMasking: {
      ...DEFAULT_OBSERVATION_MASKING_CONFIG,
      ...(config?.observationMasking ?? {}),
    },
  };

  const summarizer: Summarizer = new RuleBasedSummarizer();

  const resultStats: CompressionStats = stats ?? {
    originalTokens: 0,
    compressedTokens: 0,
    savingsPercent: 0,
    techniquesUsed: [],
    mode: "aggressive",
    timestamp: Date.now(),
  };

  const originalTokens = messages.reduce(
    (sum, m) => sum + estimateTokens(extractTextContent(m.content)),
    0
  );
  resultStats.originalTokens = originalTokens;

  let currentMessages = [...messages];
  let summarizerSavings = 0;
  let toolResultSavings = 0;
  let agingSavings = 0;
  let observationMaskingSavings = 0;
  const lastUserIdx = currentMessages.findLastIndex((m) => m.role === "user");

  // Step 0: Cache-aligned epoch-stepped Observation Masking for older tool outputs
  const protectedIndices = new Set<number>();
  try {
    const maskResult = applyObservationMasking(currentMessages, cfg.observationMasking);
    observationMaskingSavings = maskResult.saved;
    currentMessages = maskResult.messages;
    if (maskResult.maskedCount > 0) {
      for (let i = 0; i < maskResult.cutoffIndex; i++) {
        const msg = currentMessages[i];
        if (msg.role === "assistant") {
          protectedIndices.add(i);
          continue;
        }
        const text = extractTextContent(msg.content);
        if (OBSERVATION_MASKED_RE.test(text)) {
          protectedIndices.add(i);
        } else if (Array.isArray(msg.content)) {
          const hasMaskedToolResult = msg.content.some(
            (part) =>
              isAnthropicToolResultBlock(part) &&
              OBSERVATION_MASKED_RE.test(
                extractAnthropicToolResultText((part as Record<string, unknown>).content)
              )
          );
          if (hasMaskedToolResult) protectedIndices.add(i);
        }
      }
    }
  } catch (err) {
    // Downgrade: skip observation masking, continue pipeline
  }

  // Step 1: Tool-result compression
  try {
    const afterToolResult = currentMessages.map((msg) => {
      if (cfg.preserveSystemPrompt !== false && msg.role === "system") return msg;

      // OpenAI-shape: a dedicated tool/function message whose content is the result text.
      if (msg.role === "tool" || msg.role === "function") {
        const text = extractTextContent(msg.content);
        if (!text || COMPRESSED_MARKER_RE.test(text) || OBSERVATION_MASKED_RE.test(text)) {
          return msg;
        }

        const result = compressToolResult(text, cfg.toolStrategies);
        if (result.strategy === "none" || result.saved <= 0) return msg;

        toolResultSavings += result.saved;
        return setContent(msg, result.compressed);
      }

      // Anthropic-shape: `tool_result` content blocks live inside a (typically user)
      // message's content array. Compress the text inside each block while preserving
      // the tool_use_id and block structure exactly (B-AGG-ANTHROPIC-TR).
      if (!Array.isArray(msg.content)) return msg;
      if (!msg.content.some(isAnthropicToolResultBlock)) return msg;

      let blockSavings = 0;
      const nextContent = msg.content.map((part) => {
        if (!isAnthropicToolResultBlock(part)) return part;
        const inner = extractAnthropicToolResultText((part as Record<string, unknown>).content);
        if (OBSERVATION_MASKED_RE.test(inner)) return part;
        const { block, saved } = compressAnthropicToolResultBlock(part, cfg.toolStrategies);
        blockSavings += saved;
        return block;
      });
      if (blockSavings <= 0) return msg;
      toolResultSavings += blockSavings;
      return { ...msg, content: nextContent };
    });
    currentMessages = afterToolResult;
  } catch (err) {
    // Downgrade: skip tool-result compression, continue pipeline
  }

  // Step 2: Progressive aging (opt-in: tier depends on distance from tail, rewrites cached prefix turns)
  if (cfg.progressiveAging === true) try {
    const preAging = currentMessages;
    const agingResult = applyAging(
      currentMessages,
      cfg.thresholds,
      summarizer,
      cfg.preserveSystemPrompt !== false,
      lastUserIdx
    );
    agingSavings = agingResult.saved;
    currentMessages = (agingResult.messages as ChatMessage[]).map((msg, idx) =>
      protectedIndices.has(idx) ? preAging[idx] : msg
    );
  } catch (err) {
    // Downgrade: skip aging, continue with current messages
  }

  // Step 3: Fallback summarizer for remaining long messages
  if (cfg.summarizerEnabled) {
    try {
      currentMessages = currentMessages.map((msg, idx) => {
        if (cfg.preserveSystemPrompt !== false && msg.role === "system") return msg;
        if (idx === lastUserIdx || protectedIndices.has(idx)) return msg;
        const text = extractTextContent(msg.content);
        if (!text || COMPRESSED_MARKER_RE.test(text) || OBSERVATION_MASKED_RE.test(text)) return msg;
        if (text.length <= cfg.maxTokensPerMessage * 4) return msg;

        const summary = summarizer.summarize([msg], {
          maxLen: cfg.maxTokensPerMessage,
          preserveCode: true,
        });
        if (summary && summary.length < text.length) {
          summarizerSavings += estimateTokens(text) - estimateTokens(summary);
          const finalSummary = COMPRESSED_MARKER_RE.test(summary)
            ? summary
            : `[COMPRESSED:summary] ${summary}`;
          return setContent(msg, finalSummary);
        }
        return msg;
      });
    } catch (err) {
      // Downgrade: skip fallback summarizer
    }
  }

  // Downgrade chain: if total savings < threshold, try caveman then lite
  const compressedTokens = currentMessages.reduce(
    (sum, m) => sum + estimateTokens(extractTextContent(m.content)),
    0
  );
  resultStats.compressedTokens = compressedTokens;
  resultStats.savingsPercent =
    originalTokens > 0 ? ((originalTokens - compressedTokens) / originalTokens) * 100 : 0;

  if (resultStats.savingsPercent < cfg.minSavingsThreshold * 100) {
    try {
      const cavemanResult = cavemanCompress(
        {
          messages: currentMessages as unknown as Parameters<typeof cavemanCompress>[0]["messages"],
        },
        { enabled: true }
      );
      if (cavemanResult?.compressed && cavemanResult.body?.messages) {
        const rawMsgs = cavemanResult.body.messages as ChatMessage[];
        const candidateMsgs = rawMsgs.map((msg, idx) =>
          idx === lastUserIdx ? currentMessages[idx] : msg
        );
        const candidateTokens = candidateMsgs.reduce(
          (sum, m) => sum + estimateTokens(extractTextContent(m.content)),
          0
        );
        const candidateSavings =
          originalTokens > 0 ? ((originalTokens - candidateTokens) / originalTokens) * 100 : 0;
        if (candidateSavings > resultStats.savingsPercent) {
          currentMessages = candidateMsgs;
          resultStats.compressedTokens = candidateTokens;
          resultStats.savingsPercent = candidateSavings;
          resultStats.techniquesUsed.push("caveman-fallback");
        }
      }
    } catch (err) {
      // Caveman failed, try lite
    }

    try {
      const liteResult = applyLiteCompression(
        { messages: currentMessages },
        { preserveSystemPrompt: cfg.preserveSystemPrompt !== false }
      );
      if (liteResult?.compressed && liteResult.body?.messages) {
        const rawMsgs = liteResult.body.messages as ChatMessage[];
        const candidateMsgs = rawMsgs.map((msg, idx) =>
          idx === lastUserIdx ? currentMessages[idx] : msg
        );
        const candidateTokens = candidateMsgs.reduce(
          (sum, m) => sum + estimateTokens(extractTextContent(m.content)),
          0
        );
        const candidateSavings =
          originalTokens > 0 ? ((originalTokens - candidateTokens) / originalTokens) * 100 : 0;
        if (candidateSavings > resultStats.savingsPercent) {
          currentMessages = candidateMsgs;
          resultStats.compressedTokens = candidateTokens;
          resultStats.savingsPercent = candidateSavings;
          resultStats.techniquesUsed.push("lite-fallback");
        }
      }
    } catch (err) {
      // Lite also failed, return current messages as-is
    }
  }

  resultStats.techniquesUsed.push(
    ...(observationMaskingSavings > 0 ? ["observationMasking"] : []),
    ...(toolResultSavings > 0 ? ["toolResult"] : []),
    ...(agingSavings > 0 ? ["aging"] : []),
    ...(summarizerSavings > 0 ? ["summarizer"] : [])
  );

  resultStats.aggressive = {
    summarizerSavings,
    toolResultSavings,
    agingSavings,
    observationMaskingSavings,
  };

  return { messages: currentMessages, stats: resultStats };
}

export { DEFAULT_AGGRESSIVE_CONFIG, DEFAULT_OBSERVATION_MASKING_CONFIG };
