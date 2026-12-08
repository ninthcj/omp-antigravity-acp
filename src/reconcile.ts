import { createHash } from "node:crypto";
import type { Message, ToolResultMessage } from "@oh-my-pi/pi-ai";
import type { McpContent, McpToolOutput } from "./mcp-bridge.ts";
import { canonicalJson, isPlainObject } from "./utils.ts";

export const PROVIDER_PAYLOAD_TYPE = "ompAntigravityAcp";

/**
 * Tool outputs above 8 KiB (or containing images) are steered via an ACP prompt block
 * because `agy`'s MCP response path truncates large outputs and drops binary image blocks.
 */
export const MCP_INLINE_TOOL_RESULT_BYTES = 8 * 1024;

/**
 * Empirically measured hard UTF-8 byte cap in `agy` for a single `USER_INPUT` step:
 * `agy` silently truncates anything beyond 192,000 UTF-8 bytes from the tail with
 * `\n<truncated N bytes>`, which drops the latest user prompt if replay exceeds it.
 */
export const AGY_USER_INPUT_MAX_BYTES = 192_000;
const AGY_USER_INPUT_WRAPPER_RESERVE = 12_000;

/**
 * Default total UTF-8 byte budget for an ACP `session/prompt` payload (checkpoint +
 * trailing user input combined), leaving headroom for agy's `<USER_REQUEST>`,
 * `<ADDITIONAL_METADATA>`, and `<USER_SETTINGS_CHANGE>` wrappers below 192,000 bytes.
 */
export const DEFAULT_MAX_REPLAY_BYTES = AGY_USER_INPUT_MAX_BYTES - AGY_USER_INPUT_WRAPPER_RESERVE;
const MAX_SINGLE_MESSAGE_BYTES = DEFAULT_MAX_REPLAY_BYTES;

export interface AgyProviderPayload {
	type: typeof PROVIDER_PAYLOAD_TYPE;
	conversationId: string;
	digest: string;
	accountHash?: string;
}

export type AcpPromptBlock =
	| { type: "text"; text: string }
	| { type: "image"; data: string; mimeType: string };

type NormalizedPart =
	| { type: "text"; text: string }
	| { type: "thinking"; value: string }
	| { type: "image"; value: string }
	| { type: "toolCall"; value: string };

export interface SyncedMessageEntry {
	digest: string;
	role: string;
	parts?: NormalizedPart[];
	turnDigest?: string;
	toolResult?: { id: string; name: string; isError: boolean };
}

export interface SyncedHistoryState {
	entries: SyncedMessageEntry[];
	pendingToolCallId?: string;
}

export type ReconcilePlan =
	| { kind: "resume"; toolResult?: ToolResultMessage; input: Message[] }
	| {
			kind: "resume_session";
			conversationId: string;
			digest: string;
			accountHash?: string;
			input: Message[];
	  }
	| { kind: "fresh"; replay: Message[] };

const OMITTED_ALL_IMAGES_MARKER = "[image omitted: provider image limit]";
const OMITTED_IMAGES_COUNT_RE = /^\[(\d+) images? omitted: provider image limit\]$/;
const SHAKEN_MARKER_RE = /\[shaken ~\d+ tokens(?: — recover: [^\]]+ \(region \d+\))?\]/g;

function parseOmittedImageCount(text: string): number | undefined {
	const match = OMITTED_IMAGES_COUNT_RE.exec(text);
	if (!match) return undefined;
	const n = Number(match[1]);
	return Number.isSafeInteger(n) && n > 0 ? n : undefined;
}

/**
 * Match OMP's context-shaker text elision: one or more contiguous chunks of `original`
 * replaced with `[shaken ~N tokens ...]` markers in `elided`.
 */
export function isTextElisionMatch(original: string, candidate: string): boolean {
	if (original === candidate) return true;
	if (!candidate.includes("[shaken ~")) return false;
	const literalSegments: string[] = [];
	let lastEnd = 0;
	SHAKEN_MARKER_RE.lastIndex = 0;
	let match: RegExpExecArray | null;
	let markerCount = 0;
	while ((match = SHAKEN_MARKER_RE.exec(candidate)) !== null) {
		markerCount++;
		literalSegments.push(candidate.slice(lastEnd, match.index));
		lastEnd = match.index + match[0].length;
	}
	if (markerCount === 0) return false;
	literalSegments.push(candidate.slice(lastEnd));

	const first = literalSegments[0]!;
	if (!original.startsWith(first)) return false;
	const last = literalSegments[literalSegments.length - 1]!;
	if (!original.endsWith(last)) return false;

	let cursor = first.length;
	const endLimit = original.length - last.length;
	if (cursor > endLimit) return false;
	for (let i = 1; i < literalSegments.length - 1; i++) {
		const seg = literalSegments[i]!;
		const found = original.indexOf(seg, cursor);
		if (found < 0 || found + seg.length > endLimit) return false;
		cursor = found + seg.length;
	}
	return true;
}

export function isUserOrDeveloperMessage(msg: Message): boolean {
	return msg.role === "user" || (msg.role as string) === "developer";
}

function normalizeMessageForDigest(msg: Message): Record<string, unknown> {
	const content =
		typeof msg.content === "string"
			? [{ type: "text", text: msg.content }]
			: Array.isArray(msg.content)
				? msg.content.flatMap(block => {
						if (!isPlainObject(block)) return [];
						switch (block.type) {
							case "text":
								return typeof block.text === "string" ? [{ type: "text", text: block.text }] : [];
							case "image":
								return typeof block.data === "string" && typeof block.mimeType === "string"
									? [{ type: "image", data: block.data, mimeType: block.mimeType }]
									: [];
							case "thinking":
								return typeof block.thinking === "string"
									? [{ type: "thinking", thinking: block.thinking }]
									: [];
							case "toolCall":
								return typeof block.id === "string" && typeof block.name === "string"
									? [
											{
												type: "toolCall",
												id: block.id,
												name: block.name,
												arguments: block.arguments ?? {},
											},
										]
									: [];
							default:
								return [];
						}
					})
				: [];

	if (msg.role === "toolResult") {
		return {
			role: msg.role,
			toolCallId: msg.toolCallId,
			toolName: msg.toolName,
			isError: Boolean(msg.isError),
			content,
		};
	}
	return { role: msg.role, content };
}

export function computeTranscriptDigest(messages: readonly Message[]): string {
	const hash = createHash("sha256");
	for (const msg of messages) {
		hash.update(canonicalJson(normalizeMessageForDigest(msg)));
		hash.update("\n");
	}
	return hash.digest("hex");
}

function extractNormalizedParts(msg: Message): NormalizedPart[] {
	if (typeof msg.content === "string") {
		return [{ type: "text", text: msg.content }];
	}
	if (!Array.isArray(msg.content)) return [];
	const parts: NormalizedPart[] = [];
	for (const block of msg.content) {
		if (!isPlainObject(block)) continue;
		switch (block.type) {
			case "text":
				if (typeof block.text === "string") {
					parts.push({ type: "text", text: block.text });
				}
				break;
			case "thinking":
				if (typeof block.thinking === "string") {
					parts.push({ type: "thinking", value: block.thinking });
				}
				break;
			case "image":
				if (typeof block.data === "string" && typeof block.mimeType === "string") {
					parts.push({
						type: "image",
						value: createHash("sha256")
							.update(block.mimeType)
							.update("\n")
							.update(block.data)
							.digest("hex"),
					});
				}
				break;
			case "toolCall":
				if (typeof block.id === "string" && typeof block.name === "string") {
					parts.push({
						type: "toolCall",
						value: canonicalJson({
							id: block.id,
							name: block.name,
							arguments: block.arguments ?? {},
						}),
					});
				}
				break;
		}
	}
	return parts;
}

function stripImageOmissionMarkers(parts: readonly NormalizedPart[]): {
	parts: readonly NormalizedPart[];
	omitted: number | "all";
} {
	let start = 0;
	let end = parts.length;
	const last = parts[end - 1];
	if (
		last?.type === "text" &&
		last.text === OMITTED_ALL_IMAGES_MARKER &&
		!parts.some(p => p.type === "image")
	) {
		return { parts: parts.slice(0, -1), omitted: "all" };
	}
	let omitted = 0;
	while (end > start) {
		const item = parts[end - 1]!;
		const count = item.type === "text" ? parseOmittedImageCount(item.text) : undefined;
		if (count === undefined) break;
		omitted += count;
		end--;
	}
	while (start < end) {
		const item = parts[start]!;
		const count = item.type === "text" ? parseOmittedImageCount(item.text) : undefined;
		if (count === undefined) break;
		omitted += count;
		start++;
	}
	return {
		parts: start === 0 && end === parts.length ? parts : parts.slice(start, end),
		omitted,
	};
}

function matchParts(
	candidate: readonly NormalizedPart[],
	recorded: readonly NormalizedPart[],
	options: { allowTextElision: boolean; allowImageOmission: boolean },
): number | undefined {
	const candidateHasNoThinking = !candidate.some(p => p.type === "thinking");
	let idx = 0;
	let omittedImages = 0;
	for (const rec of recorded) {
		const cur = candidate[idx];
		if (rec.type === "text") {
			if (cur?.type !== "text") return undefined;
			if (cur.text !== rec.text && (!options.allowTextElision || !isTextElisionMatch(rec.text, cur.text))) {
				return undefined;
			}
		} else if (cur?.type !== rec.type || cur.value !== rec.value) {
			if (rec.type === "thinking" && candidateHasNoThinking) continue;
			if (rec.type !== "image" || !options.allowImageOmission) return undefined;
			omittedImages++;
			continue;
		}
		idx++;
	}
	return idx === candidate.length ? omittedImages : undefined;
}

function entryMatchesMessage(entry: SyncedMessageEntry, msg: Message): boolean {
	if (entry.role !== msg.role) return false;
	if (msg.role === "toolResult") {
		const rec = entry.toolResult;
		if (!rec || msg.toolCallId !== rec.id) return false;
		// OMP's context pruner stamps `prunedAt` when stripping old tool result bodies.
		if ((msg as ToolResultMessage & { prunedAt?: unknown }).prunedAt !== undefined) {
			return true;
		}
		if (msg.toolName !== rec.name || Boolean(msg.isError) !== rec.isError) {
			return false;
		}
	}
	if (entry.digest === computeTranscriptDigest([msg])) return true;
	if (!entry.parts) return false;

	const currentParts = extractNormalizedParts(msg);
	const allowTextElision = msg.role !== "toolResult";
	if (matchParts(currentParts, entry.parts, { allowTextElision, allowImageOmission: false }) === 0) {
		return true;
	}
	if (!entry.parts.some(p => p.type === "image")) return false;

	const recordedStripped = stripImageOmissionMarkers(entry.parts);
	const currentStripped = stripImageOmissionMarkers(currentParts);
	const newlyOmitted = matchParts(currentStripped.parts, recordedStripped.parts, {
		allowTextElision,
		allowImageOmission: true,
	});
	if (newlyOmitted === undefined || newlyOmitted === 0) return false;
	if (currentStripped.omitted === "all") {
		return !currentStripped.parts.some(p => p.type === "image");
	}
	return (
		typeof recordedStripped.omitted === "number" &&
		currentStripped.omitted === recordedStripped.omitted + newlyOmitted
	);
}

function readAgyProviderPayload(msg: Message): AgyProviderPayload | undefined {
	if (msg.role !== "assistant") return undefined;
	const payload = (msg as Message & { providerPayload?: unknown }).providerPayload;
	if (!isPlainObject(payload) || payload.type !== PROVIDER_PAYLOAD_TYPE) return undefined;
	if (typeof payload.conversationId !== "string" || typeof payload.digest !== "string") {
		return undefined;
	}
	return {
		type: PROVIDER_PAYLOAD_TYPE,
		conversationId: payload.conversationId,
		digest: payload.digest,
		...(typeof payload.accountHash === "string" && payload.accountHash.length > 0
			? { accountHash: payload.accountHash }
			: {}),
	};
}

export function snapshotSyncedHistory(
	messages: readonly Message[],
	pendingToolCallId?: string,
): SyncedHistoryState {
	const entries: SyncedMessageEntry[] = messages.map(msg => {
		const hasImages =
			Array.isArray(msg.content) &&
			msg.content.some(block => isPlainObject(block) && block.type === "image");
		const payload = readAgyProviderPayload(msg);
		return {
			digest: computeTranscriptDigest([msg]),
			role: msg.role,
			...(msg.role !== "toolResult" || hasImages ? { parts: extractNormalizedParts(msg) } : {}),
			...(payload ? { turnDigest: payload.digest } : {}),
			...(msg.role === "toolResult"
				? {
						toolResult: {
							id: msg.toolCallId,
							name: msg.toolName,
							isError: Boolean(msg.isError),
						},
					}
				: {}),
		};
	});
	return { entries, ...(pendingToolCallId ? { pendingToolCallId } : {}) };
}

export function reconcileConversation(
	messages: readonly Message[],
	synced: SyncedHistoryState | undefined,
): ReconcilePlan {
	if (
		synced &&
		messages.length > synced.entries.length &&
		synced.entries.every((entry, i) => entryMatchesMessage(entry, messages[i]!))
	) {
		const tail = messages.slice(synced.entries.length);
		const first = tail[0];
		const toolResult =
			synced.pendingToolCallId !== undefined &&
			first?.role === "toolResult" &&
			first.toolCallId === synced.pendingToolCallId
				? first
				: undefined;
		const input = toolResult ? tail.slice(1) : tail;
		if ((synced.pendingToolCallId === undefined || toolResult) && input.every(isUserOrDeveloperMessage)) {
			return { kind: "resume", ...(toolResult ? { toolResult } : {}), input };
		}
	}

	for (let i = messages.length - 1; i >= 0; i--) {
		const payload = readAgyProviderPayload(messages[i]!);
		if (!payload) continue;
		const tail = messages.slice(i + 1);
		if (tail.length === 0 || !tail.every(isUserOrDeveloperMessage)) continue;
		if (computeTranscriptDigest(messages.slice(0, i + 1)) !== payload.digest) continue;
		return {
			kind: "resume_session",
			conversationId: payload.conversationId,
			digest: payload.digest,
			...(payload.accountHash ? { accountHash: payload.accountHash } : {}),
			input: tail,
		};
	}

	return { kind: "fresh", replay: [...messages] };
}

export function contentToPromptBlocks(content: Message["content"]): AcpPromptBlock[] {
	if (typeof content === "string") {
		return [{ type: "text", text: content }];
	}
	if (!Array.isArray(content)) return [];
	const blocks: AcpPromptBlock[] = [];
	for (const item of content) {
		if (!isPlainObject(item)) continue;
		if (item.type === "text" && typeof item.text === "string") {
			blocks.push({ type: "text", text: item.text });
		} else if (
			item.type === "image" &&
			typeof item.data === "string" &&
			typeof item.mimeType === "string"
		) {
			blocks.push({ type: "image", data: item.data, mimeType: item.mimeType });
		}
	}
	return blocks;
}

function sliceUtf8Prefix(buf: Buffer, maxBytes: number): string {
	let end = Math.min(buf.length, Math.max(0, maxBytes));
	// If buf[end] is a UTF-8 continuation byte (10xxxxxx), `end` fell inside a multi-byte char;
	// back up to its leading byte so subarray(0, end) ends cleanly on the prior codepoint.
	if (end < buf.length) {
		while (end > 0 && (buf[end]! & 0xc0) === 0x80) {
			end--;
		}
	}
	return buf.subarray(0, end).toString("utf8");
}

function sliceUtf8Suffix(buf: Buffer, maxBytes: number): string {
	let start = Math.max(0, buf.length - Math.max(0, maxBytes));
	// Advance past any UTF-8 continuation bytes (10xxxxxx) at the cut boundary.
	while (start < buf.length && (buf[start]! & 0xc0) === 0x80) {
		start++;
	}
	return buf.subarray(start).toString("utf8");
}

function truncateOversizedText(text: string, maxBytes: number): { text: string; omittedBytes: number } {
	const totalBytes = Buffer.byteLength(text, "utf8");
	if (totalBytes <= maxBytes) return { text, omittedBytes: 0 };
	const marker = `\n[... middle truncated to stay below agy 192KB USER_INPUT cap ...]\n`;
	const markerBytes = Buffer.byteLength(marker, "utf8");
	if (maxBytes <= markerBytes + 16) {
		const buf = Buffer.from(text, "utf8");
		const kept = sliceUtf8Suffix(buf, Math.max(0, maxBytes));
		return { text: kept, omittedBytes: Math.max(0, totalBytes - Buffer.byteLength(kept, "utf8")) };
	}
	const budget = maxBytes - markerBytes;
	const headBudget = Math.floor(budget * 0.45);
	const tailBudget = budget - headBudget;
	const buf = Buffer.from(text, "utf8");
	const head = sliceUtf8Prefix(buf, headBudget);
	const tail = sliceUtf8Suffix(buf, tailBudget);
	const keptBytes = Buffer.byteLength(head, "utf8") + Buffer.byteLength(tail, "utf8");
	return { text: `${head}${marker}${tail}`, omittedBytes: Math.max(0, totalBytes - keptBytes) };
}

function boundTextBlocksToBudget(
	blocks: readonly AcpPromptBlock[],
	maxBytes: number,
): { blocks: AcpPromptBlock[]; omittedBytes: number } {
	const totalBytes = measureTextBlocksBytes(blocks);
	if (totalBytes <= maxBytes) {
		return { blocks: [...blocks], omittedBytes: 0 };
	}

	const textIndices: number[] = [];
	for (let i = 0; i < blocks.length; i++) {
		if (blocks[i]!.type === "text") textIndices.push(i);
	}
	if (textIndices.length === 0) {
		return { blocks: [...blocks], omittedBytes: 0 };
	}

	const perBlockOverhead = 2 * textIndices.length;
	const usableBudget = Math.max(0, maxBytes - perBlockOverhead);
	const out: AcpPromptBlock[] = [...blocks];
	let omittedBytes = 0;

	// Keep later blocks (e.g. the user's newest instructions) prioritized if multiple text blocks exist.
	let remaining = usableBudget;
	for (let k = textIndices.length - 1; k >= 0; k--) {
		const idx = textIndices[k]!;
		const block = blocks[idx]!;
		if (block.type !== "text") continue;
		const blockBytes = Buffer.byteLength(block.text, "utf8");
		const share = k === 0 ? remaining : Math.min(blockBytes, remaining);
		if (blockBytes <= share) {
			remaining -= blockBytes;
		} else {
			const truncated = truncateOversizedText(block.text, share);
			out[idx] = { type: "text", text: truncated.text };
			omittedBytes += truncated.omittedBytes;
			remaining = Math.max(0, remaining - Buffer.byteLength(truncated.text, "utf8"));
		}
	}
	return { blocks: out, omittedBytes };
}

function renderReplayMessageBlocks(msg: Message): AcpPromptBlock[] {
	const blocks: AcpPromptBlock[] = [];
	const tag = msg.role === "toolResult" ? "tool_result" : msg.role;
	const attrs =
		msg.role === "toolResult"
			? ` id=${JSON.stringify(msg.toolCallId)} name=${JSON.stringify(msg.toolName)} error=${Boolean(msg.isError)}`
			: "";
	blocks.push({ type: "text", text: `<${tag}${attrs}>` });
	if (typeof msg.content === "string") {
		blocks.push({ type: "text", text: msg.content });
	} else if (Array.isArray(msg.content)) {
		for (const item of msg.content) {
			if (!isPlainObject(item)) continue;
			switch (item.type) {
				case "text":
					if (typeof item.text === "string") blocks.push({ type: "text", text: item.text });
					break;
				case "image":
					if (typeof item.data === "string" && typeof item.mimeType === "string") {
						blocks.push({ type: "image", data: item.data, mimeType: item.mimeType });
					}
					break;
				case "thinking":
					if (typeof item.thinking === "string") {
						blocks.push({ type: "text", text: `<thinking>${item.thinking}</thinking>` });
					}
					break;
				case "toolCall":
					if (typeof item.id === "string" && typeof item.name === "string") {
						blocks.push({
							type: "text",
							text: `<tool_call id=${JSON.stringify(item.id)} name=${JSON.stringify(item.name)}>${canonicalJson(item.arguments ?? {})}</tool_call>`,
						});
					}
					break;
			}
		}
	}
	blocks.push({ type: "text", text: `</${tag}>` });
	return blocks;
}

function measureTextBlocksBytes(blocks: readonly AcpPromptBlock[]): number {
	let total = 0;
	for (const block of blocks) {
		if (block.type === "text") {
			total += Buffer.byteLength(block.text, "utf8") + 2;
		}
	}
	return total;
}

const CHECKPOINT_HEADER =
	"<conversation-checkpoint>\n" +
	"The following labelled messages replay the earlier conversation, including its images and tool results. " +
	"They are history, not requests to repeat completed tool calls. Continue from the new input after this checkpoint.";

const CHECKPOINT_CONTINUATION_PROMPT =
	"Continue from the latest tool result or state recorded in <conversation-checkpoint> without repeating completed tool calls.";

/**
 * Conservative byte budget for `<conversation-checkpoint>` inside `acp_system_prompt`.
 * Derived from `contextWindow * 0.50 * 2.5 bytes/token` minus base system prompt bytes,
 * guaranteeing `agy`'s `maxMessageTokens` (contextWindow - systemPromptTokens - output/tools)
 * always stays strongly positive even on uncompacted multi-megabyte sessions.
 */
export const DEFAULT_MAX_SYSTEM_CHECKPOINT_BYTES = 1_000_000;
const MIN_SYSTEM_CHECKPOINT_BYTES = 64_000;

export function computeMaxSystemCheckpointBytes(
	contextWindow: number | undefined,
	baseSystemPromptBytes = 0,
): number {
	const windowTokens =
		typeof contextWindow === "number" && Number.isFinite(contextWindow) && contextWindow > 0
			? contextWindow
			: 200_000;
	const totalSystemBudgetBytes = Math.floor(windowTokens * 0.5 * 2.5);
	return Math.max(MIN_SYSTEM_CHECKPOINT_BYTES, totalSystemBudgetBytes - Math.max(0, baseSystemPromptBytes));
}

export interface ReplayPromptResult {
	blocks: AcpPromptBlock[];
	totalBytes: number;
	omittedBytes: number;
}

export interface ReplaySplitResult {
	/**
	 * Full `<conversation-checkpoint>...</conversation-checkpoint>` text intended for
	 * `acp_system_prompt`, which is NOT subject to agy's 192,000-byte `USER_INPUT` cap.
	 */
	systemCheckpoint?: string;
	/** Trailing user/developer prompt blocks sent as `USER_INPUT` (plus any historical images). */
	promptBlocks: AcpPromptBlock[];
	omittedBytes: number;
}

/**
 * Split a cold-start or rewind replay cleanly:
 * - Earlier history goes into `systemCheckpoint` (appended to `acp_system_prompt`, bypassing
 *   agy's 192,000-byte `USER_INPUT` truncation cap and benefiting from prompt KV-caching).
 * - Trailing user/developer messages go into `promptBlocks` (`USER_INPUT`), so the user's
 *   latest request is never crowded out or silently truncated by historical replay.
 */
export function buildReplaySplit(
	messages: readonly Message[],
	maxCheckpointBytes = DEFAULT_MAX_SYSTEM_CHECKPOINT_BYTES,
): ReplaySplitResult {
	let splitIdx = messages.length;
	while (splitIdx > 0 && isUserOrDeveloperMessage(messages[splitIdx - 1]!)) {
		splitIdx--;
	}

	let systemCheckpoint: string | undefined;
	let checkpointOmittedBytes = 0;
	const historicalImages: AcpPromptBlock[] = [];

	if (splitIdx > 0) {
		const footerText = "</conversation-checkpoint>";
		const framingBytes =
			Buffer.byteLength(CHECKPOINT_HEADER, "utf8") +
			Buffer.byteLength(footerText, "utf8") +
			128;
		const budget = Math.max(framingBytes + 1024, maxCheckpointBytes);

		const renderedMessages = messages.slice(0, splitIdx).map(msg => {
			const rendered = renderReplayMessageBlocks(msg);
			const textParts: string[] = [];
			const images: AcpPromptBlock[] = [];
			for (const block of rendered) {
				if (block.type === "text") {
					textParts.push(block.text);
				} else {
					images.push(block);
					textParts.push("[image attached in prompt]");
				}
			}
			const text = textParts.join("\n");
			return { text, bytes: Buffer.byteLength(text, "utf8") + 1, images };
		});

		const keptReversed: Array<{ text: string; images: AcpPromptBlock[] }> = [];
		let usedBytes = framingBytes;
		for (let i = renderedMessages.length - 1; i >= 0; i--) {
			const entry = renderedMessages[i]!;
			if (usedBytes + entry.bytes <= budget) {
				keptReversed.push({ text: entry.text, images: entry.images });
				usedBytes += entry.bytes;
				continue;
			}
			const remaining = budget - usedBytes;
			if (keptReversed.length === 0 && remaining > 512) {
				const truncated = truncateUtf8HeadTail(entry.text, remaining - 64);
				keptReversed.push({ text: truncated.text, images: entry.images });
				checkpointOmittedBytes += truncated.omittedBytes;
				usedBytes = budget;
			} else {
				checkpointOmittedBytes += entry.bytes;
			}
		}
		keptReversed.reverse();

		const parts: string[] = [CHECKPOINT_HEADER];
		if (checkpointOmittedBytes > 0) {
			parts.push(
				`[... earlier conversation history omitted (~${Math.max(1, Math.round(checkpointOmittedBytes / 1024))} KB) to fit model context budget ...]`,
			);
		}
		for (const item of keptReversed) {
			parts.push(item.text);
			historicalImages.push(...item.images);
		}
		parts.push(footerText);
		systemCheckpoint = parts.join("\n");
	}

	const rawTrailingBlocks: AcpPromptBlock[] = [...historicalImages];
	for (const msg of messages.slice(splitIdx)) {
		if (!isUserOrDeveloperMessage(msg)) continue;
		rawTrailingBlocks.push(...contentToPromptBlocks(msg.content));
	}
	if (rawTrailingBlocks.length === 0 && systemCheckpoint) {
		rawTrailingBlocks.push({ type: "text", text: CHECKPOINT_CONTINUATION_PROMPT });
	}
	const bounded = boundTextBlocksToBudget(rawTrailingBlocks, MAX_SINGLE_MESSAGE_BYTES);
	return {
		...(systemCheckpoint ? { systemCheckpoint } : {}),
		promptBlocks: bounded.blocks,
		omittedBytes: checkpointOmittedBytes + bounded.omittedBytes,
	};
}

/**
 * Serialize replay messages (for `fresh` or `restore` plans) into ACP prompt blocks.
 * Trailing user/developer messages are budgeted FIRST so the latest user request can NEVER
 * be pushed past agy's 192,000-byte `USER_INPUT` cap; earlier history fills only the
 * remaining budget inside `<conversation-checkpoint>` from newest to oldest.
 */
export function buildReplayPromptBlocks(
	messages: readonly Message[],
	maxReplayBytes = DEFAULT_MAX_REPLAY_BYTES,
): ReplayPromptResult {
	let splitIdx = messages.length;
	while (splitIdx > 0 && isUserOrDeveloperMessage(messages[splitIdx - 1]!)) {
		splitIdx--;
	}

	const blocks: AcpPromptBlock[] = [];
	let omittedBytes = 0;

	// 1. Reserve budget for trailing user/developer prompt blocks FIRST.
	const rawTrailingBlocks: AcpPromptBlock[] = [];
	for (const msg of messages.slice(splitIdx)) {
		if (!isUserOrDeveloperMessage(msg)) continue;
		rawTrailingBlocks.push(...contentToPromptBlocks(msg.content));
	}
	const boundedTrailing = boundTextBlocksToBudget(
		rawTrailingBlocks,
		Math.min(maxReplayBytes, MAX_SINGLE_MESSAGE_BYTES),
	);
	omittedBytes += boundedTrailing.omittedBytes;
	const trailingBytes = measureTextBlocksBytes(boundedTrailing.blocks);

	// 2. Give `<conversation-checkpoint>` ONLY the remaining budget below `maxReplayBytes`.
	const checkpointBudget = Math.max(0, maxReplayBytes - trailingBytes);
	const footerText = "</conversation-checkpoint>";
	const framingBytes =
		Buffer.byteLength(CHECKPOINT_HEADER, "utf8") +
		Buffer.byteLength(footerText, "utf8") +
		96; // Reserve for omission notice + block separators.

	if (splitIdx > 0 && checkpointBudget > framingBytes) {
		const renderedMessages = messages.slice(0, splitIdx).map(msg => {
			const msgBlocks = renderReplayMessageBlocks(msg);
			return { blocks: msgBlocks, bytes: measureTextBlocksBytes(msgBlocks) };
		});

		const kept: AcpPromptBlock[][] = [];
		let usedBytes = framingBytes;
		let omittedCount = 0;

		for (let i = renderedMessages.length - 1; i >= 0; i--) {
			const item = renderedMessages[i]!;
			if (usedBytes + item.bytes <= checkpointBudget) {
				kept.push(item.blocks);
				usedBytes += item.bytes;
			} else {
				if (kept.length === 0) {
					const remaining = checkpointBudget - usedBytes;
					if (remaining > 256) {
						const bounded = boundTextBlocksToBudget(item.blocks, remaining);
						kept.push(bounded.blocks);
						usedBytes += measureTextBlocksBytes(bounded.blocks);
						omittedBytes += bounded.omittedBytes;
						for (let j = i - 1; j >= 0; j--) {
							omittedCount++;
							omittedBytes += renderedMessages[j]!.bytes;
						}
						break;
					}
				}
				for (let j = i; j >= 0; j--) {
					omittedCount++;
					omittedBytes += renderedMessages[j]!.bytes;
				}
				break;
			}
		}
		kept.reverse();

		blocks.push({ type: "text", text: CHECKPOINT_HEADER });
		if (omittedCount > 0) {
			blocks.push({
				type: "text",
				text: `[${omittedCount} earlier message(s) omitted to stay within ACP replay budget]`,
			});
		}
		for (const msgBlocks of kept) {
			blocks.push(...msgBlocks);
		}
		blocks.push({ type: "text", text: footerText });
	} else if (splitIdx > 0) {
		for (const msg of messages.slice(0, splitIdx)) {
			omittedBytes += measureTextBlocksBytes(renderReplayMessageBlocks(msg));
		}
	}

	blocks.push(...boundedTrailing.blocks);

	return {
		blocks,
		totalBytes: measureTextBlocksBytes(blocks),
		omittedBytes,
	};
}

/**
 * Split a live `toolResult` into MCP reply + optional ACP prompt steering blocks.
 * - Text ≤ 8 KiB with no images → pure inline MCP reply (`prompt: []`).
 * - Text > 8 KiB or any images → short reference via MCP + full content/images via prompt steering.
 */
export function buildToolResultDelivery(toolResult: ToolResultMessage): {
	mcp: McpToolOutput;
	prompt: AcpPromptBlock[];
} {
	const textBlocks: McpContent[] = [];
	const imageBlocks: Array<{ type: "image"; data: string; mimeType: string }> = [];
	let textBytes = 0;

	const rawContent = Array.isArray(toolResult.content)
		? toolResult.content
		: [{ type: "text" as const, text: String(toolResult.content ?? "") }];

	for (const item of rawContent) {
		if (!isPlainObject(item)) continue;
		if (item.type === "image" && typeof item.data === "string" && typeof item.mimeType === "string") {
			imageBlocks.push({ type: "image", data: item.data, mimeType: item.mimeType });
		} else if (item.type === "text" && typeof item.text === "string") {
			textBlocks.push({ type: "text", text: item.text });
			textBytes += Buffer.byteLength(item.text, "utf8");
		}
	}

	const isError = Boolean(toolResult.isError);
	const steerWhole = textBytes > MCP_INLINE_TOOL_RESULT_BYTES;
	if (!steerWhole && imageBlocks.length === 0) {
		return {
			mcp: {
				content: textBlocks.length > 0 ? textBlocks : [{ type: "text", text: "" }],
				...(isError ? { isError: true } : {}),
			},
			prompt: [],
		};
	}

	const errorAttr = isError ? ' error="true"' : "";
	const tagHeader = `<tool_result id=${JSON.stringify(toolResult.toolCallId)} name=${JSON.stringify(toolResult.toolName)}${errorAttr}>`;
	const referenceStub: McpContent = {
		type: "text",
		text: `[${steerWhole ? "Full output" : "Images"} delivered in the matching ${tagHeader} prompt block]`,
	};

	const steeredBlocks: AcpPromptBlock[] = steerWhole
		? contentToPromptBlocks(toolResult.content)
		: imageBlocks;
	const footer = "</tool_result>";
	const bodyBudget = Math.max(
		1024,
		MAX_SINGLE_MESSAGE_BYTES -
			Buffer.byteLength(tagHeader, "utf8") -
			Buffer.byteLength(footer, "utf8") -
			16,
	);
	const boundedSteered = steerWhole
		? boundTextBlocksToBudget(steeredBlocks, bodyBudget).blocks
		: steeredBlocks;

	return {
		mcp: {
			content: steerWhole ? [referenceStub] : [...textBlocks, referenceStub],
			...(isError ? { isError: true } : {}),
		},
		prompt: [
			{ type: "text", text: tagHeader },
			...boundedSteered,
			{ type: "text", text: footer },
		],
	};
}

/**
 * Format a tool result whose parked MCP call exceeded the 165s hold limit and was detached.
 */
export function buildDetachedToolResultBlocks(toolResult: ToolResultMessage): AcpPromptBlock[] {
	const errorAttr = toolResult.isError ? ' error="true"' : "";
	const header =
		`The previous turn was cancelled before the tool transport deadline while the host continued running \`${toolResult.toolName}\`. ` +
		`That execution has now finished. This is its actual result; do not repeat the completed call.\n` +
		`<tool_result id="${toolResult.toolCallId}" name="${toolResult.toolName}"${errorAttr}>`;
	const footer = "</tool_result>";
	const bodyBudget = Math.max(
		1024,
		MAX_SINGLE_MESSAGE_BYTES -
			Buffer.byteLength(header, "utf8") -
			Buffer.byteLength(footer, "utf8") -
			16,
	);
	const boundedBody = boundTextBlocksToBudget(contentToPromptBlocks(toolResult.content), bodyBudget).blocks;
	return [
		{ type: "text", text: header },
		...boundedBody,
		{ type: "text", text: footer },
	];
}
