import { createHash } from "node:crypto";
import type { Message, ToolResultMessage } from "@oh-my-pi/pi-ai";
import type { ConversationCheckpoint } from "./conversation-store.ts";
import type { McpContent, McpToolOutput } from "./mcp-bridge.ts";
import { canonicalJson, isPlainObject } from "./utils.ts";

export const PROVIDER_PAYLOAD_TYPE = "ompAntigravityAcp";

/**
 * Tool outputs above 8 KiB (or containing images) are steered via an ACP prompt block
 * because `agy`'s MCP response path truncates large outputs and drops binary image blocks.
 */
export const MCP_INLINE_TOOL_RESULT_BYTES = 8 * 1024;

/**
 * Default replay budget for cold-start `<conversation-checkpoint>` blocks.
 * Keeps latest turns below agy's prompt truncation / ACP stdin frame ceiling.
 */
export const DEFAULT_MAX_REPLAY_BYTES = 256 * 1024;
const MAX_SINGLE_MESSAGE_BYTES = 768 * 1024;

export interface AgyProviderPayload {
	type: typeof PROVIDER_PAYLOAD_TYPE;
	conversationId: string;
	digest: string;
	checkpoint?: ConversationCheckpoint;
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
			kind: "restore";
			conversationId: string;
			digest: string;
			checkpoint: ConversationCheckpoint;
			accountHash?: string;
			replay: Message[];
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
	const cp = payload.checkpoint;
	const checkpoint =
		isPlainObject(cp) &&
		typeof cp.steps === "number" &&
		typeof cp.generations === "number" &&
		typeof cp.executions === "number"
			? { steps: cp.steps, generations: cp.generations, executions: cp.executions }
			: undefined;
	return {
		type: PROVIDER_PAYLOAD_TYPE,
		conversationId: payload.conversationId,
		digest: payload.digest,
		...(checkpoint ? { checkpoint } : {}),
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
		if (!payload?.checkpoint) continue;
		if (computeTranscriptDigest(messages.slice(0, i + 1)) !== payload.digest) continue;
		return {
			kind: "restore",
			conversationId: payload.conversationId,
			digest: payload.digest,
			checkpoint: payload.checkpoint,
			...(payload.accountHash ? { accountHash: payload.accountHash } : {}),
			replay: messages.slice(i + 1),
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

function truncateOversizedText(text: string, maxBytes: number): { text: string; omittedBytes: number } {
	const totalBytes = Buffer.byteLength(text, "utf8");
	if (totalBytes <= maxBytes) return { text, omittedBytes: 0 };
	const marker = `\n[... middle truncated to fit ACP JSON-RPC frame cap ...]\n`;
	const budget = Math.max(1024, maxBytes - Buffer.byteLength(marker, "utf8"));
	const headBudget = Math.floor(budget * 0.45);
	const tailBudget = budget - headBudget;
	const buf = Buffer.from(text, "utf8");
	const head = buf.subarray(0, headBudget).toString("utf8");
	const tail = buf.subarray(buf.length - tailBudget).toString("utf8");
	return { text: `${head}${marker}${tail}`, omittedBytes: totalBytes - (headBudget + tailBudget) };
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

export interface ReplayPromptResult {
	blocks: AcpPromptBlock[];
	totalBytes: number;
	omittedBytes: number;
}

/**
 * Serialize replay messages (for `fresh` or `restore` plans) into ACP prompt blocks.
 * Trailing user/developer messages are sent directly; earlier messages are wrapped in
 * `<conversation-checkpoint>` and trimmed from the oldest side if they exceed `maxReplayBytes`
 * so account switches or cold restarts on long sessions stay below agy's frame cap.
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

	if (splitIdx > 0) {
		const renderedMessages = messages.slice(0, splitIdx).map(msg => {
			const msgBlocks = renderReplayMessageBlocks(msg);
			return { blocks: msgBlocks, bytes: measureTextBlocksBytes(msgBlocks) };
		});

		const headerBytes = Buffer.byteLength(CHECKPOINT_HEADER, "utf8") + 64;
		const kept: AcpPromptBlock[][] = [];
		let usedBytes = headerBytes;
		let omittedCount = 0;

		for (let i = renderedMessages.length - 1; i >= 0; i--) {
			const item = renderedMessages[i]!;
			if (usedBytes + item.bytes <= maxReplayBytes) {
				kept.push(item.blocks);
				usedBytes += item.bytes;
			} else {
				omittedCount++;
				omittedBytes += item.bytes;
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
		blocks.push({ type: "text", text: "</conversation-checkpoint>" });
	}

	for (const msg of messages.slice(splitIdx)) {
		if (!isUserOrDeveloperMessage(msg)) continue;
		for (const block of contentToPromptBlocks(msg.content)) {
			if (block.type === "text") {
				const bounded = truncateOversizedText(block.text, MAX_SINGLE_MESSAGE_BYTES);
				omittedBytes += bounded.omittedBytes;
				blocks.push({ type: "text", text: bounded.text });
			} else {
				blocks.push(block);
			}
		}
	}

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

	return {
		mcp: {
			content: steerWhole ? [referenceStub] : [...textBlocks, referenceStub],
			...(isError ? { isError: true } : {}),
		},
		prompt: [
			{ type: "text", text: tagHeader },
			...steeredBlocks,
			{ type: "text", text: "</tool_result>" },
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
	return [
		{ type: "text", text: header },
		...contentToPromptBlocks(toolResult.content),
		{ type: "text", text: "</tool_result>" },
	];
}
