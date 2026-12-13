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

export interface AgyProviderPayload {
	type: typeof PROVIDER_PAYLOAD_TYPE;
	conversationId: string;
	digest: string;
	structureDigest?: string;
	accountHash?: string;
	ownerSessionId?: string;
}

export type AcpPromptBlock =
	| { type: "text"; text: string }
	| { type: "image"; data: string; mimeType: string };

type NormalizedPart =
	| { type: "text"; text: string }
	| { type: "thinking"; value: string }
	| { type: "image"; value: string }
	| {
			type: "toolCall";
			id: string;
			name: string;
			value: string;
	  };

export interface SyncedMessageEntry {
	digest: string;
	role: string;
	parts?: NormalizedPart[];
	toolResult?: { id: string; name: string; isError: boolean };
}

export interface SyncedHistoryState {
	entries: SyncedMessageEntry[];
	pendingToolCallIds: readonly string[];
	digest: string;
	structureDigest?: string;
}

export type ReconcilePlan =
	| { kind: "resume"; toolResults: ToolResultMessage[]; input: Message[] }
	| {
			kind: "resume_session";
			conversationId: string;
			digest: string;
			accountHash?: string;
			ownerSessionId?: string;
			input: Message[];
	  }
	| { kind: "fresh"; replay: Message[] };

const OMITTED_ALL_IMAGES_MARKER = "[image omitted: provider image limit]";
const OMITTED_IMAGES_COUNT_RE = /^\[(\d+) images? omitted: provider image limit\]$/;
const SHAKEN_MARKER_RE = /\[shaken ~\d+ tokens(?: — recover: [^\]]+ \(region \d+\))?\]/g;
const WHOLE_SHAKEN_LINE_RE = /^\[shaken ~\d+ tokens(?: — recover: [^\]]+ \(region \d+\))?\]\r?$/;
const COMPACTED_FOOTER_RE = /^\[… \d+ lines? compacted \(~\d+ tokens\)(?: — recover: [^\]]+ \(region \d+\))?\]\r?$/;
const OMITTED_LINES_RE = /^… \[(\d+) lines? omitted\]\r?$/;
const SUPERSEDED_READ_MARKER = "[Superseded by a newer read of this file]";

function isSupersededToolResult(msg: ToolResultMessage): boolean {
	if (typeof msg.content === "string") {
		return msg.content === SUPERSEDED_READ_MARKER;
	}
	if (!Array.isArray(msg.content) || msg.content.length !== 1) return false;
	const only = msg.content[0];
	return isPlainObject(only) && only.type === "text" && only.text === SUPERSEDED_READ_MARKER;
}

function isShakenOrCompactedToolResult(msg: ToolResultMessage): boolean {
	let text = "";
	if (typeof msg.content === "string") {
		text = msg.content;
	} else if (Array.isArray(msg.content)) {
		const textBlocks: string[] = [];
		for (const item of msg.content) {
			if (isPlainObject(item) && item.type === "text" && typeof item.text === "string") {
				textBlocks.push(item.text);
			}
		}
		text = textBlocks.join("\n");
	}
	if (!text) return false;
	const lines = text.split("\n");
	for (let i = lines.length - 1; i >= 0; i--) {
		const line = lines[i]!;
		if (line.length === 0) continue;
		return WHOLE_SHAKEN_LINE_RE.test(line) || COMPACTED_FOOTER_RE.test(line);
	}
	return false;
}

function parseOmittedImageCount(text: string): number | undefined {
	const match = OMITTED_IMAGES_COUNT_RE.exec(text);
	if (!match) return undefined;
	const n = Number(match[1]);
	return Number.isSafeInteger(n) && n > 0 ? n : undefined;
}

function matchShakenInline(original: string, candidate: string): boolean {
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

function findLastCompactedFooter(lines: readonly string[]): number {
	for (let i = lines.length - 1; i >= 0; i--) {
		if (COMPACTED_FOOTER_RE.test(lines[i]!)) return i;
	}
	return -1;
}

function compactedChunkLineDelta(chunkLines: readonly string[]): number {
	const lastFooter = findLastCompactedFooter(chunkLines);
	let delta = 0;
	for (let i = 0; i < chunkLines.length; i++) {
		const line = chunkLines[i]!;
		if (COMPACTED_FOOTER_RE.test(line)) continue;
		if (i < lastFooter) {
			const omitted = OMITTED_LINES_RE.exec(line);
			if (omitted) {
				const skip = Number(omitted[1]);
				if (!Number.isSafeInteger(skip) || skip <= 0) return -1;
				delta += skip;
				continue;
			}
		}
		delta++;
	}
	return delta;
}

function matchCompactedChunkAt(
	oLines: readonly string[],
	startOi: number,
	chunkLines: readonly string[],
): number {
	const lastFooter = findLastCompactedFooter(chunkLines);
	let oi = startOi;
	for (let i = 0; i < chunkLines.length; i++) {
		const cLine = chunkLines[i]!;
		if (COMPACTED_FOOTER_RE.test(cLine)) continue;
		const beforeFooter = i < lastFooter;
		if (beforeFooter) {
			const omitted = OMITTED_LINES_RE.exec(cLine);
			if (omitted) {
				const skip = Number(omitted[1]);
				if (!Number.isSafeInteger(skip) || skip <= 0 || oi + skip > oLines.length) {
					return -1;
				}
				oi += skip;
				continue;
			}
		}
		if (oi >= oLines.length) return -1;
		const oLine = oLines[oi]!;
		const cleanCandidateLine = cLine.endsWith("\r") ? cLine.slice(0, -1) : cLine;
		if (
			oLine === cLine ||
			(beforeFooter &&
				cleanCandidateLine.endsWith("…") &&
				cleanCandidateLine.length > 1 &&
				oLine.startsWith(cleanCandidateLine.slice(0, -1))) ||
			(cLine.includes("[shaken ~") && matchShakenInline(oLine, cLine))
		) {
			oi++;
			continue;
		}
		return -1;
	}
	return oi;
}

function matchCompactedLines(original: string, candidate: string): boolean {
	const oLines = original.split("\n");
	const cLines = candidate.split("\n");
	if (findLastCompactedFooter(cLines) < 0) return false;

	const chunks: string[][] = [[]];
	for (const line of cLines) {
		if (WHOLE_SHAKEN_LINE_RE.test(line)) {
			chunks.push([]);
		} else {
			chunks[chunks.length - 1]!.push(line);
		}
	}

	if (chunks.length === 1) {
		return matchCompactedChunkAt(oLines, 0, chunks[0]!) === oLines.length;
	}

	let cursor = matchCompactedChunkAt(oLines, 0, chunks[0]!);
	if (cursor < 0) return false;

	const lastChunk = chunks[chunks.length - 1]!;
	const lastDelta = compactedChunkLineDelta(lastChunk);
	if (lastDelta < 0) return false;
	const endLimit = oLines.length - lastDelta;
	if (cursor > endLimit) return false;
	if (matchCompactedChunkAt(oLines, endLimit, lastChunk) !== oLines.length) return false;

	for (let c = 1; c < chunks.length - 1; c++) {
		const chunk = chunks[c]!;
		const delta = compactedChunkLineDelta(chunk);
		if (delta < 0) return false;
		let matchedAt = -1;
		for (let pos = cursor; pos + delta <= endLimit; pos++) {
			if (matchCompactedChunkAt(oLines, pos, chunk) === pos + delta) {
				matchedAt = pos + delta;
				break;
			}
		}
		if (matchedAt < 0) return false;
		cursor = matchedAt;
	}
	return true;
}

/**
 * Match OMP's context-shaker text rewrites:
 * - elision: contiguous chunks replaced with `[shaken ~N tokens ...]`
 * - line compaction: kept head/tail/signal lines, `… [N line(s) omitted]`,
 *   long-line `…` truncation, and `[… N line(s) compacted (~M tokens) ...]` footers.
 */
export function isTextElisionMatch(original: string, candidate: string): boolean {
	if (original === candidate) return true;
	const hasCompacted = candidate.includes("compacted (~");
	if (hasCompacted && matchCompactedLines(original, candidate)) {
		return true;
	}
	return matchShakenInline(original, candidate);
}

export function isUserOrDeveloperMessage(msg: Message): boolean {
	return msg.role === "user" || (msg.role as string) === "developer";
}

function normalizeMessageForDigest(msg: Message): Record<string, unknown> {
	const content =
		typeof msg.content === "string"
			? [{ type: "text", text: msg.content }]
			: Array.isArray(msg.content)
				? msg.content.flatMap<Record<string, unknown>>(block => {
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

function normalizeMessageForStructuralDigest(msg: Message, parts?: NormalizedPart[]): Record<string, unknown> {
	if (msg.role === "toolResult") {
		return {
			role: msg.role,
			toolCallId: msg.toolCallId,
			toolName: msg.toolName,
			isError: Boolean(msg.isError),
		};
	}

	const stripped = stripImageOmissionMarkers(parts ?? extractNormalizedParts(msg)).parts;
	const stableParts = stripped.flatMap<Record<string, string>>(part => {
		switch (part.type) {
			case "text":
				return [{ type: "text", text: part.text }];
			case "toolCall":
				return [{ type: "toolCall", value: part.value }];
			case "thinking":
			case "image":
				return [];
		}
	});
	return { role: msg.role, content: stableParts };
}

/**
 * Pruning/supersede/thinking-invariant structural digest for cross-restart `session/resume`.
 * Stays stable when OMP prunes old tool results (`prunedAt`), supersedes duplicate file reads
 * (`[Superseded by a newer read of this file]`), strips historical thinking blocks, or omits
 * old images — while still detecting any edited user/assistant text, changed tool call, or
 * reordered/rewound transcript.
 */
export function computeStructuralTranscriptDigest(messages: readonly Message[]): string {
	const hash = createHash("sha256");
	for (const msg of messages) {
		hash.update(canonicalJson(normalizeMessageForStructuralDigest(msg)));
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
					const args = isPlainObject(block.arguments) ? block.arguments : {};
					parts.push({
						type: "toolCall",
						id: block.id,
						name: block.name,
						value: canonicalJson({
							id: block.id,
							name: block.name,
							arguments: args,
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

function toolCallArgValueMatch(recorded: unknown, candidate: unknown, allowTextElision: boolean): boolean {
	if (recorded === candidate) return true;
	if (
		allowTextElision &&
		typeof recorded === "string" &&
		typeof candidate === "string" &&
		isTextElisionMatch(recorded, candidate)
	) {
		return true;
	}
	if (isPlainObject(recorded) && isPlainObject(candidate)) {
		return toolCallArgsMatch(recorded, candidate, allowTextElision);
	}
	return canonicalJson(recorded) === canonicalJson(candidate);
}

function toolCallArgsMatch(
	recorded: Record<string, unknown>,
	candidate: Record<string, unknown>,
	allowTextElision: boolean,
): boolean {
	const recKeys = Object.keys(recorded);
	const curKeys = Object.keys(candidate);
	if (recKeys.length !== curKeys.length) return false;
	for (const key of recKeys) {
		if (!Object.prototype.hasOwnProperty.call(candidate, key)) return false;
		if (!toolCallArgValueMatch(recorded[key], candidate[key], allowTextElision)) return false;
	}
	return true;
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
		} else if (rec.type === "toolCall") {
			if (cur?.type !== "toolCall") return undefined;
			if (
				cur.value !== rec.value &&
				!(
					options.allowTextElision &&
					cur.id === rec.id &&
					cur.name === rec.name &&
					toolCallArgsMatch(JSON.parse(rec.value).arguments, JSON.parse(cur.value).arguments, true)
				)
			) {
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
		// OMP's read-dedup and line-compacting shake rewrite tool results in-place without `prunedAt`.
		if (isSupersededToolResult(msg) || (!entry.parts && isShakenOrCompactedToolResult(msg))) {
			return true;
		}
	}
	if (entry.digest === computeTranscriptDigest([msg])) return true;
	if (!entry.parts) return false;

	const currentParts = extractNormalizedParts(msg);
	const allowTextElision = true;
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
		...(typeof payload.structureDigest === "string" && payload.structureDigest.length > 0
			? { structureDigest: payload.structureDigest }
			: {}),
		...(typeof payload.accountHash === "string" && payload.accountHash.length > 0
			? { accountHash: payload.accountHash }
			: {}),
		...(typeof payload.ownerSessionId === "string" && payload.ownerSessionId.length > 0
			? { ownerSessionId: payload.ownerSessionId }
			: {}),
	};
}

export function snapshotSyncedHistory(
	messages: readonly Message[],
	pendingToolCallIds: readonly string[] = [],
	resumable = true,
): SyncedHistoryState {
	const transcript = createHash("sha256");
	const structure = resumable ? createHash("sha256") : undefined;
	const entries: SyncedMessageEntry[] = messages.map(msg => {
		const hasImages =
			Array.isArray(msg.content) &&
			msg.content.some(block => isPlainObject(block) && block.type === "image");
		const parts = msg.role !== "toolResult" || hasImages ? extractNormalizedParts(msg) : undefined;
		const line = canonicalJson(normalizeMessageForDigest(msg)) + "\n";
		transcript.update(line);
		structure?.update(canonicalJson(normalizeMessageForStructuralDigest(msg, parts)) + "\n");
		return {
			digest: createHash("sha256").update(line).digest("hex"),
			role: msg.role,
			...(parts ? { parts } : {}),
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
	return { entries, pendingToolCallIds, digest: transcript.digest("hex"), structureDigest: structure?.digest("hex") };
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
		const waiting = new Set(synced.pendingToolCallIds);
		const toolResults: ToolResultMessage[] = [];
		const input: Message[] = [];
		for (const msg of tail) {
			if (msg.role === "toolResult" && waiting.delete(msg.toolCallId)) toolResults.push(msg);
			else if (isUserOrDeveloperMessage(msg)) input.push(msg);
			else break;
		}
		if (!waiting.size && toolResults.length + input.length === tail.length) {
			return { kind: "resume", toolResults, input };
		}
	}

	const lastResponse = messages.findLastIndex(msg => !isUserOrDeveloperMessage(msg));
	const payload = lastResponse >= 0 && readAgyProviderPayload(messages[lastResponse]!);
	if (payload && lastResponse + 1 < messages.length) {
		const prefix = messages.slice(0, lastResponse + 1);
		const exactMatch = computeTranscriptDigest(prefix) === payload.digest;
		const structuralMatch =
			!exactMatch &&
			payload.structureDigest !== undefined &&
			computeStructuralTranscriptDigest(prefix) === payload.structureDigest;
		if (exactMatch || structuralMatch) return {
			kind: "resume_session",
			conversationId: payload.conversationId,
			digest: payload.digest,
			...(payload.accountHash ? { accountHash: payload.accountHash } : {}),
			...(payload.ownerSessionId ? { ownerSessionId: payload.ownerSessionId } : {}),
			input: messages.slice(lastResponse + 1),
		};
	}

	return { kind: "fresh", replay: [...messages] };
}

export function coalescePromptBlocks(blocks: readonly AcpPromptBlock[]): AcpPromptBlock[] {
	const out: AcpPromptBlock[] = [];
	let pendingText: string[] = [];

	const flushText = () => {
		if (pendingText.length === 0) return;
		out.push({ type: "text", text: pendingText.join("\n") });
		pendingText = [];
	};

	for (const block of blocks) {
		if (block.type === "text") {
			if (block.text.length > 0) {
				pendingText.push(block.text);
			}
		} else {
			flushText();
			out.push(block);
		}
	}
	flushText();
	return out;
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

// Complete small results first, then split what remains among the larger peers.
function fitResultBodies(frames: { body: AcpPromptBlock[]; bytes: number }[], remaining: number): number {
	let omittedBytes = 0;
	const bySize = frames.toSorted((a, b) => a.bytes - b.bytes);
	for (const [i, frame] of bySize.entries()) {
		const share = Math.max(0, Math.floor(remaining / (bySize.length - i)));
		if (frame.bytes > share) {
			const bounded = boundTextBlocksToBudget(frame.body, share);
			frame.body = coalescePromptBlocks(bounded.blocks);
			omittedBytes += bounded.omittedBytes;
		}
		remaining -= measureTextBlocksBytes(frame.body);
	}
	return omittedBytes;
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

function measureTextBlocksBytes(blocks: readonly AcpPromptBlock[], coalesce = false): number {
	let total = 0;
	let adjacent = false;
	for (const block of blocks) {
		if (block.type === "text") {
			if (coalesce && !block.text.length) continue;
			// Adjacent text shares a block: one newline rather than a new block allowance.
			total += Buffer.byteLength(block.text, "utf8") + (adjacent ? 1 : 2);
			adjacent = coalesce;
		} else {
			adjacent = false;
		}
	}
	return total;
}

/** Check the actual coalesced USER_INPUT, including the per-text-block allowance. */
export function assertPromptBudget(blocks: readonly AcpPromptBlock[], maxBytes = DEFAULT_MAX_REPLAY_BYTES): void {
	const bytes = measureTextBlocksBytes(blocks, true);
	const limit = Math.min(maxBytes, DEFAULT_MAX_REPLAY_BYTES);
	if (bytes > limit) {
		throw new Error(`ACP input too large: ${bytes} UTF-8 bytes exceed the ${limit}-byte prompt budget. Shorten or split the current input.`);
	}
}

function contextTooLarge(bytes: number, limit: number): Error {
	return new Error(`ACP context too large: ${bytes} UTF-8 bytes exceed the ${limit}-byte prompt budget. Reduce the context in OMP before retrying.`);
}

const CHECKPOINT_HEADER =
	"<conversation-checkpoint>\n" +
	"The following labelled messages replay the earlier conversation, including its images and tool results. " +
	"They are history, not requests to repeat completed tool calls. Continue from the new input after this checkpoint.";

const CHECKPOINT_CONTINUATION_PROMPT =
	"Continue from the latest tool result or state recorded in <conversation-checkpoint> without repeating completed tool calls.";

export interface ReplayPromptResult {
	blocks: AcpPromptBlock[];
	totalBytes: number;
	omittedBytes: number;
}

enum ReplayPriority {
	Continuation,
	Instruction,
	Answer,
	PastExchange,
}

/**
 * Serialize replay messages (for `fresh` or `restore` plans) into ACP prompt blocks.
 * Reserve the live input first, then pack history in dependency groups and emit it chronologically.
 */
export function buildReplayPromptBlocks(
	messages: readonly Message[],
	maxReplayBytes = DEFAULT_MAX_REPLAY_BYTES,
	{ requireFullHistory = false }: { requireFullHistory?: boolean } = {},
): ReplayPromptResult {
	maxReplayBytes = Math.min(maxReplayBytes, DEFAULT_MAX_REPLAY_BYTES);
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
	const trailing = coalescePromptBlocks(rawTrailingBlocks);
	assertPromptBudget(trailing, maxReplayBytes);
	if (!trailing.length && splitIdx > 0) {
		trailing.push({ type: "text", text: CHECKPOINT_CONTINUATION_PROMPT });
	}
	const trailingBytes = measureTextBlocksBytes(trailing);
	if (trailingBytes > maxReplayBytes) throw contextTooLarge(trailingBytes, maxReplayBytes);

	// 2. Give `<conversation-checkpoint>` ONLY the remaining budget below `maxReplayBytes`.
	const checkpointBudget = maxReplayBytes - trailingBytes;
	const history = messages.slice(0, splitIdx);
	const groups: { first: number; frames: AcpPromptBlock[][]; priority: ReplayPriority; bytes: number }[] = [];
	for (let i = 0; i < history.length; i++) {
		const first = i;
		const msg = history[i]!;
		const calls = new Set(msg.role === "assistant" && Array.isArray(msg.content)
			? msg.content.flatMap(b => b.type === "toolCall" ? [b.id] : []) : []);
		const frames = [renderReplayMessageBlocks(msg)];
		while (calls.size && i + 1 < history.length) {
			const result = history[i + 1]!;
			if (result.role !== "toolResult" || !calls.delete(result.toolCallId)) break;
			frames.push(renderReplayMessageBlocks(result));
			i++;
		}
		const exchange = frames.length > 1 || calls.size > 0 || msg.role === "toolResult";
		// A trailing tool exchange is the state from which the next step continues.
		const priority = exchange
			? (i === history.length - 1 ? ReplayPriority.Continuation : ReplayPriority.PastExchange)
			: (isUserOrDeveloperMessage(msg) ? ReplayPriority.Instruction : ReplayPriority.Answer);
		groups.push({ first, frames, priority, bytes: frames.reduce((n, frame) => n + measureTextBlocksBytes(frame), 0) });
	}
	const omissionNotice = (n: number) => `[${n} earlier message(s) omitted to stay within ACP replay budget]`;
	const footerText = "</conversation-checkpoint>";
	const frameBytes = (text: string) => Buffer.byteLength(text) + 2;
	const framingBytes = frameBytes(CHECKPOINT_HEADER) + frameBytes(footerText);
	const historyBytes = groups.reduce((n, g) => n + g.bytes, 0);
	if (history.length) {
		const full: AcpPromptBlock[] = [
			{ type: "text", text: CHECKPOINT_HEADER },
			...groups.flatMap(group => group.frames.flat()),
			{ type: "text", text: footerText },
			...trailing,
		];
		const totalBytes = measureTextBlocksBytes(full, true);
		if (totalBytes <= maxReplayBytes) return { blocks: coalescePromptBlocks(full), totalBytes, omittedBytes: 0 };
		// Only OMP may select or shorten the source material of a one-shot request.
		if (requireFullHistory) throw contextTooLarge(totalBytes, maxReplayBytes);
	}
	if (history.length && checkpointBudget >= framingBytes) {
		let remaining = checkpointBudget - framingBytes;
		remaining -= frameBytes(omissionNotice(history.length));
		const selected = new Map<number, AcpPromptBlock[][]>();
		let omittedCount = history.length;
		const candidates = groups.toSorted((a, b) => a.priority - b.priority || b.first - a.first);
		const keep = (group: typeof groups[number], frames: AcpPromptBlock[][]) => {
			selected.set(group.first, frames);
			omittedCount -= frames.length;
			remaining -= frames.reduce((n, f) => n + measureTextBlocksBytes(f), 0);
		};
		// After a tool-only cutover there is no trailing instruction: the original task is still live.
		if (!rawTrailingBlocks.length && groups.at(-1)?.priority === ReplayPriority.Continuation) {
			const last = groups.findLastIndex(g => g.priority === ReplayPriority.Instruction);
			for (let i = last; i >= 0 && groups[i]!.priority === ReplayPriority.Instruction; i--) {
				const g = groups[i]!;
				if (g.bytes > remaining) throw contextTooLarge(historyBytes + framingBytes + trailingBytes, maxReplayBytes);
				keep(g, g.frames);
			}
		}
		// Preserve the active calls and all result labels together, even when multiple results overflow.
		for (const g of candidates) {
			if (g.priority === ReplayPriority.PastExchange || selected.has(g.first)) continue;
			if (g.bytes <= remaining) {
				keep(g, g.frames);
			} else if (g.priority === ReplayPriority.Continuation) {
				const results = g.frames.flatMap((frame, index) => {
					if (history[g.first + index]!.role !== "toolResult") return [];
					const body = frame.slice(1, -1);
					return [{ index, body, bytes: measureTextBlocksBytes(body) }];
				});
				const available = remaining - g.bytes + results.reduce((n, result) => n + result.bytes, 0);
				if (available <= 0) {
					if (!rawTrailingBlocks.length) throw contextTooLarge(historyBytes + framingBytes + trailingBytes, maxReplayBytes);
					continue;
				}
				omittedBytes += fitResultBodies(results, available);
				const frames = [...g.frames];
				for (const { index, body } of results) {
					const frame = frames[index]!;
					frames[index] = [frame[0]!, ...body, frame.at(-1)!];
				}
				keep(g, frames);
			}
		}
		for (const g of candidates) {
			if (selected.has(g.first)) continue;
			if (g.bytes <= remaining) {
				keep(g, g.frames);
				continue;
			}
			const last = g.frames.at(-1)!;
			const body = last.slice(1, -1);
			const available = remaining - (g.bytes - measureTextBlocksBytes(body));
			if (g.priority === ReplayPriority.PastExchange || g.priority === ReplayPriority.Continuation || available <= 0 || !body.length) continue;
			const bounded = boundTextBlocksToBudget(body, available);
			if (measureTextBlocksBytes(bounded.blocks) > available) continue;
			omittedBytes += bounded.omittedBytes;
			keep(g, [...g.frames.slice(0, -1), [last[0]!, ...bounded.blocks, last.at(-1)!]]);
		}
		omittedBytes += groups.reduce((n, g) => n + (selected.has(g.first) ? 0 : g.bytes), 0);

		blocks.push({ type: "text", text: CHECKPOINT_HEADER });
		if (omittedCount && checkpointBudget >= framingBytes + frameBytes(omissionNotice(omittedCount))) {
			blocks.push({ type: "text", text: omissionNotice(omittedCount) });
		}
		for (const group of groups) for (const frame of selected.get(group.first) ?? []) blocks.push(...frame);
		blocks.push({ type: "text", text: footerText });
	} else {
		if (!rawTrailingBlocks.length && history.length) throw contextTooLarge(historyBytes + framingBytes + trailingBytes, maxReplayBytes);
		omittedBytes += historyBytes;
	}

	blocks.push(...trailing);
	const coalesced = coalescePromptBlocks(blocks);

	return {
		blocks: coalesced,
		totalBytes: measureTextBlocksBytes(coalesced),
		omittedBytes,
	};
}

function toolResultFrame(toolResult: ToolResultMessage, detached: boolean): {
	mcp: McpToolOutput;
	frame?: { header: string; body: AcpPromptBlock[] };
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
	if (!detached && !steerWhole && imageBlocks.length === 0) {
		return {
			mcp: {
				content: textBlocks.length > 0 ? textBlocks : [{ type: "text", text: "" }],
				...(isError ? { isError: true } : {}),
			},
		};
	}

	const errorAttr = isError ? ' error="true"' : "";
	const tagHeader = `<tool_result id=${JSON.stringify(toolResult.toolCallId)} name=${JSON.stringify(toolResult.toolName)}${errorAttr}>`;
	const referenceStub: McpContent = {
		type: "text",
		text: `[${steerWhole ? "Full output" : "Images"} delivered in the matching ${tagHeader} prompt block]`,
	};

	const header = detached
		? `The previous turn was cancelled before the tool transport deadline. This is the actual result; do not repeat the completed call.\n${tagHeader}`
		: tagHeader;
	const body = detached || steerWhole ? contentToPromptBlocks(toolResult.content) : imageBlocks;

	return {
		mcp: {
			content: steerWhole ? [referenceStub] : [...textBlocks, referenceStub],
			...(isError ? { isError: true } : {}),
		},
		frame: { header, body },
	};
}

export function buildToolContinuation(results: readonly ToolResultMessage[], input: readonly Message[], detached = false) {
	const replies = new Map<string, McpToolOutput>();
	const frames = results.flatMap(result => {
		const { mcp, frame } = toolResultFrame(result, detached);
		replies.set(result.toolCallId, mcp);
		return frame ? [{ ...frame, bytes: measureTextBlocksBytes(frame.body) }] : [];
	});
	const footer = "</tool_result>";
	const steering = coalescePromptBlocks(input.flatMap(msg => contentToPromptBlocks(msg.content)));
	assertPromptBudget(steering);
	// Images are mandatory and break text runs even when all result text is omitted.
	const envelope = frames.flatMap(({ header, body }): AcpPromptBlock[] => [
		{ type: "text", text: header }, ...body.filter(block => block.type === "image"), { type: "text", text: footer },
	]);
	const required = measureTextBlocksBytes([...envelope, ...steering], true);
	if (required > DEFAULT_MAX_REPLAY_BYTES) throw contextTooLarge(required, DEFAULT_MAX_REPLAY_BYTES);
	fitResultBodies(frames, DEFAULT_MAX_REPLAY_BYTES - required);
	const prompt: AcpPromptBlock[] = [];
	for (const frame of frames) prompt.push({ type: "text", text: frame.header }, ...frame.body, { type: "text", text: footer });
	return { replies, prompt: coalescePromptBlocks([...prompt, ...steering]) };
}

export function buildToolResultDelivery(result: ToolResultMessage) {
	const { replies, prompt } = buildToolContinuation([result], []);
	return { mcp: replies.get(result.toolCallId)!, prompt };
}

export function buildDetachedToolResultBlocks(result: ToolResultMessage): AcpPromptBlock[] {
	return buildToolContinuation([result], [], true).prompt;
}
