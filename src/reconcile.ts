import { createHash } from "node:crypto";
import type { Message, ToolResultMessage } from "@oh-my-pi/pi-ai";
import type { flattenFallbackMediaBlocks } from "@oh-my-pi/pi-ai/providers/vision-guard";
import type { McpContent, McpToolOutput } from "./mcp-bridge.ts";
import { ContextOverflowError, canonicalJson, isPlainObject } from "./utils.ts";

export const PROVIDER_PAYLOAD_TYPE = "ompAntigravityAcp";

let matchHostShake: ((original: string, candidate: string) => boolean) | undefined;

/** The installed OMP owns the grammar. Never override a negative answer with legacy heuristics. */
export function setShakeMatcher(matcher: (original: string, candidate: string) => boolean): void {
	matchHostShake = matcher;
}

/**
 * Tool outputs above 8 KiB (or containing media) are steered via an ACP prompt block
 * because `agy`'s MCP response path truncates large outputs and drops binary blocks.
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
	forkMessageId?: string;
}

export type AcpPromptBlock =
	| { type: "text"; text: string }
	| { type: "image"; data: string; mimeType: string }
	| { type: "audio"; data: string; mimeType: string };

export interface PromptMedia {
	image: boolean;
	audio: boolean;
}

const DEFAULT_MEDIA: PromptMedia = { image: true, audio: false };
let mediaGuard: { flatten: typeof flattenFallbackMediaBlocks; imagePlaceholder: string } | undefined;

export function setMediaFlattener(flatten: typeof flattenFallbackMediaBlocks, imagePlaceholder: string): void {
	mediaGuard = { flatten, imagePlaceholder };
}

type NormalizedPart =
	| { type: "text"; text: string }
	| { type: "thinking"; value: string }
	| { type: "image"; value: string }
	| { type: "audio" | "video"; value: string }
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
	forkMessageId?: string;
	toolResult?: {
		id: string;
		name: string;
		isError: boolean;
		textBytes?: number;
		textSha256?: string;
	};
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
			prefixLength?: number;
			forkMessageId?: string;
			accountHash?: string;
			ownerSessionId?: string;
			hasIntermediateTurns?: boolean;
			detachedToolResults?: ToolResultMessage[];
			input: Message[];
	  }
	| { kind: "fresh"; replay: Message[] };

const OMITTED_ALL_IMAGES_MARKER = "[image omitted: provider image limit]";
const IMAGE_REMOVED_MARKER = "[image removed]";
const OMITTED_IMAGES_COUNT_RE = /^\[(\d+) images? omitted: provider image limit\]$/;
const OMITTED_UNDECODABLE_IMAGE_RE =
	/^\[image omitted: undecodable (?:image|[a-zA-Z0-9][a-zA-Z0-9!#$&^_.+-]*\/[a-zA-Z0-9][a-zA-Z0-9!#$&^_.+-]*) data \([^\]\r\n]{1,120}\)\]$/;
const OMITTED_SNAPCOMPACT_MIDDLE_RE =
	/^-{14} snapcompact image middle omitted\n([1-9]\d{0,2}(?:,\d{3})*|[1-9]\d*) archived image frames? could not be included\.(?: \d+(?:\.\d+)? (?:B|KB|KiB|MB|MiB|GB|GiB) of base64 exceeded the per-request snapcompact payload budget\.)? The compacted summary and visible text edges remain available\.\n-{14}$/;
const WHOLE_SHAKEN_LINE_RE = /^\[shaken ~\d+ tokens(?: — recover: [^\]]+ \(region \d+\))?\]\r?$/;
const COMPACTED_FOOTER_RE = /^\[… \d+ lines? compacted \(~\d+ tokens\)(?: — recover: [^\]]+ \(region \d+\))?\]\r?$/;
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
	const nonEmptyLines = text.split("\n").filter(line => line.length > 0);
	if (nonEmptyLines.length === 0) return false;
	if (nonEmptyLines.length === 1 && WHOLE_SHAKEN_LINE_RE.test(nonEmptyLines[0]!)) {
		return true;
	}
	return nonEmptyLines.length >= 2 && COMPACTED_FOOTER_RE.test(nonEmptyLines[nonEmptyLines.length - 1]!);
}

function parseOmittedImageCount(text: string): number | undefined {
	const match = OMITTED_IMAGES_COUNT_RE.exec(text);
	if (match) {
		const n = Number(match[1]);
		return Number.isSafeInteger(n) && n > 0 ? n : undefined;
	}
	const snapMatch = OMITTED_SNAPCOMPACT_MIDDLE_RE.exec(text);
	if (snapMatch) {
		const n = Number(snapMatch[1]!.replaceAll(",", ""));
		return Number.isSafeInteger(n) && n > 0 ? n : undefined;
	}
	if (OMITTED_UNDECODABLE_IMAGE_RE.test(text)) return 1;
	return undefined;
}

function isWholeProseShakenMatch(recorded: string, candidate: string): boolean {
	if (!candidate) return false;
	const nonEmptyLines = candidate.split("\n").filter(line => line.length > 0);
	if (nonEmptyLines.length === 0) return false;
	if (nonEmptyLines.length === 1 && WHOLE_SHAKEN_LINE_RE.test(nonEmptyLines[0]!)) {
		return true;
	}
	if (nonEmptyLines.length < 2 || !COMPACTED_FOOTER_RE.test(nonEmptyLines[nonEmptyLines.length - 1]!)) {
		return false;
	}
	const recLines = recorded.split("\n");
	let recIdx = 0;
	for (let i = 0; i < nonEmptyLines.length - 1; i++) {
		const target = nonEmptyLines[i]!;
		while (recIdx < recLines.length && recLines[recIdx] !== target) {
			recIdx++;
		}
		if (recIdx >= recLines.length) return false;
		recIdx++;
	}
	return true;
}

// OMP rewrites short wire aliases (`$$SEC14$$`) to persistent 12-char keyed placeholders
// (`$$JWT_6QL9DDIMM8CL:M$$` or `$$ABCD1234EFGH(:U|L|C|M)?$$`) between provider emit
// and persisted transcript replay. Normalize only those exact forms to a sentinel
// via a callback (avoiding JS `$$` replacement-string escaping) so ordinary LaTeX,
// numeric tokens (`$$2025$$`), literal `$SEC$`, and non-SEC wire refs stay distinct.
const OMP_SECRET_PLACEHOLDER_RE =
	/\$\$(?:SEC[1-9][0-9]*|(?:[A-Z0-9]{1,32}_)?(?!(?:IMG|VID|AUD|ATT|MDL)[1-9][0-9]*\$\$)(?![0-9]{12}\$\$)[A-Z0-9]{12}(?::[ULCM])?)\$\$/g;
const OMP_SECRET_CANONICAL_MARKER = "\u0000OMP_SECRET_PLACEHOLDER\u0000";

function normalizeSecretPlaceholders(text: string): string {
	return text.includes("$$") ? text.replace(OMP_SECRET_PLACEHOLDER_RE, () => OMP_SECRET_CANONICAL_MARKER) : text;
}

function normalizeSecretPlaceholdersInValue(value: unknown): unknown {
	if (typeof value === "string") return normalizeSecretPlaceholders(value);
	if (Array.isArray(value)) return value.map(normalizeSecretPlaceholdersInValue);
	if (isPlainObject(value)) {
		const out: Record<string, unknown> = {};
		for (const [k, v] of Object.entries(value)) {
			Object.defineProperty(out, k, {
				value: normalizeSecretPlaceholdersInValue(v),
				enumerable: true,
				writable: true,
				configurable: true,
			});
		}
		return out;
	}
	return value;
}

export function isTextElisionMatch(original: string, candidate: string): boolean {
	return original === candidate || matchHostShake?.(original, candidate) === true;
}

export function isUserOrDeveloperMessage(msg: Message): boolean {
	return msg.role === "user" || (msg.role as string) === "developer";
}

function normalizeMessageForDigest(msg: Message): Record<string, unknown> {
	const content =
		typeof msg.content === "string"
			? [{ type: "text", text: normalizeSecretPlaceholders(msg.content) }]
			: Array.isArray(msg.content)
				? msg.content.flatMap<Record<string, unknown>>(block => {
						if (!isPlainObject(block)) return [];
						switch (block.type) {
							case "text":
								return typeof block.text === "string"
									? [{ type: "text", text: normalizeSecretPlaceholders(block.text) }]
									: [];
							case "image":
								return typeof block.data === "string" && typeof block.mimeType === "string"
									? [{ type: "image", data: block.data, mimeType: block.mimeType }]
									: [];
							case "audio":
							case "video":
								return [mediaFingerprint(block)];
							case "thinking":
								return typeof block.thinking === "string"
									? [{ type: "thinking", thinking: normalizeSecretPlaceholders(block.thinking) }]
									: [];
							case "toolCall":
								return typeof block.id === "string" && typeof block.name === "string"
									? [
											{
												type: "toolCall",
												id: block.id,
												name: block.name,
												arguments: normalizeSecretPlaceholdersInValue(block.arguments ?? {}),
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
			case "audio":
			case "video":
				return [{ type: part.type, value: part.value }];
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

// Fingerprint the source, not its wire preview: distinct clips can share a contact sheet.
function mediaFingerprint(block: { type: "audio" | "video" }) {
	return { type: block.type, value: createHash("sha256").update(canonicalJson(block)).digest("hex") };
}

function hasMedia(msg: Message): boolean {
	return Array.isArray(msg.content) && msg.content.some(block =>
		isPlainObject(block) && (block.type === "image" || block.type === "audio" || block.type === "video"));
}

function extractNormalizedParts(msg: Message): NormalizedPart[] {
	if (typeof msg.content === "string") {
		return [{ type: "text", text: normalizeSecretPlaceholders(msg.content) }];
	}
	if (!Array.isArray(msg.content)) return [];
	const parts: NormalizedPart[] = [];
	for (const block of msg.content) {
		if (!isPlainObject(block)) continue;
		switch (block.type) {
			case "text":
				if (typeof block.text === "string") {
					parts.push({ type: "text", text: normalizeSecretPlaceholders(block.text) });
				}
				break;
			case "thinking":
				if (typeof block.thinking === "string") {
					parts.push({ type: "thinking", value: normalizeSecretPlaceholders(block.thinking) });
				}
				break;
			case "audio":
			case "video":
				parts.push(mediaFingerprint(block));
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
							arguments: normalizeSecretPlaceholdersInValue(args),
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
	const last = parts[parts.length - 1];
	if (
		last?.type === "text" &&
		(last.text === OMITTED_ALL_IMAGES_MARKER || last.text === IMAGE_REMOVED_MARKER) &&
		!parts.some(p => p.type === "image")
	) {
		return { parts: parts.slice(0, -1), omitted: "all" };
	}
	let omitted = 0;
	const filtered: NormalizedPart[] = [];
	for (let i = 0; i < parts.length; i++) {
		const item = parts[i]!;
		if (item.type === "text") {
			const count = parseOmittedImageCount(item.text);
			const isInlineMarker =
				OMITTED_UNDECODABLE_IMAGE_RE.test(item.text) ||
				OMITTED_SNAPCOMPACT_MIDDLE_RE.test(item.text);
			if (count !== undefined && (i === 0 || i === parts.length - 1 || isInlineMarker)) {
				omitted += count;
				continue;
			}
		}
		filtered.push(item);
	}
	return {
		parts: filtered.length === parts.length ? parts : filtered,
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
	if (Array.isArray(recorded) && Array.isArray(candidate)) {
		return recorded.length === candidate.length &&
			recorded.every((item, i) => toolCallArgValueMatch(item, candidate[i], allowTextElision));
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
	options: { allowTextElision: boolean; allowWholeProseShake?: boolean; allowImageOmission: boolean },
): number | undefined {
	const candidateHasNoThinking = !candidate.some(p => p.type === "thinking");
	let idx = 0;
	let omittedImages = 0;
	for (const rec of recorded) {
		const cur = candidate[idx];
		if (rec.type === "text") {
			if (cur?.type !== "text") return undefined;
			if (
				cur.text !== rec.text &&
				(!options.allowTextElision ||
					(!isTextElisionMatch(rec.text, cur.text) &&
						(!options.allowWholeProseShake || !isWholeProseShakenMatch(rec.text, cur.text))))
			) {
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

export function entryMatchesMessage(entry: SyncedMessageEntry, msg: Message): boolean {
	if (entry.role !== msg.role) return false;
	let allowCompactedToolResultText = false;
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
		if (entry.digest === computeTranscriptDigest([msg])) return true;
		// OMP's read-dedup and line-compacting shake (`compactedAt`) rewrite tool result text in-place
		// while preserving `toolName`, `isError`, and any non-text media blocks.
		const compactedToolText = isShakenOrCompactedToolResult(msg);
		if (isSupersededToolResult(msg) || (!entry.parts && !hasMedia(msg) && compactedToolText)) {
			return true;
		}
		if (
			compactedToolText &&
			(msg as ToolResultMessage & { compactedAt?: unknown }).compactedAt !== undefined
		) {
			allowCompactedToolResultText = true;
		}
	}
	if (entry.digest === computeTranscriptDigest([msg])) return true;
	if (!entry.parts) return false;

	const currentParts = extractNormalizedParts(msg);
	const allowTextElision = true;
	const allowWholeProseShake =
		allowCompactedToolResultText ||
		("shakeRewriteAt" in msg && typeof (msg as { shakeRewriteAt?: unknown }).shakeRewriteAt === "number");
	if (matchParts(currentParts, entry.parts, { allowTextElision, allowWholeProseShake, allowImageOmission: false }) === 0) {
		return true;
	}
	if (!entry.parts.some(p => p.type === "image")) return false;

	const recordedStripped = stripImageOmissionMarkers(entry.parts);
	const currentStripped = stripImageOmissionMarkers(currentParts);
	const newlyOmitted = matchParts(currentStripped.parts, recordedStripped.parts, {
		allowTextElision,
		allowWholeProseShake,
		allowImageOmission: true,
	});
	if (newlyOmitted === undefined || newlyOmitted === 0) return false;
	if (currentStripped.omitted === "all") {
		return !currentStripped.parts.some(p => p.type === "image");
	}
	// OMP `/drop-images` (`shake("images")`) strips all image blocks without inserting ANY omission marker
	// (`omitted === 0`) whenever sibling text blocks remain on the message (and stamps `shakeRewriteAt`).
	if (
		"shakeRewriteAt" in msg &&
		typeof (msg as { shakeRewriteAt?: unknown }).shakeRewriteAt === "number" &&
		currentStripped.omitted === 0 &&
		recordedStripped.omitted === 0 &&
		!currentStripped.parts.some(p => p.type === "image")
	) {
		return true;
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
		...(typeof payload.forkMessageId === "string" && payload.forkMessageId.length > 0
			? { forkMessageId: payload.forkMessageId }
			: {}),
	};
}

export function extractToolResultPlainText(msg: ToolResultMessage): string {
	return contentToPromptBlocks(msg.content)
		.filter((block): block is Extract<AcpPromptBlock, { type: "text" }> => block.type === "text")
		.map(block => block.text)
		.join("\n");
}

export function snapshotSyncedHistory(
	messages: readonly Message[],
	pendingToolCallIds: readonly string[] = [],
	resumable = true,
	trailingForkMessageId?: string,
): SyncedHistoryState {
	const transcript = createHash("sha256");
	const structure = resumable ? createHash("sha256") : undefined;
	const entries: SyncedMessageEntry[] = messages.map((msg, index) => {
		const parts = msg.role !== "toolResult" || hasMedia(msg) ? extractNormalizedParts(msg) : undefined;
		const line = canonicalJson(normalizeMessageForDigest(msg)) + "\n";
		transcript.update(line);
		structure?.update(canonicalJson(normalizeMessageForStructuralDigest(msg, parts)) + "\n");
		const toolPlainText = msg.role === "toolResult" ? extractToolResultPlainText(msg) : undefined;
		const hasToolCall = parts?.some(p => p.type === "toolCall") ?? false;
		// Only stamp `forkMessageId` on the newly completed turn-end message (`trailingForkMessageId`).
		// Prior entries inherit trusted anchors exclusively via `#preserveToolBaselines` from an
		// authoritative parent ledger — never from untrusted caller payloads or collapsed cold replays.
		const forkMessageId =
			msg.role === "assistant" && !hasToolCall && index === messages.length - 1 && trailingForkMessageId
				? trailingForkMessageId
				: undefined;
		return {
			digest: createHash("sha256").update(line).digest("hex"),
			role: msg.role,
			...(parts ? { parts } : {}),
			...(forkMessageId ? { forkMessageId } : {}),
			...(msg.role === "toolResult"
				? {
						toolResult: {
							id: msg.toolCallId,
							name: msg.toolName,
							isError: Boolean(msg.isError),
							textBytes: Buffer.byteLength(toolPlainText!, "utf8"),
							textSha256: createHash("sha256").update(toolPlainText!).digest("hex"),
						},
					}
				: {}),
		};
	});
	return { entries, pendingToolCallIds, digest: transcript.digest("hex"), structureDigest: structure?.digest("hex") };
}

export interface ReconcileConversationOptions {
	allowTrailingToolResults?: boolean;
	allowPartialTrailingToolResults?: boolean;
	allowDetachedToolContinuation?: boolean;
	isAnchorUsable?: (candidate: {
		conversationId: string;
		digest: string;
		forkMessageId?: string;
		prefix: readonly Message[];
		accountHash?: string;
		ownerSessionId?: string;
		hasDetachedToolResults: boolean;
		hasIntermediateTurns: boolean;
	}) => boolean;
	onFallback?: (reason: string) => void;
}

export function reconcileConversation(
	messages: readonly Message[],
	synced: SyncedHistoryState | undefined,
	lookupSynced?: (
		conversationId: string,
		digest: string,
		forkMessageId?: string,
		prefixLength?: number,
	) => SyncedHistoryState | undefined,
	options?: ReconcileConversationOptions,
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

	const strictLastResponse = messages.findLastIndex(msg =>
		options?.allowTrailingToolResults ||
		options?.allowPartialTrailingToolResults ||
		options?.allowDetachedToolContinuation
			? !isUserOrDeveloperMessage(msg) && msg.role !== "toolResult"
			: !isUserOrDeveloperMessage(msg),
	);
	if (strictLastResponse >= 0 && strictLastResponse === messages.length - 1) {
		const trailingPayload = readAgyProviderPayload(messages[strictLastResponse]!);
		if (trailingPayload) {
			options?.onFallback?.(`empty_tail(lastResponse=n${strictLastResponse},msgs=n${messages.length})`);
			return { kind: "fresh", replay: [...messages] };
		}
	}

	let firstFailureReason: string | undefined;
	const recordFailure = (reason: string) => {
		if (!firstFailureReason) firstFailureReason = reason;
	};

	// Scan backward across assistant messages to locate the latest matching AgyProviderPayload anchor.
	// This recovers native ACP sessions across `/btw` follow-ups, `branchFromBtw`, temporary
	// `modelFallback` turns on foreign providers, mid-stream `streamMessage` projections,
	// `/tree` tool-boundary rewinds, and cross-restart interrupted tool continuations.
	let seenLaterAssistant = false;
	for (let idx = messages.length - 1; idx >= 0; idx--) {
		const candidateMsg = messages[idx]!;
		if (isUserOrDeveloperMessage(candidateMsg) || candidateMsg.role === "toolResult") {
			continue;
		}
		const payload = readAgyProviderPayload(candidateMsg);
		if (!payload) {
			seenLaterAssistant = true;
			continue;
		}
		if (idx + 1 >= messages.length) {
			recordFailure(`empty_tail(lastResponse=n${idx},msgs=n${messages.length})`);
			seenLaterAssistant = true;
			continue;
		}

		const tail = messages.slice(idx + 1);
		const expectedIds = new Set<string>();
		if (candidateMsg.role === "assistant" && Array.isArray(candidateMsg.content)) {
			for (const block of candidateMsg.content) {
				if (block.type === "toolCall" && typeof block.id === "string") expectedIds.add(block.id);
			}
		}

		const leadingToolResults: ToolResultMessage[] = [];
		const seenIds = new Set<string>();
		let tailValid = true;
		let scanPos = 0;
		while (scanPos < tail.length && tail[scanPos]!.role === "toolResult") {
			const tr = tail[scanPos]! as ToolResultMessage;
			if (!expectedIds.has(tr.toolCallId) || seenIds.has(tr.toolCallId)) {
				tailValid = false;
				break;
			}
			seenIds.add(tr.toolCallId);
			leadingToolResults.push(tr);
			scanPos++;
		}

		const remainder = tail.slice(scanPos);
		const remainderHasNonUser = remainder.some(m => !isUserOrDeveloperMessage(m));
		let detachedToolResults: ToolResultMessage[] | undefined;
		let hasIntermediateTurns = seenLaterAssistant || remainderHasNonUser;
		let planInput: Message[] = tail;

		if (tailValid) {
			if (!hasIntermediateTurns) {
				if (expectedIds.size > 0) {
					if (options?.allowPartialTrailingToolResults) {
						// Mid-tool fork-only side turn (`:side:` / `aside` / `/btw` / `title-fork`):
						// `0..expectedIds.size` completed toolResults are valid.
						planInput = tail;
					} else if (options?.allowTrailingToolResults && seenIds.size === expectedIds.size) {
						planInput = tail;
					} else if (options?.allowDetachedToolContinuation && seenIds.size === expectedIds.size) {
						detachedToolResults = leadingToolResults;
						planInput = remainder;
					} else {
						tailValid = false;
					}
				}
			} else {
				// Anchor is followed by intermediate turns (e.g. /btw synthetic turn or foreign fallback turn).
				if (
					expectedIds.size > 0 &&
					!options?.allowPartialTrailingToolResults &&
					seenIds.size !== expectedIds.size
				) {
					tailValid = false;
				}
			}
		}

		if (!tailValid) {
			recordFailure(`tail_invalid(expected=n${expectedIds.size},seen=n${seenIds.size},tail=n${tail.length})`);
			seenLaterAssistant = true;
			continue;
		}

		const prefix = messages.slice(0, idx + 1);
		const exactMatch = computeTranscriptDigest(prefix) === payload.digest;
		const trackedSynced = !exactMatch
			? lookupSynced?.(payload.conversationId, payload.digest, payload.forkMessageId, prefix.length)
			: undefined;
		const trackedSyncedMatch =
			trackedSynced !== undefined &&
			prefix.length === trackedSynced.entries.length &&
			trackedSynced.entries.every((entry, i) => entryMatchesMessage(entry, prefix[i]!));
		const structuralMatch =
			!exactMatch &&
			trackedSynced === undefined &&
			payload.structureDigest !== undefined &&
			(!synced || synced.digest !== payload.digest) &&
			prefix.every(msg => {
				if (msg.role === "toolResult") {
					return (
						("prunedAt" in msg && msg.prunedAt !== undefined) ||
						isSupersededToolResult(msg) ||
						(!hasMedia(msg) && isShakenOrCompactedToolResult(msg))
					);
				}
				return !Array.isArray(msg.content) || !msg.content.some(part => part.type === "image");
			}) &&
			computeStructuralTranscriptDigest(prefix) === payload.structureDigest;

		if (exactMatch || trackedSyncedMatch || structuralMatch) {
			const usable = options?.isAnchorUsable
				? options.isAnchorUsable({
						conversationId: payload.conversationId,
						digest: payload.digest,
						forkMessageId: payload.forkMessageId,
						prefix,
						accountHash: payload.accountHash,
						ownerSessionId: payload.ownerSessionId,
						hasDetachedToolResults: Boolean(detachedToolResults?.length),
						hasIntermediateTurns,
					})
				: true;
			if (usable) {
				return {
					kind: "resume_session",
					conversationId: payload.conversationId,
					digest: payload.digest,
					prefixLength: prefix.length,
					...(payload.forkMessageId ? { forkMessageId: payload.forkMessageId } : {}),
					...(payload.accountHash ? { accountHash: payload.accountHash } : {}),
					...(payload.ownerSessionId ? { ownerSessionId: payload.ownerSessionId } : {}),
					...(hasIntermediateTurns ? { hasIntermediateTurns: true } : {}),
					...(detachedToolResults?.length ? { detachedToolResults } : {}),
					input: planInput,
				};
			}
			recordFailure(`anchor_unusable(idx=n${idx},prefix=n${prefix.length})`);
		} else {
			if (trackedSynced === undefined) {
				recordFailure(`no_tracked_synced(prefix=n${prefix.length})`);
			} else if (prefix.length !== trackedSynced.entries.length) {
				recordFailure(`prefix_len_mismatch(prefix=n${prefix.length},synced=n${trackedSynced.entries.length})`);
			} else {
				const mismatchIdx = trackedSynced.entries.findIndex((entry, i) => !entryMatchesMessage(entry, prefix[i]!));
				const entry = mismatchIdx >= 0 ? trackedSynced.entries[mismatchIdx] : undefined;
				const cur = mismatchIdx >= 0 ? prefix[mismatchIdx] : undefined;
				const toolDetail =
					cur?.role === "toolResult"
						? `,idMatch=${entry?.toolResult?.id === cur.toolCallId},shaken=${isShakenOrCompactedToolResult(cur)},hasMedia=${hasMedia(cur)}`
						: "";
				recordFailure(
					`entry_mismatch(idx=n${mismatchIdx},prefix=n${prefix.length},recRole=${entry?.role ?? "none"},curRole=${cur?.role ?? "none"},recParts=n${entry?.parts?.length ?? 0}${toolDetail})`,
				);
			}
		}

		seenLaterAssistant = true;
	}

	if (options?.onFallback) {
		if (firstFailureReason) {
			options.onFallback(firstFailureReason);
		} else {
			const lastRole = strictLastResponse >= 0 ? messages[strictLastResponse]!.role : "none";
			options.onFallback(`no_payload(lastResponse=n${strictLastResponse},msgs=n${messages.length},lastRole=${lastRole})`);
		}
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

export function contentToPromptBlocks(content: Message["content"], media = DEFAULT_MEDIA): AcpPromptBlock[] {
	return renderContent(content, media, false);
}

function renderContent(content: Message["content"], media: PromptMedia, replay: boolean): AcpPromptBlock[] {
	if (typeof content === "string") return [{ type: "text", text: content }];
	if (!Array.isArray(content)) return [];
	const blocks: AcpPromptBlock[] = [];
	for (const item of content) {
		if (!isPlainObject(item)) continue;
		if (item.type === "toolCall" && replay && typeof item.id === "string" && typeof item.name === "string") {
			blocks.push({
				type: "text",
				text: `<tool_call id=${JSON.stringify(item.id)} name=${JSON.stringify(item.name)}>${canonicalJson(item.arguments ?? {})}</tool_call>`,
			});
		} else if (item.type === "text" && typeof item.text === "string") {
			blocks.push({ type: "text", text: item.text });
		} else if (item.type === "image" && !media.image) {
			if (!mediaGuard) throw new Error("OMP media guard is not installed");
			blocks.push({ type: "text", text: mediaGuard.imagePlaceholder });
		} else if (item.type === "video" || (item.type === "audio" && !media.audio)) {
			if (!mediaGuard) throw new Error("OMP media guard is not installed");
			// ACP has no video block. Only offer OMP a preview when we can actually transmit it.
			const source = item.type === "video" && !media.image ? { ...item, preview: undefined } : item;
			for (const block of mediaGuard.flatten([source])) {
				blocks.push(block.type === "text" ? { type: "text", text: block.text }
					: { type: "image", data: block.data, mimeType: block.mimeType });
			}
		} else if (item.type === "image" || item.type === "audio") {
			if (typeof item.data !== "string" || typeof item.mimeType !== "string") {
				throw new Error(`Invalid ${item.type} block: expected data and mimeType`);
			}
			blocks.push({ type: item.type, data: item.data, mimeType: item.mimeType });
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

function renderReplayMessageBlocks(msg: Message, media: PromptMedia): AcpPromptBlock[] {
	const tag = msg.role === "toolResult" ? "tool_result" : msg.role;
	const attrs =
		msg.role === "toolResult"
			? ` id=${JSON.stringify(msg.toolCallId)} name=${JSON.stringify(msg.toolName)} error=${Boolean(msg.isError)}`
			: "";
	return [
		{ type: "text", text: `<${tag}${attrs}>` },
		...renderContent(msg.content, media, true),
		{ type: "text", text: `</${tag}>` },
	];
}

export function messageToPromptBlocks(
	msg: Message,
	media: PromptMedia = { image: true, audio: false },
): AcpPromptBlock[] {
	if (msg.role === "toolResult") {
		return coalescePromptBlocks(renderReplayMessageBlocks(msg, media));
	}
	return contentToPromptBlocks(msg.content, media);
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

function contextTooLarge(bytes: number, limit: number): ContextOverflowError {
	return new ContextOverflowError(`ACP context too large: ${bytes} UTF-8 bytes exceed the ${limit}-byte prompt budget (prompt is too long). Reduce the context in OMP before retrying.`);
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
	{ requireFullHistory = false, media = DEFAULT_MEDIA }: { requireFullHistory?: boolean; media?: PromptMedia } = {},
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
		rawTrailingBlocks.push(...contentToPromptBlocks(msg.content, media));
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
		const frames = [renderReplayMessageBlocks(msg, media)];
		while (calls.size && i + 1 < history.length) {
			const result = history[i + 1]!;
			if (result.role !== "toolResult" || !calls.delete(result.toolCallId)) break;
			frames.push(renderReplayMessageBlocks(result, media));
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

function toolResultFrame(toolResult: ToolResultMessage, detached: boolean, media: PromptMedia): {
	mcp: McpToolOutput;
	frame?: { header: string; body: AcpPromptBlock[] };
} {
	const content = contentToPromptBlocks(toolResult.content, media);
	const textBlocks = content.filter(block => block.type === "text");
	const mediaBlocks = content.filter(block => block.type !== "text");
	const textBytes = textBlocks.reduce((bytes, block) => bytes + Buffer.byteLength(block.text), 0);
	const isError = Boolean(toolResult.isError);
	const steerWhole = textBytes > MCP_INLINE_TOOL_RESULT_BYTES;
	if (!detached && !steerWhole && mediaBlocks.length === 0) {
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
		text: `[${steerWhole ? "Full output" : "Media"} delivered in the matching ${tagHeader} prompt block]`,
	};

	const header = detached
		? `The previous turn was cancelled before the tool transport deadline. This is the actual result; do not repeat the completed call.\n${tagHeader}`
		: tagHeader;
	const body = detached || steerWhole ? content : mediaBlocks;

	return {
		mcp: {
			content: steerWhole ? [referenceStub] : [...textBlocks, referenceStub],
			...(isError ? { isError: true } : {}),
		},
		frame: { header, body },
	};
}

export function buildToolContinuation(
	results: readonly ToolResultMessage[], input: readonly Message[], detached = false, media = DEFAULT_MEDIA,
) {
	const replies = new Map<string, McpToolOutput>();
	const frames = results.flatMap(result => {
		const { mcp, frame } = toolResultFrame(result, detached, media);
		replies.set(result.toolCallId, mcp);
		return frame ? [{ ...frame, bytes: measureTextBlocksBytes(frame.body) }] : [];
	});
	const footer = "</tool_result>";
	const steering = coalescePromptBlocks(input.flatMap(msg => contentToPromptBlocks(msg.content, media)));
	assertPromptBudget(steering);
	// Binary media are mandatory and break text runs even when all result text is omitted.
	const envelope = frames.flatMap(({ header, body }): AcpPromptBlock[] => [
		{ type: "text", text: header }, ...body.filter(block => block.type !== "text"), { type: "text", text: footer },
	]);
	const required = measureTextBlocksBytes([...envelope, ...steering], true);
	if (required > DEFAULT_MAX_REPLAY_BYTES) throw contextTooLarge(required, DEFAULT_MAX_REPLAY_BYTES);
	fitResultBodies(frames, DEFAULT_MAX_REPLAY_BYTES - required);
	const prompt: AcpPromptBlock[] = [];
	for (const frame of frames) prompt.push({ type: "text", text: frame.header }, ...frame.body, { type: "text", text: footer });
	return { replies, prompt: coalescePromptBlocks([...prompt, ...steering]) };
}

export function buildToolResultDelivery(result: ToolResultMessage, media = DEFAULT_MEDIA) {
	const { replies, prompt } = buildToolContinuation([result], [], false, media);
	return { mcp: replies.get(result.toolCallId)!, prompt };
}

export function buildDetachedToolResultBlocks(result: ToolResultMessage, media = DEFAULT_MEDIA): AcpPromptBlock[] {
	return buildToolContinuation([result], [], true, media).prompt;
}
