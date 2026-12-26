import { Database } from "bun:sqlite";
import { createHash, randomUUID } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { Message, ToolResultMessage } from "@oh-my-pi/pi-ai";
import { extractToolResultPlainText, type SyncedHistoryState, type SyncedMessageEntry } from "./reconcile.ts";
import { isPlainObject } from "./utils.ts";

/**
 * Minimum cumulative UTF-8 byte reduction across historical tool results before
 * performing a Copy-on-Write SQLite trajectory compaction. Avoids churning
 * session IDs and prompt caches for tiny single-line edits while firing reliably
 * whenever OMP's `shake` / tool-result pruning reclaims meaningful context.
 */
export const MIN_DB_SHAKE_SAVED_BYTES = 16 * 1024;

// Antigravity CLI trajectory `steps.step_type` protobuf enum values (unsigned user/tool inputs).
// Model response steps (`step_type = 15`) carry server thought signatures and are NEVER modified.
const STEP_TYPE_USER_INPUT = 14;
const STEP_TYPE_MCP_TOOL = 132;
const UUID_BYTE_LENGTH = 36;
const MAX_VARINT_BYTES = 10;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MAX_PERSISTED_SYNCED_LEDGERS = 64;
const MAX_PERSISTED_TOMBSTONES = 1024;
const SYNCED_LEDGER_DIR_NAME = "omp-synced-ledgers";

export type PersistedSyncedLedger =
	| {
			version: 1;
			conversationId: string;
			state: "committed" | "parked";
			digest: string;
			synced: SyncedHistoryState;
	  }
	| {
			version: 1;
			conversationId: string;
			state: "inflight" | "dirty";
	  };
const TOOL_RESULT_OPEN_TAG_RE = /<tool_result id="((?:\\.|[^"\\])*)" name="((?:\\.|[^"\\])*)"(?: error="(?:true|false)")?>/g;
const TOOL_RESULT_CLOSE_TAG = "</tool_result>";

export interface ShakenToolReplacement {
	toolCallId: string;
	toolName: string;
	isError: boolean;
	originalTextSha256: string;
	originalTextBytes: number;
	currentText: string;
	currentTextBytes: number;
}

export function sha256Hex(input: string | Uint8Array): string {
	return createHash("sha256").update(input).digest("hex");
}

export function resolveConversationDbPath(geminiDir: string, conversationId: string): string | undefined {
	if (!geminiDir || !UUID_RE.test(conversationId)) return undefined;
	for (const subdir of ["antigravity-cli", "antigravity"]) {
		const candidate = path.join(geminiDir, subdir, "conversations", `${conversationId}.db`);
		if (existsSync(candidate)) return candidate;
	}
	return undefined;
}

export function removeConversationDb(geminiDir: string, conversationId: string): void {
	removePersistedSyncedLedger(geminiDir, conversationId);
	const dbPath = resolveConversationDbPath(geminiDir, conversationId);
	if (!dbPath) return;
	for (const suffix of ["", "-wal", "-shm"]) {
		try {
			rmSync(`${dbPath}${suffix}`, { force: true });
		} catch {
			// Best-effort cleanup of abandoned COW clone.
		}
	}
}

function resolveSyncedLedgerPathForExistingDb(geminiDir: string, conversationId: string): string | undefined {
	const dbPath = resolveConversationDbPath(geminiDir, conversationId);
	if (!dbPath) return undefined;
	return path.join(path.dirname(path.dirname(dbPath)), SYNCED_LEDGER_DIR_NAME, `${conversationId}.json`);
}

export function removePersistedSyncedLedger(geminiDir: string, conversationId: string): void {
	if (!geminiDir || !UUID_RE.test(conversationId)) return;
	for (const subdir of ["antigravity-cli", "antigravity"]) {
		const candidate = path.join(geminiDir, subdir, SYNCED_LEDGER_DIR_NAME, `${conversationId}.json`);
		try {
			rmSync(candidate, { force: true });
		} catch {
			// Best-effort cleanup.
		}
	}
}

function writePersistedLedgerAtomically(
	geminiDir: string,
	conversationId: string,
	payload: PersistedSyncedLedger,
): void {
	const filePath = resolveSyncedLedgerPathForExistingDb(geminiDir, conversationId);
	if (!filePath) return;
	const dir = path.dirname(filePath);
	const tmpPath = `${filePath}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`;
	try {
		mkdirSync(dir, { recursive: true, mode: 0o700 });
		writeFileSync(tmpPath, JSON.stringify(payload), { encoding: "utf8", mode: 0o600 });
		try {
			chmodSync(tmpPath, 0o600);
		} catch {
			// Ignore chmod failures on filesystems without POSIX permissions.
		}
		renameSync(tmpPath, filePath);
	} catch {
		try {
			rmSync(tmpPath, { force: true });
		} catch {
			// Ignore temp cleanup failure.
		}
		if (payload.state === "inflight" || payload.state === "dirty") {
			try {
				rmSync(filePath, { force: true });
			} catch {
				// Never leave a stale committed ledger behind on invalidation failure.
			}
		}
		return;
	}

	try {
		const files = readdirSync(dir).filter(name => name.endsWith(".json"));
		if (files.length <= MAX_PERSISTED_SYNCED_LEDGERS) return;
		const snapshotEntries: Array<{ full: string; mtimeMs: number }> = [];
		const tombstoneEntries: Array<{ full: string; mtimeMs: number }> = [];
		for (const name of files) {
			const full = path.join(dir, name);
			try {
				const st = statSync(full);
				// Tombstones (`{"version":1,"conversationId":"...","state":"dirty"}`) are < 160 bytes; never evict them under the 64-snapshot cap.
				if (st.size < 256) {
					const raw = readFileSync(full, "utf8");
					if (raw.includes('"state":"inflight"') || raw.includes('"state":"dirty"')) {
						tombstoneEntries.push({ full, mtimeMs: st.mtimeMs });
						continue;
					}
				}
				snapshotEntries.push({ full, mtimeMs: st.mtimeMs });
			} catch {
				// Ignore concurrent removal.
			}
		}
		if (snapshotEntries.length > MAX_PERSISTED_SYNCED_LEDGERS) {
			snapshotEntries.sort((a, b) => a.mtimeMs - b.mtimeMs);
			const excess = snapshotEntries.length - MAX_PERSISTED_SYNCED_LEDGERS;
			for (let i = 0; i < excess; i++) {
				try {
					rmSync(snapshotEntries[i]!.full, { force: true });
				} catch {
					// Best-effort eviction.
				}
			}
		}
		if (tombstoneEntries.length > MAX_PERSISTED_TOMBSTONES) {
			tombstoneEntries.sort((a, b) => a.mtimeMs - b.mtimeMs);
			const excess = tombstoneEntries.length - MAX_PERSISTED_TOMBSTONES;
			for (let i = 0; i < excess; i++) {
				try {
					rmSync(tombstoneEntries[i]!.full, { force: true });
				} catch {
					// Best-effort eviction.
				}
			}
		}
	} catch {
		// Ignore directory pruning errors.
	}
}

export function savePersistedLedgerState(
	geminiDir: string,
	conversationId: string,
	state: "inflight" | "dirty",
): void {
	writePersistedLedgerAtomically(geminiDir, conversationId, {
		version: 1,
		conversationId,
		state,
	});
}

export function savePersistedSyncedLedger(
	geminiDir: string,
	conversationId: string,
	state: "committed" | "parked",
	digest: string,
	synced: SyncedHistoryState,
): void {
	if (!digest || synced.digest !== digest) return;
	writePersistedLedgerAtomically(geminiDir, conversationId, {
		version: 1,
		conversationId,
		state,
		digest,
		synced,
	});
}

function isValidPersistedPart(part: unknown): boolean {
	if (!isPlainObject(part) || typeof part.type !== "string") return false;
	switch (part.type) {
		case "text":
			return typeof part.text === "string";
		case "thinking":
		case "image":
		case "audio":
		case "video":
			return typeof part.value === "string";
		case "toolCall":
			return typeof part.id === "string" && typeof part.name === "string" && typeof part.value === "string";
		default:
			return false;
	}
}

function isValidSyncedEntry(entry: unknown): entry is SyncedMessageEntry {
	if (!isPlainObject(entry)) return false;
	if (typeof entry.digest !== "string" || typeof entry.role !== "string") return false;
	if (entry.parts !== undefined) {
		if (!Array.isArray(entry.parts) || !entry.parts.every(isValidPersistedPart)) return false;
	}
	if (entry.forkMessageId !== undefined) {
		if (typeof entry.forkMessageId !== "string" || entry.forkMessageId.length === 0) return false;
	}
	if (entry.toolResult !== undefined) {
		const tr = entry.toolResult;
		if (!isPlainObject(tr)) return false;
		if (typeof tr.id !== "string" || typeof tr.name !== "string" || typeof tr.isError !== "boolean") return false;
		if (tr.textBytes !== undefined && (typeof tr.textBytes !== "number" || !Number.isFinite(tr.textBytes))) {
			return false;
		}
		if (tr.textSha256 !== undefined && typeof tr.textSha256 !== "string") return false;
	}
	return true;
}

export function loadPersistedSyncedLedger(
	geminiDir: string,
	conversationId: string,
): PersistedSyncedLedger | undefined {
	const filePath = resolveSyncedLedgerPathForExistingDb(geminiDir, conversationId);
	if (!filePath || !existsSync(filePath)) return undefined;
	try {
		const parsed: unknown = JSON.parse(readFileSync(filePath, "utf8"));
		if (!isPlainObject(parsed) || parsed.version !== 1) return undefined;
		if (parsed.conversationId !== conversationId) return undefined;
		if (parsed.state === "inflight" || parsed.state === "dirty") {
			return { version: 1, conversationId, state: parsed.state };
		}
		if (parsed.state !== "committed" && parsed.state !== "parked") return undefined;
		if (typeof parsed.digest !== "string" || !parsed.digest) return undefined;
		const synced = parsed.synced;
		if (!isPlainObject(synced) || synced.digest !== parsed.digest || !Array.isArray(synced.entries)) {
			return undefined;
		}
		if (!synced.entries.every(isValidSyncedEntry)) return undefined;
		if (!Array.isArray(synced.pendingToolCallIds) || !synced.pendingToolCallIds.every(id => typeof id === "string")) {
			return undefined;
		}
		if (synced.structureDigest !== undefined && typeof synced.structureDigest !== "string") return undefined;
		return parsed as unknown as PersistedSyncedLedger;
	} catch {
		return undefined;
	}
}

export interface ShakenToolSchedule {
	replacements: ShakenToolReplacement[];
	/** Per-originalSha256 positional FIFO schedule (`null` = keep unshaken occurrence intact, `Uint8Array` = replace). */
	inlineFifoBySha256: ReadonlyMap<string, ReadonlyArray<Uint8Array | null>>;
	savedBytes: number;
}

export function collectShakenToolReplacements(
	synced: SyncedHistoryState,
	messages: readonly Message[],
): ShakenToolSchedule {
	const replacements: ShakenToolReplacement[] = [];
	const rawQueues = new Map<string, Array<Uint8Array | null>>();
	const encoder = new TextEncoder();
	let savedBytes = 0;
	const limit = Math.min(synced.entries.length, messages.length);
	for (let i = 0; i < limit; i++) {
		const entry = synced.entries[i]!;
		const msg = messages[i]!;
		const meta = entry.toolResult;
		if (!meta || msg.role !== "toolResult") continue;
		if (meta.textBytes === undefined || !meta.textSha256) continue;
		const currentText = extractToolResultPlainText(msg as ToolResultMessage);
		const currentTextBytes = Buffer.byteLength(currentText, "utf8");
		const currentSha = sha256Hex(currentText);
		let queue = rawQueues.get(meta.textSha256);
		if (!queue) {
			queue = [];
			rawQueues.set(meta.textSha256, queue);
		}
		if (currentTextBytes < meta.textBytes && currentSha !== meta.textSha256) {
			queue.push(encoder.encode(currentText));
			replacements.push({
				toolCallId: meta.id,
				toolName: meta.name,
				isError: meta.isError,
				originalTextSha256: meta.textSha256,
				originalTextBytes: meta.textBytes,
				currentText,
				currentTextBytes,
			});
			savedBytes += meta.textBytes - currentTextBytes;
		} else {
			queue.push(null);
		}
	}
	const inlineFifoBySha256 = new Map<string, ReadonlyArray<Uint8Array | null>>();
	for (const [sha, queue] of rawQueues) {
		if (queue.some(item => item !== null)) {
			inlineFifoBySha256.set(sha, queue);
		}
	}
	return { replacements, inlineFifoBySha256, savedBytes };
}

function encodeVarint(n: number): Uint8Array {
	const out: number[] = [];
	let v = Math.trunc(n);
	if (v < 0 || !Number.isSafeInteger(v)) {
		throw new RangeError(`Invalid protobuf length varint: ${n}`);
	}
	while (v >= 0x80) {
		out.push((v % 0x80) | 0x80);
		v = Math.floor(v / 0x80);
	}
	out.push(v);
	return new Uint8Array(out);
}

/**
 * Decodes a non-negative integer varint up to 53 safe integer bits (tags & byte lengths).
 */
function readSafeUintVarint(buf: Uint8Array, offset: number): { value: number; next: number } | null {
	let result = 0;
	let factor = 1;
	let pos = offset;
	let count = 0;
	while (pos < buf.length && count < MAX_VARINT_BYTES) {
		const b = buf[pos++]!;
		count++;
		const low = b & 0x7f;
		if (count === 10 && b > 0x01) return null;
		const nextResult = result + low * factor;
		if (!Number.isSafeInteger(nextResult)) return null;
		result = nextResult;
		if ((b & 0x80) === 0) return { value: result, next: pos };
		factor *= 128;
	}
	return null;
}

/**
 * Skips any valid 1..10-byte protobuf wire-type-0 varint (including full 64-bit uint64
 * timestamps and 10-byte sign-extended negative int32/int64 values).
 */
function skipWireVarint(buf: Uint8Array, offset: number): number | null {
	let pos = offset;
	let count = 0;
	while (pos < buf.length && count < MAX_VARINT_BYTES) {
		const b = buf[pos++]!;
		count++;
		if (count === 10 && b > 0x01) return null;
		if ((b & 0x80) === 0) return pos;
	}
	return null;
}

/**
 * Rewrite `<tool_result id="..." name="...">...</tool_result>` blocks inside a UTF-8
 * `USER_INPUT` string (`step_type = 14`). Candidate closing `</tool_result>` tags within
 * the block's span are verified against `repl.originalTextSha256` first (falling back to
 * exact byte length when bodies were budget-trimmed), so neither literal `"</tool_result>"`
 * inside source files nor `"</tool_result>"` inside trailing steering instructions can
 * shift the closing boundary.
 */
export function rewriteSteeredToolResultText(
	text: string,
	byToolCallId: ReadonlyMap<string, ShakenToolReplacement>,
): { text: string; changed: boolean } {
	if (!text.includes("<tool_result id=")) return { text, changed: false };
	const openRe = new RegExp(TOOL_RESULT_OPEN_TAG_RE.source, "g");
	let changed = false;
	let cursor = 0;
	const parts: string[] = [];
	let m: RegExpExecArray | null;

	while ((m = openRe.exec(text)) !== null) {
		const openEnd = m.index + m[0].length;
		let parsedId: string;
		try {
			parsedId = JSON.parse(`"${m[1]}"`);
		} catch {
			parsedId = m[1]!;
		}
		const repl = byToolCallId.get(parsedId);
		if (!repl) continue;

		let matchedCloseIdx = -1;
		let searchFrom = openEnd;
		while (searchFrom <= text.length - TOOL_RESULT_CLOSE_TAG.length) {
			const candidateIdx = text.indexOf(TOOL_RESULT_CLOSE_TAG, searchFrom);
			if (candidateIdx === -1) break;
			const trimmedBody = text.slice(openEnd, candidateIdx).replace(/^\n/, "").replace(/\n$/, "");
			if (sha256Hex(trimmedBody) === repl.originalTextSha256) {
				matchedCloseIdx = candidateIdx;
				break;
			}
			searchFrom = candidateIdx + TOOL_RESULT_CLOSE_TAG.length;
		}
		if (matchedCloseIdx < 0) continue;

		const existingBody = text.slice(openEnd, matchedCloseIdx).replace(/^\n/, "").replace(/\n$/, "");
		if (Buffer.byteLength(existingBody, "utf8") <= repl.currentTextBytes) {
			openRe.lastIndex = matchedCloseIdx + TOOL_RESULT_CLOSE_TAG.length;
			continue;
		}

		parts.push(text.slice(cursor, openEnd));
		parts.push(`\n${repl.currentText}\n`);
		cursor = matchedCloseIdx;
		openRe.lastIndex = matchedCloseIdx + TOOL_RESULT_CLOSE_TAG.length;
		changed = true;
	}

	if (!changed) return { text, changed: false };
	parts.push(text.slice(cursor));
	return { text: parts.join(""), changed: true };
}

function isPlainUtf8TextLeaf(buf: Uint8Array, decoded: string): boolean {
	if (Buffer.byteLength(decoded, "utf8") !== buf.length) return false;
	// Reject binary control bytes (NUL, SOH..BS, VT, FF, SO..US) that appear in binary protobuf
	// messages (field 1 tag 0x08/0x0a, varints, fixed64) but not in steered UTF-8 prompt text.
	for (let i = 0; i < buf.length; i++) {
		const b = buf[i]!;
		if (b < 0x20 && b !== 0x09 && b !== 0x0a && b !== 0x0d) return false;
	}
	return true;
}

interface ProtoTransformContext {
	stepType: number;
	uuidPairs: ReadonlyArray<{ from: Uint8Array; to: Uint8Array }>;
	/** Positional FIFO queues per originalTextSha256 (`null` = keep unshaken occurrence, `Uint8Array` = replace). */
	bySha256Queues: Map<string, Array<Uint8Array | null>>;
	byToolCallId: ReadonlyMap<string, ShakenToolReplacement>;
}

/**
 * Schema-free protobuf wire-format walker supporting full 10-byte 64-bit varints:
 * 1. Replaces exact 36-byte UUID wire-type-2 leaves (`cascade_id` / `trajectory_id`) across all steps.
 * 2. Replaces inline MCP tool outputs (`step_type = 132`) matched in FIFO order by exact SHA-256 of leaf bytes.
 * 3. Recurses into nested protobuf messages first; if a wire-type-2 payload parses as a valid protobuf message,
 *    it is NEVER reinterpreted as a UTF-8 text leaf (preventing nested length-prefix corruption).
 * 4. Rewrites steered `<tool_result id=...>` plain-UTF-8 leaves (`step_type = 14`) verified by body SHA-256.
 */
export function transformStepProtoBytes(
	buf: Uint8Array,
	ctx: ProtoTransformContext,
): { out: Uint8Array; uuidChanged: boolean; contentShaken: boolean } | null {
	const chunks: Uint8Array[] = [];
	let pos = 0;
	let uuidChanged = false;
	let contentShaken = false;

	while (pos < buf.length) {
		const tagStart = pos;
		const tag = readSafeUintVarint(buf, pos);
		if (!tag || tag.value === 0 || Math.floor(tag.value / 8) === 0) return null;
		const wire = tag.value & 0x7;
		pos = tag.next;

		if (wire === 0) {
			const nextPos = skipWireVarint(buf, pos);
			if (nextPos === null) return null;
			chunks.push(buf.subarray(tagStart, nextPos));
			pos = nextPos;
		} else if (wire === 1) {
			if (pos + 8 > buf.length) return null;
			chunks.push(buf.subarray(tagStart, pos + 8));
			pos += 8;
		} else if (wire === 5) {
			if (pos + 4 > buf.length) return null;
			chunks.push(buf.subarray(tagStart, pos + 4));
			pos += 4;
		} else if (wire === 2) {
			const len = readSafeUintVarint(buf, pos);
			if (!len || len.value < 0 || len.next + len.value > buf.length) return null;
			const payload = buf.subarray(len.next, len.next + len.value);
			pos = len.next + len.value;

			// 1. Exact 36-byte UUID leaf replacement (same length, safe on all step types)
			if (payload.length === UUID_BYTE_LENGTH) {
				let matchedUuid: Uint8Array | undefined;
				for (const pair of ctx.uuidPairs) {
					if (Buffer.compare(payload, pair.from) === 0) {
						matchedUuid = pair.to;
						break;
					}
				}
				if (matchedUuid) {
					chunks.push(buf.subarray(tagStart, tag.next), encodeVarint(matchedUuid.length), matchedUuid);
					uuidChanged = true;
					continue;
				}
			}

			// 2. Exact SHA-256 positional FIFO leaf match for inline MCP tool outputs (step_type = 132)
			if (ctx.stepType === STEP_TYPE_MCP_TOOL && ctx.bySha256Queues.size > 0 && payload.length > 0) {
				const key = sha256Hex(payload);
				const queue = ctx.bySha256Queues.get(key);
				if (queue && queue.length > 0) {
					const nextAction = queue.shift() ?? null;
					if (queue.length === 0) ctx.bySha256Queues.delete(key);
					if (nextAction !== null && nextAction.length < payload.length) {
						chunks.push(buf.subarray(tagStart, tag.next), encodeVarint(nextAction.length), nextAction);
						contentShaken = true;
						continue;
					}
					chunks.push(buf.subarray(tagStart, pos));
					continue;
				}
			}

			// 3. Always probe nested protobuf structure BEFORE considering plain-text leaf rewriting!
			const payloadBuf = Buffer.from(payload.buffer, payload.byteOffset, payload.byteLength);
			const mayContainUuid = ctx.uuidPairs.some(pair => payloadBuf.includes(pair.from));
			const hasSteeredTag =
				ctx.stepType === STEP_TYPE_USER_INPUT &&
				ctx.byToolCallId.size > 0 &&
				payloadBuf.includes("<tool_result id=");
			const mayContainInlineTool =
				ctx.stepType === STEP_TYPE_MCP_TOOL && ctx.bySha256Queues.size > 0 && payload.length > 0;

			if (mayContainUuid || hasSteeredTag || mayContainInlineTool) {
				const inner = transformStepProtoBytes(payload, ctx);
				if (inner !== null) {
					if (inner.uuidChanged || inner.contentShaken) {
						chunks.push(buf.subarray(tagStart, tag.next), encodeVarint(inner.out.length), inner.out);
						uuidChanged ||= inner.uuidChanged;
						contentShaken ||= inner.contentShaken;
					} else {
						chunks.push(buf.subarray(tagStart, pos));
					}
					continue;
				}
			}

			// 4. Plain UTF-8 leaf string containing `<tool_result id=...>` blocks (step_type = 14)
			if (hasSteeredTag) {
				const decoded = payloadBuf.toString("utf8");
				if (isPlainUtf8TextLeaf(payload, decoded)) {
					const rewritten = rewriteSteeredToolResultText(decoded, ctx.byToolCallId);
					if (rewritten.changed) {
						const encoded = new TextEncoder().encode(rewritten.text);
						if (encoded.length < payload.length) {
							chunks.push(buf.subarray(tagStart, tag.next), encodeVarint(encoded.length), encoded);
							contentShaken = true;
							continue;
						}
					}
				}
			}

			chunks.push(buf.subarray(tagStart, pos));
		} else {
			return null;
		}
	}

	if (!uuidChanged && !contentShaken) {
		return { out: buf, uuidChanged: false, contentShaken: false };
	}
	const total = chunks.reduce((sum, c) => sum + c.length, 0);
	const out = new Uint8Array(total);
	let offset = 0;
	for (const c of chunks) {
		out.set(c, offset);
		offset += c.length;
	}
	return { out, uuidChanged, contentShaken };
}

export interface CloneShakenDbOptions {
	geminiDir: string;
	sourceConversationId: string;
	replacements: readonly ShakenToolReplacement[];
	inlineFifoBySha256?: ReadonlyMap<string, ReadonlyArray<Uint8Array | null>>;
	minSavedBytes?: number;
}

function buildSha256Queues(
	replacements: readonly ShakenToolReplacement[],
	inlineFifoBySha256: ReadonlyMap<string, ReadonlyArray<Uint8Array | null>> | undefined,
	encoder: TextEncoder,
): Map<string, Array<Uint8Array | null>> {
	const queues = new Map<string, Array<Uint8Array | null>>();
	if (inlineFifoBySha256) {
		for (const [sha, list] of inlineFifoBySha256) {
			queues.set(sha, [...list]);
		}
		return queues;
	}
	for (const r of replacements) {
		const list = queues.get(r.originalTextSha256);
		const encoded = encoder.encode(r.currentText);
		if (list) list.push(encoded);
		else queues.set(r.originalTextSha256, [encoded]);
	}
	return queues;
}

/**
 * Read-only preflight check validating that `<sourceConversationId>.db` has valid
 * protobuf steps and achieves at least `minSavedBytes` of actual byte reduction.
 * Call this BEFORE detaching a parked mid-turn MCP tool batch so failed/no-op
 * compactions never cancel a live tool call.
 */
export function canShakeConversationDb(options: CloneShakenDbOptions): boolean {
	const minSaved = options.minSavedBytes ?? MIN_DB_SHAKE_SAVED_BYTES;
	const expectedSaved = options.replacements.reduce(
		(sum, r) => sum + Math.max(0, r.originalTextBytes - r.currentTextBytes),
		0,
	);
	if (options.replacements.length === 0 || expectedSaved < minSaved) return false;

	const srcPath = resolveConversationDbPath(options.geminiDir, options.sourceConversationId);
	if (!srcPath) return false;

	const encoder = new TextEncoder();
	try {
		const db = new Database(srcPath, { readonly: true });
		try {
			const meta = db
				.query("SELECT trajectory_id, cascade_id FROM trajectory_meta LIMIT 1")
				.get() as { trajectory_id?: string; cascade_id?: string } | null;
			if (
				!meta ||
				typeof meta.trajectory_id !== "string" ||
				typeof meta.cascade_id !== "string" ||
				meta.trajectory_id.length !== UUID_BYTE_LENGTH ||
				meta.cascade_id.length !== UUID_BYTE_LENGTH
			) {
				return false;
			}
			const bySha256Queues = buildSha256Queues(options.replacements, options.inlineFifoBySha256, encoder);
			const byToolCallId = new Map<string, ShakenToolReplacement>();
			for (const r of options.replacements) byToolCallId.set(r.toolCallId, r);

			const rows = db
				.query("SELECT idx, step_type, step_payload FROM steps ORDER BY idx")
				.all() as Array<{ idx: number; step_type: number; step_payload: Uint8Array | null }>;

			let actualSavedBytes = 0;
			for (const row of rows) {
				if (!row.step_payload || row.step_payload.byteLength === 0) continue;
				const raw = new Uint8Array(row.step_payload);
				const res = transformStepProtoBytes(raw, {
					stepType: row.step_type,
					uuidPairs: [],
					bySha256Queues,
					byToolCallId,
				});
				if (!res) return false;
				if (res.contentShaken && raw.byteLength > res.out.byteLength) {
					actualSavedBytes += raw.byteLength - res.out.byteLength;
				}
			}
			return actualSavedBytes >= minSaved;
		} finally {
			db.close();
		}
	} catch {
		return false;
	}
}

/**
 * Creates a Copy-on-Write `<newConversationId>.db` clone of `sourceConversationId`
 * with shaken tool outputs compacted in `steps` (`step_type IN (14, 132)`).
 * Leaves `<sourceConversationId>.db` 100% untouched and requires zero `agy` process restarts.
 * Returns `newConversationId` only when verified actual savings >= `minSavedBytes`.
 */
export function cloneShakenConversationDb(options: CloneShakenDbOptions): string | undefined {
	const minSaved = options.minSavedBytes ?? MIN_DB_SHAKE_SAVED_BYTES;
	const expectedSaved = options.replacements.reduce(
		(sum, r) => sum + Math.max(0, r.originalTextBytes - r.currentTextBytes),
		0,
	);
	if (options.replacements.length === 0 || expectedSaved < minSaved) return undefined;

	const srcPath = resolveConversationDbPath(options.geminiDir, options.sourceConversationId);
	if (!srcPath) return undefined;

	const newConversationId = randomUUID();
	const newTrajectoryId = randomUUID();
	const dstPath = path.join(path.dirname(srcPath), `${newConversationId}.db`);
	const encoder = new TextEncoder();

	const cleanupDst = () => {
		for (const suffix of ["", "-wal", "-shm"]) {
			try {
				rmSync(`${dstPath}${suffix}`, { force: true });
			} catch {
				// Best-effort cleanup.
			}
		}
	};

	try {
		const srcDb = new Database(srcPath, { readonly: true });
		try {
			const escapedDst = dstPath.replaceAll("'", "''");
			srcDb.exec(`VACUUM INTO '${escapedDst}'`);
		} finally {
			srcDb.close();
		}

		const dstDb = new Database(dstPath);
		let actualSavedBytes = 0;
		try {
			const meta = dstDb
				.query("SELECT trajectory_id, cascade_id FROM trajectory_meta LIMIT 1")
				.get() as { trajectory_id?: string; cascade_id?: string } | null;
			if (
				!meta ||
				typeof meta.trajectory_id !== "string" ||
				typeof meta.cascade_id !== "string" ||
				meta.trajectory_id.length !== UUID_BYTE_LENGTH ||
				meta.cascade_id.length !== UUID_BYTE_LENGTH
			) {
				dstDb.close();
				cleanupDst();
				return undefined;
			}

			const uuidPairs = [
				{ from: encoder.encode(meta.cascade_id), to: encoder.encode(newConversationId) },
				{ from: encoder.encode(meta.trajectory_id), to: encoder.encode(newTrajectoryId) },
			];
			const bySha256Queues = buildSha256Queues(options.replacements, options.inlineFifoBySha256, encoder);
			const byToolCallId = new Map<string, ShakenToolReplacement>();
			for (const r of options.replacements) byToolCallId.set(r.toolCallId, r);

			const rows = dstDb
				.query("SELECT idx, step_type, step_payload FROM steps ORDER BY idx")
				.all() as Array<{ idx: number; step_type: number; step_payload: Uint8Array | null }>;

			const tx = dstDb.transaction(() => {
				dstDb
					.query("UPDATE trajectory_meta SET trajectory_id = ?, cascade_id = ?")
					.run(newTrajectoryId, newConversationId);
				const updateStep = dstDb.query("UPDATE steps SET step_payload = ? WHERE idx = ?");
				for (const row of rows) {
					if (!row.step_payload || row.step_payload.byteLength === 0) continue;
					const raw = new Uint8Array(row.step_payload);
					const transformed = transformStepProtoBytes(raw, {
						stepType: row.step_type,
						uuidPairs,
						bySha256Queues,
						byToolCallId,
					});
					if (!transformed) {
						throw new Error(`Invalid protobuf step payload at idx=${row.idx}`);
					}
					if (transformed.uuidChanged || transformed.contentShaken) {
						updateStep.run(transformed.out, row.idx);
						if (transformed.contentShaken && raw.byteLength > transformed.out.byteLength) {
							actualSavedBytes += raw.byteLength - transformed.out.byteLength;
						}
					}
				}
			});
			tx();
		} finally {
			dstDb.close();
		}

		if (actualSavedBytes < minSaved) {
			cleanupDst();
			return undefined;
		}
		return newConversationId;
	} catch {
		cleanupDst();
		return undefined;
	}
}
