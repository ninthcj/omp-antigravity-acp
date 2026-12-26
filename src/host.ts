import { randomUUID } from "node:crypto";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import type {
	Api,
	AssistantMessage,
	AssistantMessageEventStream,
	Context,
	Message,
	Model,
	SimpleStreamOptions,
	Tool,
	ToolCall,
} from "@oh-my-pi/pi-ai";
import {
	AcpClient,
	acpCommand,
	type AcpConfigOption,
	type AcpSessionParams,
	type ExistingSessionParams,
	type ForkSessionParams,
	SessionUnavailableError,
	type AcpMcpHttpServer,
	type AcpPromptResponse,
	type AcpSessionInfo,
	type AcpSessionUpdate,
} from "./acp-client.ts";
import {
	canShakeConversationDb,
	cloneShakenConversationDb,
	collectShakenToolReplacements,
	loadPersistedSyncedLedger,
	MIN_DB_SHAKE_SAVED_BYTES,
	removeConversationDb,
	resolveConversationDbPath,
	savePersistedLedgerState,
	savePersistedSyncedLedger,
} from "./db-shake.ts";
import {
	type AccountFingerprintReader,
	type AgyAccountMonitor,
	type AgyAccountSwitchEvent,
	AgyAccountTracker,
	type ExternalAgyAcpProcess,
	findStaleExternalAgyAcp,
	formatStaleExternalAgyAcpHint,
	getSharedAccountMonitor,
} from "./account-switch.ts";
import {
	McpBridge,
	type McpCallHandler,
	type McpToolDefinition,
	type McpToolOutput,
} from "./mcp-bridge.ts";
import { AgySessionConfig, resolveAgyBinary, resolveMinimizedEffort } from "./models.ts";
export { resolveAgyModelValue } from "./models.ts";
import {
	type AcpPromptBlock,
	type AgyProviderPayload,
	buildToolContinuation,
	assertPromptBudget,
	buildReplayPromptBlocks,
	coalescePromptBlocks,
	computeTranscriptDigest,
	contentToPromptBlocks,
	DEFAULT_MAX_REPLAY_BYTES,
	entryMatchesMessage,
	messageToPromptBlocks,
	PROVIDER_PAYLOAD_TYPE,
	type ReconcileConversationOptions,
	reconcileConversation,
	snapshotSyncedHistory,
	type SyncedHistoryState,
} from "./reconcile.ts";
import {
	ACCOUNT_BLOCKED_RE,
	ACCOUNT_SWITCH_RESET_MESSAGE,
	AccountAvailability,
	API_ERROR_RE,
	ContextOverflowError,
	ProviderRefusalError,
	canonicalJson,
	createAbortError,
	defaultGeminiDir,
	defaultScheduler,
	detachedSpawnOption,
	extractAgyWarningBanner,
	extractErrorHttpStatus,
	isAbortError,
	isAccountBlockedError,
	isPlainObject,
	isQuotaOrAuthError,
	type ScheduledTimer,
	sha256Hex,
	type TimerScheduler,
	toAgyProviderError,
	withTimeout,
} from "./utils.ts";

export const AGENT_NAME = "omp-antigravity-acp";
const AGENT_DEFINITION = `---
name: ${AGENT_NAME}
description: Host-provided system prompt and tools for OMP.
mainAgent: true
subagent: false
tools: []
inheritCustomizations: false
excludeDefaultComponents: true
---
`;

export const DEFAULT_STARTUP_TIMEOUT_MS = 60_000;
const DEFAULT_ANNOUNCEMENT_TIMEOUT_MS = 2_000;
const DEFAULT_HOLD_LIMIT_MS = 165_000;
const YIELD_WORKER_HOLD_MS = 5_000;
const DEFAULT_CANCEL_TIMEOUT_MS = 5_000;
const DEFAULT_IDLE_STOP_MS = 10 * 60_000;
const AGY_MCP_HARD_DEADLINE_MS = 180_000;

const MCP_TOOL_TITLE_RE = /\bmcp_(?:omp(?:_[a-f0-9]+)*|ide-tools)_(\S+)/;

const PARTIAL_WARNING_TAIL_RE = /(?:^|\n)[^\S\n]*\u26A0[^\n]*\s*$/;
const LEADING_WARNING_BANNER_RE = /^\s*\u26A0/;
const MAX_LEADING_WARNING_BUFFER_CHARS = 1024;
const MAX_POISONED_SESSION_IDS = 32;
const LEADING_WARNING_RE = /^[^\S\n]*(?:\u26A0\uFE0F?[^\S\n]*)?/;
const API_ERROR_PREFIX = "API error (attempt ";
const API_ERROR_SUFFIX_RE = /^\d*$|^\d+\)(?::.*)?$/;

export type CostCalculator = (model: Model<Api>, usage: AssistantMessage["usage"]) => unknown;

export interface AcpClientLike {
	readonly promptCapabilities?: { image: boolean; audio: boolean };
	initialize(): Promise<Record<string, unknown>>;
	newSession(params: AcpSessionParams): Promise<AcpSessionInfo>;
	resumeSession?(params: ExistingSessionParams): Promise<AcpSessionInfo>;
	loadSession(params: ExistingSessionParams): Promise<AcpSessionInfo>;
	forkSession?(params: ForkSessionParams): Promise<AcpSessionInfo>;
	closeSession(params: { sessionId: string }): Promise<void>;
	setConfigOption(params: {
		sessionId: string;
		configId: string;
		value: string;
	}): Promise<{ configOptions?: AcpConfigOption[] }>;
	prompt(params: { sessionId: string; prompt: AcpPromptBlock[] }): Promise<AcpPromptResponse>;
	cancel(params: { sessionId: string }): Promise<void>;
	close(): void;
}

export interface AgyTransport {
	readonly client: AcpClientLike;
	readonly mcpServers?: AcpMcpHttpServer[];
	readonly additionalDirectories?: string[];
	readonly closed: Promise<void>;
	close(): void;
	/** Stop assigning new work to an unresponsive process while sibling requests finish. */
	retireBackingProcess?: () => void;
	/** True once the backing process has been retired and must not be reused for future turns. */
	isRetiring?: () => boolean;
}

export interface StartTransportParams {
	geminiDir: string;
	binary: string;
	cwd: string;
	tools: readonly McpToolDefinition[];
	signal: AbortSignal;
	onCall: McpCallHandler;
	onUpdate: (update: AcpSessionUpdate) => void;
	onDisconnect: (error: Error) => void;
	/** Optional callback fired when a shared backing process enters retirement. */
	onRetiring?: () => void;
}

export type StartTransportFn = (params: StartTransportParams) => Promise<AgyTransport>;

export interface AgyAcpHostOptions {
	calculateCost?: CostCalculator;
	geminiDir?: string;
	binary?: string;
	holdLimitMs?: number;
	cancelTimeoutMs?: number;
	announcementTimeoutMs?: number;
	startupTimeoutMs?: number;
	idleStopMs?: number;
	onIdleStop?: () => void;
	onParkedDetached?: () => void;
	workerFallback?: boolean;
	maxReplayBytes?: number;
	schedule?: TimerScheduler;
	startTransport?: StartTransportFn;
	accountMonitor?: AgyAccountMonitor;
	accountAvailability?: AccountAvailability;
	readAccountFingerprint?: AccountFingerprintReader;
	disableAccountWatch?: boolean;
	/** Override the read-only stale process lookup on authentication failure after a switch. */
	findExternalStaleAcp?: (cutoffMs: number) => Promise<ExternalAgyAcpProcess[]>;
	requireToolAnnouncement?: boolean;
	onNotice?: (message: string, severity: "info" | "warning" | "error") => void;
	/**
	 * Shared in-process tracker of live/committed conversation tails so side-channel turns
	 * and `/fork` only call `session/fork` when the parent conversation is cleanly committed
	 * at the exact target transcript digest (never while in-flight, parked mid-tool, dirty,
	 * or already advanced past the fork point).
	 */
	conversationTailTracker?: ConversationTailTracker;
	/**
	 * Mark this host as ephemeral (e.g. compaction:handoff, composer-prediction, recap, memory).
	 * Ephemeral hosts NEVER call `session/resume` on an existing conversationId (which would
	 * mutate the main conversation's persistent agy trajectory on disk) — they isolate via
	 * `session/fork` when safe or fall back to fresh replay — and NEVER emit a resumable
	 * `providerPayload`.
	 */
	ephemeral?: boolean;
}

const MAX_TRACKED_CONVERSATION_TAILS = 512;
const MAX_TRACKED_SYNCED_SNAPSHOTS = 64;

type ConversationTailState =
	| { state: "inflight"; local?: boolean }
	| { state: "dirty"; detachToken?: symbol; local?: boolean }
	| { state: "parked"; digest: string; synced?: SyncedHistoryState }
	| { state: "committed"; digest: string; synced?: SyncedHistoryState };

/**
 * Tracks the latest committed/parked transcript digest (or in-flight/dirty status) of active
 * `agy` conversations within this extension instance so `session/fork` never branches
 * off an actively streaming, cancelled, or already-advanced trajectory.
 * Read-only side turns (`toolChoice === "none"`, e.g. mid-turn compaction handoff) may
 * fork a `parked` mid-tool conversation without disturbing the parent's parked MCP call.
 */
export class ConversationTailTracker {
	readonly #entries = new Map<string, ConversationTailState>();
	readonly #syncedOrder: string[] = [];

	markInFlight(conversationId: string, geminiDir?: string): void {
		if (!conversationId) return;
		this.#dropSyncedRef(conversationId);
		this.#set(conversationId, { state: "inflight", local: true });
		if (geminiDir) savePersistedLedgerState(geminiDir, conversationId, "inflight");
	}

	markParked(conversationId: string, digest: string, synced?: SyncedHistoryState, geminiDir?: string): void {
		if (!conversationId || !digest) return;
		this.#storeTail(conversationId, "parked", digest, synced, geminiDir);
	}

	markCommitted(conversationId: string, digest: string, synced?: SyncedHistoryState, geminiDir?: string): void {
		if (!conversationId || !digest) return;
		this.#storeTail(conversationId, "committed", digest, synced, geminiDir);
	}

	#storeTail(
		conversationId: string,
		state: "committed" | "parked",
		digest: string,
		synced?: SyncedHistoryState,
		persistToGeminiDir?: string,
	): void {
		this.#dropSyncedRef(conversationId);
		this.#set(conversationId, { state, digest, ...(synced ? { synced } : {}) });
		if (synced) {
			if (persistToGeminiDir) {
				savePersistedSyncedLedger(persistToGeminiDir, conversationId, state, digest, synced);
			}
			this.#syncedOrder.push(conversationId);
			while (this.#syncedOrder.length > MAX_TRACKED_SYNCED_SNAPSHOTS) {
				const oldestId = this.#syncedOrder.shift();
				if (!oldestId) break;
				const entry = this.#entries.get(oldestId);
				if ((entry?.state === "committed" || entry?.state === "parked") && entry.synced) {
					entry.synced = undefined;
				}
			}
		}
	}

	markDirty(conversationId: string, geminiDir?: string): void {
		if (!conversationId) return;
		this.#dropSyncedRef(conversationId);
		this.#set(conversationId, { state: "dirty", local: true });
		if (geminiDir) savePersistedLedgerState(geminiDir, conversationId, "dirty");
	}

	/**
	 * Marks a currently-parked conversation `dirty` for the duration of a controlled
	 * `#detachParked` cancel and returns a one-shot ownership token. Only returns a token
	 * when the tracker positively holds `state === "parked"` at `digest` (never for missing,
	 * evicted, in-flight, or already-dirty entries).
	 */
	beginControlledDetach(conversationId: string, digest: string, geminiDir?: string): symbol | undefined {
		if (!conversationId || !digest) return undefined;
		const entry = this.#entries.get(conversationId);
		if (entry?.state !== "parked" || entry.digest !== digest) return undefined;
		const detachToken = Symbol("detach");
		this.#dropSyncedRef(conversationId);
		this.#set(conversationId, { state: "dirty", detachToken, local: true });
		if (geminiDir) savePersistedLedgerState(geminiDir, conversationId, "dirty");
		return detachToken;
	}

	/**
	 * Restores `parked` eligibility after controlled detach completes cleanly, ONLY if no
	 * intervening tracker mutation (`markDirty`, `markInFlight`, `clear`, etc.) replaced the
	 * detach token.
	 */
	restoreParkedAfterDetach(
		conversationId: string,
		digest: string,
		synced: SyncedHistoryState,
		detachToken: symbol,
		geminiDir?: string,
	): boolean {
		const entry = this.#entries.get(conversationId);
		if (entry?.state !== "dirty" || entry.detachToken !== detachToken) return false;
		this.#storeTail(conversationId, "parked", digest, synced, geminiDir);
		return true;
	}

	/**
	 * Resolves whether `conversationId` can safely be resumed or forked at `digest`:
	 * - `"unknown"`: Unknown to both in-memory tracker and persisted ledger.
	 * - `"tail"`: Cleanly committed (or parked when `allowParked`) at this exact tail `digest`.
	 * - `"historical"`: Cleanly committed (or parked when `allowParked`) at a later turn, and
	 *   `forkMessageId` + `prefix` match a verified turn-ending historical prefix of the ledger.
	 * - `false`: In-flight, dirty, or mismatched digest without a verified historical fork anchor.
	 */
	resolveForkEligibility(
		conversationId: string,
		digest: string,
		options?: {
			allowParked?: boolean;
			geminiDir?: string;
			forkMessageId?: string;
			prefix?: readonly Message[];
		},
	): "tail" | "historical" | "unknown" | false {
		const entry = this.#entries.get(conversationId);
		if (entry && (entry.state === "inflight" || entry.state === "dirty") && entry.local) {
			return false;
		}
		let tail: { state: "committed" | "parked"; digest: string; synced?: SyncedHistoryState } | undefined;
		if (options?.geminiDir) {
			const persisted = loadPersistedSyncedLedger(options.geminiDir, conversationId);
			if (persisted) {
				if (persisted.state === "inflight" || persisted.state === "dirty") {
					this.#dropSyncedRef(conversationId);
					this.#set(conversationId, { state: persisted.state, local: false });
					return false;
				}
				if (!entry || entry.state !== persisted.state || entry.digest !== persisted.digest || !entry.synced) {
					this.#storeTail(conversationId, persisted.state, persisted.digest, persisted.synced);
				}
				tail = { state: persisted.state, digest: persisted.digest, synced: persisted.synced };
			} else if (options.forkMessageId && resolveConversationDbPath(options.geminiDir, conversationId)) {
				// Any real `.db` conversation that ever emitted `forkMessageId` also persisted a ledger;
				// if that ledger was deleted or evicted, fail closed even if a stale in-memory entry exists.
				this.#entries.delete(conversationId);
				this.#dropSyncedRef(conversationId);
				return false;
			}
		}
		if (!tail) {
			if (!entry) return "unknown";
			if (entry.state === "inflight" || entry.state === "dirty") return false;
			tail = entry;
		}
		const stateAllowed = tail.state === "committed" || (Boolean(options?.allowParked) && tail.state === "parked");
		if (!stateAllowed) return false;
		if (tail.digest === digest) return "tail";

		const forkMessageId = options?.forkMessageId;
		const prefix = options?.prefix;
		if (!forkMessageId || !prefix || prefix.length === 0 || !tail.synced) return false;
		if (prefix.length >= tail.synced.entries.length) return false;
		const anchor = tail.synced.entries[prefix.length - 1];
		if (!anchor || anchor.forkMessageId !== forkMessageId) {
			return false;
		}
		for (let i = 0; i < prefix.length; i++) {
			if (!entryMatchesMessage(tail.synced.entries[i]!, prefix[i]!)) return false;
		}
		return "historical";
	}

	canForkAt(
		conversationId: string,
		digest: string,
		options?: {
			allowParked?: boolean;
			geminiDir?: string;
			forkMessageId?: string;
			prefix?: readonly Message[];
		},
	): boolean {
		return this.resolveForkEligibility(conversationId, digest, options) !== false;
	}

	getCommittedSynced(
		conversationId: string,
		digest: string,
		options?: {
			allowParked?: boolean;
			geminiDir?: string;
			forkMessageId?: string;
			prefixLength?: number;
		},
	): SyncedHistoryState | undefined {
		const entry = this.#entries.get(conversationId);
		if (entry && (entry.state === "inflight" || entry.state === "dirty") && entry.local) {
			return undefined;
		}
		let tail: { state: "committed" | "parked"; digest: string; synced?: SyncedHistoryState } | undefined;
		if (options?.geminiDir) {
			const persisted = loadPersistedSyncedLedger(options.geminiDir, conversationId);
			if (persisted) {
				if (persisted.state === "inflight" || persisted.state === "dirty") {
					this.#dropSyncedRef(conversationId);
					this.#set(conversationId, { state: persisted.state, local: false });
					return undefined;
				}
				if (!entry || entry.state !== persisted.state || entry.digest !== persisted.digest || !entry.synced) {
					this.#storeTail(conversationId, persisted.state, persisted.digest, persisted.synced);
				}
				tail = { state: persisted.state, digest: persisted.digest, synced: persisted.synced };
			}
		}
		if (!tail) {
			if (!entry || entry.state === "inflight" || entry.state === "dirty") return undefined;
			tail = entry;
		}
		const eligible =
			tail.state === "committed" || (Boolean(options?.allowParked) && tail.state === "parked");
		if (!eligible || !tail.synced) return undefined;
		if (tail.digest === digest) return tail.synced;
		const prefixLength = options?.prefixLength;
		if (
			options?.forkMessageId &&
			prefixLength !== undefined &&
			prefixLength > 0 &&
			prefixLength < tail.synced.entries.length
		) {
			const anchor = tail.synced.entries[prefixLength - 1];
			if (!anchor || anchor.forkMessageId !== options.forkMessageId) {
				return undefined;
			}
			return {
				entries: tail.synced.entries.slice(0, prefixLength),
				pendingToolCallIds: [],
				digest,
			};
		}
		return undefined;
	}

	describeState(conversationId: string, digest: string): string {
		const entry = this.#entries.get(conversationId);
		if (!entry) return "missing";
		if (entry.state === "committed" || entry.state === "parked") {
			return `${entry.state}(digestMatch=${entry.digest === digest},hasSynced=${entry.synced !== undefined})`;
		}
		return entry.state;
	}

	clear(): void {
		this.#entries.clear();
		this.#syncedOrder.length = 0;
	}

	#dropSyncedRef(conversationId: string): void {
		const idx = this.#syncedOrder.indexOf(conversationId);
		if (idx >= 0) this.#syncedOrder.splice(idx, 1);
	}

	#set(conversationId: string, value: ConversationTailState): void {
		this.#entries.delete(conversationId);
		this.#entries.set(conversationId, value);
		while (this.#entries.size > MAX_TRACKED_CONVERSATION_TAILS) {
			const oldest = this.#entries.keys().next().value;
			if (!oldest) break;
			this.#entries.delete(oldest);
			this.#dropSyncedRef(oldest);
		}
	}
}

interface ActiveTransport {
	token: symbol;
	transport: AgyTransport;
	tools: Map<string, McpToolDefinition>;
	toolsKey: string;
	cwd: string;
	credentialVersion: number;
}

interface ActiveSession {
	id: string;
	systemKey: string;
	loaded: boolean;
	config: AgySessionConfig;
	model?: string;
	requestedEffort?: string | null;
	unreported?: AcpPromptResponse["usage"];
}

interface PromptAccountedUsage {
	inputTokens: number;
	outputTokens: number;
	cachedReadTokens: number;
	cachedWriteTokens: number;
	thoughtTokens: number;
	hasThoughtCounter?: boolean;
}

interface ActivePrompt {
	conversationId: string;
	modelId: string;
	response: PromiseWithResolvers<AcpPromptResponse>;
	stopped: PromiseWithResolvers<never>;
	cancelling: boolean;
	cancellation?: Promise<void>;
	accountedUsage?: PromptAccountedUsage;
	lastStepInputSide?: number;
	lastMessageId?: string;
}

interface ParkedToolCall {
	call: ToolCall;
	settle: (output: McpToolOutput) => void;
	expiry: ScheduledTimer;
}

interface ParkedToolBatch {
	calls: ParkedToolCall[];
	state: "parked" | "cancelling" | "detached";
	drain?: Promise<void>;
}

interface ActiveRequest {
	writer: StepWriter;
	messages: readonly Message[];
	ownerSessionId?: string;
	preserveDbBaselineFrom?: SyncedHistoryState;
	done: PromiseWithResolvers<void>;
	interrupted: PromiseWithResolvers<never>;
	controller: AbortController;
	aborted: boolean;
}

interface AnnouncementWaiter {
	name: string;
	finish: (announced: boolean) => void;
}

interface BufferedWarning {
	kind: "text" | "thinking";
	text: string;
}

function makeMcpErrorOutput(text: string): McpToolOutput {
	return { content: [{ type: "text", text }], isError: true };
}

function isPotentialApiErrorPrefix(line: string): boolean {
	const stripped = line.replace(LEADING_WARNING_RE, "");
	if (!stripped) return false;
	if (API_ERROR_PREFIX.startsWith(stripped)) return true;
	if (!stripped.startsWith(API_ERROR_PREFIX)) return false;
	return API_ERROR_SUFFIX_RE.test(stripped.slice(API_ERROR_PREFIX.length));
}

function toProviderError(detail: string): Error {
	return toAgyProviderError(detail);
}

function unavailableSession(error: unknown): boolean {
	if (error instanceof SessionUnavailableError) return true;
	// ACP Resource not found / JSON-RPC Method not found, scoped to an attachment RPC.
	return isPlainObject(error) && (error.code === -32002 || error.code === -32601);
}

export function extractForcedToolName(toolChoice: unknown): string | undefined {
	if (!isPlainObject(toolChoice)) return undefined;
	if ((toolChoice.type === "tool" || toolChoice.type === "function") && typeof toolChoice.name === "string" && toolChoice.name) {
		return toolChoice.name;
	}
	if (
		toolChoice.type === "function" &&
		isPlainObject(toolChoice.function) &&
		typeof toolChoice.function.name === "string" &&
		toolChoice.function.name
	) {
		return toolChoice.function.name;
	}
	return undefined;
}

export function isForcedToolChoice(toolChoice: unknown): boolean {
	return (
		toolChoice === "required" ||
		toolChoice === "any" ||
		extractForcedToolName(toolChoice) !== undefined
	);
}

export function isEphemeralRequest(
	context: Context,
	options:
		| (Pick<SimpleStreamOptions, "sessionId" | "providerSessionState" | "toolChoice"> & {
				oneOff?: boolean;
				cursorRole?: unknown;
				parentSessionId?: string;
		  })
		| undefined,
): boolean {
	if (options?.oneOff === true) return true;
	const sessionId = options?.sessionId;
	if (options?.toolChoice === "none") return true;
	if (typeof sessionId === "string" && /:side:(?!conversation:)/.test(sessionId)) return true;
	if (
		options?.cursorRole === "fork" &&
		!(typeof sessionId === "string" && sessionId.includes(":side:conversation:"))
	) {
		return true;
	}

	if (options?.providerSessionState instanceof Map) return false;
	if (!sessionId) return true;

	// Without a retained provider state, a forced tool is the result of a one-shot request.
	if (isForcedToolChoice(options?.toolChoice)) return true;

	// Worker-thread subagents lose `providerSessionState` across RPC mirroring,
	// but carry `parentSessionId` on their non-side main turns.
	if (
		typeof options?.parentSessionId === "string" &&
		options.parentSessionId.length > 0 &&
		!(typeof sessionId === "string" && sessionId.includes(":side:"))
	) {
		return false;
	}

	const hasTools = (context.tools?.length ?? 0) > 0;
	const hasAssistantHistory = context.messages.some(m => m.role === "assistant");
	return !hasTools && !hasAssistantHistory;
}

type ToolWireSchemaFn = (tool: Tool) => unknown;
type NormalizeSchemaForMcpFn = (schema: unknown) => unknown;
type ValidateJsonSchemaValueFn = (
	schema: unknown,
	value: unknown,
) => { success: boolean; issues?: Array<{ path?: unknown[]; message?: string }> };

let toolWireSchemaFn: ToolWireSchemaFn | undefined;
let normalizeSchemaForMcpFn: NormalizeSchemaForMcpFn | undefined;
let validateJsonSchemaValueFn: ValidateJsonSchemaValueFn | undefined;
let hostHelpers: Promise<void> | undefined;

async function loadSchemaHelpers(): Promise<void> {
	try {
		const mod = (await import("@oh-my-pi/pi-ai")) as Record<string, unknown>;
		if (typeof mod.toolWireSchema === "function") toolWireSchemaFn = mod.toolWireSchema as ToolWireSchemaFn;
		if (typeof mod.normalizeSchemaForMCP === "function") {
			normalizeSchemaForMcpFn = mod.normalizeSchemaForMCP as NormalizeSchemaForMcpFn;
		}
		if (typeof mod.validateJsonSchemaValue === "function") {
			validateJsonSchemaValueFn = mod.validateJsonSchemaValue as ValidateJsonSchemaValueFn;
		}
	} catch {
		// Standalone test environment without @oh-my-pi/pi-ai installed; built-in fallback applies.
	}
}

function stripUnsupportedSchemaFields(node: unknown): unknown {
	if (Array.isArray(node)) return node.map(stripUnsupportedSchemaFields);
	if (!isPlainObject(node)) return node;
	const out: Record<string, unknown> = {};
	for (const [key, val] of Object.entries(node)) {
		if (key === "$schema") continue;
		out[key] = stripUnsupportedSchemaFields(val);
	}
	return out;
}

function normalizeToolSchema(tool: Tool): Record<string, unknown> {
	let candidate: unknown = tool.parameters;
	if (toolWireSchemaFn || normalizeSchemaForMcpFn) {
		try {
			const raw = toolWireSchemaFn ? toolWireSchemaFn(tool) : tool.parameters;
			const normalized = normalizeSchemaForMcpFn ? normalizeSchemaForMcpFn(raw) : raw;
			if (isPlainObject(normalized)) candidate = normalized;
		} catch {
			// Fall back to raw JSON schema if helper rejects custom/test tool shape.
		}
	}
	if (!isPlainObject(candidate)) {
		return { type: "object", properties: {} };
	}
	const cleaned = stripUnsupportedSchemaFields(candidate) as Record<string, unknown>;
	if (cleaned.type === undefined) cleaned.type = "object";
	if (cleaned.type === "object" && !isPlainObject(cleaned.properties)) {
		cleaned.properties = {};
	}
	return cleaned;
}

function validateToolArguments(tool: McpToolDefinition, args: unknown): string | undefined {
	if (!isPlainObject(args)) {
		return `Invalid arguments for tool "${tool.name}": expected a JSON object, received ${typeof args}.`;
	}
	if (validateJsonSchemaValueFn) {
		try {
			const result = validateJsonSchemaValueFn(tool.inputSchema, args);
			if (result.success) return undefined;
			const summary = (result.issues ?? [])
				.slice(0, 8)
				.map(issue => {
					const loc =
						Array.isArray(issue.path) && issue.path.length > 0 ? issue.path.join(".") : "(root)";
					return `${loc}: ${issue.message ?? "invalid value"}`;
				})
				.join("; ");
			const schemaPreview = JSON.stringify(tool.inputSchema).slice(0, 4096);
			return `Invalid arguments for tool "${tool.name}": ${summary || "schema validation failed"}. Expected schema: ${schemaPreview}`;
		} catch {
			// Fall through to lightweight required-field check.
		}
	}
	const required = tool.inputSchema.required;
	if (Array.isArray(required)) {
		const missing = required.filter(
			key => typeof key === "string" && (args[key] === undefined || !(key in args)),
		);
		if (missing.length > 0) {
			return `Invalid arguments for tool "${tool.name}": missing required field(s): ${missing.join(", ")}.`;
		}
	}
	return undefined;
}

export function normalizeTools(context: Context, toolChoice: unknown): McpToolDefinition[] {
	if (toolChoice === "none") return [];
	const forcedName = extractForcedToolName(toolChoice);
	const seen = new Set<string>();
	const out: McpToolDefinition[] = [];
	for (const tool of context.tools ?? []) {
		if (!tool.name || seen.has(tool.name)) continue;
		seen.add(tool.name);
		out.push({
			name: tool.name,
			description: tool.description ?? "",
			inputSchema: normalizeToolSchema(tool),
		});
	}
	if (!forcedName) return out;
	const selected = out.find(tool => tool.name === forcedName);
	if (!selected) throw new Error(`OMP requested unavailable tool: ${forcedName}`);
	return [selected];
}

// ACP has no toolChoice field. Carry only that constraint; OMP owns all task instructions.
export function resolveEffectiveSystemPrompt(
	basePrompt: string,
	toolChoice: unknown,
	tools: readonly McpToolDefinition[] = [],
): string {
	const forcedName = extractForcedToolName(toolChoice);
	if (forcedName && tools.some(t => t.name === forcedName)) {
		const directive = `You MUST respond by calling the \`${forcedName}\` tool with valid arguments.`;
		return basePrompt ? `${basePrompt}\n\n${directive}` : directive;
	}
	if ((toolChoice === "required" || toolChoice === "any") && tools.length > 0) {
		const directive = "You MUST call at least one available tool in this response.";
		return basePrompt ? `${basePrompt}\n\n${directive}` : directive;
	}
	return basePrompt;
}

function usageCounters(u: Record<string, unknown>) {
	const num = (...keys: string[]): number | undefined => {
		for (const k of keys) {
			const v = u[k];
			if (typeof v === "number" && Number.isFinite(v) && v >= 0) return v;
		}
		return undefined;
	};

	return {
		used: num("used", "contextTokens"),
		input: num("inputTokens", "input_tokens"),
		output: num("outputTokens", "output_tokens"),
		cacheRead: num("cachedReadTokens", "cacheReadTokens", "cache_read_tokens"),
		cacheWrite: num("cachedWriteTokens", "cacheWriteTokens", "cache_write_tokens"),
		thought: num("thoughtTokens", "reasoningTokens", "thought_tokens"),
	};
}

export function applyAcpUsageToOutput(
	target: AssistantMessage["usage"] & { contextTokens?: number; reasoningTokens?: number },
	usage: AcpPromptResponse["usage"] | Record<string, unknown> | undefined,
	model?: Model<Api>,
	calculateCostFn?: CostCalculator,
): void {
	if (!usage || typeof usage !== "object") return;
	const { used, input, output, cacheRead, cacheWrite, thought } = usageCounters(usage);
	if (used !== undefined && used > 0) target.contextTokens = used;
	if (input !== undefined) target.input = input;
	if (output !== undefined) target.output = output;
	if (cacheRead !== undefined) target.cacheRead = cacheRead;
	if (cacheWrite !== undefined) target.cacheWrite = cacheWrite;
	if (thought !== undefined) target.reasoningTokens = thought;

	target.totalTokens = target.input + target.output + target.cacheRead + target.cacheWrite;
	if (
		(target.contextTokens === undefined || target.contextTokens === 0) &&
		target.input + target.cacheRead + target.cacheWrite > 0
	) {
		target.contextTokens = target.input + target.cacheRead + target.cacheWrite;
	}

	if (model && calculateCostFn) {
		calculateCostFn(model, target);
	}
}

export class StepWriter {
	static lifecycle?: typeof import("@oh-my-pi/pi-ai/providers/assistant-stream");
	#started = performance.now();
	#firstToken?: number;
	#estimatedThinkingChars = 0;
	#hasAuthoritativeThought = false;
	readonly output: AssistantMessage;
	readonly #stream: AssistantMessageEventStream;
	readonly #model: Model<Api>;
	readonly #calculateCost: CostCalculator | undefined;
	readonly #hideThinking: boolean;
	#textIndex: number | undefined;
	#thinkingIndex: number | undefined;
	#ended = false;

	constructor(
		model: Model<Api>,
		stream: AssistantMessageEventStream,
		calculateCostFn?: CostCalculator,
		hideThinking = false,
	) {
		this.#hideThinking = hideThinking;
		this.#stream = stream;
		this.#model = model;
		this.#calculateCost = calculateCostFn;
		this.output = StepWriter.lifecycle?.createInitialAssistantMessage(model.api, model.provider, model.id) ?? {
			role: "assistant",
			content: [],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: Date.now(),
		};
		stream.push({ type: "start", partial: this.output });
	}

	get done(): boolean {
		return this.#ended;
	}

	get hasOutput(): boolean {
		return this.output.content.some(b => b.type === "text" || b.type === "toolCall");
	}

	markPromptDispatched(): void {
		if (this.#firstToken !== undefined || this.#ended) return;
		this.#started = performance.now();
		this.output.timestamp = Date.now();
	}

	thinking(delta: string): void {
		if (this.#hideThinking || !delta || this.#ended) return;
		this.#firstToken ??= performance.now();
		this.#closeText();
		if (this.#thinkingIndex === undefined) {
			this.output.content.push({ type: "thinking", thinking: "" });
			this.#thinkingIndex = this.output.content.length - 1;
			this.#stream.push({
				type: "thinking_start",
				contentIndex: this.#thinkingIndex,
				partial: this.output,
			});
		}
		const block = this.output.content[this.#thinkingIndex];
		if (block?.type !== "thinking") return;
		block.thinking += delta;
		this.#estimatedThinkingChars += delta.length;
		if (!this.#hasAuthoritativeThought) {
			(this.output.usage as AssistantMessage["usage"] & { reasoningTokens?: number }).reasoningTokens =
				Math.max(1, Math.ceil(this.#estimatedThinkingChars / 4));
		}
		this.#stream.push({
			type: "thinking_delta",
			contentIndex: this.#thinkingIndex,
			delta,
			partial: this.output,
		});
	}

	text(delta: string): void {
		if (!delta || this.#ended) return;
		this.#firstToken ??= performance.now();
		this.#closeThinking();
		if (this.#textIndex === undefined) {
			this.output.content.push({ type: "text", text: "" });
			this.#textIndex = this.output.content.length - 1;
			this.#stream.push({
				type: "text_start",
				contentIndex: this.#textIndex,
				partial: this.output,
			});
		}
		const block = this.output.content[this.#textIndex];
		if (block?.type !== "text") return;
		block.text += delta;
		this.#stream.push({
			type: "text_delta",
			contentIndex: this.#textIndex,
			delta,
			partial: this.output,
		});
	}

	toolCall(call: ToolCall): void {
		if (this.#ended) return;
		this.#firstToken ??= performance.now();
		this.#closeThinking();
		this.#closeText();
		this.output.content.push(call);
		const contentIndex = this.output.content.length - 1;
		this.#stream.push({ type: "toolcall_start", contentIndex, partial: this.output });
		this.#stream.push({
			type: "toolcall_delta",
			contentIndex,
			delta: JSON.stringify(call.arguments),
			partial: this.output,
		});
		this.#stream.push({ type: "toolcall_end", contentIndex, toolCall: call, partial: this.output });
	}

	applyUsage(usage: AcpPromptResponse["usage"] | Record<string, unknown> | undefined): void {
		if (usage && typeof usage === "object") {
			const { thought } = usageCounters(usage);
			if (thought !== undefined) {
				this.#hasAuthoritativeThought = true;
			} else if (this.#estimatedThinkingChars > 0 && !this.#hasAuthoritativeThought) {
				delete (this.output.usage as AssistantMessage["usage"] & { reasoningTokens?: number }).reasoningTokens;
			}
		}
		applyAcpUsageToOutput(
			this.output.usage as AssistantMessage["usage"] & {
				contextTokens?: number;
				reasoningTokens?: number;
			},
			usage,
			this.#model,
			this.#calculateCost,
		);
	}

	finish(reason: "stop" | "length" | "toolUse", providerPayload?: AgyProviderPayload): void {
		if (this.#ended) return;
		this.#ended = true;
		this.#closeThinking();
		this.#closeText();
		if (!this.#hasAuthoritativeThought && this.#estimatedThinkingChars > 0) {
			delete (this.output.usage as AssistantMessage["usage"] & { reasoningTokens?: number }).reasoningTokens;
		}
		this.output.stopReason = reason;
		if (providerPayload) {
			// OMP serializes external provider state but its static union lists only bundled providers.
			Object.assign(this.output, { providerPayload });
		}
		if (StepWriter.lifecycle) {
			StepWriter.lifecycle.finishStream(this.#stream, this.output, reason, this.#started, this.#firstToken);
			return;
		}
		this.#stream.push({ type: "done", reason, message: this.output });
		this.#stream.end(this.output);
	}

	static finalize?: typeof import("@oh-my-pi/pi-ai/error").finalize;

	async failFrom(error: unknown, signal?: AbortSignal, aborted = false, hint?: string): Promise<void> {
		if (this.done) return;
		const cause = !aborted && isAccountBlockedError(error)
			? toAgyProviderError(error instanceof Error ? error.message : String(error)) : error;
		const status = aborted ? undefined : extractErrorHttpStatus(cause);
		const fallback = cause instanceof Error ? cause.message : String(cause);
		const { api, provider, id: model } = this.#model;
		// Map ACP status data before OMP decides auth, retry and quota flags.
		const normalized = status === undefined ? cause : Object.assign(new Error(fallback, { cause }), { status });
		const result = await StepWriter.finalize?.(normalized, { api, provider, model, signal }).catch(() => undefined);
		if (this.done) return;
		if (!this.#hasAuthoritativeThought && this.#estimatedThinkingChars > 0) {
			delete (this.output.usage as AssistantMessage["usage"] & { reasoningTokens?: number }).reasoningTokens;
		}
		if (
			!aborted &&
			(cause instanceof ContextOverflowError ||
				(cause instanceof Error && cause.message.startsWith("ACP context too large:")))
		) {
			(this.output as AssistantMessage & { errorRequiresCompaction?: boolean }).errorRequiresCompaction = true;
		}
		if (!aborted && cause instanceof ProviderRefusalError) {
			(this.output as AssistantMessage & { stopDetails?: { type: string } }).stopDetails = { type: "refusal" };
		}
		if (result) {
			this.output.errorId = result.id;
			if (result.modelScoped) this.output.errorModelScoped = true;
		}
		if (!aborted && cause instanceof ProviderRefusalError) {
			// OMP ErrorFlag.Class (4096) | ErrorFlag.ContentBlocked (32768)
			this.output.errorId = ((this.output.errorId ?? 0) | 4096 | 32768) >>> 0;
		}
		const reason = aborted || signal?.aborted ? "aborted" : result?.stopReason ?? "error";
		const message = result?.message ?? fallback;
		this.fail(reason, hint ? `${message} ${hint}` : message, reason === "aborted" ? undefined : result?.status ?? status);
	}

	fail(reason: "error" | "aborted", errorMessage: string, errorStatus?: number): void {
		if (this.#ended) return;
		this.#ended = true;
		this.#closeThinking();
		this.#closeText();
		this.output.stopReason = reason;
		this.output.errorMessage = errorMessage;
		if (errorStatus !== undefined) {
			this.output.errorStatus = errorStatus;
		}
		if (StepWriter.lifecycle && this.output.errorId !== undefined) {
			StepWriter.lifecycle.failStream(this.#stream, this.output, {
				id: this.output.errorId, status: errorStatus, stopReason: reason, message: errorMessage,
				modelScoped: this.output.errorModelScoped === true,
			}, this.#started, this.#firstToken);
			return;
		}
		this.#stream.push({ type: "error", reason, error: this.output });
		this.#stream.end(this.output);
	}

	#closeText(): void {
		if (this.#textIndex === undefined) return;
		const block = this.output.content[this.#textIndex];
		const content = block?.type === "text" ? block.text : "";
		this.#stream.push({
			type: "text_end",
			contentIndex: this.#textIndex,
			content,
			partial: this.output,
		});
		this.#textIndex = undefined;
	}

	#closeThinking(): void {
		if (this.#thinkingIndex === undefined) return;
		const block = this.output.content[this.#thinkingIndex];
		const content = block?.type === "thinking" ? block.thinking : "";
		this.#stream.push({
			type: "thinking_end",
			contentIndex: this.#thinkingIndex,
			content,
			partial: this.output,
		});
		this.#thinkingIndex = undefined;
	}
}

const ensureBridgeAgentInFlight = new Map<string, Promise<string>>();

export function ensureBridgeAgent(geminiDir: string): Promise<string> {
	const resolvedDir = path.resolve(geminiDir);
	const pending = ensureBridgeAgentInFlight.get(resolvedDir);
	if (pending) return pending;

	const task = (async () => {
		const dir = path.join(resolvedDir, "config", "agents");
		const targetPath = path.join(dir, `${AGENT_NAME}.md`);
		await mkdir(dir, { recursive: true });
		let existing: string | undefined;
		try {
			existing = await readFile(targetPath, "utf8");
		} catch {
			existing = undefined;
		}
		if (existing !== AGENT_DEFINITION) {
			const tmpPath = `${targetPath}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`;
			await writeFile(tmpPath, AGENT_DEFINITION, "utf8");
			try {
				await rename(tmpPath, targetPath);
			} catch (err) {
				await rm(tmpPath, { force: true }).catch(() => undefined);
				throw err;
			}
		}
		// Remove legacy nested agent directory or stray antigravity-cli/agents file so agy loads only the canonical definition.
		await Promise.all([
			rm(path.join(dir, AGENT_NAME), { recursive: true, force: true }).catch(() => undefined),
			rm(path.join(resolvedDir, "antigravity-cli", "agents", `${AGENT_NAME}.md`), { force: true }).catch(
				() => undefined,
			),
		]);
		return targetPath;
	})().finally(() => {
		if (ensureBridgeAgentInFlight.get(resolvedDir) === task) {
			ensureBridgeAgentInFlight.delete(resolvedDir);
		}
	});
	ensureBridgeAgentInFlight.set(resolvedDir, task);
	return task;
}

async function defaultStartTransport(params: StartTransportParams): Promise<AgyTransport> {
	await ensureBridgeAgent(params.geminiDir);
	const closed = Promise.withResolvers<void>();
	let stopped = false;
	const markClosed = () => {
		if (stopped) return;
		stopped = true;
		closed.resolve();
	};

	const bridge = new McpBridge(params.tools, params.onCall);

	let client: AcpClient | undefined;
	try {
		const spawnOpts = detachedSpawnOption();
		const proc = Bun.spawn(
			acpCommand(params.binary, AGENT_NAME, params.geminiDir),
			{
				cwd: params.cwd,
				stdin: "pipe",
				stdout: "pipe",
				stderr: "pipe",
				...spawnOpts,
				env: {
					...process.env,
					AGY_CLI_DISABLE_AUTO_UPDATE: "1",
				},
			},
		);

		let stderrTail = "";
		void (async () => {
			const reader = proc.stderr.getReader();
			const decoder = new TextDecoder();
			try {
				while (true) {
					const { value, done } = await reader.read();
					if (done) break;
					stderrTail += decoder.decode(value, { stream: true });
					if (stderrTail.length > 2048) {
						stderrTail = stderrTail.slice(-2048);
					}
				}
			} catch {
				// Ignore stderr read error on shutdown.
			} finally {
				reader.releaseLock();
			}
		})();

		void proc.exited.finally(markClosed);

		client = new AcpClient(
			proc,
			params.onUpdate,
			err => {
				markClosed();
				const detail = stderrTail.trim();
				params.onDisconnect(
					detail && !err.message.includes(detail)
						? new Error(`${err.message}: ${detail.slice(-400)}`)
						: err,
				);
			},
			{ detached: Boolean(spawnOpts.detached), sessionUpdates: { notices: true, compaction: true } },
		);

		const onAbort = () => {
			client?.close();
			bridge.close();
		};
		params.signal.addEventListener("abort", onAbort, { once: true });
		try {
			await client.initialize();
		} finally {
			params.signal.removeEventListener("abort", onAbort);
		}

		return {
			client,
			mcpServers: params.tools.length > 0 ? [bridge.mcpServerConfig] : [],
			additionalDirectories: bridge.additionalDirectories,
			closed: closed.promise,
			close: () => {
				markClosed();
				client?.close();
				bridge.close();
			},
		};
	} catch (error) {
		markClosed();
		client?.close();
		bridge.close();
		throw error;
	}
}

/**
 * Stateful, single-flight ACP host managing one `agy acp` process and conversation lifecycle.
 *
 * Key invariants:
 * - Single-flight `step()` execution per host instance (never overlaps two active turns).
 * - Setup operations (`initialize`, `newSession`, `loadSession`, `setConfigOption`) bounded by
 *   `startupTimeoutMs` (60s); NO blind 120s mid-stream stall kill during active LLM thinking.
 * - Live `⚠️ API error (attempt N): ...` / 429 interception cancels immediately instead of
 *   letting `agy` retry silently or leak error banners as assistant text.
 * - Tool calls parked up to `holdLimitMs` (165s < 180s MCP limit), then cleanly detached via
 *   `session/cancel` and resumed on the next turn without losing tool execution results.
 * - Full transcript reconciliation (`prunedAt`, `[shaken ~N tokens]`, omitted images) and
 *   SQLite `VACUUM INTO` checkpoint cloning for rewind/fork/recovery without full replay.
 * - Deduplicated external account-switch detection (`AgyAccountMonitor` + `AgyAccountTracker`).
 */
export class AgyAcpHost {
	readonly #geminiDir: string;
	readonly #binary: string;
	readonly #calculateCost: CostCalculator | undefined;
	readonly #holdLimitMs: number;
	readonly #cancelTimeoutMs: number;
	readonly #announcementTimeoutMs: number;
	readonly #startupTimeoutMs: number;
	readonly #idleStopMs: number;
	readonly #onIdleStop: (() => void) | undefined;
	readonly #onParkedDetached: (() => void) | undefined;
	readonly #workerFallback: boolean;
	readonly #maxReplayBytes: number;
	readonly #schedule: TimerScheduler;
	readonly #startTransport: StartTransportFn;
	readonly #requireToolAnnouncement: boolean;
	readonly #onNotice: AgyAcpHostOptions["onNotice"];
	readonly #ephemeral: boolean;
	readonly #conversationTailTracker: ConversationTailTracker;

	readonly #accountTracker: AgyAccountTracker;
	readonly #accountAvailability: AccountAvailability;
	readonly #accountMonitor: AgyAccountMonitor | undefined;
	readonly #findExternalStaleAcp:
		| ((cutoffMs: number) => Promise<ExternalAgyAcpProcess[]>)
		| undefined;
	#unsubscribeAccount: (() => void) | undefined;
	#credentialVersion = 0;
	#pendingAccountSwitch: AgyAccountSwitchEvent | undefined;
	#switchedSinceLastStep = false;

	#transport: ActiveTransport | undefined;
	#session: ActiveSession | undefined;
	#synced: SyncedHistoryState | undefined;
	#parked: ParkedToolBatch | undefined;
	readonly #queuedCalls: ParkedToolCall[] = [];
	#activeRequest: ActiveRequest | undefined;
	#activePrompt: ActivePrompt | undefined;
	readonly #promptsInFlight = new Set<ActivePrompt>();
	readonly #closingTransports = new Set<Promise<void>>();
	#loadingToken: symbol | undefined;
	#idleTimer: ScheduledTimer | undefined;
	#lastUsedContextTokens?: number;
	#stepMeasuredContextTokens?: number;
	#bufferedWarning: BufferedWarning | undefined;
	// ACP updates are keyed by ID. MCP carries a tool name, not the ACP ID; each announcement authorizes at most one call.
	readonly #announcements = new Map<string | symbol, string | null>();
	readonly #announcementWaiters = new Set<AnnouncementWaiter>();
	readonly #poisonedSessionIds = new Set<string>();
	readonly #ownedEphemeralSessionIds = new Set<string>();
	#lastUsedAt = Date.now();
	#hadTools = false;
	#disposed = false;

	constructor(options: AgyAcpHostOptions = {}) {
		this.#geminiDir = options.geminiDir ?? defaultGeminiDir();
		this.#binary = options.binary ?? resolveAgyBinary();
		this.#calculateCost = options.calculateCost;
		this.#holdLimitMs = options.holdLimitMs ?? DEFAULT_HOLD_LIMIT_MS;
		this.#cancelTimeoutMs = options.cancelTimeoutMs ?? DEFAULT_CANCEL_TIMEOUT_MS;
		this.#announcementTimeoutMs = options.announcementTimeoutMs ?? DEFAULT_ANNOUNCEMENT_TIMEOUT_MS;
		this.#startupTimeoutMs = options.startupTimeoutMs ?? DEFAULT_STARTUP_TIMEOUT_MS;
		this.#idleStopMs = options.idleStopMs ?? DEFAULT_IDLE_STOP_MS;
		this.#onIdleStop = options.onIdleStop;
		this.#onParkedDetached = options.onParkedDetached;
		this.#workerFallback = options.workerFallback ?? false;
		this.#maxReplayBytes = options.maxReplayBytes ?? DEFAULT_MAX_REPLAY_BYTES;
		this.#schedule = options.schedule ?? defaultScheduler;
		this.#startTransport = options.startTransport ?? defaultStartTransport;
		this.#requireToolAnnouncement = options.requireToolAnnouncement ?? true;
		this.#onNotice = options.onNotice;
		this.#ephemeral = options.ephemeral ?? false;
		this.#accountAvailability = options.accountAvailability ?? new AccountAvailability();
		this.#conversationTailTracker = options.conversationTailTracker ?? new ConversationTailTracker();

		if (
			this.#holdLimitMs <= 0 ||
			this.#cancelTimeoutMs <= 0 ||
			this.#holdLimitMs + this.#cancelTimeoutMs >= AGY_MCP_HARD_DEADLINE_MS
		) {
			throw new Error("Antigravity CLI cancellation must finish before its 180s MCP deadline");
		}

		if (options.readAccountFingerprint) {
			this.#accountTracker = new AgyAccountTracker(undefined, null, {
				readFingerprint: options.readAccountFingerprint,
			});
			this.#accountMonitor = options.accountMonitor;
		} else {
			this.#accountMonitor = options.disableAccountWatch
				? undefined
				: (options.accountMonitor ?? getSharedAccountMonitor());
			this.#accountTracker = new AgyAccountTracker(undefined, undefined, {
				readFingerprint: this.#accountMonitor
					? () => this.#accountMonitor!.probe()
					: () => Promise.resolve(undefined),
			});
		}
		if (options.findExternalStaleAcp) {
			this.#findExternalStaleAcp = options.findExternalStaleAcp;
		} else if (!options.disableAccountWatch && !options.readAccountFingerprint) {
			this.#findExternalStaleAcp = cutoffMs => findStaleExternalAgyAcp(cutoffMs);
		}

		if (this.#accountMonitor && !options.disableAccountWatch) {
			this.#unsubscribeAccount = this.#accountMonitor.subscribe(fp => {
				const sw = this.#accountTracker.observeFingerprint(fp);
				if (sw) this.#handleAccountSwitchObserved(sw);
			});
		}
	}

	get conversationId(): string | undefined {
		return this.#session?.id;
	}

	get isEphemeral(): boolean {
		return this.#ephemeral;
	}

	get hasPendingTurn(): boolean {
		return (
			this.#activePrompt !== undefined ||
			(this.#parked !== undefined && this.#parked.state !== "detached") ||
			this.#activeRequest !== undefined
		);
	}

	get pendingToolIds(): readonly string[] | undefined {
		return this.#parked && this.#parked.state !== "detached"
			? this.#parked.calls.map(item => item.call.id)
			: undefined;
	}

	get isBusy(): boolean {
		return this.#activeRequest !== undefined;
	}

	get hasTools(): boolean {
		return this.#hadTools || (this.#transport?.tools.size ?? 0) > 0;
	}

	get isAlive(): boolean {
		return this.#transport !== undefined;
	}

	get lastUsedAt(): number {
		return this.#lastUsedAt;
	}

	/**
	 * External check hook (e.g. triggered on account switch or retry).
	 * Returns true if a switch was detected and queued/applied.
	 */
	async checkAccountSwitch(): Promise<boolean> {
		if (this.#pendingAccountSwitch) return true;
		const sw = await this.#accountTracker.detectSwitch();
		if (!sw) return false;
		this.#handleAccountSwitchObserved(sw);
		return true;
	}

	async step(
		model: Model<Api>,
		context: Context,
		options: SimpleStreamOptions | undefined,
		stream: AssistantMessageEventStream,
	): Promise<void> {
		const writer = new StepWriter(model, stream, this.#calculateCost, options?.hideThinkingSummary);
		if (this.#disposed) {
			await writer.failFrom(new Error("Antigravity CLI host has been disposed"), options?.signal);
			return;
		}
		if (this.#activeRequest) {
			await writer.failFrom(new Error("Antigravity CLI is already running a request for this session"), options?.signal);
			return;
		}

		this.#cancelIdleTimer();
		this.#lastUsedAt = Date.now();

		const req: ActiveRequest = {
			writer,
			messages: context.messages,
			ownerSessionId: options?.sessionId,
			done: Promise.withResolvers<void>(),
			interrupted: Promise.withResolvers<never>(),
			controller: new AbortController(),
			aborted: false,
		};
		req.done.promise.catch(() => undefined);
		req.interrupted.promise.catch(() => undefined);
		this.#activeRequest = req;

		const signal = options?.signal;
		const onAbort = () => {
			req.aborted = true;
			this.#fail(createAbortError(signal, "Request was aborted"));
		};
		signal?.addEventListener("abort", onAbort, { once: true });

		let requestAccountId: string | undefined;
		try {
			if (signal?.aborted) onAbort();
			req.controller.signal.throwIfAborted();
			await (hostHelpers ??= loadSchemaHelpers());

			const opts = options as
				| (SimpleStreamOptions & {
						cwd?: string;
						toolChoice?: unknown;
						parentSessionId?: string;
						minimizeEffort?: boolean;
				  })
				| undefined;
			const cwd = opts?.cwd ?? process.cwd();
			const toolChoice = opts?.toolChoice;
			const requestSessionId = opts?.sessionId;
			const parentSessionId = opts?.parentSessionId;
			const reasoning =
				options?.disableReasoning || options?.forceReasoningOff
					? null
					: opts?.minimizeEffort
						? resolveMinimizedEffort(model)
						: options?.reasoning;
			const tools = normalizeTools(context, toolChoice);
			if (!this.#ephemeral && tools.length > 0) {
				this.#hadTools = true;
			}
			const toolsKey = canonicalJson(tools);
			const rawSystemPrompt = Array.isArray(context.systemPrompt)
				? context.systemPrompt.join("\n\n")
				: (context.systemPrompt ?? "");
			const systemPrompt = resolveEffectiveSystemPrompt(rawSystemPrompt, toolChoice, tools);
			const systemKey = systemPrompt;

			const isSideSession = typeof requestSessionId === "string" && requestSessionId.includes(":side:");
			const allowParkedFork = this.#ephemeral || toolChoice === "none" || isSideSession;
			const diagnosticFork = this.#ephemeral || allowParkedFork;
			let forkSkipReason: string | undefined;
			const lookupCommittedSynced = (
				convId: string,
				digest: string,
				forkMessageId?: string,
				prefixLength?: number,
			) =>
				this.#conversationTailTracker.getCommittedSynced(convId, digest, {
					// Also allow reading persisted `parked` ledgers for cross-restart tool recovery (`detachedToolResults`);
					// `resolveForkEligibility` still enforces whether `parked` is valid for the chosen plan mode.
					allowParked: true,
					geminiDir: this.#geminiDir,
					forkMessageId,
					prefixLength,
				});
			const reconcileOpts: ReconcileConversationOptions = {
				...(allowParkedFork
					? {
							allowTrailingToolResults: true,
							...(toolChoice !== "none" || isSideSession ? { allowPartialTrailingToolResults: true } : {}),
						}
					: { allowDetachedToolContinuation: true }),
				...(diagnosticFork ? { onFallback: (reason: string) => { forkSkipReason = reason; } } : {}),
			};
			let plan = reconcileConversation(context.messages, this.#synced, lookupCommittedSynced, reconcileOpts);
			// A watched live session stays bound until its account-change event retires the transport.
			const watchedAccount = this.#unsubscribeAccount && plan.kind === "resume" &&
				this.#session?.loaded && this.#session.systemKey === systemKey && this.#session.model === model.id &&
				this.#session.requestedEffort === reasoning && this.#transport?.toolsKey === toolsKey &&
				this.#transport.cwd === cwd && !this.#transport.transport.isRetiring?.() && this.#accountTracker.boundId;
			let credentialChanged = this.#switchedSinceLastStep;
			this.#switchedSinceLastStep = false;
			const fp = watchedAccount ? undefined : await this.#accountTracker.readFingerprint();
			const pendingSwitch = this.#pendingAccountSwitch ?? (fp && this.#accountTracker.observeFingerprint(fp));
			if (pendingSwitch) {
				this.#pendingAccountSwitch = undefined;
				this.#accountTracker.acknowledge(pendingSwitch.nextId);
				this.#credentialVersion++;
				credentialChanged = true;
			}
			const currentAccountHash = this.#currentAccountHash();
			requestAccountId = watchedAccount || fp?.id;
			this.#accountAvailability.check(requestAccountId);

			const currentTransport = this.#transport;
			const needTransportRestart =
				!currentTransport ||
				currentTransport.toolsKey !== toolsKey ||
				currentTransport.cwd !== cwd ||
				currentTransport.credentialVersion !== this.#credentialVersion ||
				Boolean(currentTransport.transport.isRetiring?.());

			const parkedIncompatible =
				this.#parked !== undefined &&
				this.#parked.state !== "detached" &&
				(needTransportRestart ||
					this.#session?.systemKey !== systemKey ||
					this.#session.model !== model.id ||
					this.#session.requestedEffort !== reasoning);

			if (
				plan.kind === "resume" &&
				(!this.#session ||
					toolChoice === "none" ||
					credentialChanged ||
					(plan.toolResults.length > 0 && !this.#parked))
			) {
				plan = reconcileConversation(context.messages, undefined, lookupCommittedSynced, reconcileOpts);
			}
			let shouldForkSession = false;
			let forkMessageIdToUse: string | undefined;
			const buildPlanForkOpts = (
				candidate: Extract<typeof plan, { kind: "resume_session" }>,
				allowParked: boolean,
			) => ({
				allowParked,
				geminiDir: this.#geminiDir,
				forkMessageId: candidate.forkMessageId,
				prefix:
					candidate.prefixLength !== undefined
						? context.messages.slice(0, candidate.prefixLength)
						: undefined,
			});
			if (plan.kind === "resume_session") {
				const evaluateResumeSessionPlan = (
					candidate: Extract<typeof plan, { kind: "resume_session" }>,
				): { ok: true; shouldFork: boolean; forkMsgId?: string } | { ok: false; reason?: string } => {
					const differentOwner =
						candidate.ownerSessionId !== undefined &&
						requestSessionId !== undefined &&
						candidate.ownerSessionId !== requestSessionId;
					const legacySideOrParent =
						candidate.ownerSessionId === undefined &&
						(parentSessionId !== undefined || isSideSession);
					const baseShouldFork =
						this.#ephemeral || toolChoice === "none" || isSideSession || differentOwner || legacySideOrParent;
					const allowParked = baseShouldFork
						? allowParkedFork
						: Boolean(candidate.detachedToolResults?.length);
					const preEligibility = this.#conversationTailTracker.resolveForkEligibility(
						candidate.conversationId,
						candidate.digest,
						buildPlanForkOpts(candidate, allowParked),
					);
					const hardReasons: string[] = [];
					if (credentialChanged) hardReasons.push("credentialChanged");
					if (this.#poisonedSessionIds.has(candidate.conversationId)) hardReasons.push("poisoned");
					if (
						this.#synced !== undefined &&
						this.#session?.id === candidate.conversationId &&
						preEligibility !== "historical"
					) {
						hardReasons.push("sameLiveSession");
					}
					if (
						candidate.accountHash !== undefined &&
						currentAccountHash !== undefined &&
						candidate.accountHash !== currentAccountHash
					) {
						hardReasons.push("accountHashMismatch");
					}
					if (hardReasons.length > 0) {
						return { ok: false, reason: `hard_disqualified(${hardReasons.join(",")})` };
					}
					if (!preEligibility) {
						return {
							ok: false,
							reason: `canForkAt_false(${this.#conversationTailTracker.describeState(candidate.conversationId, candidate.digest)},allowParked=${allowParked})`,
						};
					}
					return {
						ok: true,
						shouldFork: baseShouldFork || preEligibility === "historical",
						forkMsgId: preEligibility === "historical" ? candidate.forkMessageId : undefined,
					};
				};

				const firstEval = evaluateResumeSessionPlan(plan);
				if (firstEval.ok) {
					shouldForkSession = firstEval.shouldFork;
					forkMessageIdToUse = firstEval.forkMsgId;
				} else {
					if (diagnosticFork && firstEval.reason) forkSkipReason = firstEval.reason;
					// Try scanning backward past this disqualified anchor (e.g. an earlier clean conversation
					// before an aborted/foreign/switched turn) while preserving `forkSkipReason` if none exists.
					const rejectedConvId = plan.conversationId;
					const rejectedDigest = plan.digest;
					const fallbackPlan = reconcileConversation(context.messages, undefined, lookupCommittedSynced, {
						...reconcileOpts,
						onFallback: undefined,
						isAnchorUsable: cand => {
							if (cand.conversationId === rejectedConvId && cand.digest === rejectedDigest) return false;
							const probePlan: Extract<typeof plan, { kind: "resume_session" }> = {
								kind: "resume_session",
								conversationId: cand.conversationId,
								digest: cand.digest,
								prefixLength: cand.prefix.length,
								...(cand.forkMessageId ? { forkMessageId: cand.forkMessageId } : {}),
								...(cand.accountHash ? { accountHash: cand.accountHash } : {}),
								...(cand.ownerSessionId ? { ownerSessionId: cand.ownerSessionId } : {}),
								...(cand.hasIntermediateTurns ? { hasIntermediateTurns: true } : {}),
								input: [],
							};
							return evaluateResumeSessionPlan(probePlan).ok;
						},
					});
					if (fallbackPlan.kind === "resume_session") {
						const secondEval = evaluateResumeSessionPlan(fallbackPlan);
						if (secondEval.ok) {
							plan = fallbackPlan;
							shouldForkSession = secondEval.shouldFork;
							forkMessageIdToUse = secondEval.forkMsgId;
							forkSkipReason = undefined;
						} else {
							plan = { kind: "fresh", replay: [...context.messages] };
						}
					} else {
						plan = { kind: "fresh", replay: [...context.messages] };
					}
				}
			}

			if (plan.kind !== "resume") {
				await this.#awaitSetup(this.#resetActiveTurn());
			} else if (parkedIncompatible && this.#parked) {
				const parked = this.#parked;
				this.#detachParked(parked);
				if (parked.drain) await this.#awaitSetup(parked.drain);
			}

			if (needTransportRestart) {
				const parked = this.#parked;
				if (parked) {
					this.#detachParked(parked);
					if (parked.drain) await this.#awaitSetup(parked.drain);
				}
				await this.#startOrRestartTransport(tools, toolsKey, cwd, req);
			}

			let cowShakenSessionId: string | undefined;
			const baselineForCowShake =
				plan.kind === "resume"
					? this.#synced
					: plan.kind === "resume_session" && !shouldForkSession && !this.#ephemeral
						? lookupCommittedSynced(
								plan.conversationId,
								plan.digest,
								plan.forkMessageId,
								plan.prefixLength,
							)
						: undefined;
			const sourceConvForCowShake =
				plan.kind === "resume"
					? this.#session?.id
					: plan.kind === "resume_session" && !shouldForkSession && !this.#ephemeral
						? plan.conversationId
						: undefined;
			if (
				!this.#ephemeral &&
				sourceConvForCowShake &&
				baselineForCowShake &&
				resolveConversationDbPath(this.#geminiDir, sourceConvForCowShake)
			) {
				const shaken = collectShakenToolReplacements(baselineForCowShake, context.messages);
				if (
					shaken.savedBytes >= MIN_DB_SHAKE_SAVED_BYTES &&
					canShakeConversationDb({
						geminiDir: this.#geminiDir,
						sourceConversationId: sourceConvForCowShake,
						replacements: shaken.replacements,
						inlineFifoBySha256: shaken.inlineFifoBySha256,
					})
				) {
					const parked = this.#parked;
					if (parked && parked.state === "parked") {
						this.#detachParked(parked);
						if (parked.drain) await this.#awaitSetup(parked.drain);
					}
					cowShakenSessionId = cloneShakenConversationDb({
						geminiDir: this.#geminiDir,
						sourceConversationId: sourceConvForCowShake,
						replacements: shaken.replacements,
						inlineFifoBySha256: shaken.inlineFifoBySha256,
					});
				}
			}
			if (plan.kind === "resume" && this.#synced && !cowShakenSessionId) {
				req.preserveDbBaselineFrom = this.#synced;
			} else if (plan.kind === "resume_session" && !this.#ephemeral && !cowShakenSessionId) {
				req.preserveDbBaselineFrom =
					baselineForCowShake ??
					lookupCommittedSynced(
						plan.conversationId,
						plan.digest,
						plan.forkMessageId,
						plan.prefixLength,
					);
			}

			let sessionIdToLoad: string | undefined;
			let sessionIdToFork: string | undefined;
			if (plan.kind === "resume") {
				const session = this.#session;
				if (!session) throw new Error("Antigravity CLI conversation was lost");
				if (cowShakenSessionId) {
					sessionIdToLoad = cowShakenSessionId;
				} else if (!session.loaded || session.systemKey !== systemKey) {
					sessionIdToLoad = session.id;
				}
			} else if (plan.kind === "resume_session") {
				const allowParked = shouldForkSession
					? allowParkedFork
					: Boolean(plan.detachedToolResults?.length);
				const eligibility = this.#conversationTailTracker.resolveForkEligibility(
					plan.conversationId,
					plan.digest,
					buildPlanForkOpts(plan, allowParked),
				);
				if (!eligibility) {
					if (diagnosticFork) {
						forkSkipReason = `canForkAt_false(${this.#conversationTailTracker.describeState(plan.conversationId, plan.digest)},allowParked=${allowParked})`;
					}
					if (cowShakenSessionId) {
						removeConversationDb(this.#geminiDir, cowShakenSessionId);
						cowShakenSessionId = undefined;
					}
					req.preserveDbBaselineFrom = undefined;
					plan = { kind: "fresh", replay: [...context.messages] };
				} else {
					if (eligibility === "historical") {
						if (cowShakenSessionId) {
							removeConversationDb(this.#geminiDir, cowShakenSessionId);
							cowShakenSessionId = undefined;
						}
						shouldForkSession = true;
						forkMessageIdToUse = plan.forkMessageId;
					}
					if (shouldForkSession) {
						sessionIdToFork = plan.conversationId;
					} else {
						sessionIdToLoad = cowShakenSessionId ?? plan.conversationId;
					}
				}
			}

			const attachId = sessionIdToFork ?? sessionIdToLoad;
			if (attachId) {
				try {
					if (cowShakenSessionId) {
						await this.#awaitSetup(this.#closeCurrentSession());
					}
					await this.#awaitSetup(
						this.#attachSession(
							attachId,
							sessionIdToFork ? "fork" : "resume",
							systemPrompt,
							cwd,
							sessionIdToFork ? forkMessageIdToUse : undefined,
						),
					);
					if (plan.kind === "resume_session" && !cowShakenSessionId) {
						const postAllowParked = sessionIdToFork
							? allowParkedFork
							: Boolean(plan.detachedToolResults?.length);
						const postEligibility = this.#conversationTailTracker.resolveForkEligibility(
							attachId,
							plan.digest,
							buildPlanForkOpts(plan, postAllowParked),
						);
						const anchoredHistoricalFork = Boolean(sessionIdToFork && forkMessageIdToUse);
						const postValid = anchoredHistoricalFork
							? postEligibility === "historical"
							: postEligibility === "tail" || postEligibility === "unknown";
						if (!postValid) {
							if (diagnosticFork) {
								forkSkipReason = `canForkAt_post_attach(${this.#conversationTailTracker.describeState(attachId, plan.digest)},allowParked=${postAllowParked})`;
							}
							req.preserveDbBaselineFrom = undefined;
							plan = { kind: "fresh", replay: [...context.messages] };
						}
					}
				} catch (error) {
					if (cowShakenSessionId) {
						removeConversationDb(this.#geminiDir, cowShakenSessionId);
						cowShakenSessionId = undefined;
					}
					req.preserveDbBaselineFrom = undefined;
					if (
						req.controller.signal.aborted ||
						!this.#transport ||
						!unavailableSession(error) ||
						(!(error instanceof SessionUnavailableError) && isQuotaOrAuthError(error))
					) {
						throw error;
					}
					if (diagnosticFork) {
						forkSkipReason = "attach_unavailable";
					}
					this.#takeParked();
					plan = { kind: "fresh", replay: [...context.messages] };
				}
			}

			const capabilities = this.#requireTransport().transport.client.promptCapabilities;
			const media = {
				image: (model.input?.includes("image") ?? true) && capabilities?.image !== false,
				audio: !!model.input?.includes("audio") && capabilities?.audio === true,
			};
			let freshPromptBlocks: AcpPromptBlock[] | undefined;

			if (plan.kind === "fresh") {
				if (
					diagnosticFork &&
					forkSkipReason &&
					context.messages.some(m => m.role === "assistant" || m.role === "toolResult")
				) {
					console.warn(`[antigravity-acp] Fork skipped (${forkSkipReason}); falling back to cold replay.`);
				}
				// A replay is conversation history, never a system instruction.
				let replay;
				try {
					replay = buildReplayPromptBlocks(plan.replay, this.#maxReplayBytes, {
						requireFullHistory: this.#ephemeral || toolChoice === "none",
						media,
					});
				} catch (error) {
					if (diagnosticFork && forkSkipReason && error instanceof Error && error.message.startsWith("ACP context too large:")) {
						throw new ContextOverflowError(`${error.message} [fork skipped: ${forkSkipReason}]`);
					}
					throw error;
				}
				if (replay.omittedBytes > 0) console.warn(`[antigravity-acp] Cold replay omitted ${replay.omittedBytes} bytes to fit the ACP input budget. The local transcript is unchanged.`);
				freshPromptBlocks = replay.blocks;
				const activeTransport = this.#requireTransport();
				await this.#awaitSetup(this.#closeCurrentSession());
				const newSessionPromise = activeTransport.transport.client.newSession({
					cwd,
					systemPrompt: systemPrompt || undefined,
					mcpServers: activeTransport.transport.mcpServers,
					additionalDirectories: activeTransport.transport.additionalDirectories,
				});
				void newSessionPromise.then(
					info => {
						if (
							this.#disposed ||
							this.#transport !== activeTransport ||
							this.#activeRequest !== req ||
							req.controller.signal.aborted
						) {
							void activeTransport.transport.client
								.closeSession({ sessionId: info.sessionId })
								.catch(() => undefined)
								.finally(() => {
									if (this.#ephemeral && info.sessionId) {
										removeConversationDb(this.#geminiDir, info.sessionId);
									}
								});
						}
					},
					() => undefined,
				);
				const created = await this.#awaitSetup(newSessionPromise);
				if (this.#ephemeral && created.sessionId) {
					this.#ownedEphemeralSessionIds.add(created.sessionId);
				}
				this.#adoptSession(created, systemKey);
			}

			await this.#awaitSetup(this.#applyModelConfig(model, reasoning));
			req.controller.signal.throwIfAborted();
			req.writer.markPromptDispatched();

			if (plan.kind === "resume") {
				const parked = this.#parked;
				if (parked?.drain) await this.#awaitSetup(parked.drain);

				if (parked?.state === "detached") {
					this.#takeParked();
					this.#sendPrompt(buildToolContinuation(plan.toolResults, plan.input, true, media).prompt);
				} else {
					for (const item of parked?.calls ?? []) item.expiry.cancel();
					const { replies, prompt: steeringBlocks } = buildToolContinuation(plan.toolResults, plan.input, false, media);
					if (steeringBlocks.length > 0) {
						const priorPrompt = this.#activePrompt;
						this.#sendPrompt(steeringBlocks);
						if (priorPrompt) {
							await this.#awaitSetup(
								withTimeout(
									priorPrompt.response.promise,
									this.#cancelTimeoutMs,
									"Antigravity CLI did not accept steering",
									{ schedule: this.#schedule },
								),
							);
						}
					}
					if (parked?.drain) await this.#awaitSetup(parked.drain);
					if (replies.size) {
						if (this.#parked !== parked || !parked || parked.state !== "parked") {
							throw new Error("Antigravity CLI tool continuation was interrupted");
						}
						if (this.#session?.id) {
							this.#conversationTailTracker.markInFlight(this.#session.id, this.#ephemeral ? undefined : this.#geminiDir);
						}
						this.#takeParked();
						for (const item of parked.calls) item.settle(replies.get(item.call.id)!);
						if (this.#queuedCalls.length) this.#parkAndYield(req);
					} else if (steeringBlocks.length === 0) {
						throw new Error("Antigravity CLI has nothing new to send for this request");
					}
				}
			} else if (plan.kind === "resume_session") {
				let inputBlocks: AcpPromptBlock[];
				if (plan.detachedToolResults?.length) {
					inputBlocks = buildToolContinuation(plan.detachedToolResults, plan.input, true, media).prompt;
				} else if (plan.hasIntermediateTurns) {
					const deltaReplay = buildReplayPromptBlocks(plan.input, this.#maxReplayBytes, {
						requireFullHistory: this.#ephemeral || toolChoice === "none",
						media,
					});
					if (deltaReplay.omittedBytes > 0) {
						console.warn(
							`[antigravity-acp] Delta replay omitted ${deltaReplay.omittedBytes} bytes to fit the ACP input budget. The local transcript is unchanged.`,
						);
					}
					inputBlocks = deltaReplay.blocks;
				} else {
					inputBlocks = plan.input.flatMap(m => messageToPromptBlocks(m, media));
				}
				if (inputBlocks.length === 0) {
					throw new Error("Antigravity CLI has nothing new to send for this request");
				}
				this.#sendPrompt(inputBlocks);
			} else {
				if (!freshPromptBlocks?.length) {
					throw new Error("Antigravity CLI has nothing new to send for this request");
				}
				this.#sendPrompt(freshPromptBlocks);
			}

			await req.done.promise;
		} catch (error) {
			if (!req.aborted) this.#accountAvailability.observe(requestAccountId, error);
			if (!req.controller.signal.aborted) this.#fail(error);
			const rawErr = req.aborted || isAbortError(error)
				? createAbortError(signal, "Request was aborted")
				: error instanceof Error
					? error
					: new Error(String(error));
			if (!writer.done) {
				const aborted = req.aborted || isAbortError(rawErr);
				let hint: string | undefined;
				const cutoff = this.#accountMonitor?.lastPreviousAccountObservedAt;
				if (!aborted && cutoff && this.#findExternalStaleAcp && extractErrorHttpStatus(rawErr) === 401) {
					const stale = await this.#findExternalStaleAcp(cutoff).catch(() => []);
					hint = formatStaleExternalAgyAcpHint(stale);
				}
				await writer.failFrom(rawErr, signal, aborted, hint);
			}
		} finally {
			signal?.removeEventListener("abort", onAbort);
			if (this.#ephemeral && !this.#activePrompt && !this.#parked && this.#session?.loaded) {
				await withTimeout(
					this.#closeCurrentSession(),
					this.#cancelTimeoutMs,
					"Antigravity CLI ephemeral session close timed out",
					{ schedule: this.#schedule },
				).catch(() => undefined);
			}
			if (this.#activeRequest === req) {
				this.#activeRequest = undefined;
			}
			this.#lastUsedAt = Date.now();
			if (!this.#activeRequest && this.#transport?.transport.isRetiring?.()) {
				this.#stopTransport();
			} else {
				this.#scheduleIdleStop();
			}
		}
	}

	/** OMP has ended the agent loop without another tool-result delivery step. */
	abandonPendingTools(): void {
		if (!this.#parked || (this.#activeRequest && !this.#activeRequest.writer.done)) return;
		this.#poisonSession(this.#session?.id);
		this.#stopTransport();
		this.#session = undefined;
	}

	close(): void {
		this.#cancelIdleTimer();
		this.#fail(new Error("Antigravity CLI session closed"));
		this.#session = undefined;
		this.#synced = undefined;
		this.#cleanupOwnedEphemeralDbs();
		this.#unsubscribeAccount?.();
		this.#unsubscribeAccount = undefined;
	}

	async dispose(): Promise<void> {
		this.#disposed = true;
		this.close();
		if (this.#closingTransports.size > 0) {
			await withTimeout(
				Promise.all([...this.#closingTransports]),
				this.#cancelTimeoutMs,
				"Antigravity CLI did not exit",
				{ schedule: this.#schedule },
			).catch(() => undefined);
		}
	}

	#handleAccountSwitchObserved(ev: AgyAccountSwitchEvent): void {
		// Never allow an old-account `agy acp` process to survive an account switch (whether
		// idle, parked waiting for an OMP tool, or streaming mid-turn): a surviving old-account
		// process can block account switching or overwrite credentials on token refresh.
		this.#accountTracker.acknowledge(ev.nextId);
		this.#credentialVersion++;
		this.#switchedSinceLastStep = true;
		this.#pendingAccountSwitch = undefined;
		this.#session = undefined;
		this.#synced = undefined;
		if (!this.#activeRequest) {
			// Idle or parked on an OMP tool: killing the old process loses zero work because
			// OMP owns tool execution and the next step will replay cleanly on the new account.
			this.#stopTransport();
			return;
		}
		this.#fail(new Error(ACCOUNT_SWITCH_RESET_MESSAGE));
	}

	#currentAccountHash(): string | undefined {
		const id = this.#accountTracker.boundId;
		return id ? sha256Hex(id).slice(0, 16) : undefined;
	}

	async #awaitSetup<T>(promise: Promise<T>): Promise<T> {
		const req = this.#activeRequest;
		if (!req) throw new Error("Antigravity CLI request ended during setup");
		return withTimeout(
			Promise.race([promise, req.interrupted.promise]),
			this.#startupTimeoutMs,
			"Antigravity CLI setup timed out",
			{ schedule: this.#schedule },
		);
	}

	#requireTransport(): ActiveTransport {
		if (!this.#transport) {
			throw new Error("Antigravity CLI process is unavailable");
		}
		return this.#transport;
	}

	#cancelIdleTimer(): void {
		this.#idleTimer?.cancel();
		this.#idleTimer = undefined;
	}

	#scheduleIdleStop(): void {
		this.#cancelIdleTimer();
		if (this.#disposed || !this.#transport || this.hasPendingTurn || this.#idleStopMs <= 0) {
			return;
		}
		this.#idleTimer = this.#schedule(this.#idleStopMs, () => {
			this.#idleTimer = undefined;
			if (this.#transport && !this.hasPendingTurn) {
				this.#stopTransport();
				this.#onIdleStop?.();
			}
		});
	}

	async #startOrRestartTransport(
		tools: readonly McpToolDefinition[],
		toolsKey: string,
		cwd: string,
		req: ActiveRequest,
	): Promise<void> {
		const detached = this.#parked?.state === "detached" ? this.#parked : undefined;
		const savedSynced = this.#synced;
		this.#stopTransport();
		if (detached) {
			this.#parked = detached;
			this.#synced = savedSynced;
		}

		const token = Symbol("transport");
		const startPromise = this.#startTransport({
			geminiDir: this.#geminiDir,
			binary: this.#binary,
			cwd,
			tools,
			signal: req.controller.signal,
			onCall: async (name, args, conversationId) => {
				try {
					return await this.#onMcpCall(token, name, args, conversationId);
				} catch (error) {
					if (this.#transport?.token === token) {
						this.#fail(error);
					}
					return makeMcpErrorOutput("Tool transport failed; the turn was stopped.");
				}
			},
			onUpdate: update => {
				if (this.#transport?.token !== token) return;
				try {
					this.#onSessionUpdate(update);
				} catch (error) {
					this.#fail(error);
				}
			},
			onDisconnect: error => {
				if (this.#transport?.token !== token) return;
				this.#fail(error);
			},
			onRetiring: () => {
				if (this.#transport?.token !== token) return;
				// Release immediately when idle OR parked waiting on an OMP tool (no active LLM stream),
				// so a long-running bash/subagent tool never pins a retiring agy process alive.
				if (!this.#activeRequest) {
					this.#stopTransport();
				}
			},
		});

		startPromise.then(
			t => {
				if (req.controller.signal.aborted) t.close();
			},
			() => undefined,
		);

		const transport = await this.#awaitSetup(startPromise);
		if (req.controller.signal.aborted || this.#activeRequest !== req) {
			transport.close();
			throw createAbortError(req.controller.signal, "Request was aborted");
		}

		const exitPromise = transport.closed.finally(() => {
			this.#closingTransports.delete(exitPromise);
		});
		this.#closingTransports.add(exitPromise);

		this.#transport = {
			token,
			transport,
			tools: new Map(tools.map(t => [t.name, t])),
			toolsKey,
			cwd,
			credentialVersion: this.#credentialVersion,
		};
		if (this.#session) {
			this.#session.loaded = false;
		}
	}

	async #attachSession(
		sessionId: string,
		mode: "resume" | "fork",
		systemPrompt: string,
		cwd: string,
		forkMessageId?: string,
	): Promise<void> {
		const transport = this.#requireTransport();
		const { client, mcpServers, additionalDirectories } = transport.transport;
		const req = this.#activeRequest;
		const token = Symbol(mode);
		this.#loadingToken = token;
		try {
			const params = {
				sessionId,
				cwd,
				systemPrompt: systemPrompt || undefined,
				mcpServers,
				additionalDirectories,
			};
			let info: AcpSessionInfo;
			if (mode === "fork") {
				if (!client.forkSession) throw new SessionUnavailableError("ACP transport does not support session/fork");
				await this.#closeCurrentSession();
				req?.controller.signal.throwIfAborted();
				info = await client.forkSession(
					forkMessageId ? { ...params, forkMessageId } : params,
				);
				if (!info.sessionId || info.sessionId === sessionId) {
					throw new SessionUnavailableError("ACP session/fork did not return a distinct sessionId");
				}
			} else {
				info = client.resumeSession ? await client.resumeSession(params) : await client.loadSession(params);
			}
			if (this.#ephemeral && mode === "fork" && info.sessionId && info.sessionId !== sessionId) {
				this.#ownedEphemeralSessionIds.add(info.sessionId);
			}
			if (this.#transport !== transport || this.#activeRequest !== req || req?.controller.signal.aborted) {
				if (mode === "fork") {
					void client
						.closeSession({ sessionId: info.sessionId })
						.catch(() => undefined)
						.finally(() => {
							if (this.#ownedEphemeralSessionIds.delete(info.sessionId)) {
								removeConversationDb(this.#geminiDir, info.sessionId);
							}
						});
				}
				throw new Error(`Antigravity CLI session/${mode} was interrupted`);
			}
			this.#adoptSession(info, systemPrompt);
		} finally {
			if (this.#loadingToken === token) this.#loadingToken = undefined;
		}
	}

	#cleanupOwnedEphemeralDbs(onlySessionId?: string): void {
		if (!this.#ephemeral || this.#ownedEphemeralSessionIds.size === 0) return;
		if (onlySessionId) {
			if (this.#ownedEphemeralSessionIds.delete(onlySessionId)) {
				removeConversationDb(this.#geminiDir, onlySessionId);
			}
			return;
		}
		for (const id of [...this.#ownedEphemeralSessionIds]) {
			this.#ownedEphemeralSessionIds.delete(id);
			removeConversationDb(this.#geminiDir, id);
		}
	}

	async #closeCurrentSession(): Promise<void> {
		const session = this.#session;
		this.#session = undefined;
		if (!session) return;
		if (!session.loaded || !this.#transport) {
			this.#cleanupOwnedEphemeralDbs(session.id);
			return;
		}
		try {
			await this.#transport.transport.client.closeSession({ sessionId: session.id });
		} catch {
			// Best effort — older agy builds or already-closed sessions may reject session/close.
		} finally {
			this.#cleanupOwnedEphemeralDbs(session.id);
		}
	}

	#preserveToolBaselines(
		next: SyncedHistoryState,
		prev: SyncedHistoryState | undefined,
	): SyncedHistoryState {
		if (!prev) return next;
		const limit = Math.min(prev.entries.length, next.entries.length);
		for (let i = 0; i < limit; i++) {
			const prevEntry = prev.entries[i];
			const nextEntry = next.entries[i];
			if (prevEntry && nextEntry) {
				if (prevEntry.forkMessageId) {
					nextEntry.forkMessageId = prevEntry.forkMessageId;
				} else {
					delete nextEntry.forkMessageId;
				}
			}
			const prevTool = prevEntry?.toolResult;
			const nextTool = nextEntry?.toolResult;
			if (prevTool && nextTool && prevTool.id === nextTool.id && prevTool.textBytes !== undefined && prevTool.textSha256) {
				nextTool.textBytes = prevTool.textBytes;
				nextTool.textSha256 = prevTool.textSha256;
			}
		}
		return next;
	}

	#adoptSession(info: AcpSessionInfo, systemKey: string): void {
		this.#session = {
			id: info.sessionId,
			systemKey,
			loaded: true,
			config: new AgySessionConfig(info.configOptions),
		};
		this.#lastUsedContextTokens = undefined;
		this.#stepMeasuredContextTokens = undefined;
	}

	async #applyModelConfig(model: Model<Api>, reasoning: string | null | undefined): Promise<void> {
		const session = this.#session;
		if (!session) throw new Error("Antigravity CLI conversation is unavailable");
		const client = this.#requireTransport().transport.client;
		await session.config.select(model, reasoning, (configId, value) =>
			client.setConfigOption({ sessionId: session.id, configId, value }),
		);
		if (session.model !== model.id) session.unreported = undefined;
		session.model = model.id;
		session.requestedEffort = reasoning;
	}

	#sendPrompt(rawBlocks: AcpPromptBlock[]): void {
		const session = this.#session;
		if (!session) throw new Error("Antigravity CLI conversation is unavailable");
		const blocks = coalescePromptBlocks(rawBlocks);
		assertPromptBudget(blocks);

		const prompt: ActivePrompt = {
			conversationId: session.id,
			modelId: session.model!,
			response: Promise.withResolvers<AcpPromptResponse>(),
			stopped: Promise.withResolvers<never>(),
			cancelling: false,
		};
		prompt.stopped.promise.catch(() => undefined);
		this.#bufferedWarning = undefined;
		this.#stepMeasuredContextTokens = undefined;
		this.#announcements.clear();
		this.#activePrompt = prompt;
		this.#promptsInFlight.add(prompt);
		this.#conversationTailTracker.markInFlight(session.id, this.#ephemeral ? undefined : this.#geminiDir);

		prompt.response.promise
			.then(
				res => {
					if (!this.#promptsInFlight.delete(prompt)) return;
					// Steering and deadline cancellation can settle an older, already superseded prompt.
					if (res.usage && this.#session === session && session.model === prompt.modelId) {
						this.#recordPromptCumulativeUsage(session, prompt, res.usage);
					}
					this.#onPromptComplete(prompt, res);
				},
				err => {
					this.#promptsInFlight.delete(prompt);
					if (this.#activePrompt === prompt && !prompt.cancelling) {
						this.#fail(err);
					}
				},
			)
			.catch(err => this.#fail(err));

		try {
			this.#requireTransport()
				.transport.client.prompt({ sessionId: session.id, prompt: blocks })
				.then(prompt.response.resolve, prompt.response.reject);
		} catch (error) {
			prompt.response.reject(error instanceof Error ? error : new Error(String(error)));
		}
	}

	#recordPromptCumulativeUsage(
		session: ActiveSession,
		prompt: ActivePrompt,
		rawUsage: AcpPromptResponse["usage"] | Record<string, unknown> | undefined,
	): void {
		if (!rawUsage || typeof rawUsage !== "object") return;
		const u = usageCounters(rawUsage as Record<string, unknown>);
		if (this.#activePrompt === prompt && !prompt.cancelling && u.used !== undefined) {
			this.#lastUsedContextTokens = u.used;
			this.#stepMeasuredContextTokens = u.used;
		}
		const hasAnyCounter =
			u.input !== undefined ||
			u.output !== undefined ||
			u.cacheRead !== undefined ||
			u.cacheWrite !== undefined ||
			u.thought !== undefined;
		if (!hasAnyCounter) return;

		const acc = (prompt.accountedUsage ??= {
			inputTokens: 0,
			outputTokens: 0,
			cachedReadTokens: 0,
			cachedWriteTokens: 0,
			thoughtTokens: 0,
		});
		if (u.thought !== undefined) {
			acc.hasThoughtCounter = true;
		}
		const nextInput = u.input !== undefined ? Math.max(acc.inputTokens, u.input) : acc.inputTokens;
		const nextOutput = u.output !== undefined ? Math.max(acc.outputTokens, u.output) : acc.outputTokens;
		const nextCacheRead =
			u.cacheRead !== undefined ? Math.max(acc.cachedReadTokens, u.cacheRead) : acc.cachedReadTokens;
		const nextCacheWrite =
			u.cacheWrite !== undefined ? Math.max(acc.cachedWriteTokens, u.cacheWrite) : acc.cachedWriteTokens;
		const nextThought =
			u.thought !== undefined ? Math.max(acc.thoughtTokens, u.thought) : acc.thoughtTokens;

		const dInput = nextInput - acc.inputTokens;
		const dOutput = nextOutput - acc.outputTokens;
		const dCacheRead = nextCacheRead - acc.cachedReadTokens;
		const dCacheWrite = nextCacheWrite - acc.cachedWriteTokens;
		const dThought = nextThought - acc.thoughtTokens;

		acc.inputTokens = nextInput;
		acc.outputTokens = nextOutput;
		acc.cachedReadTokens = nextCacheRead;
		acc.cachedWriteTokens = nextCacheWrite;
		acc.thoughtTokens = nextThought;

		const stepInputSide = dInput + dCacheRead + dCacheWrite;
		if (stepInputSide > 0) {
			prompt.lastStepInputSide = (prompt.lastStepInputSide ?? 0) + stepInputSide;
		}

		if (
			dInput === 0 &&
			dOutput === 0 &&
			dCacheRead === 0 &&
			dCacheWrite === 0 &&
			dThought === 0 &&
			session.unreported
		) {
			return;
		}
		const prev = session.unreported;
		const includeThought =
			acc.hasThoughtCounter === true || prev?.thoughtTokens !== undefined;
		session.unreported = {
			inputTokens: (prev?.inputTokens ?? 0) + dInput,
			outputTokens: (prev?.outputTokens ?? 0) + dOutput,
			cachedReadTokens: (prev?.cachedReadTokens ?? 0) + dCacheRead,
			cachedWriteTokens: (prev?.cachedWriteTokens ?? 0) + dCacheWrite,
			...(includeThought ? { thoughtTokens: (prev?.thoughtTokens ?? 0) + dThought } : {}),
		};
	}

	#settleUsage(writer: StepWriter, current?: AcpPromptResponse["usage"], prompt?: ActivePrompt) {
		const session = this.#session;
		if (!session || writer.done || writer.output.model !== session.model) return;
		const usage = session.unreported;
		session.unreported = undefined;
		// Occupancy belongs to the current step's context, never to stale steps or the sum of several prompts.
		const stepEst = prompt?.lastStepInputSide;
		const stepMeasured = this.#stepMeasuredContextTokens;
		this.#stepMeasuredContextTokens = undefined;
		if (prompt) prompt.lastStepInputSide = undefined;
		const used =
			stepMeasured !== undefined && (stepMeasured > 0 || !stepEst)
				? stepMeasured
				: stepEst;
		if (used !== undefined && used > 0) {
			this.#lastUsedContextTokens = used;
		}
		if (usage || used !== undefined) {
			writer.applyUsage({ ...usage, ...(used !== undefined ? { used } : {}) });
		}
	}

	#takeParked(output?: McpToolOutput): void {
		const parked = this.#parked;
		this.#parked = undefined;
		for (const item of parked?.calls ?? []) {
			item.expiry.cancel();
			if (output) item.settle(output);
		}
	}

	#settleQueued(output: McpToolOutput): void {
		for (const item of this.#queuedCalls.splice(0)) {
			item.expiry.cancel();
			item.settle(output);
		}
	}

	#detachParked(parked: ParkedToolBatch): void {
		if (this.#parked !== parked || parked.state !== "parked") return;
		const hadQueued = this.#queuedCalls.length > 0;
		const sessionId = this.#session?.id;
		const synced = this.#synced;
		const ledgerDir = this.#ephemeral ? undefined : this.#geminiDir;
		const detachToken =
			!this.#ephemeral && !hadQueued && sessionId && synced
				? this.#conversationTailTracker.beginControlledDetach(sessionId, synced.digest, ledgerDir)
				: undefined;
		for (const item of parked.calls) item.expiry.cancel();
		this.#settleQueued(
			makeMcpErrorOutput("Tool call cancelled before execution: the turn was interrupted."),
		);
		parked.state = "cancelling";
		parked.drain = this.#cancelActivePrompt(detachToken ? sessionId : undefined).then(() => {
			if (this.#parked !== parked) {
				throw new Error("Antigravity CLI tool call was interrupted during cancellation");
			}
			parked.state = "detached";
			const output = makeMcpErrorOutput("Tool transport cancelled while the host continues execution; the actual result will follow in a new turn.");
			for (const item of parked.calls) item.settle(output);
			if (detachToken && sessionId && synced && this.#session?.id === sessionId && this.#synced === synced) {
				this.#conversationTailTracker.restoreParkedAfterDetach(sessionId, synced.digest, synced, detachToken, ledgerDir);
			}
			this.#onParkedDetached?.();
			if (!this.#activeRequest) {
				this.#scheduleIdleStop();
			}
		});
		parked.drain.catch(err => this.#fail(err));
	}

	#cancelActivePrompt(preserveDetachForConversationId?: string): Promise<void> {
		const prompt = this.#activePrompt;
		if (!prompt) return Promise.resolve();
		if (prompt.cancellation) return prompt.cancellation;
		prompt.cancelling = true;
		if (preserveDetachForConversationId !== prompt.conversationId) {
			this.#conversationTailTracker.markDirty(prompt.conversationId, this.#ephemeral ? undefined : this.#geminiDir);
		}
		prompt.cancellation = (async () => {
			const client = this.#requireTransport().transport.client;
			const [, res] = await withTimeout(
				Promise.race([
					Promise.all([
						client.cancel({ sessionId: prompt.conversationId }),
						prompt.response.promise,
					]),
					prompt.stopped.promise,
				]),
				this.#cancelTimeoutMs,
				"Antigravity CLI cancellation timed out",
				{ schedule: this.#schedule },
			);
			if (res.stopReason !== "cancelled" || this.#activePrompt !== prompt) {
				throw new Error("Antigravity CLI cancellation was not acknowledged");
			}
			this.#activePrompt = undefined;
			this.#announcements.clear();
		})();
		return prompt.cancellation;
	}

	async #resetActiveTurn(): Promise<void> {
		this.#synced = undefined;
		for (const item of this.#parked?.calls ?? []) item.expiry.cancel();
		try {
			if (this.#parked?.drain) await this.#parked.drain;
			await this.#cancelActivePrompt();
			const cancelled = makeMcpErrorOutput(
				"Tool call cancelled: the supplied conversation changed.",
			);
			this.#takeParked(cancelled);
			this.#settleQueued(cancelled);
		} catch {
			this.#stopTransport();
		}
	}

	async #onMcpCall(
		token: symbol,
		name: string,
		args: unknown,
		conversationId?: string,
	): Promise<McpToolOutput> {
		const transport = this.#transport;
		if (!transport || transport.token !== token) {
			return makeMcpErrorOutput("Tool call belongs to a stopped process.");
		}
		if (!transport.tools.has(name)) {
			const shortName = name.slice(0, 128);
			this.#fail(new Error(`Antigravity CLI requested an unknown tool: ${shortName}`));
			return makeMcpErrorOutput(`Unknown tool: ${shortName}; no execution occurred.`);
		}
		const toolDef = transport.tools.get(name)!;

		const announced = this.#requireToolAnnouncement ? await this.#waitForAnnouncement(name) : true;
		const req = this.#activeRequest;
		const liveReq = req && !req.writer.done && !req.aborted ? req : undefined;
		const sessionId = this.#session?.id;

		if (
			!announced ||
			this.#transport !== transport ||
			!sessionId ||
			(conversationId !== undefined && conversationId !== sessionId) ||
			!this.#activePrompt ||
			this.#activePrompt.cancelling ||
			(this.#parked ? this.#parked.state !== "parked" : !liveReq)
		) {
			if (this.#transport === transport) {
				this.#fail(new Error("Antigravity CLI requested a tool outside the active step"));
			}
			return makeMcpErrorOutput("Tool call rejected; no execution occurred.");
		}

		const validationError = validateToolArguments(toolDef, args);
		if (validationError) {
			return makeMcpErrorOutput(validationError);
		}
		const validatedArgs = args as Record<string, unknown>;

		const reply = Promise.withResolvers<McpToolOutput>();
		const holdMs =
			this.#workerFallback && name === "yield"
				? Math.min(this.#holdLimitMs, YIELD_WORKER_HOLD_MS)
				: this.#holdLimitMs;
		const parked: ParkedToolCall = {
			call: {
				type: "toolCall",
				id: `agy_${randomUUID().replaceAll("-", "")}`,
				name,
				arguments: validatedArgs,
			},
			settle: reply.resolve,
			expiry: this.#schedule(holdMs, () => {
				if (this.#parked?.calls.includes(parked)) this.#detachParked(this.#parked);
				else {
					const index = this.#queuedCalls.indexOf(parked);
					if (index >= 0) this.#queuedCalls.splice(index, 1);
					parked.settle(makeMcpErrorOutput("Tool deadline expired before dispatch; no execution occurred."));
				}
			}),
		};

		this.#queuedCalls.push(parked);
		if (this.#parked && this.#session?.id) {
			this.#conversationTailTracker.markInFlight(this.#session.id, this.#ephemeral ? undefined : this.#geminiDir);
		}
		if (liveReq && !this.#parked && this.#queuedCalls.length === 1) {
			queueMicrotask(() => {
				if (this.#activeRequest !== liveReq || liveReq.writer.done || this.#transport !== transport || !this.#queuedCalls.length || this.#parked) return;
				try { this.#parkAndYield(liveReq); } catch (error) { this.#fail(error); }
			});
		}
		return reply.promise;
	}

	#parkAndYield(req: ActiveRequest): void {
		const sessionId = this.#session?.id;
		if (!sessionId) throw new Error("Antigravity CLI conversation is unavailable");

		const calls = this.#queuedCalls.splice(0);
		this.#parked = { calls, state: "parked" };
		this.#flushWarningBuffer(req.writer);
		for (const item of calls) req.writer.toolCall(item.call);
		this.#settleUsage(req.writer, undefined, this.#activePrompt);
		if (this.#activePrompt) this.#activePrompt.lastMessageId = undefined;
		const snapshot = this.#preserveToolBaselines(
			snapshotSyncedHistory([...req.messages, req.writer.output], calls.map(item => item.call.id), !this.#ephemeral),
			req.preserveDbBaselineFrom,
		);
		const { digest, structureDigest } = snapshot;
		const accountHash = this.#currentAccountHash();
		this.#conversationTailTracker.markParked(
			sessionId,
			digest,
			!this.#ephemeral ? snapshot : undefined,
			this.#ephemeral ? undefined : this.#geminiDir,
		);
		this.#synced = snapshot;
		if (!this.#ephemeral && this.#activeRequest === req) {
			this.#activeRequest = undefined;
		}
		req.writer.finish(
			"toolUse",
			!this.#ephemeral
				? {
						type: PROVIDER_PAYLOAD_TYPE,
						conversationId: sessionId,
						digest,
						structureDigest,
						...(accountHash ? { accountHash } : {}),
						...(req.ownerSessionId ? { ownerSessionId: req.ownerSessionId } : {}),
					}
				: undefined,
		);
		req.done.resolve();
	}

	#waitForAnnouncement(name: string): Promise<boolean> {
		for (const [id, announced] of this.#announcements) {
			if (announced !== name) continue;
			this.#announcements.set(id, null);
			return Promise.resolve(true);
		}
		const { promise, resolve } = Promise.withResolvers<boolean>();
		const waiter: AnnouncementWaiter = {
			name,
			finish: announced => {
				timer.cancel();
				this.#announcementWaiters.delete(waiter);
				resolve(announced);
			},
		};
		const timer = this.#schedule(this.#announcementTimeoutMs, () => waiter.finish(false));
		this.#announcementWaiters.add(waiter);
		return promise;
	}

	#announceTool(update: Record<string, unknown>) {
		const id = typeof update.toolCallId === "string" && update.toolCallId ? update.toolCallId : undefined;
		if (!id && update.sessionUpdate === "tool_call_update") return;
		const key = id ?? Symbol(); // Older agy builds emit title-only calls.
		const previous = this.#announcements.get(key);
		if (previous === null) return;
		if (update.status === "failed" || update.status === "completed" || update.status === "cancelled") {
			this.#announcements.set(key, null);
			return;
		}
		const candidate = typeof update.name === "string" ? update.name : previous ?? update.title;
		if (typeof candidate !== "string") return;
		const tools = this.#transport?.tools;
		const name = tools?.has(candidate) ? candidate : MCP_TOOL_TITLE_RE.exec(candidate)?.[1];
		if (!name || !tools?.has(name)) {
			if (previous) this.#announcements.delete(key);
			return;
		}
		const waiter = [...this.#announcementWaiters].find(w => w.name === name);
		this.#announcements.set(key, waiter ? null : name);
		waiter?.finish(true);
	}

	#onSessionUpdate(event: AcpSessionUpdate): void {
		if (this.#loadingToken || !this.#session || event.sessionId !== this.#session.id) return;
		const { update } = event;
		// Runtime notices and compaction are informational. OMP owns history, summaries and memory.
		switch (update.sessionUpdate) {
			case "config_option_update":
				if (Array.isArray(update.configOptions)) this.#session.config.update(update.configOptions);
				return;
			case "notice":
				if (typeof update.title === "string" && update.title) {
					const message = typeof update.description === "string" && update.description ? `${update.title}: ${update.description}` : update.title;
					this.#onNotice?.(message, update.severity === "warning" || update.severity === "error" ? update.severity : "info");
				}
				return;
			case "compaction_update":
				if (typeof update.status === "string" && typeof update.compactionId === "string") {
					this.#onNotice?.(`ACP context compaction: ${update.status}`, update.status === "failed" ? "warning" : "info");
				}
				return;
			case "compaction_summary_chunk":
				return;
			case "usage_update": {
				const activePrompt = this.#activePrompt;
				// Only attribute step occupancy and streaming turnUsage when an unambiguous single active prompt is running.
				const singleActivePrompt =
					Boolean(activePrompt && !activePrompt.cancelling && this.#promptsInFlight.size === 1);
				if (
					singleActivePrompt &&
					typeof update.used === "number" &&
					Number.isFinite(update.used) &&
					update.used >= 0
				) {
					this.#lastUsedContextTokens = update.used;
					this.#stepMeasuredContextTokens = update.used;
				}
				const turnUsage =
					isPlainObject(update._meta) &&
					isPlainObject(update._meta.antigravity) &&
					isPlainObject(update._meta.antigravity.turnUsage)
						? update._meta.antigravity.turnUsage
						: undefined;
				if (
					turnUsage &&
					singleActivePrompt &&
					activePrompt &&
					this.#promptsInFlight.has(activePrompt) &&
					this.#session.model === activePrompt.modelId
				) {
					this.#recordPromptCumulativeUsage(this.#session, activePrompt, turnUsage);
				}
				return;
			}
		}
		if (!this.#activePrompt || this.#activePrompt.cancelling) return;
		const writer = this.#activeRequest?.aborted ? undefined : this.#activeRequest?.writer;

		switch (update.sessionUpdate) {
			case "agent_message_chunk":
			case "agent_thought_chunk": {
				if (typeof update.messageId === "string" && update.messageId.length > 0) {
					this.#activePrompt.lastMessageId = update.messageId;
				}
				const content = isPlainObject(update.content) ? update.content : undefined;
				if (!content || content.type !== "text" || typeof content.text !== "string") return;
				this.#handleStreamChunk(
					update.sessionUpdate === "agent_message_chunk" ? "text" : "thinking",
					content.text,
					writer,
				);
				return;
			}
			case "tool_call":
			case "tool_call_update":
				this.#announceTool(update);
				return;
		}
	}

	#handleStreamChunk(kind: "text" | "thinking", chunk: string, writer: StepWriter | undefined): void {
		if (this.#bufferedWarning && this.#bufferedWarning.kind !== kind) {
			this.#flushWarningBuffer(writer);
		}
		const combined = (this.#bufferedWarning?.text ?? "") + chunk;
		this.#bufferedWarning = undefined;

		// A chunk boundary isn't a line boundary. Only agy's marked retry banner
		// can interrupt the turn; quoted API errors are ordinary model content.
		const apiErrMatch = kind === "text" && /(?:^|\n)[^\S\n]*\u26A0/.test(combined)
			? API_ERROR_RE.exec(combined) : null;
		if (apiErrMatch?.[1]) {
			const err = toProviderError(apiErrMatch[1]);
			const finishErr = () => this.#fail(err);
			this.#cancelActivePrompt().then(finishErr, finishErr);
			return;
		}

		const isLeadingWarningBanner =
			!writer?.hasOutput &&
			LEADING_WARNING_BANNER_RE.test(combined) &&
			combined.length <= MAX_LEADING_WARNING_BUFFER_CHARS;
		if (isLeadingWarningBanner) {
			this.#bufferedWarning = { kind, text: combined };
			return;
		}

		const midStreamWarningMatch = /(?:^|\n)[^\S\n]*\u26A0\uFE0F?[^\S\n]*([\s\S]+)$/.exec(combined);
		if (midStreamWarningMatch?.[1] && ACCOUNT_BLOCKED_RE.test(midStreamWarningMatch[1])) {
			const err = toProviderError(midStreamWarningMatch[1]);
			const finishErr = () => this.#fail(err);
			this.#cancelActivePrompt().then(finishErr, finishErr);
			return;
		}

		const lastLineStart = combined.lastIndexOf("\n") + 1;
		const prefixHoldIdx = isPotentialApiErrorPrefix(combined.slice(lastLineStart))
			? lastLineStart
			: combined.length;
		const warningHoldIdx = PARTIAL_WARNING_TAIL_RE.exec(combined)?.index ?? combined.length;
		const emitEnd = Math.min(prefixHoldIdx, warningHoldIdx);

		if (emitEnd < combined.length) {
			this.#bufferedWarning = { kind, text: combined.slice(emitEnd) };
		}
		const safeText = combined.slice(0, emitEnd);
		if (safeText && writer) {
			if (kind === "text") writer.text(safeText);
			else writer.thinking(safeText);
		}
	}

	#flushWarningBuffer(writer: StepWriter | undefined): void {
		const pending = this.#bufferedWarning;
		this.#bufferedWarning = undefined;
		if (!pending || !writer) return;
		if (pending.kind === "text") writer.text(pending.text);
		else writer.thinking(pending.text);
	}

	#onPromptComplete(prompt: ActivePrompt, res: AcpPromptResponse): void {
		if (this.#activePrompt !== prompt || prompt.cancelling) return;
		this.#activePrompt = undefined;

		const req = this.#activeRequest;
		if (!req || req.writer.done || this.#parked) {
			this.#fail(new Error("Antigravity CLI ended a turn while a tool was still parked"));
			return;
		}
		this.#settleUsage(req.writer, res.usage, prompt);
		if (res.stopReason !== "end_turn" && res.stopReason !== "max_tokens") {
			this.#poisonSession(prompt.conversationId);
			if (res.stopReason === "refusal") {
				this.#fail(new ProviderRefusalError("Antigravity CLI refusal: the agent did not retain this turn"));
				return;
			}
			const reason =
				res.stopReason === "max_turn_requests"
					? "max_turn_requests: agent request limit reached"
					: res.stopReason === "cancelled"
						? "cancelled the request"
						: `unexpected stop reason: ${res.stopReason}`;
			this.#fail(new Error(`Antigravity CLI ${reason}`));
			return;
		}

		const trailingWarning = this.#bufferedWarning
			? extractAgyWarningBanner(this.#bufferedWarning.text)
			: undefined;
		if (trailingWarning) {
			this.#bufferedWarning = undefined;
			this.#fail(toProviderError(trailingWarning));
			return;
		}

		this.#flushWarningBuffer(req.writer);

		const hasOutput = req.writer.output.content.some(
			block =>
				(block.type === "text" && block.text.trim().length > 0) || block.type === "toolCall",
		);
		if (!hasOutput) {
			this.#fail(new Error("Antigravity CLI returned an empty response (stream stall)"));
			return;
		}

		const forkMessageId = prompt.lastMessageId;
		const snapshot = this.#preserveToolBaselines(
			snapshotSyncedHistory(
				[...req.messages, req.writer.output],
				[],
				!this.#ephemeral,
				!this.#ephemeral ? forkMessageId : undefined,
			),
			req.preserveDbBaselineFrom,
		);
		const { digest, structureDigest } = snapshot;
		const sessionId = this.#session?.id;
		const stopReason = res.stopReason === "max_tokens" ? "length" : "stop";
		const accountHash = this.#currentAccountHash();
		if (sessionId) {
			this.#conversationTailTracker.markCommitted(
				sessionId,
				digest,
				!this.#ephemeral ? snapshot : undefined,
				this.#ephemeral ? undefined : this.#geminiDir,
			);
		}
		this.#synced = snapshot;
		if (!this.#ephemeral && this.#activeRequest === req) {
			this.#activeRequest = undefined;
		}
		req.writer.finish(
			stopReason,
			!this.#ephemeral && sessionId
				? {
						type: PROVIDER_PAYLOAD_TYPE,
						conversationId: sessionId,
						digest,
						structureDigest,
						...(forkMessageId ? { forkMessageId } : {}),
						...(accountHash ? { accountHash } : {}),
						...(req.ownerSessionId ? { ownerSessionId: req.ownerSessionId } : {}),
					}
				: undefined,
		);
		req.done.resolve();
	}

	#stopTransport(): void {
		this.#cancelIdleTimer();
		const transport = this.#transport;
		this.#transport = undefined;
		this.#loadingToken = undefined;
		this.#bufferedWarning = undefined;
		this.#announcements.clear();
		for (const waiter of [...this.#announcementWaiters]) {
			waiter.finish(false);
		}
		const closedErr = new Error("Antigravity CLI process terminated unexpectedly (stream stall)");
		for (const prompt of [...this.#promptsInFlight]) {
			prompt.stopped.reject(closedErr);
		}
		this.#promptsInFlight.clear();
		this.#activePrompt = undefined;

		const stoppedOutput = makeMcpErrorOutput("Antigravity CLI process stopped.");
		this.#takeParked(stoppedOutput);
		this.#settleQueued(stoppedOutput);
		this.#synced = undefined;
		if (this.#session) {
			this.#session.loaded = false;
		}
		transport?.transport.close();
	}

	#poisonSession(sessionId: string | undefined): void {
		if (!sessionId) return;
		this.#conversationTailTracker.markDirty(sessionId, this.#ephemeral ? undefined : this.#geminiDir);
		this.#poisonedSessionIds.add(sessionId);
		while (this.#poisonedSessionIds.size > MAX_POISONED_SESSION_IDS) {
			const oldest = this.#poisonedSessionIds.values().next().value;
			if (!oldest) break;
			this.#poisonedSessionIds.delete(oldest);
		}
	}

	#fail(reason: unknown): void {
		const err = reason instanceof Error ? reason : new Error(String(reason));
		const req = this.#activeRequest;
		if (this.#activePrompt || this.#parked) {
			const sid = this.#activePrompt?.conversationId ?? this.#session?.id;
			if (sid) this.#conversationTailTracker.markDirty(sid, this.#ephemeral ? undefined : this.#geminiDir);
		}
		if (req && this.#session?.unreported) this.#settleUsage(req.writer, undefined, this.#activePrompt);
		// A settled refusal with no output or tools leaves the last committed prefix usable.
		const refused = !isAbortError(err) && isQuotaOrAuthError(err);
		if (refused && req && !req.writer.output.content.length && !this.#promptsInFlight.size &&
			!this.#parked && !this.#queuedCalls.length && !this.#synced?.pendingToolCallIds.length) {
			this.#activePrompt = undefined;
			this.#bufferedWarning = undefined;
			this.#announcements.clear();
		} else {
			if (refused || req?.writer.hasOutput || unavailableSession(err) ||
				err.message.includes("returned an empty response") || err.message.includes("ended a turn while a tool was still parked")) {
				this.#poisonSession(this.#session?.id);
				this.#session = undefined;
			}
			// Only an unresponsive transport needs retirement. EOF/exit is handled by the pool.
			if (err.message.includes("setup timed out")) this.#transport?.transport.retireBackingProcess?.();
			this.#stopTransport();
		}
		if (req) {
			req.controller.abort(err);
			req.interrupted.reject(err);
			req.done.reject(err);
		}
	}
}
