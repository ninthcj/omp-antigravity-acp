import { randomUUID } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import type {
	Api,
	AssistantMessage,
	AssistantMessageEventStream,
	Context,
	Message,
	Model,
	SimpleStreamOptions,
	ToolCall,
} from "@oh-my-pi/pi-ai";
import { AcpClient, type AcpPromptResponse, extractConfigOptionValues } from "./acp-client.ts";
import { AgyAccountTracker } from "./account-switch.ts";
import { McpBridge, type McpContent, type McpToolDefinition, type McpToolOutput } from "./mcp-bridge.ts";
import { resolveAgyBinary } from "./models.ts";

const AGENT_NAME = "omp-antigravity-acp";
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

interface ParkedToolCall {
	id: string;
	name: string;
	arguments: Record<string, unknown>;
	resolve: (output: McpToolOutput) => void;
	reject: (error: Error) => void;
}

export type CostCalculator = (model: Model<Api>, usage: AssistantMessage["usage"]) => unknown;

export interface AgyAcpHostOptions {
	calculateCost?: CostCalculator;
}

export function applyAcpUsageToOutput(
	target: AssistantMessage["usage"] & { contextTokens?: number; reasoningTokens?: number },
	usage: AcpPromptResponse["usage"] | Record<string, unknown> | undefined,
	model?: Model<Api>,
	calculateCostFn?: CostCalculator,
): void {
	if (!usage || typeof usage !== "object") return;
	const u = usage as Record<string, unknown>;
	const num = (...keys: string[]): number | undefined => {
		for (const k of keys) {
			const v = u[k];
			if (typeof v === "number" && Number.isFinite(v)) return v;
		}
		return undefined;
	};

	const used = num("used", "contextTokens");
	if (used !== undefined && used > 0) {
		target.contextTokens = used;
	}

	const input = num("inputTokens", "input_tokens");
	const output = num("outputTokens", "output_tokens");
	const cacheRead = num("cachedReadTokens", "cacheReadTokens", "cache_read_tokens");
	const cacheWrite = num("cachedWriteTokens", "cacheWriteTokens", "cache_write_tokens");
	const thought = num("thoughtTokens", "reasoningTokens", "thought_tokens");

	if (input !== undefined) target.input = input;
	if (output !== undefined) target.output = output;
	if (cacheRead !== undefined) target.cacheRead = cacheRead;
	if (cacheWrite !== undefined) target.cacheWrite = cacheWrite;
	if (thought !== undefined) target.reasoningTokens = thought;

	target.totalTokens = target.input + target.output + target.cacheRead + target.cacheWrite;
	if (target.contextTokens === undefined && target.input + target.cacheRead + target.cacheWrite > 0) {
		target.contextTokens = target.input + target.cacheRead + target.cacheWrite;
	}

	if (model && calculateCostFn) {
		calculateCostFn(model, target);
	}
}

class StepWriter {
	readonly output: AssistantMessage;
	readonly #stream: AssistantMessageEventStream;
	readonly #model: Model<Api>;
	readonly #calculateCost: CostCalculator | undefined;
	#textIndex: number | undefined;
	#thinkingIndex: number | undefined;
	#ended = false;

	constructor(model: Model<Api>, stream: AssistantMessageEventStream, calculateCostFn?: CostCalculator) {
		this.#stream = stream;
		this.#model = model;
		this.#calculateCost = calculateCostFn;
		this.output = {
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

	thinking(delta: string): void {
		if (!delta || this.#ended) return;
		this.#closeText();
		if (this.#thinkingIndex === undefined) {
			this.output.content.push({ type: "thinking", thinking: "" });
			this.#thinkingIndex = this.output.content.length - 1;
			this.#stream.push({ type: "thinking_start", contentIndex: this.#thinkingIndex, partial: this.output });
		}
		const block = this.output.content[this.#thinkingIndex];
		if (block?.type !== "thinking") return;
		block.thinking += delta;
		this.#stream.push({
			type: "thinking_delta",
			contentIndex: this.#thinkingIndex,
			delta,
			partial: this.output,
		});
	}

	text(delta: string): void {
		if (!delta || this.#ended) return;
		this.#closeThinking();
		if (this.#textIndex === undefined) {
			this.output.content.push({ type: "text", text: "" });
			this.#textIndex = this.output.content.length - 1;
			this.#stream.push({ type: "text_start", contentIndex: this.#textIndex, partial: this.output });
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

	finish(reason: "stop" | "toolUse" | "length" = "stop", providerPayload?: unknown): void {
		if (this.#ended) return;
		this.#ended = true;
		this.#closeThinking();
		this.#closeText();
		this.output.stopReason = reason;
		if (providerPayload !== undefined) {
			(this.output as AssistantMessage & { providerPayload?: unknown }).providerPayload = providerPayload;
		}
		this.#stream.push({ type: "done", reason, message: this.output });
		this.#stream.end();
	}

	fail(message: string, aborted = false): void {
		if (this.#ended) return;
		this.#ended = true;
		this.#closeThinking();
		this.#closeText();
		this.output.stopReason = aborted ? "aborted" : "error";
		this.output.errorMessage = message;
		this.#stream.push({ type: "error", reason: aborted ? "aborted" : "error", error: this.output });
		this.#stream.end();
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
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === "object" && !Array.isArray(value);
}

const IDENTITY_PREFIX_RE =
	/^You are (?:omp['’]s trusted coding assistant|omp['’]s coding assistant|a coding assistant running inside pi, a coding agent harness|an expert coding assistant operating inside pi, a coding agent harness)\.[\t ]*/gim;

const IDLE_REAP_MS = 5 * 60_000;
const NO_TOOL_IDLE_REAP_MS = 30_000;

export function sanitizeSystemPrompt(text: string): string {
	return text.replace(IDENTITY_PREFIX_RE, "");
}

const DYNAMIC_MEMORIES_BLOCK_RE = /<memories>[\s\S]*?<\/memories>/gi;
const EPHEMERAL_USER_PREFIX_RE =
	/^\s*<(?:memories|system-reminder|date-cwd-reminder|system-notice|system-interrupt|current-date|environment-context)\b/i;

function stableSystemPromptKey(text: string): string {
	return text.replace(DYNAMIC_MEMORIES_BLOCK_RE, "").trim();
}

function isEphemeralInjectedMessage(msg: Message, text: string): boolean {
	return msg.role === "user" && EPHEMERAL_USER_PREFIX_RE.test(text);
}

function normalizeSystemPrompt(sp: unknown): string {
	const raw =
		typeof sp === "string"
			? sp
			: Array.isArray(sp)
				? sp.filter(item => typeof item === "string").join("\n\n")
				: "";
	return sanitizeSystemPrompt(raw);
}

function normalizeTools(context: Context): McpToolDefinition[] {
	const raw = context.tools ?? [];
	return raw.map(tool => ({
		name: tool.name,
		description: tool.description || tool.name,
		inputSchema: isRecord(tool.parameters) ? tool.parameters : { type: "object", properties: {} },
	}));
}

function toolsSignature(tools: readonly McpToolDefinition[]): string {
	return JSON.stringify(tools.map(t => t.name));
}

function extractMcpContent(content: unknown): McpContent[] {
	if (typeof content === "string") return [{ type: "text", text: content }];
	if (!Array.isArray(content)) return [{ type: "text", text: JSON.stringify(content ?? "") }];
	const out: McpContent[] = [];
	for (const block of content) {
		if (!isRecord(block)) continue;
		if (block.type === "text" && typeof block.text === "string") {
			out.push({ type: "text", text: block.text });
		} else if (block.type === "image" && typeof block.data === "string" && typeof block.mimeType === "string") {
			out.push({ type: "image", data: block.data, mimeType: block.mimeType });
		}
	}
	return out.length > 0 ? out : [{ type: "text", text: "" }];
}

function formatMessageText(msg: Message): string {
	const content = msg.content;
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	const parts: string[] = [];
	for (const block of content) {
		if (!isRecord(block)) continue;
		if (block.type === "text" && typeof block.text === "string") {
			parts.push(block.text);
		} else if (block.type === "toolCall" && typeof block.name === "string") {
			parts.push(`[tool_call: ${block.name}(${JSON.stringify(block.arguments ?? {})})]`);
		}
	}
	return parts.join("\n");
}

const MAX_HISTORY_ENTRY_CHARS = 6000;
const MAX_HISTORY_BYTES = 400_000;
// Go's agy ACP stdio JSON-RPC line scanner has a hard 1 MiB (1,048,576-byte) frame ceiling.
// Keep serialized text prompt blocks safely below 850 KB so large soft-compaction or handoff
// transcripts never stall the scanner.
const MAX_ACP_TEXT_JSON_BYTES = 850_000;
const DEFAULT_STALL_TIMEOUT_MS = 120_000;

function resolveStallTimeoutMs(): number {
	const raw = process.env.OMP_AGY_STALL_TIMEOUT_MS?.trim();
	if (!raw) return DEFAULT_STALL_TIMEOUT_MS;
	const parsed = Number.parseInt(raw, 10);
	return Number.isFinite(parsed) ? parsed : DEFAULT_STALL_TIMEOUT_MS;
}

export function computeHistoryFingerprints(messages: readonly Message[]): string[] {
	const out: string[] = [];
	for (const msg of messages) {
		const text = formatMessageText(msg);
		// Skip transient OMP injections (mnemopi <memories>, reminders, system notices)
		// that are added/replaced/removed per turn, so they never falsely trigger
		// historyDiverged and cold-restart a warm agy ACP session.
		if (isEphemeralInjectedMessage(msg, text)) continue;
		const head = text.slice(0, 64);
		const tail = text.length > 64 ? text.slice(-64) : "";
		out.push(`${msg.role}:${text.length}:${head}|${tail}`);
	}
	return out;
}

export function hasHistoryDiverged(prev: readonly string[], next: readonly string[]): boolean {
	if (prev.length === 0) return false;
	if (next.length < prev.length) return true;
	for (let i = 0; i < prev.length; i++) {
		if (prev[i] !== next[i]) return true;
	}
	return false;
}

/**
 * Return the start index of the trailing run of `user` messages,
 * or `messages.length` when the conversation does not end with a `user` message
 * (e.g. restarting mid-turn right after `toolResult`s).
 */
export function findTrailingUserStartIndex(messages: readonly Message[]): number {
	let idx = messages.length;
	while (idx > 0 && messages[idx - 1]?.role === "user") {
		idx--;
	}
	return idx;
}

export interface TrailingParkedStep {
	results: Array<{ toolCallId: string; content: McpContent[]; isError: boolean }>;
	trailingUserTexts: string[];
}

/**
 * Extract trailing `toolResult` messages for resuming parked MCP calls, even when
 * OMP appends steering / `async-result` / ephemeral reminder `user` messages
 * immediately after the `toolResult`s.
 */
export function extractTrailingParkedStep(messages: readonly Message[]): TrailingParkedStep {
	let i = messages.length - 1;
	const trailingUserTexts: string[] = [];
	while (i >= 0 && messages[i]?.role === "user") {
		const text = formatMessageText(messages[i]!).trim();
		if (text) trailingUserTexts.unshift(text);
		i--;
	}

	const results: Array<{ toolCallId: string; content: McpContent[]; isError: boolean }> = [];
	while (i >= 0 && messages[i]?.role === "toolResult") {
		const msg = messages[i]!;
		if (msg.role === "toolResult") {
			results.push({
				toolCallId: msg.toolCallId,
				content: extractMcpContent(msg.content),
				isError: Boolean(msg.isError),
			});
		}
		i--;
	}

	return { results, trailingUserTexts };
}

function appendMessageContentBlocks(msg: Message, blocks: Array<Record<string, unknown>>): void {
	if (typeof msg.content === "string") {
		if (msg.content.length > 0) blocks.push({ type: "text", text: msg.content });
		return;
	}
	if (!Array.isArray(msg.content)) return;
	for (const block of msg.content) {
		if (!isRecord(block)) continue;
		if (block.type === "text" && typeof block.text === "string") {
			blocks.push({ type: "text", text: block.text });
		} else if (
			block.type === "image" &&
			typeof block.data === "string" &&
			typeof block.mimeType === "string"
		) {
			blocks.push({ type: "image", data: block.data, mimeType: block.mimeType });
		}
	}
}

export function buildPromptBlocks(
	messages: readonly Message[],
	includeHistory: boolean,
	maxHistoryBytes = MAX_HISTORY_BYTES,
): Array<Record<string, unknown>> {
	const blocks: Array<Record<string, unknown>> = [];
	const trailingUserStart = findTrailingUserStartIndex(messages);
	const hasTrailingUsers = trailingUserStart < messages.length;
	const historyEnd = hasTrailingUsers ? trailingUserStart : messages.length;

	if (includeHistory && historyEnd > 0) {
		const formatted: string[] = [];
		for (let i = 0; i < historyEnd; i++) {
			const msg = messages[i];
			if (!msg) continue;
			const text = formatMessageText(msg).trim();
			if (!text) continue;
			const label = msg.role === "toolResult" ? `tool_result(${msg.toolName})` : msg.role;
			formatted.push(`[${label}]\n${text.slice(0, MAX_HISTORY_ENTRY_CHARS)}`);
		}

		if (formatted.length > 0) {
			const selected: string[] = [];
			let usedBytes = 0;
			let omitted = false;
			for (let i = formatted.length - 1; i >= 0; i--) {
				const entry = formatted[i]!;
				const entryBytes = Buffer.byteLength(entry, "utf8") + 2;
				if (usedBytes + entryBytes > maxHistoryBytes) {
					if (selected.length === 0) {
						// Always include at least a truncated slice of the most recent history entry
						const budget = Math.max(256, maxHistoryBytes - 64);
						selected.unshift(entry.slice(0, budget));
					}
					omitted = true;
					break;
				}
				selected.unshift(entry);
				usedBytes += entryBytes;
			}
			const prefix = omitted ? "[Earlier messages omitted to fit ACP stdin limit]\n\n" : "";
			blocks.push({
				type: "text",
				text: `<prior_conversation>\n${prefix}${selected.join("\n\n")}\n</prior_conversation>\n\n`,
			});
		}
	}

	if (hasTrailingUsers) {
		for (let i = trailingUserStart; i < messages.length; i++) {
			const msg = messages[i];
			if (msg) appendMessageContentBlocks(msg, blocks);
		}
	} else if (messages.length > 0) {
		// Mid-turn recovery where conversation ends on toolResult/assistant:
		// never replay an old user message from earlier in the session.
		blocks.push({
			type: "text",
			text: "Continue from the latest tool results and state in <prior_conversation> above. Do not repeat already-completed work or re-initialize completed todos.",
		});
	}

	if (blocks.length === 0) return [{ type: "text", text: "" }];

	// Enforce the hard <1 MiB ACP JSON-RPC line limit across all text blocks (e.g. when OMP
	// soft-compaction packs a 500K-token transcript into a single trailing user message).
	const textOnlyBytes = () =>
		blocks.reduce(
			(sum, b) =>
				sum + (b.type === "text" && typeof b.text === "string" ? Buffer.byteLength(JSON.stringify(b.text), "utf8") : 0),
			0,
		);

	if (textOnlyBytes() > MAX_ACP_TEXT_JSON_BYTES) {
		// Shrink largest text block(s), preserving head context + latest tail instructions.
		while (textOnlyBytes() > MAX_ACP_TEXT_JSON_BYTES) {
			let largestIdx = -1;
			let largestLen = 0;
			for (let i = 0; i < blocks.length; i++) {
				const b = blocks[i];
				if (b?.type === "text" && typeof b.text === "string" && b.text.length > largestLen) {
					largestLen = b.text.length;
					largestIdx = i;
				}
			}
			if (largestIdx < 0 || largestLen <= 1024) break;
			const raw = blocks[largestIdx]!.text as string;
			const keepChars = Math.max(1024, Math.floor(raw.length * 0.65));
			const headChars = Math.min(16_000, Math.floor(keepChars * 0.15));
			const tailChars = Math.max(512, keepChars - headChars);
			blocks[largestIdx] = {
				type: "text",
				text: `${raw.slice(0, headChars)}\n\n[... middle omitted to fit 1 MiB ACP JSON-RPC frame limit ...]\n\n${raw.slice(-tailChars)}`,
			};
		}
	}

	return blocks;
}

function resolveAgyModelValue(
	model: Model<Api>,
	effort: string | undefined,
	advertised: string[] | undefined,
): string {
	if (!advertised || advertised.length === 0) {
		return effort ? `${model.id}-${effort}` : model.id;
	}
	if (effort && advertised.includes(`${model.id}-${effort}`)) {
		return `${model.id}-${effort}`;
	}
	const defaultLevel = (model.thinking as { defaultLevel?: string } | undefined)?.defaultLevel;
	if (!effort && defaultLevel && advertised.includes(`${model.id}-${defaultLevel}`)) {
		return `${model.id}-${defaultLevel}`;
	}
	if (advertised.includes(model.id)) return model.id;
	return advertised.find(id => id.startsWith(`${model.id}-`)) ?? model.id;
}

async function ensureAgentDefinition(): Promise<void> {
	const dir = path.join(homedir(), ".gemini", "config", "agents", AGENT_NAME);
	await mkdir(dir, { recursive: true, mode: 0o700 });
	await writeFile(path.join(dir, "agent.md"), AGENT_DEFINITION, { mode: 0o600 });
}

/**
 * Owns one warm `agy acp` subprocess using native local login (no --gemini-dir isolation).
 */
export class AgyAcpHost {
	readonly #accountTracker = new AgyAccountTracker();
	readonly #calculateCost: CostCalculator | undefined;

	constructor(options?: AgyAcpHostOptions) {
		this.#calculateCost = options?.calculateCost;
	}
	#client: AcpClient | undefined;
	#bridge: McpBridge | undefined;
	#sessionId: string | undefined;
	#cwd: string | undefined;
	#toolsKey: string | undefined;
	#systemPrompt: string | undefined;
	#advertisedModels: string[] | undefined;
	#configuredModel: string | undefined;
	#configuredEffort: string | undefined;

	#activeWriter: StepWriter | undefined;
	#activePrompt: Promise<AcpPromptResponse> | undefined;
	#parkedCalls = new Map<string, ParkedToolCall>();
	#queuedCalls: ParkedToolCall[] = [];
	#stepDoneResolver: (() => void) | undefined;
	#syncedHistory: string[] = [];
	#stallTimer: ReturnType<typeof setTimeout> | undefined;
	#idleTimer: ReturnType<typeof setTimeout> | undefined;
	#pendingAccountSwitch = false;
	#lastUsedAt = Date.now();
	#hadTools = false;
	#inFlight = false;

	get isBusy(): boolean {
		return this.#isBusy();
	}

	get isAlive(): boolean {
		return Boolean(this.#client && !this.#client.closed);
	}

	get lastUsedAt(): number {
		return this.#lastUsedAt;
	}

	canResumeParkedCalls(messages: readonly Message[]): boolean {
		if (this.#parkedCalls.size === 0 || !this.#activePrompt) return false;
		const { results } = extractTrailingParkedStep(messages);
		return results.some(res => this.#parkedCalls.has(res.toolCallId));
	}

	#isBusy(): boolean {
		return Boolean(
			this.#inFlight ||
				this.#activePrompt ||
				(this.#activeWriter && !this.#activeWriter.done) ||
				this.#parkedCalls.size > 0 ||
				this.#queuedCalls.length > 0,
		);
	}

	async checkAccountSwitch(): Promise<boolean> {
		const switched = await this.#accountTracker.detectSwitch();
		if (!switched) return false;
		this.#accountTracker.acknowledge(switched.nextId);
		if (this.#isBusy()) {
			// Let the in-flight turn finish using the previous account's remaining quota,
			// then close the warm agy process immediately once the turn completes.
			this.#pendingAccountSwitch = true;
		} else {
			this.close();
		}
		return true;
	}

	close(): void {
		this.#clearStallWatchdog();
		this.#clearIdleTimer();
		this.#syncedHistory = [];
		this.#pendingAccountSwitch = false;
		const err = new Error("Antigravity ACP session reset");
		for (const parked of this.#parkedCalls.values()) parked.reject(err);
		this.#parkedCalls.clear();
		for (const queued of this.#queuedCalls) queued.reject(err);
		this.#queuedCalls = [];
		this.#activeWriter?.fail(err.message);
		this.#activeWriter = undefined;
		this.#activePrompt = undefined;
		this.#stepDoneResolver?.();
		this.#stepDoneResolver = undefined;
		this.#client?.close();
		this.#client = undefined;
		this.#bridge?.close();
		this.#bridge = undefined;
		this.#sessionId = undefined;
		this.#configuredModel = undefined;
		this.#configuredEffort = undefined;
	}

	async step(
		model: Model<Api>,
		context: Context,
		options: SimpleStreamOptions | undefined,
		stream: AssistantMessageEventStream,
	): Promise<void> {
		const writer = new StepWriter(model, stream, this.#calculateCost);
		const signal = options?.signal;
		if (signal?.aborted) {
			writer.fail("Request aborted", true);
			return;
		}

		// Mark busy synchronously before any await so concurrent callers sharing the same
		// sessionId (e.g. OMP split-turn compaction Promise.all) never clobber this host.
		this.#inFlight = true;
		this.#clearIdleTimer();
		this.#lastUsedAt = Date.now();
		try {
			await this.checkAccountSwitch();
		} catch {
			// Ignore account-check read errors
		}
		this.#lastUsedAt = Date.now();

		const onAbort = () => {
			if (this.#sessionId && this.#client) {
				this.#client.cancel(this.#sessionId);
			}
			writer.fail("Request aborted", true);
			this.#clearStallWatchdog();
			this.#releaseStepWaiter();
		};
		signal?.addEventListener("abort", onAbort, { once: true });

		try {
			// Check if OMP is returning toolResult(s) for our parked MCP call(s)
			const resumed = this.#tryResumeParkedCalls(context.messages, writer);
			if (resumed) {
				this.#armStallWatchdog();
				await this.#waitForStepCompletion(writer);
				return;
			}

			// Starting a fresh user turn — if an old parked turn exists, reset cleanly
			if (this.#parkedCalls.size > 0 || this.#activePrompt || this.#pendingAccountSwitch) {
				this.close();
			}

			const cwd = process.cwd();
			const systemPrompt = normalizeSystemPrompt(context.systemPrompt);
			const toolChoice = (options as { toolChoice?: unknown } | undefined)?.toolChoice;
			// Honor OMP toolChoice="none" (e.g. compaction handoff / side requests) by exposing
			// zero MCP tools so agy cannot emit a toolCall that yields an empty text handoff.
			const tools = toolChoice === "none" ? [] : normalizeTools(context);
			this.#hadTools = tools.length > 0;
			const nextToolsKey = toolsSignature(tools);

			const trailingUserStart = findTrailingUserStartIndex(context.messages);
			const priorMessages =
				trailingUserStart > 0 ? context.messages.slice(0, trailingUserStart) : [];
			const priorFingerprints = computeHistoryFingerprints(priorMessages);
			const historyDiverged = hasHistoryDiverged(this.#syncedHistory, priorFingerprints);

			const needsRestart =
				!this.#client ||
				this.#client.closed ||
				!this.#sessionId ||
				this.#cwd !== cwd ||
				this.#toolsKey !== nextToolsKey ||
				stableSystemPromptKey(this.#systemPrompt ?? "") !== stableSystemPromptKey(systemPrompt) ||
				historyDiverged;

			if (needsRestart) {
				await this.#start(cwd, systemPrompt, tools, nextToolsKey);
			}

			await this.#configureModel(model, options?.reasoning);
			if (signal?.aborted) {
				writer.fail("Request aborted", true);
				return;
			}

			this.#activeWriter = writer;
			this.#syncedHistory = computeHistoryFingerprints(context.messages);
			const promptBlocks = buildPromptBlocks(context.messages, needsRestart);
			const sessionId = this.#sessionId!;
			const client = this.#client!;

			this.#armStallWatchdog();
			let promptPromise: Promise<AcpPromptResponse>;
			promptPromise = client
				.prompt({ sessionId, prompt: promptBlocks })
				.then(res => {
					if (this.#activePrompt !== promptPromise) return res;
					this.#clearStallWatchdog();
					this.#activePrompt = undefined;
					if (this.#activeWriter && !this.#activeWriter.done) {
						this.#activeWriter.applyUsage(res.usage);
						const reason = res.stopReason === "max_tokens" ? "length" : "stop";
						this.#activeWriter.finish(reason, res);
					}
					this.#activeWriter = undefined;
					this.#releaseStepWaiter();
					if (this.#pendingAccountSwitch && !this.#isBusy()) {
						this.close();
					} else if (!this.#isBusy()) {
						this.#armIdleTimer();
					}
					return res;
				})
				.catch(error => {
					if (this.#activePrompt !== promptPromise) return {};
					this.#clearStallWatchdog();
					this.#activePrompt = undefined;
					const msg = error instanceof Error ? error.message : String(error);
					if (this.#activeWriter && !this.#activeWriter.done) {
						this.#activeWriter.fail(msg, signal?.aborted ?? false);
					}
					// Reset warm session on quota/auth/transport failure so next turn starts fresh
					if (
						this.#pendingAccountSwitch ||
						/quota|429|resource_exhausted|rate.?limit|auth|token|unauthorized|closed|exited/i.test(msg)
					) {
						this.close();
					} else if (!this.#isBusy()) {
						this.#armIdleTimer();
					}
					this.#releaseStepWaiter();
					return {};
				});

			this.#activePrompt = promptPromise;
			await this.#waitForStepCompletion(writer);
		} catch (error) {
			const msg = error instanceof Error ? error.message : String(error);
			writer.fail(msg, signal?.aborted ?? false);
		} finally {
			this.#inFlight = false;
			signal?.removeEventListener("abort", onAbort);
			if (this.#activeWriter === writer) {
				this.#activeWriter = undefined;
			}
			if (!this.#isBusy() && this.isAlive) {
				this.#armIdleTimer();
			}
		}
	}

	#tryResumeParkedCalls(messages: readonly Message[], writer: StepWriter): boolean {
		if (this.#parkedCalls.size === 0 || !this.#activePrompt) return false;

		const { results: trailingResults, trailingUserTexts } = extractTrailingParkedStep(messages);
		if (trailingResults.length === 0) return false;

		const matched: Array<{
			parked: ParkedToolCall;
			content: McpContent[];
			isError: boolean;
		}> = [];
		for (const res of trailingResults) {
			const parked = this.#parkedCalls.get(res.toolCallId);
			if (!parked) continue;
			this.#parkedCalls.delete(res.toolCallId);
			matched.push({ parked, content: [...res.content], isError: res.isError });
		}
		if (matched.length === 0) return false;

		// Forward any steering / async-result / ephemeral user updates injected right after
		// the toolResult(s) without tearing down or replaying the live agy ACP session.
		if (trailingUserTexts.length > 0) {
			const target = matched[0]!;
			target.content.push({
				type: "text",
				text: `\n\n<runtime_update>\n${trailingUserTexts.join("\n\n")}\n</runtime_update>`,
			});
		}

		for (const item of matched) {
			item.parked.resolve({ content: item.content, isError: item.isError });
		}
		this.#activeWriter = writer;

		// If agy already queued another concurrent tool call, emit it right away
		if (this.#queuedCalls.length > 0) {
			const next = this.#queuedCalls.shift()!;
			this.#parkedCalls.set(next.id, next);
			writer.toolCall({
				type: "toolCall",
				id: next.id,
				name: next.name,
				arguments: next.arguments,
			});
			writer.finish("toolUse");
		}
		return true;
	}

	#waitForStepCompletion(writer: StepWriter): Promise<void> {
		if (writer.done) return Promise.resolve();
		return new Promise<void>(resolve => {
			this.#stepDoneResolver = resolve;
		});
	}

	#releaseStepWaiter(): void {
		const resolver = this.#stepDoneResolver;
		this.#stepDoneResolver = undefined;
		resolver?.();
	}

	async #start(
		cwd: string,
		systemPrompt: string,
		tools: readonly McpToolDefinition[],
		toolsKey: string,
	): Promise<void> {
		this.close();
		await ensureAgentDefinition();
		await this.#accountTracker.syncBaseline();

		const bridge = new McpBridge(tools, (name, args) => this.#handleIncomingMcpCall(name, args));
		const binary = resolveAgyBinary();
		const proc = Bun.spawn(
			[
				binary,
				"acp",
				"--agent",
				AGENT_NAME,
				"--ide-mcp-port",
				String(bridge.port),
				"--dangerously-skip-permissions",
			],
			{
				cwd,
				stdin: "pipe",
				stdout: "pipe",
				stderr: "ignore",
				env: {
					...process.env,
					AGY_CLI_DISABLE_AUTO_UPDATE: "1",
					// Defer agy's internal ~100K checkpoint compaction so OMP owns context compaction
					// and status-line context_pct stays aligned with OMP's stored context.
					AGY_CLI_AUTO_COMPACT_OVERRIDE: process.env.AGY_CLI_AUTO_COMPACT_OVERRIDE ?? "95%",
				},
			},
		);

		const client = new AcpClient(
			proc,
			event => {
				if (this.#client !== client) return;
				this.#handleSessionUpdate(event.update);
			},
			reason => {
				if (this.#client !== client) return;
				if (this.#activeWriter && !this.#activeWriter.done) {
					this.#activeWriter.fail(reason.message);
				}
				this.#releaseStepWaiter();
			},
		);

		this.#bridge = bridge;
		this.#client = client;
		this.#cwd = cwd;
		this.#toolsKey = toolsKey;
		this.#systemPrompt = systemPrompt;

		await client.initialize();
		const created = await client.newSession({ cwd, systemPrompt });
		this.#sessionId = created.sessionId;
		this.#advertisedModels = extractConfigOptionValues(created.configOptions, "model");
	}

	async #configureModel(model: Model<Api>, effort: string | undefined): Promise<void> {
		if (!this.#client || !this.#sessionId) return;
		const desiredModel = resolveAgyModelValue(model, effort, this.#advertisedModels);
		if (this.#configuredModel !== desiredModel) {
			const res = await this.#client.setConfigOption({
				sessionId: this.#sessionId,
				configId: "model",
				value: desiredModel,
			});
			this.#advertisedModels = extractConfigOptionValues(res.configOptions, "model") ?? this.#advertisedModels;
			this.#configuredModel = desiredModel;
		}
		if (desiredModel === model.id && effort && this.#configuredEffort !== effort) {
			try {
				await this.#client.setConfigOption({
					sessionId: this.#sessionId,
					configId: "thought_level",
					value: effort,
				});
				this.#configuredEffort = effort;
			} catch {
				// Model does not expose a separate thought_level option
			}
		}
	}

	#handleSessionUpdate(update: Record<string, unknown>): void {
		const writer = this.#activeWriter;
		if (!writer || writer.done) return;
		this.#armStallWatchdog();
		const kind = typeof update.sessionUpdate === "string" ? update.sessionUpdate : "";
		if (kind === "agent_message_chunk" || kind === "agent_thought_chunk") {
			const content = isRecord(update.content) ? update.content : undefined;
			const text = typeof content?.text === "string" ? content.text : "";
			if (kind === "agent_thought_chunk") {
				writer.thinking(text);
			} else {
				writer.text(text);
			}
		} else if (kind === "usage_update") {
			writer.applyUsage(update);
		}
	}

	#handleIncomingMcpCall(name: string, rawArgs: unknown): Promise<McpToolOutput> {
		const args = isRecord(rawArgs) ? rawArgs : {};
		const id = `agy_tc_${randomUUID().slice(0, 12)}`;
		return new Promise<McpToolOutput>((resolve, reject) => {
			const call: ParkedToolCall = { id, name, arguments: args, resolve, reject };
			const writer = this.#activeWriter;
			// Pause stall watchdog while waiting for OMP to execute the local tool
			this.#clearStallWatchdog();
			if (writer && !writer.done) {
				this.#parkedCalls.set(id, call);
				writer.toolCall({
					type: "toolCall",
					id,
					name,
					arguments: args,
				});
				writer.finish("toolUse");
				this.#releaseStepWaiter();
			} else {
				this.#queuedCalls.push(call);
			}
		});
	}

	#armStallWatchdog(): void {
		this.#clearStallWatchdog();
		const timeoutMs = resolveStallTimeoutMs();
		if (timeoutMs <= 0) return;
		this.#stallTimer = setTimeout(() => {
			this.#stallTimer = undefined;
			if (!this.#activeWriter || this.#activeWriter.done) return;
			if (this.#parkedCalls.size > 0) return;
			if (this.#sessionId && this.#client) {
				this.#client.cancel(this.#sessionId);
			}
			this.#activeWriter.fail(
				`Antigravity ACP stream stalled after ${Math.round(timeoutMs / 1000)}s (connection reset)`,
			);
			this.close();
		}, timeoutMs);
	}

	#clearStallWatchdog(): void {
		if (this.#stallTimer) {
			clearTimeout(this.#stallTimer);
			this.#stallTimer = undefined;
		}
	}

	#armIdleTimer(): void {
		this.#clearIdleTimer();
		const ttl = this.#hadTools ? IDLE_REAP_MS : NO_TOOL_IDLE_REAP_MS;
		this.#idleTimer = setTimeout(() => {
			this.#idleTimer = undefined;
			if (!this.#isBusy()) {
				this.close();
			}
		}, ttl);
		(this.#idleTimer as { unref?: () => void }).unref?.();
	}

	#clearIdleTimer(): void {
		if (this.#idleTimer) {
			clearTimeout(this.#idleTimer);
			this.#idleTimer = undefined;
		}
	}
}
