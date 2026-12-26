import { Database } from "bun:sqlite";
import { randomUUID } from "node:crypto";
import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type {
	Api,
	AssistantMessage,
	AssistantMessageEventStream,
	Context,
	Message,
	Model,
	SimpleStreamOptions,
	ToolResultMessage,
} from "@oh-my-pi/pi-ai";
import { AgyAccountMonitor } from "../src/account-switch.ts";
import {
	type AcpConfigOption,
	type AcpPromptResponse,
	type AcpSessionInfo,
	type AcpSessionUpdate,
	SessionUnavailableError,
} from "../src/acp-client.ts";
import {
	AgyAcpHost,
	ConversationTailTracker,
	type AcpClientLike,
	type AgyTransport,
	type StartTransportParams,
} from "../src/host.ts";
import type { McpToolOutput } from "../src/mcp-bridge.ts";
import { MCP_INLINE_TOOL_RESULT_BYTES, PROVIDER_PAYLOAD_TYPE } from "../src/reconcile.ts";
import type { AcpPromptBlock } from "../src/reconcile.ts";
import { AccountAvailability, type ScheduledTimer, type TimerScheduler } from "../src/utils.ts";

class VirtualClock {
	now = 0;
	#nextId = 1;
	readonly #timers = new Map<number, { fireAt: number; fn: () => void }>();
	#timerWaiter: (() => void) | undefined;

	readonly schedule: TimerScheduler = (ms, fn): ScheduledTimer => {
		const id = this.#nextId++;
		this.#timers.set(id, { fireAt: this.now + Math.max(0, ms), fn });
		if (this.#timerWaiter) {
			const wake = this.#timerWaiter;
			this.#timerWaiter = undefined;
			wake();
		}
		return {
			cancel: () => {
				this.#timers.delete(id);
			},
		};
	};

	async waitForScheduledTimer(): Promise<void> {
		if (this.#timers.size > 0) return;
		const deferred = Promise.withResolvers<void>();
		this.#timerWaiter = deferred.resolve;
		await deferred.promise;
	}

	advance(ms: number): void {
		const target = this.now + ms;
		while (true) {
			let nextId: number | undefined;
			let nextFireAt = Number.POSITIVE_INFINITY;
			for (const [id, entry] of this.#timers) {
				if (entry.fireAt <= target && entry.fireAt < nextFireAt) {
					nextFireAt = entry.fireAt;
					nextId = id;
				}
			}
			if (nextId === undefined) break;
			const entry = this.#timers.get(nextId);
			this.#timers.delete(nextId);
			if (!entry) continue;
			this.now = entry.fireAt;
			entry.fn();
		}
		this.now = target;
	}
}

interface MockPromptCall {
	sessionId: string;
	prompt: AcpPromptBlock[];
	resolve: (res: AcpPromptResponse) => void;
	reject: (err: Error) => void;
}

interface MockTransportRecord {
	readonly index: number;
	readonly params: StartTransportParams;
	readonly newSessionCalls: Array<{ cwd: string; systemPrompt?: string }>;
	readonly loadSessionCalls: Array<{ sessionId: string; cwd: string; systemPrompt?: string }>;
	readonly forkSessionCalls: Array<{ sessionId: string; cwd: string; systemPrompt?: string; forkMessageId?: string }>;
	readonly closeSessionCalls: string[];
	readonly cancelCalls: string[];
	readonly setConfigCalls: Array<{ sessionId: string; configId: string; value: string }>;
	readonly prompts: MockPromptCall[];
	closed: boolean;
	emitUpdate: (sessionId: string, update: Record<string, unknown>) => void;
	callTool: (name: string, args: Record<string, unknown>, conversationId?: string) => Promise<McpToolOutput>;
	crash: (reason: string) => void;
}

interface MockHarnessOptions {
	cancelUsage?: AcpPromptResponse["usage"];
	configOptions?: AcpConfigOption[];
	loadError?: Error;
	forkError?: Error;
	omitForkSession?: boolean;
	forkReturnsSameId?: boolean;
	sessionIdPrefix?: string;
	hangInitialize?: boolean;
	onStartTransportEnter?: () => void;
	onPrompt?: (
		transport: MockTransportRecord,
		call: MockPromptCall,
	) => void | Promise<void>;
}

const HIGH = "high" as SimpleStreamOptions["reasoning"];
const TEST_MODEL: Model<Api> = {
	id: "gemini-4-neon",
	name: "Gemini 4 Neon",
	api: "antigravity-acp" as Api,
	provider: "antigravity-acp",
	identity: { class: "gemini" },
	compat: undefined,
	baseUrl: "http://127.0.0.1",
	reasoning: true,
	input: ["text", "image"],
	cost: { input: 1, output: 2, cacheRead: 0.1, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65_536,
};

const DEFAULT_CONFIG_OPTIONS: AcpConfigOption[] = [
	{
		id: "model",
		currentValue: "gemini-4-neon",
		options: [{ value: "gemini-4-neon" }, { value: "claude-opus-5-5" }],
	},
	{
		id: "reasoning_effort",
		currentValue: "high",
		options: [{ value: "low" }, { value: "medium" }, { value: "high" }],
	},
];

function createMockTransportFactory(options: MockHarnessOptions = {}) {
	const transports: MockTransportRecord[] = [];
	let sessionCounter = 0;

	const startTransport = async (params: StartTransportParams): Promise<AgyTransport> => {
		options.onStartTransportEnter?.();
		if (options.hangInitialize) {
			await new Promise<void>((_resolve, reject) => {
				if (params.signal.aborted) {
					reject(new Error("Aborted during initialize"));
					return;
				}
				params.signal.addEventListener("abort", () => reject(new Error("Aborted during initialize")), {
					once: true,
				});
			});
		}

		const closed = Promise.withResolvers<void>();
		const record: MockTransportRecord = {
			index: transports.length,
			params,
			newSessionCalls: [],
			loadSessionCalls: [],
			forkSessionCalls: [],
			closeSessionCalls: [],
			cancelCalls: [],
			setConfigCalls: [],
			prompts: [],
			closed: false,
			emitUpdate(sessionId, update) {
				params.onUpdate({ sessionId, update });
			},
			callTool(name, args, conversationId) {
				return params.onCall(name, args, conversationId);
			},
			crash(reason) {
				if (record.closed) return;
				record.closed = true;
				const err = new Error(reason);
				for (const p of record.prompts) p.reject(err);
				closed.resolve();
				params.onDisconnect(err);
			},
		};
		transports.push(record);

		const client: AcpClientLike = {
			async initialize() {
				return { protocolVersion: 1 };
			},
			async newSession(req): Promise<AcpSessionInfo> {
				record.newSessionCalls.push(req);
				sessionCounter++;
				const prefix = options.sessionIdPrefix ?? "11111111-1111-4111-8111";
				const sessionId = `${prefix}-${String(sessionCounter).padStart(12, "0")}`;
				return { sessionId, configOptions: options.configOptions ?? DEFAULT_CONFIG_OPTIONS };
			},
			async loadSession(req): Promise<AcpSessionInfo> {
				record.loadSessionCalls.push(req);
				if (options.loadError) throw options.loadError;
				return { sessionId: req.sessionId, configOptions: DEFAULT_CONFIG_OPTIONS };
			},
			...(options.omitForkSession
				? {}
				: {
						async forkSession(req: {
							sessionId: string;
							cwd: string;
							systemPrompt?: string;
							forkMessageId?: string;
						}): Promise<AcpSessionInfo> {
							expect(this).toBe(client);
							record.forkSessionCalls.push(req);
							if (options.forkError) throw options.forkError;
							if (options.forkReturnsSameId) {
								return { sessionId: req.sessionId, configOptions: DEFAULT_CONFIG_OPTIONS };
							}
							sessionCounter++;
							const forkedId = `22222222-2222-4222-8222-${String(sessionCounter).padStart(12, "0")}`;
							return { sessionId: forkedId, configOptions: options.configOptions ?? DEFAULT_CONFIG_OPTIONS };
						},
					}),
			async closeSession(req) {
				record.closeSessionCalls.push(req.sessionId);
			},
			async setConfigOption(req) {
				record.setConfigCalls.push(req);
				return { configOptions: (options.configOptions ?? DEFAULT_CONFIG_OPTIONS).map(option =>
					option.id === req.configId ? { ...option, currentValue: req.value } : option) };
			},
			prompt(req): Promise<AcpPromptResponse> {
				const deferred = Promise.withResolvers<AcpPromptResponse>();
				const call: MockPromptCall = {
					sessionId: req.sessionId,
					prompt: req.prompt,
					resolve: deferred.resolve,
					reject: deferred.reject,
				};
				record.prompts.push(call);
				void options.onPrompt?.(record, call);
				return deferred.promise;
			},
			async cancel(req) {
				record.cancelCalls.push(req.sessionId);
				const active = record.prompts[record.prompts.length - 1];
				if (active) {
					active.resolve({ stopReason: "cancelled", usage: options.cancelUsage });
				}
			},
			close() {
				if (record.closed) return;
				record.closed = true;
				closed.resolve();
			},
		};

		return {
			client,
			closed: closed.promise,
			close: () => client.close(),
		};
	};

	return { startTransport, transports };
}

class TestEventStream {
	readonly events: unknown[] = [];
	readonly #done = Promise.withResolvers<AssistantMessage>();

	push(event: unknown): void {
		this.events.push(event);
	}

	end(result: AssistantMessage): void {
		this.#done.resolve(result);
	}

	result(): Promise<AssistantMessage> {
		return this.#done.promise;
	}
}

async function runStep(
	host: AgyAcpHost,
	context: Context,
	options?: Parameters<AgyAcpHost["step"]>[2],
): Promise<AssistantMessage> {
	const stream = new TestEventStream();
	const stepPromise = host.step(
		TEST_MODEL,
		context,
		options,
		stream as unknown as AssistantMessageEventStream,
	);
	const result = await stream.result();
	await stepPromise;
	return result;
}

function userMsg(content: string | Array<Record<string, unknown>>, timestamp = 1): Message {
	return { role: "user", content, timestamp } as unknown as Message;
}

function toolResultMsg(
	toolCallId: string,
	toolName: string,
	content: Array<Record<string, unknown>>,
	isError = false,
	timestamp = 3,
): ToolResultMessage {
	return {
		role: "toolResult",
		toolCallId,
		toolName,
		content,
		isError,
		timestamp,
	} as unknown as ToolResultMessage;
}

async function flushMicrotasks(rounds = 32): Promise<void> {
	for (let i = 0; i < rounds; i++) {
		await Promise.resolve();
	}
}

describe("AgyAcpHost integration suite (8 failure modes)", () => {
	test("shares confirmed suspensions across main and ephemeral hosts, without latching transient errors", async () => {
		const availability = new AccountAvailability();
		let failure = "";
		let prompts = 0;
		const { startTransport, transports } = createMockTransportFactory({
			onPrompt(transport, call) {
				prompts++;
				if (failure) return call.reject(new Error(failure));
				transport.emitUpdate(call.sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } });
				call.resolve({ stopReason: "end_turn" });
			},
		});
		let identity: string | undefined = "first";
		const options = { startTransport, accountAvailability: availability, readAccountFingerprint: async () => identity ? { id: identity } : undefined };
		const main = new AgyAcpHost(options);
		const child = new AgyAcpHost({ ...options, ephemeral: true });
		const context = { messages: [userMsg("check")] };
		try {
			for (const temporary of ["429 RESOURCE_EXHAUSTED", "HTTP 403 permission denied", "VALIDATION_REQUIRED", "connection reset"]) {
				failure = temporary;
				expect((await runStep(main, context)).stopReason).toBe("error");
				failure = "";
				expect((await runStep(child, context)).stopReason).toBe("stop");
			}
			failure = "This service has been disabled in this account for violation of Terms of Service.";
			expect((await runStep(main, context)).stopReason).toBe("error");
			const before = [prompts, transports.length];
			failure = "";
			expect((await runStep(child, context)).errorMessage).toContain("disabled in this account");
			expect([prompts, transports.length]).toEqual(before);
			identity = "second";
			expect((await runStep(child, context)).stopReason).toBe("stop");
			identity = undefined;
			expect((await runStep(main, context)).stopReason).toBe("stop");
			identity = "first";
			expect(availability.forget(identity)).toBe(true);
			expect((await runStep(main, context)).stopReason).toBe("stop");
		} finally {
			await main.dispose();
			await child.dispose();
		}
	});

	for (const chunks of [["\u26a0\ufe0f 请先备份。"], ["quote API error (attempt 1): 429"], ["quote ", "API error (attempt 1): 429"]]) {
		test(`ordinary prose survives ${chunks.length} chunks: ${chunks[0]}`, async () => {
			const { startTransport } = createMockTransportFactory({
				onPrompt(transport, call) {
					for (const text of chunks) transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk", content: { type: "text", text },
					});
					call.resolve({ stopReason: "end_turn" });
				},
			});
			const host = new AgyAcpHost({ startTransport, disableAccountWatch: true });
			try {
				const result = await runStep(host, { messages: [userMsg("example")] });
				expect(result.stopReason).toBe("stop");
				expect(result.content).toMatchObject([{ type: "text", text: chunks.join("") }]);
			} finally { await host.dispose(); }
		});
	}

	test("1. intercepts split ⚠️ API error / 429 mid-stream without leaking warning banner", async () => {
		const clock = new VirtualClock();
		const { startTransport, transports } = createMockTransportFactory({
			onPrompt(transport, call) {
				// Emit split warning banner across multiple chunks
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "⚠️ API error " },
				});
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "(attempt 1): code 429 RESOURCE_EXHAUSTED\n" },
				});
			},
		});

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		try {
			const res = await runStep(host, {
				systemPrompt: ["Be helpful."],
				messages: [userMsg("hello")],
			});
			expect(res.stopReason).toBe("error");
			expect(res.errorMessage).toMatch(/rate limit|RESOURCE_EXHAUSTED|429/i);
			// Raw warning text must NOT leak into content blocks
			const textBlocks = res.content.filter(b => b.type === "text");
			expect(textBlocks.length).toBe(0);
			expect(transports[0]?.closed).toBe(false);
			expect(transports[0]?.cancelCalls).toHaveLength(1);
		} finally {
			await host.dispose();
		}
	});

	test("2a. long-running tool at 140s completes inline with NO blind 120s kill", async () => {
		const clock = new VirtualClock();
		let mcpReply: McpToolOutput | undefined;
		const { startTransport } = createMockTransportFactory({
			async onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "tool_call",
					title: "mcp_ide-tools_bash",
				});
				mcpReply = await transport.callTool("bash", { command: "sleep 140" }, call.sessionId);
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Command finished cleanly." },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		const tools = [
			{
				name: "bash",
				description: "Run bash",
				parameters: { type: "object", properties: { command: { type: "string" } } } as never,
			},
		];
		try {
			const m0 = userMsg("run long build", 1);
			const turn1 = await runStep(host, { systemPrompt: ["sys"], messages: [m0], tools });
			expect(turn1.stopReason).toBe("toolUse");
			const tc = turn1.content.find(b => b.type === "toolCall");
			expect(tc?.type).toBe("toolCall");
			if (!tc || tc.type !== "toolCall") throw new Error("Expected toolCall");

			// Advance virtual clock 140s (> old 120s blind kill, < 165s holdLimitMs)
			clock.advance(140_000);
			await flushMicrotasks();
			expect(mcpReply).toBeUndefined();

			const tr = toolResultMsg(tc.id, "bash", [{ type: "text", text: "BUILD OK" }], false, 3);
			const turn2 = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [m0, turn1, tr],
				tools,
			});
			expect(turn2.stopReason).toBe("stop");
			expect(mcpReply?.content[0]).toEqual({ type: "text", text: "BUILD OK" });
			expect(turn2.content.find(b => b.type === "text")).toMatchObject({
				text: "Command finished cleanly.",
			});
		} finally {
			await host.dispose();
		}
	});

	test("2b. tool exceeding 165s holdLimitMs detaches via session/cancel and delivers result on next turn", async () => {
		const clock = new VirtualClock();
		let promptNum = 0;
		const detachedMcpReply = Promise.withResolvers<McpToolOutput>();
		const { startTransport, transports } = createMockTransportFactory({
			cancelUsage: { inputTokens: 100, outputTokens: 10, cachedReadTokens: 60, thoughtTokens: 4 },
			async onPrompt(transport, call) {
				promptNum++;
				if (promptNum === 1) {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_ide-tools_bash",
					});
					const out = await transport.callTool("bash", { command: "sleep 200" }, call.sessionId);
					detachedMcpReply.resolve(out);
					// Prompt 1 was cancelled by detach; do not resolve again.
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Received detached result!" },
				});
				call.resolve({ stopReason: "end_turn", usage: { inputTokens: 20, outputTokens: 3 } });
			},
		});

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		const tools = [
			{
				name: "bash",
				description: "Run bash",
				parameters: { type: "object", properties: { command: { type: "string" } } } as never,
			},
		];
		try {
			const m0 = userMsg("run 200s build", 1);
			const turn1 = await runStep(host, { systemPrompt: ["sys"], messages: [m0], tools });
			expect(turn1.stopReason).toBe("toolUse");
			const tc = turn1.content.find(b => b.type === "toolCall");
			if (!tc || tc.type !== "toolCall") throw new Error("Expected toolCall");

			// Exceed 165s hold limit -> triggers clean detach + session/cancel
			clock.advance(166_000);
			const reply = await detachedMcpReply.promise;

			expect(transports[0]?.cancelCalls.length).toBe(1);
			expect(reply.isError).toBe(true);

			// Tool finally finishes at 200s -> OMP calls step() with toolResult
			clock.advance(34_000);
			const tr = toolResultMsg(tc.id, "bash", [{ type: "text", text: "DONE AT 200S" }], false, 3);
			const turn2 = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [m0, turn1, tr],
				tools,
			});

			// Same transport & same session, detached result delivered as follow-up prompt!
			expect(transports.length).toBe(1);
			expect(promptNum).toBe(2);
			expect(JSON.stringify(transports[0]?.prompts[1]?.prompt)).toContain("DONE AT 200S");
			expect(turn2.stopReason).toBe("stop");
			expect(turn2.content.find(b => b.type === "text")).toMatchObject({
				text: "Received detached result!",
			});
			expect(turn1.usage.totalTokens).toBe(0);
			expect(turn2.usage).toMatchObject({ totalTokens: 193, contextTokens: 20, reasoningTokens: 4 });
			const turn3 = await runStep(host, { systemPrompt: ["sys"], messages: [m0, turn1, tr, turn2, userMsg("next")], tools });
			expect(turn3.usage.totalTokens).toBe(23);
		} finally {
			await host.dispose();
		}
	});

	test("3. steers >8KB tool output and binary image blocks via ACP prompt without truncating", async () => {
		const clock = new VirtualClock();
		const hugeText = "L".repeat(MCP_INLINE_TOOL_RESULT_BYTES + 4096);
		let mcpReply: McpToolOutput | undefined;
		let steeringPromptBlocks: AcpPromptBlock[] | undefined;
		let steeringCall: MockPromptCall | undefined;

		const { startTransport } = createMockTransportFactory({
			async onPrompt(transport, call) {
				if (transport.prompts.length === 1) {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_ide-tools_read",
					});
					mcpReply = await transport.callTool("read", { path: "big.png" }, call.sessionId);
					// Real agy streams continuation & resolves the superseding steering prompt
					const active = steeringCall ?? call;
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "Analyzed huge output and image." },
					});
					transport.emitUpdate(call.sessionId, { sessionUpdate: "usage_update", used: 75 });
					active.resolve({ stopReason: "end_turn", usage: { inputTokens: 20, outputTokens: 3, thoughtTokens: 1 } });
				} else {
					// Real agy accepts steering by immediately resolving the superseded prior prompt
					steeringPromptBlocks = call.prompt;
					steeringCall = call;
					const usage = { input_tokens: 100, output_tokens: 10, cacheReadTokens: 60, reasoningTokens: 4, totalTokens: 170 };
					transport.prompts[0]?.resolve({ stopReason: "end_turn", usage });
				}
			},
		});

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		const tools = [
			{
				name: "read",
				description: "Read file",
				parameters: { type: "object", properties: { path: { type: "string" } } } as never,
			},
		];
		try {
			const m0 = userMsg("inspect big file", 1);
			const turn1 = await runStep(host, { systemPrompt: ["sys"], messages: [m0], tools });
			const tc = turn1.content.find(b => b.type === "toolCall");
			if (!tc || tc.type !== "toolCall") throw new Error("Expected toolCall");

			const tr = toolResultMsg(
				tc.id,
				"read",
				[
					{ type: "text", text: hugeText },
					{ type: "image", data: "iVBORw0KGgo=", mimeType: "image/png" },
				],
				false,
				3,
			);
			const turn2 = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [m0, turn1, tr],
				tools,
			});

			expect(turn2.stopReason).toBe("stop");
			expect(turn2.usage).toMatchObject({ input: 120, output: 13, cacheRead: 60, totalTokens: 193, contextTokens: 75, reasoningTokens: 5 });
			const mcpFirst = mcpReply?.content[0];
			expect(mcpFirst?.type === "text" ? mcpFirst.text : "").toContain(tc.id);
			expect(steeringPromptBlocks?.some(b => b.type === "image")).toBe(true);
			expect(
				steeringPromptBlocks?.some(b => b.type === "text" && b.text.includes(hugeText)),
			).toBe(true);
		} finally {
			await host.dispose();
		}
	});

	test("dispatches ready tool calls together, matches reversed results by ID and skips hot credential probes", async () => {
		const clock = new VirtualClock();
		const settled: Array<{ name: string; text: string }> = [];

		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, { sessionUpdate: "tool_call", toolCallId: "one", name: "read", title: "Search project" });
				transport.emitUpdate(call.sessionId, { sessionUpdate: "tool_call", toolCallId: "two", title: "Reading files" });
				transport.emitUpdate(call.sessionId, { sessionUpdate: "tool_call_update", toolCallId: "two", name: "mcp_omp_grep" });
				const [r1, r2] = await Promise.all([
					transport.callTool("read", { path: "a.ts" }, call.sessionId),
					transport.callTool("grep", { pattern: "foo" }, call.sessionId),
				]);
				settled.push({
					name: "read",
					text: r1.content[0]?.type === "text" ? r1.content[0].text : "",
				});
				settled.push({
					name: "grep",
					text: r2.content[0]?.type === "text" ? r2.content[0].text : "",
				});
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Both tools completed." },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const fp = { id: "monitored-account" };
		const monitor = new AgyAccountMonitor({ readFingerprint: async () => fp, disableFsWatch: true, keyringPollMs: 0 });
		let probes = 0;
		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			accountMonitor: monitor,
			readAccountFingerprint: async () => { probes++; return fp; },
		});
		const tools = [
			{ name: "read", description: "Read", parameters: { type: "object", properties: {} } as never },
			{ name: "grep", description: "Grep", parameters: { type: "object", properties: {} } as never },
		];
		try {
			const m0 = userMsg("read and grep", 1);
			const turn1 = await runStep(host, { systemPrompt: ["sys"], messages: [m0], tools });
			const calls = turn1.content.filter(b => b.type === "toolCall");
			expect(calls.map(c => c.name)).toEqual(["read", "grep"]);
			expect(settled).toHaveLength(0);
			const tr1 = toolResultMsg(calls[0]!.id, "read", [{ type: "text", text: "CONTENT_A" }]);
			const tr2 = toolResultMsg(calls[1]!.id, "grep", [{ type: "text", text: "MATCH_FOO" }]);
			expect((await runStep(host, { systemPrompt: ["sys"], messages: [m0, turn1, tr2, tr1], tools })).stopReason).toBe("stop");
			expect(transports).toHaveLength(1);
			expect(transports[0]!.prompts).toHaveLength(1);
			expect(probes).toBe(1);
			expect(settled).toEqual([
				{ name: "read", text: "CONTENT_A" },
				{ name: "grep", text: "MATCH_FOO" },
			]);
		} finally {
			await host.dispose();
			monitor.dispose();
		}
	});

	test("late name resolves an awaiting MCP call; repeated updates cannot authorize a second one", async () => {
		const calls: Promise<McpToolOutput>[] = [];
		const { startTransport } = createMockTransportFactory({ onPrompt(t, p) {
			const update = { sessionUpdate: "tool_call_update", toolCallId: "same", name: "read" };
			t.emitUpdate(p.sessionId, { sessionUpdate: "tool_call", toolCallId: "same", title: "Reading code" });
			calls.push(t.callTool("read", { path: "first" }, p.sessionId));
			t.emitUpdate(p.sessionId, update);
			t.emitUpdate(p.sessionId, update);
			calls.push(t.callTool("read", { path: "second" }, p.sessionId));
		} });
		const host = new AgyAcpHost({ startTransport, disableAccountWatch: true });
		try {
			const result = await runStep(host, { messages: [userMsg("go")], tools: [{ name: "read", description: "read", parameters: { type: "object" } as never }] });
			expect(result.content).toHaveLength(1);
			expect(result.content[0]).toMatchObject({ name: "read", arguments: { path: "first" } });
			host.abandonPendingTools();
			expect((await Promise.all(calls)).every(c => c.isError)).toBe(true);
		} finally { await host.dispose(); }
	});

	test("a batch that reaches its tool deadline detaches once and delivers both results without executing either again", async () => {
		const clock = new VirtualClock();
		const released = Promise.withResolvers<McpToolOutput[]>();
		const { startTransport, transports } = createMockTransportFactory({ async onPrompt(t, p) {
			if (t.prompts.length === 1) {
				const calls = ["one", "two"].map(path => {
					t.emitUpdate(p.sessionId, { sessionUpdate: "tool_call", title: "mcp_omp_read" });
					return t.callTool("read", { path }, p.sessionId);
				});
				released.resolve(await Promise.all(calls));
				return;
			}
			t.emitUpdate(p.sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "done" } });
			p.resolve({ stopReason: "end_turn" });
		} });
		const host = new AgyAcpHost({ startTransport, schedule: clock.schedule, disableAccountWatch: true, holdLimitMs: 100 });
		const tools = [{name: "read", description: "read", parameters: { type: "object", properties: {} } as never }];
		try {
			const u = userMsg("read");
			const turn = await runStep(host, { messages: [u], tools });
			const calls = turn.content.filter(b => b.type === "toolCall");
			expect(calls).toHaveLength(2);
			clock.advance(100);
			expect((await released.promise).map(r => r.isError)).toEqual([true, true]);
			const results = calls.map(c => toolResultMsg(c.id, c.name, [{ type: "text", text: c.id }]));
			const done = await runStep(host, { messages: [u, turn, ...results], tools });
			expect(done.stopReason).toBe("stop");
			expect(transports[0]!.cancelCalls).toHaveLength(1);
			expect(transports[0]!.newSessionCalls).toHaveLength(1);
			expect(transports[0]!.prompts).toHaveLength(2);
			for (const c of calls) expect(JSON.stringify(transports[0]!.prompts[1]!.prompt)).toContain(c.id);
		} finally {
			await host.dispose();
		}
	});

	test("5. resumes persisted conversationId on restart via session/resume and uses clean USER_INPUT replay on in-session rewind", async () => {
		const clock = new VirtualClock();
		let stepNum = 0;

		const { startTransport, transports } = createMockTransportFactory({
			onPrompt(transport, call) {
				stepNum++;
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: `Reply #${stepNum}` },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		const restartedHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		try {
			const m0 = userMsg("Turn 1 prompt", 1);
			const a1 = await runStep(host, { systemPrompt: ["sys"], messages: [m0] });
			expect(a1.stopReason).toBe("stop");
			const payload1 = (a1 as unknown as { providerPayload: { type: string; conversationId: string } }).providerPayload;
			expect(payload1.type).toBe(PROVIDER_PAYLOAD_TYPE);
			expect(typeof payload1.conversationId).toBe("string");

			// 5a. Restarted host resumes persisted conversationId directly via session/resume
			const m1Restart = userMsg("Resumed Turn 2 prompt", 2);
			const a2Restart = await runStep(restartedHost, {
				systemPrompt: ["sys"],
				messages: [m0, a1, m1Restart],
			});
			expect(a2Restart.stopReason).toBe("stop");
			expect(transports[1]?.loadSessionCalls.length).toBe(1);
			expect(transports[1]?.loadSessionCalls[0]?.sessionId).toBe(payload1?.conversationId);
			expect(JSON.stringify(transports[1]?.prompts[0]?.prompt)).toContain("Resumed Turn 2 prompt");

			const m1 = userMsg("Turn 2 prompt", 3);
			const a2 = await runStep(host, { systemPrompt: ["sys"], messages: [m0, a1, m1] });
			expect(a2.stopReason).toBe("stop");
			expect(transports[0]?.loadSessionCalls.length).toBe(0);

			// 5b. In-session rewind back to [m0, a1] must NOT dirty-resume the session that already ran Turn 2;
			// instead it starts a clean session with Turn 1 replayed in USER_INPUT (never in systemPrompt).
			const m1Branch = userMsg("Branched Turn 2 prompt", 5);
			const a2Branch = await runStep(host, { systemPrompt: ["sys"], messages: [m0, a1, m1Branch] });
			expect(a2Branch.stopReason).toBe("stop");
			expect(transports[0]?.loadSessionCalls.length).toBe(0);
			expect(transports[0]?.newSessionCalls.length).toBe(2);
			expect(transports[0]?.newSessionCalls[1]?.systemPrompt).toBe("sys");
			const branchPrompt = JSON.stringify(transports[0]?.prompts.at(-1)?.prompt);
			expect(branchPrompt).toContain("Turn 1 prompt");
			expect(branchPrompt).not.toContain('"Turn 2 prompt"');
			expect(branchPrompt).not.toContain("Reply #2");
			expect(branchPrompt).toContain("Branched Turn 2 prompt");
		} finally {
			await host.dispose();
			await restartedHost.dispose();
		}
	});

	test("6. immediately kills old-account transport on mid-turn account switch and restarts fresh on new account without cross-account resume", async () => {
		const geminiDir = await mkdtemp(path.join(tmpdir(), "omp-agy-host-acct-"));
		await mkdir(path.join(geminiDir, "antigravity-cli", "conversations"), { recursive: true });
		const clock = new VirtualClock();
		let currentSub = "sub:acct-A";

		const monitor = new AgyAccountMonitor({
			disableFsWatch: true,
			keyringPollMs: 600_000,
			readFingerprint: async () => ({
				id: currentSub,
				email: currentSub === "sub:acct-A" ? "a@example.com" : "b@example.com",
			}),
		});

		let promptCount = 0;
		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				promptCount++;
				if (promptCount === 2) {
					// Simulate external account switch mid-turn on turn 2!
					currentSub = "sub:acct-B";
					await monitor.probe();
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: `From transport ${transport.index}` },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const host = new AgyAcpHost({
			geminiDir,
			startTransport,
			schedule: clock.schedule,
			accountMonitor: monitor,
		});
		try {
			await monitor.probe();
			// Turn 1 succeeds under acct A and emits acct A providerPayload
			const m0 = userMsg("hello acct A", 1);
			const a1 = await runStep(host, { systemPrompt: ["sys"], messages: [m0] });
			expect(a1.stopReason).toBe("stop");
			expect(transports.length).toBe(1);
			expect(transports[0]?.closed).toBe(false);

			// Turn 2 encounters an account switch mid-turn -> old-account process MUST be killed immediately!
			const m1 = userMsg("hello acct B", 3);
			const a2Failed = await runStep(host, { systemPrompt: ["sys"], messages: [m0, a1, m1] });
			expect(a2Failed.stopReason).toBe("error");
			expect(a2Failed.errorMessage).toContain("connection reset");
			expect(transports[0]?.closed).toBe(true);

			// Retry of turn 2 restarts fresh under new account AND refuses acct A's checkpoint!
			const a2Retry = await runStep(host, { systemPrompt: ["sys"], messages: [m0, a1, m1] });
			expect(a2Retry.stopReason).toBe("stop");
			expect(transports.length).toBe(2);
			expect(transports[1]?.loadSessionCalls.length).toBe(0);
			expect(transports[1]?.newSessionCalls.length).toBe(1);
			// Replay checkpoint MUST stay in USER_INPUT (never injected into systemPrompt)
			expect(transports[1]?.newSessionCalls[0]?.systemPrompt).toBe("sys");
			const replayPrompt = JSON.stringify(transports[1]?.prompts[0]?.prompt);
			expect(replayPrompt).toContain("<conversation-checkpoint>");
			expect(replayPrompt).toContain("hello acct A");
			expect(replayPrompt).toContain("hello acct B");
		} finally {
			await host.dispose();
			monitor.dispose();
			await rm(geminiDir, { recursive: true, force: true });
		}
	});

	test("7. handles startup timeout (60s), mid-stream crash, and AbortSignal cleanly without hanging", async () => {
		const clock = new VirtualClock();

		// 7a. Startup timeout
		const enteredStart = Promise.withResolvers<void>();
		const hangingFactory = createMockTransportFactory({
			hangInitialize: true,
			onStartTransportEnter: () => enteredStart.resolve(),
		});
		const timeoutHost = new AgyAcpHost({
			startTransport: hangingFactory.startTransport,
			schedule: clock.schedule,
			startupTimeoutMs: 5_000,
			disableAccountWatch: true,
		});
		try {
			const stream = new TestEventStream();
			const stepP = timeoutHost.step(
				TEST_MODEL,
				{ systemPrompt: ["sys"], messages: [userMsg("hi")] },
				undefined,
				stream as unknown as AssistantMessageEventStream,
			);
			await enteredStart.promise;
			await clock.waitForScheduledTimer();
			clock.advance(5_001);
			const res = await stream.result();
			await stepP;
			expect(res.stopReason).toBe("error");
			expect(res.errorMessage).toMatch(/timed out/i);
		} finally {
			await timeoutHost.dispose();
		}

		// 7b. Mid-stream crash
		const crashFactory = createMockTransportFactory({
			onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "partial..." },
				});
				transport.crash("agy segfaulted");
			},
		});
		const crashHost = new AgyAcpHost({
			startTransport: crashFactory.startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		try {
			const res = await runStep(crashHost, { systemPrompt: ["sys"], messages: [userMsg("crash me")] });
			expect(res.stopReason).toBe("error");
			expect(res.errorMessage).toContain("agy segfaulted");
		} finally {
			await crashHost.dispose();
		}

		// 7c. AbortSignal
		const abortFactory = createMockTransportFactory({
			onPrompt() {
				// Leave prompt pending until aborted
			},
		});
		const abortHost = new AgyAcpHost({
			startTransport: abortFactory.startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		try {
			const ac = new AbortController();
			const stream = new TestEventStream();
			const stepP = abortHost.step(
				TEST_MODEL,
				{ systemPrompt: ["sys"], messages: [userMsg("abort me")] },
				{ signal: ac.signal },
				stream as unknown as AssistantMessageEventStream,
			);
			await flushMicrotasks();
			ac.abort(new Error("User cancelled"));
			const res = await stream.result();
			await stepP;
			expect(res.stopReason).toBe("aborted");
		} finally {
			await abortHost.dispose();
		}
	});

	for (const mode of ["load", "fork"] as const) {
		test(`${mode} failures never turn transient or access errors into a new prompt`, async () => {
			const options: MockHarnessOptions = {
				onPrompt(transport, call) {
					transport.emitUpdate(call.sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } });
					call.resolve({ stopReason: "end_turn" });
				},
			};
			const { startTransport, transports } = createMockTransportFactory(options);
			const shared = { startTransport, disableAccountWatch: true, conversationTailTracker: new ConversationTailTracker() };
			const parent = new AgyAcpHost(shared);
			const next = new AgyAcpHost(shared);
			const sessionId = mode === "load" ? "main" : "child";
			const field = mode === "load" ? "loadError" : "forkError";
			try {
				const first = userMsg("original input");
				const reply = await runStep(parent, { messages: [first] }, { sessionId: "main" });
				const context = { messages: [first, reply, userMsg("new input")] };
				for (const [code, expected] of [[429, 429], [-32000, 401], [403, 403], [503, 503], [-32603, undefined]] as const) {
					options[field] = Object.assign(new Error("temporary refusal"), { code });
					const failure = await runStep(next, context, { sessionId });
					expect(failure.stopReason).toBe("error");
					expect(failure.errorStatus).toBe(expected);
					expect(transports.flatMap(t => t.newSessionCalls)).toHaveLength(1);
					expect(transports.flatMap(t => t.prompts)).toHaveLength(1);
				}
				delete options[field];
				expect((await runStep(next, context, { sessionId })).stopReason).toBe("stop");
				expect(transports.flatMap(t => t.newSessionCalls)).toHaveLength(1);
				expect(transports.flatMap(t => t.prompts).at(-1)?.prompt).toEqual([{ type: "text", text: "new input" }]);
			} finally {
				await next.dispose();
				await parent.dispose();
			}
		});
	}

	test("a model removed from a hot session cannot silently fall back or run tools", async () => {
		const { startTransport, transports } = createMockTransportFactory({
			onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "first" } });
				call.resolve({ stopReason: "end_turn" });
			},
		});
		const host = new AgyAcpHost({ startTransport, disableAccountWatch: true });
		try {
			const first = userMsg("hello");
			const answer = await runStep(host, { messages: [first] }, { reasoning: HIGH });
			const transport = transports[0]!;
			expect(transport.setConfigCalls).toHaveLength(0);
			transport.emitUpdate(transport.prompts[0]!.sessionId, {
				sessionUpdate: "config_option_update",
				configOptions: [{ id: "thought_level", currentValue: "low", options: [{ value: "low" }] }],
			});
			const result = await runStep(host, { messages: [first, answer, userMsg("second")] }, { reasoning: HIGH });
			expect(result.stopReason).toBe("error");
			expect(result.errorMessage).toContain("gemini-4-neon");
			expect(transport.prompts).toHaveLength(1);
			expect(transport.setConfigCalls).toHaveLength(0);
		} finally {
			await host.dispose();
		}
	});

	test("preserves OMP's handoff template and handles a missing session on the same healthy transport", async () => {
		const clock = new VirtualClock();

		const { startTransport, transports } = createMockTransportFactory({
			loadError: Object.assign(new Error("Session unavailable"), { code: -32002 }),
			onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "## Goal\nDone." },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		const restartedHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		try {
			const m0 = userMsg("Work on feature", 1);
			const m1 = userMsg("Write a handoff document\n<output>\n## Goal\n</output>", 2);
			const handoffRes = await runStep(
				host,
				{
					systemPrompt: ["Follow AGENTS.md. Always use tools."],
					messages: [m0, m1],
				},
				{ toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(handoffRes.stopReason).toBe("stop");
			expect(transports[0]?.newSessionCalls[0]?.systemPrompt).toBe("Follow AGENTS.md. Always use tools.");
			expect(transports[0]?.params.tools).toEqual([]);
			expect(transports[0]?.prompts[0]?.prompt).toEqual([{ type: "text", text: `${m0.content}\n${m1.content}` }]);

			// ACP reports that the old session no longer exists, not that the process is broken.
			const resumeRes = await runStep(restartedHost, {
				systemPrompt: ["sys"],
				messages: [m0, m1, handoffRes, userMsg("branch", 5)],
			});
			expect(resumeRes.stopReason).toBe("stop");
			expect(transports[1]?.loadSessionCalls.length).toBe(1);
			expect(transports.length).toBe(2);
			expect(transports[1]?.newSessionCalls[0]?.systemPrompt).toBe("sys");
			const fallbackPrompt = JSON.stringify(transports[1]?.prompts[0]?.prompt);
			expect(fallbackPrompt).toContain("Work on feature");
			expect(fallbackPrompt).toContain("branch");
		} finally {
			await host.dispose();
			await restartedHost.dispose();
		}
	});

	test("9. recovers cleanly from toolResult-tail cold replay, validates tool args, and invokes onIdleStop", async () => {
		const clock = new VirtualClock();
		let idleStopped = 0;
		let invalidArgReply: { content: Array<{ type: string; text?: string }>; isError?: boolean } | undefined;

		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				if (transport.prompts.length === 1) {
					// Simulate invalid tool call (missing required field `path`) followed by text recovery
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_read",
					});
					invalidArgReply = await transport.callTool("read", {}, call.sessionId);
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "Recovered after arg error" },
					});
					call.resolve({ stopReason: "end_turn" });
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Continued from toolResult" },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			idleStopMs: 60_000,
			onIdleStop: () => {
				idleStopped++;
			},
		});

		try {
			// 9a. Cold replay ending with toolResult (e.g. account switch or crash right after tool execution)
			const m0 = userMsg("Inspect file", 1);
			const a0 = {
				role: "assistant",
				content: [{ type: "toolCall", id: "tc-9", name: "read", arguments: { path: "a.txt" } }],
				api: "omp-antigravity-acp",
				provider: "antigravity-acp",
				model: "gemini-4-neon",
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "toolUse",
				timestamp: 2,
			} as unknown as Message;
			const tr0 = toolResultMsg("tc-9", "read", [{ type: "text", text: "file contents here" }], false, 3);

			const res = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [m0, a0, tr0],
				tools: [
					{
						name: "read",
						description: "Read file",
						parameters: {
							type: "object",
							properties: { path: { type: "string" } },
							required: ["path"],
						},
					} as unknown as NonNullable<Context["tools"]>[number],
				],
			});
			expect(res.stopReason).toBe("stop");
			expect(invalidArgReply?.isError).toBe(true);
			expect(invalidArgReply?.content[0]?.text).toContain("missing required field");
			expect(transports[0]?.newSessionCalls[0]?.systemPrompt).toBe("sys");
			const toolTailPrompt = JSON.stringify(transports[0]?.prompts[0]?.prompt);
			expect(toolTailPrompt).toContain("file contents here");
			expect(toolTailPrompt).toContain("Continue from the latest tool result");

			// 9b. Idle timeout fires onIdleStop cleanly so worker fallbackHosts reclaim their process
			expect(idleStopped).toBe(0);
			clock.advance(60_001);
			expect(idleStopped).toBe(1);
			expect(transports[0]?.closed).toBe(true);
		} finally {
			await host.dispose();
		}
	});

	for (const stopReason of ["refusal", "max_turn_requests"] as const) {
		test(`${stopReason} is not a successful transcript commit, even with partial text`, async () => {
			const { startTransport } = createMockTransportFactory({ onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "partial" } });
				call.resolve({ stopReason, usage: { inputTokens: 41, outputTokens: 7 } });
			} });
			const host = new AgyAcpHost({ startTransport, disableAccountWatch: true });
			try {
				const res = await runStep(host, { messages: [userMsg("new")] });
				expect(res.stopReason).toBe("error");
				expect(res.errorMessage).toContain(stopReason);
				expect(res.providerPayload).toBeUndefined();
				expect(res.usage.totalTokens).toBe(48);
			} finally { await host.dispose(); }
		});
	}

	for (const flag of ["disableReasoning", "forceReasoningOff"]) {
		test(`${flag} wins over high; compaction and notices never become model output`, async () => {
			const notices: string[] = [];
			const { startTransport, transports } = createMockTransportFactory({
				configOptions: [DEFAULT_CONFIG_OPTIONS[0]!, { id: "thought_level", currentValue: "high", options: [{ value: "off" }, { value: "high" }] }],
				onPrompt(t, call) {
					for (const event of [
						{ sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "hidden" } },
						{ sessionUpdate: "notice", title: "Advisory", severity: "error" },
						{ sessionUpdate: "usage_update", used: 401 },
						{ sessionUpdate: "compaction_summary_chunk", compactionId: "one", content: { type: "text", text: "internal" } },
						{ sessionUpdate: "compaction_update", compactionId: "one", status: "completed", summary: [{ type: "text", text: "not OMP's memory" }] },
						{ sessionUpdate: "agent_message_chunk", content: { type: "text", text: "reply" } },
					]) t.emitUpdate(call.sessionId, event);
					call.resolve({ stopReason: "end_turn", usage: { outputTokens: 6, thoughtTokens: 2 } });
				},
			});
			const host = new AgyAcpHost({ startTransport, disableAccountWatch: true, onNotice: text => notices.push(text) });
			try {
				const input = userMsg("start");
				const res = await runStep(host, { messages: [input] }, { reasoning: HIGH, hideThinkingSummary: true, [flag]: true });
				expect(res.content).toEqual([{ type: "text", text: "reply" }]);
				expect(res.usage).toMatchObject({ contextTokens: 401, reasoningTokens: 2, totalTokens: 6 });
				expect(notices).toEqual(["Advisory", "ACP context compaction: completed"]);
				expect(transports[0]!.setConfigCalls.map(c => c.value)).toEqual(["off"]);
				await runStep(host, { messages: [input, res, userMsg("resume")] });
				expect(transports[0]!.setConfigCalls.map(c => c.value)).toEqual(["off", "high"]);
				expect(transports[0]!.prompts[1]!.prompt).toEqual([{ type: "text", text: "resume" }]);
			} finally { await host.dispose(); }
		});
	}

	test("a live context or complete one-shot turns too large for the wire fail before prompt dispatch", async () => {
		const { startTransport, transports } = createMockTransportFactory({});
		const host = new AgyAcpHost({ startTransport, disableAccountWatch: true });
		try {
			const res = await runStep(host, { messages: [userMsg("x".repeat(200_000)), { role: "assistant", content: [{ type: "text", text: "previous" }] } as AssistantMessage, userMsg("新模板")] }, { toolChoice: "none" });
			expect(res.errorMessage).toMatch(/context too large/i);
			expect(transports.flatMap(t => t.prompts)).toHaveLength(0);
		} finally { await host.dispose(); }
	});

	test("10. ephemeral and toolChoice='none' side-channel requests NEVER session/resume or mutate the main conversation", async () => {
		const clock = new VirtualClock();
		const { startTransport, transports } = createMockTransportFactory({
			onPrompt(transport, call) {
				const text = JSON.stringify(call.prompt).includes("handoff")
					? "## Goal\nIsolated handoff."
					: "Main reply";
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const mainHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		const ephemeralHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			ephemeral: true,
		});
		const toolChoiceNoneHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});

		try {
			// Main session turn 1 establishes a conversationId in providerPayload
			const u1 = userMsg("Implement slice 2", 1);
			const a1 = await runStep(mainHost, { systemPrompt: ["coding sys"], messages: [u1] });
			expect(a1.stopReason).toBe("stop");
			expect(mainHost.conversationId).toBeDefined();

			// Ephemeral side-channel request (e.g. compaction:handoff / composer-prediction / recap)
			// with toolChoice="none" forks mainHost's conversationId (never session/resume!) and sends only the new prompt.
			const handoffReq = userMsg("Write a handoff document\n<output>\n## Goal\n</output>", 2);
			const ephRes = await runStep(
				ephemeralHost,
				{ systemPrompt: ["coding sys"], messages: [u1, a1, handoffReq] },
				{ toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(ephRes.stopReason).toBe("stop");
			expect((ephRes as unknown as { providerPayload?: unknown }).providerPayload).toBeUndefined();
			expect(transports[1]?.loadSessionCalls.length).toBe(0);
			expect(transports[1]?.forkSessionCalls.length).toBe(1);
			expect(transports[1]?.forkSessionCalls[0]?.sessionId).toBe(mainHost.conversationId);
			expect(transports[1]?.newSessionCalls.length).toBe(0);
			expect(JSON.stringify(transports[1]?.prompts[0]?.prompt)).toContain("Write a handoff document");
			expect(JSON.stringify(transports[1]?.prompts[0]?.prompt)).not.toContain("<conversation-checkpoint>");

			// Even a non-ephemeral host receiving toolChoice="none" MUST fork (never session/resume) an existing conversation
			const recapReq = userMsg("Recap this session", 3);
			const recapRes = await runStep(
				toolChoiceNoneHost,
				{ systemPrompt: ["recap sys"], messages: [u1, a1, recapReq] },
				{ toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(recapRes.stopReason).toBe("stop");
			expect(transports[2]?.loadSessionCalls.length).toBe(0);
			expect(transports[2]?.forkSessionCalls.length).toBe(1);
			expect(transports[2]?.newSessionCalls.length).toBe(0);
		} finally {
			await mainHost.dispose();
			await ephemeralHost.dispose();
			await toolChoiceNoneHost.dispose();
		}
	});

	test("ephemeral one-shot toolUse (e.g. Sharpshooter extract) omits providerPayload and closes transport cleanly on dispose", async () => {
		const clock = new VirtualClock();
		let mcpReply: McpToolOutput | undefined;
		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "tool_call",
					title: "mcp_ide-tools_record_deltas",
				});
				mcpReply = await transport.callTool("record_deltas", { deltas: [] }, call.sessionId);
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			ephemeral: true,
		});
		const tools = [
			{
				name: "record_deltas",
				description: "Record deltas",
				parameters: { type: "object", properties: { deltas: { type: "array" } }, required: ["deltas"] } as never,
			},
		];
		const res = await runStep(
			host,
			{ systemPrompt: ["Extract deltas"], messages: [userMsg("use sqlite")], tools },
			{ toolChoice: "required" } as Parameters<AgyAcpHost["step"]>[2],
		);
		expect(res.stopReason).toBe("toolUse");
		expect((res as unknown as { providerPayload?: unknown }).providerPayload).toBeUndefined();
		expect(res.content.some(b => b.type === "toolCall" && b.name === "record_deltas")).toBe(true);

		await host.dispose();
		expect(transports[0]?.closed).toBe(true);
		expect(mcpReply?.isError).toBe(true);
	});

	test("11. fails cleanly on agy 1.5.25 leading-newline trailing 429 warning with zero leaked text and resumes across restart after read-supersede", async () => {
		const clock = new VirtualClock();
		let mode: "rate_limit" | "normal" = "rate_limit";

		const { startTransport, transports } = createMockTransportFactory({
			onPrompt(transport, call) {
				if (mode === "rate_limit") {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: {
							type: "text",
							text: "\n⚠ RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n",
						},
					});
					call.resolve({ stopReason: "end_turn" });
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Resumed cleanly!" },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const host1 = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		const host2 = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		try {
			// 11a. Leading-newline ⚠ warning from agy 1.5.25+ fails as 429 without leaking "\n" text block
			const rlRes = await runStep(host1, { systemPrompt: ["sys"], messages: [userMsg("hi")] });
			expect(rlRes.stopReason).toBe("error");
			expect(rlRes.errorMessage).toMatch(/rate limit|RESOURCE_EXHAUSTED|429/i);
			expect(rlRes.content.filter(b => b.type === "text")).toEqual([]);

			// 11b. Normal turn records structureDigest; restarted host resumes via session/load even after toolResult supersede
			mode = "normal";
			const u1 = userMsg("read file", 1);
			const aCall = {
				role: "assistant",
				content: [{ type: "toolCall", id: "tc-sup", name: "read", arguments: { path: "AGENTS.md" } }],
				timestamp: 2,
			} as unknown as Message;
			const trOriginal = toolResultMsg("tc-sup", "read", [{ type: "text", text: "full file contents" }], false, 3);
			const a1 = await runStep(host1, { systemPrompt: ["sys-v1"], messages: [u1, aCall, trOriginal] });
			expect(a1.stopReason).toBe("stop");
			const payload = (a1 as unknown as { providerPayload?: { conversationId?: string; structureDigest?: string } })
				.providerPayload;
			expect(payload?.conversationId).toBeDefined();
			expect(payload?.structureDigest).toBeDefined();

			// Restarted host receives transcript where OMP superseded earlier read in-place
			const trSuperseded = toolResultMsg(
				"tc-sup",
				"read",
				[{ type: "text", text: "[Superseded by a newer read of this file]" }],
				false,
				3,
			);
			const a2 = await runStep(host2, {
				systemPrompt: ["sys-v2-updated-agents"],
				messages: [u1, aCall, trSuperseded, a1, userMsg("after restart", 5)],
			});
			expect(a2.stopReason).toBe("stop");
			const restartTransport = transports[transports.length - 1]!;
			expect(restartTransport.loadSessionCalls.length).toBe(1);
			expect(restartTransport.loadSessionCalls[0]?.sessionId).toBe(payload!.conversationId!);
			expect(restartTransport.loadSessionCalls[0]?.systemPrompt).toBe("sys-v2-updated-agents");
			expect(restartTransport.newSessionCalls.length).toBe(0);
		} finally {
			await host1.dispose();
			await host2.dispose();
		}
	});

	test("12. forks committed parent conversation for ephemeral side turns and /fork without mutating parent, and resumes forked session on subsequent turns", async () => {
		const clock = new VirtualClock();
		const tracker = new ConversationTailTracker();

		const { startTransport, transports } = createMockTransportFactory({
			onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: `Reply from ${call.sessionId}` },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const mainHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
		});
		const ephemeralHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
			ephemeral: true,
		});
		const forkedSessionHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
		});
		const forkedRestartedHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
		});

		try {
			// Main session turn 1 commits with ownerSessionId="omp-main"
			const u1 = userMsg("Remember KEY=LOTUS", 1);
			const a1 = await runStep(
				mainHost,
				{ systemPrompt: ["main sys"], messages: [u1] },
				{ sessionId: "omp-main" },
			);
			expect(a1.stopReason).toBe("stop");
			const mainPayload = (
				a1 as unknown as { providerPayload?: { conversationId: string; ownerSessionId?: string } }
			).providerPayload;
			expect(mainPayload?.ownerSessionId).toBe("omp-main");
			const mainConvId = mainPayload!.conversationId;

			// 12a. Ephemeral side turn (recap / composer-prediction, toolChoice !== "none") forks mainConvId,
			// sends ONLY the new prompt (no replay), omits providerPayload, and closes the forked session!
			const ephRes = await runStep(
				ephemeralHost,
				{ systemPrompt: ["main sys"], messages: [u1, a1, userMsg("Summarize progress", 2)] },
				{ sessionId: "omp-main:side:123", parentSessionId: "omp-main" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(ephRes.stopReason).toBe("stop");
			expect((ephRes as unknown as { providerPayload?: unknown }).providerPayload).toBeUndefined();
			expect(transports[1]?.loadSessionCalls.length).toBe(0);
			expect(transports[1]?.newSessionCalls.length).toBe(0);
			expect(transports[1]?.forkSessionCalls.length).toBe(1);
			expect(transports[1]?.forkSessionCalls[0]?.sessionId).toBe(mainConvId);
			expect(JSON.stringify(transports[1]?.prompts[0]?.prompt)).toContain("Summarize progress");
			expect(JSON.stringify(transports[1]?.prompts[0]?.prompt)).not.toContain("<conversation-checkpoint>");
			const ephForkId = transports[1]!.prompts[0]!.sessionId;
			expect(ephForkId).not.toBe(mainConvId);
			expect(transports[1]?.closeSessionCalls).toContain(ephForkId);

			// 12b. OMP /fork (different ownerSessionId="omp-fork-B") forks mainConvId via session/fork
			// and records its OWN distinct conversationId + ownerSessionId="omp-fork-B"
			const uFork1 = userMsg("Branch into plan B", 3);
			const aFork1 = await runStep(
				forkedSessionHost,
				{ systemPrompt: ["main sys"], messages: [u1, a1, uFork1] },
				{ sessionId: "omp-fork-B" },
			);
			expect(aFork1.stopReason).toBe("stop");
			const forkPayload = (
				aFork1 as unknown as { providerPayload?: { conversationId: string; ownerSessionId?: string } }
			).providerPayload;
			expect(forkPayload?.ownerSessionId).toBe("omp-fork-B");
			expect(forkPayload?.conversationId).toBeDefined();
			expect(forkPayload?.conversationId).not.toBe(mainConvId);
			expect(transports[2]?.forkSessionCalls.length).toBe(1);
			expect(transports[2]?.forkSessionCalls[0]?.sessionId).toBe(mainConvId);
			expect(transports[2]?.loadSessionCalls.length).toBe(0);

			// 12c. Restarted host for "omp-fork-B" resumes its OWN forked conversationId (does NOT re-fork!)
			const aFork2 = await runStep(
				forkedRestartedHost,
				{ systemPrompt: ["main sys"], messages: [u1, a1, uFork1, aFork1, userMsg("Continue plan B", 4)] },
				{ sessionId: "omp-fork-B" },
			);
			expect(aFork2.stopReason).toBe("stop");
			expect(transports[3]?.forkSessionCalls.length).toBe(0);
			expect(transports[3]?.loadSessionCalls.length).toBe(1);
			expect(transports[3]?.loadSessionCalls[0]?.sessionId).toBe(forkPayload!.conversationId);
		} finally {
			await mainHost.dispose();
			await ephemeralHost.dispose();
			await forkedSessionHost.dispose();
			await forkedRestartedHost.dispose();
		}
	});

	test("12d. handoff (toolChoice='none') forks parent even after partial shake on >180KB history, and falls back on tampered history", async () => {
		const clock = new VirtualClock();
		const tracker = new ConversationTailTracker();
		let stepNum = 0;
		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				stepNum++;
				if (stepNum === 1) {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_read",
					});
					await transport.callTool("read", { path: "big.txt" }, call.sessionId);
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "Analyzed big.txt" },
					});
					call.resolve({ stopReason: "end_turn" });
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "## Handoff\nCompleted analysis." },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const mainHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
		});
		const handoffHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			ephemeral: true,
			conversationTailTracker: tracker,
		});
		const tamperedHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			ephemeral: true,
			conversationTailTracker: tracker,
		});

		try {
			const readTool = { name: "read", description: "read", parameters: { type: "object" } as never };
			const u1 = userMsg("Inspect big.txt", 1);
			const aTool = await runStep(
				mainHost,
				{ systemPrompt: ["main sys"], messages: [u1], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			const toolCall = aTool.content.find(c => c.type === "toolCall");
			expect(toolCall).toBeDefined();

			// Multi-turn history totalling >195KB (each individual turn stays under 180KB, but cold replay exceeds 180KB)
			const tr1: ToolResultMessage = {
				role: "toolResult",
				toolCallId: toolCall!.id,
				toolName: "read",
				content: [{ type: "text", text: "line-data-".repeat(500) }],
				isError: false,
				timestamp: 2,
			};
			const a2 = await runStep(
				mainHost,
				{ systemPrompt: ["main sys"], messages: [u1, aTool, tr1], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			expect(a2.stopReason).toBe("stop");
			const u2 = userMsg("More context " + "y".repeat(95_000), 3);
			const a3 = await runStep(
				mainHost,
				{ systemPrompt: ["main sys"], messages: [u1, aTool, tr1, a2, u2], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			expect(a3.stopReason).toBe("stop");
			const u3 = userMsg("Final context " + "z".repeat(95_000), 4);
			const a4 = await runStep(
				mainHost,
				{ systemPrompt: ["main sys"], messages: [u1, aTool, tr1, a2, u2, a3, u3], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			expect(a4.stopReason).toBe("stop");
			const mainConvId = mainHost.conversationId!;
			expect(mainConvId).toBeDefined();

			// Simulate OMP shake compacting the tool result in-place (real OMP compacted footer, no prunedAt)
			const shakenTr1: ToolResultMessage = {
				...tr1,
				content: [{ type: "text", text: "line-data-...\n[… 120 lines compacted (~4000 tokens)]" }],
			};
			const handoffReq = userMsg("Write a concise handoff document.", 5);
			const handoffRes = await runStep(
				handoffHost,
				{ systemPrompt: ["main sys"], messages: [u1, aTool, shakenTr1, a2, u2, a3, u3, a4, handoffReq], tools: [readTool] },
				{ sessionId: "omp-main:side:1", toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(handoffRes.stopReason).toBe("stop");
			expect((handoffRes as unknown as { providerPayload?: unknown }).providerPayload).toBeUndefined();
			expect(transports[1]?.forkSessionCalls.length).toBe(1);
			expect(transports[1]?.forkSessionCalls[0]?.sessionId).toBe(mainConvId);
			expect(transports[1]?.loadSessionCalls.length).toBe(0);
			expect(transports[1]?.newSessionCalls.length).toBe(0);
			expect(JSON.stringify(transports[1]?.prompts[0]?.prompt)).toContain("Write a concise handoff document.");
			expect(JSON.stringify(transports[1]?.prompts[0]?.prompt)).not.toContain("<conversation-checkpoint>");
			const forkId = transports[1]!.prompts[0]!.sessionId;
			expect(transports[1]?.closeSessionCalls).toContain(forkId);

			// Tampered user message in history must NOT fork; falls back to fresh replay (and rejects >180KB)
			const tamperedU1 = userMsg("Tampered prompt", 1);
			const tamperedRes = await runStep(
				tamperedHost,
				{ systemPrompt: ["main sys"], messages: [tamperedU1, aTool, tr1, a2, u2, a3, u3, a4, handoffReq], tools: [readTool] },
				{ sessionId: "omp-main:side:2", toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(tamperedRes.stopReason).toBe("error");
			expect(tamperedRes.errorMessage).toMatch(/context too large/i);
			expect(transports[2]?.forkSessionCalls.length ?? 0).toBe(0);
		} finally {
			await mainHost.dispose();
			await handoffHost.dispose();
			await tamperedHost.dispose();
		}
	});

	test("12e. cross-restart handoff forks and main session resumes via persisted synced ledger on >180KB mixed shaken+unshaken history, while rejecting tampered unshaken toolResult and clearing ledger on in-flight turns", async () => {
		const tempGemini = await mkdtemp(path.join(tmpdir(), "agy-persisted-ledger-"));
		const convDir = path.join(tempGemini, "antigravity-cli", "conversations");
		await mkdir(convDir, { recursive: true });
		// Pre-create DB file for first mock session UUID so ledger persistence activates cleanly in isolated temp dir
		const expectedConvId = "11111111-1111-4111-8111-000000000001";
		await Bun.write(path.join(convDir, `${expectedConvId}.db`), "sqlite-placeholder");

		const clock = new VirtualClock();
		const trackerBeforeRestart = new ConversationTailTracker();
		let promptCount = 0;
		let holdNextPrompt = false;
		let holdInFlightPrompt: MockPromptCall | undefined;
		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				promptCount++;
				if (holdNextPrompt) {
					holdInFlightPrompt = call;
					return;
				}
				if (promptCount === 1) {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_read",
					});
					await transport.callTool("read", { path: "old.txt" }, call.sessionId);
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_read",
					});
					await transport.callTool("read", { path: "recent.txt" }, call.sessionId);
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "Read old.txt and recent.txt" },
					});
					call.resolve({ stopReason: "end_turn" });
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "## Goal\nCross-restart handoff succeeded." },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const mainHost1 = new AgyAcpHost({
			geminiDir: tempGemini,
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: trackerBeforeRestart,
		});

		// Simulate fresh OMP process after restart: brand-new empty ConversationTailTracker!
		const trackerAfterRestart = new ConversationTailTracker();
		const restartedHandoffHost = new AgyAcpHost({
			geminiDir: tempGemini,
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			ephemeral: true,
			conversationTailTracker: trackerAfterRestart,
		});
		const restartedTamperedHost = new AgyAcpHost({
			geminiDir: tempGemini,
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			ephemeral: true,
			conversationTailTracker: new ConversationTailTracker(),
		});
		const restartedMainHost = new AgyAcpHost({
			geminiDir: tempGemini,
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: trackerAfterRestart,
		});

		try {
			const readTool = { name: "read", description: "read", parameters: { type: "object" } as never };
			const u1 = userMsg("Read old.txt", 1);
			const aTool1 = await runStep(
				mainHost1,
				{ systemPrompt: ["main sys"], messages: [u1], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			const tc1 = aTool1.content.find(c => c.type === "toolCall")!;
			const tr1: ToolResultMessage = {
				role: "toolResult",
				toolCallId: tc1.id,
				toolName: "read",
				content: [{ type: "text", text: "old-tool-body-".repeat(300) }],
				isError: false,
				timestamp: 2,
			};
			const aTool2 = await runStep(
				mainHost1,
				{ systemPrompt: ["main sys"], messages: [u1, aTool1, tr1], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			const tc2 = aTool2.content.find(c => c.type === "toolCall")!;
			const tr2Unshaken: ToolResultMessage = {
				role: "toolResult",
				toolCallId: tc2.id,
				toolName: "read",
				content: [{ type: "text", text: "recent-unshaken-tool-body-".repeat(200) }],
				isError: false,
				timestamp: 3,
			};
			const a2 = await runStep(
				mainHost1,
				{ systemPrompt: ["main sys"], messages: [u1, aTool1, tr1, aTool2, tr2Unshaken], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			expect(a2.stopReason).toBe("stop");
			const u2 = userMsg("Large turn A " + "a".repeat(95_000), 4);
			const a3 = await runStep(
				mainHost1,
				{ systemPrompt: ["main sys"], messages: [u1, aTool1, tr1, aTool2, tr2Unshaken, a2, u2], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			const u3 = userMsg("Large turn B " + "b".repeat(95_000), 5);
			const a4 = await runStep(
				mainHost1,
				{ systemPrompt: ["main sys"], messages: [u1, aTool1, tr1, aTool2, tr2Unshaken, a2, u2, a3, u3], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			expect(a4.stopReason).toBe("stop");
			expect(mainHost1.conversationId).toBe(expectedConvId);

			const ledgerFile = path.join(tempGemini, "antigravity-cli", "omp-synced-ledgers", `${expectedConvId}.json`);
			expect(await Bun.file(ledgerFile).exists()).toBe(true);
			expect((await stat(ledgerFile)).mode & 0o777).toBe(0o600);

			// Simulate `omp --resume` restart where pre-prompt shake pruned `tr1` ONLY, leaving `tr2Unshaken` intact!
			const shakenTr1: ToolResultMessage = {
				...tr1,
				content: [{ type: "text", text: "[shaken ~2100 tokens]" }],
			};
			const mixedPrefix = [u1, aTool1, shakenTr1, aTool2, tr2Unshaken, a2, u2, a3, u3, a4];
			const handoffPrompt = userMsg("Generate handoff after restart.", 6);

			// Malformed persisted ledger entries (e.g. `[null]`) never throw and return undefined; restore valid ledger afterwards
			const savedLedgerText = await Bun.file(ledgerFile).text();
			const corrupted = JSON.parse(savedLedgerText) as Record<string, unknown>;
			(corrupted.synced as Record<string, unknown>).entries = [null];
			await Bun.write(ledgerFile, JSON.stringify(corrupted));
			const malformedTracker = new ConversationTailTracker();
			let malformedResult: unknown = "sentinel";
			expect(() => {
				malformedResult = malformedTracker.getCommittedSynced(
					expectedConvId,
					(a4 as unknown as { providerPayload: { digest: string } }).providerPayload.digest,
					{ allowParked: true, geminiDir: tempGemini },
				);
			}).not.toThrow();
			expect(malformedResult).toBeUndefined();
			await Bun.write(ledgerFile, savedLedgerText);

			// 1) Cross-restart handoff forks cleanly instead of failing with >180KB `no_tracked_synced`!
			const handoffRes = await runStep(
				restartedHandoffHost,
				{ systemPrompt: ["main sys"], messages: [...mixedPrefix, handoffPrompt], tools: [readTool] },
				{ sessionId: "omp-main:side:restart-1", toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(handoffRes.stopReason).toBe("stop");
			expect(transports[1]?.forkSessionCalls.length).toBe(1);
			expect(transports[1]?.forkSessionCalls[0]?.sessionId).toBe(expectedConvId);
			expect(transports[1]?.newSessionCalls.length).toBe(0);

			// 2) Tampering with the UNSHAKEN toolResult `tr2Unshaken` across restart is caught and rejected!
			const tamperedTr2: ToolResultMessage = {
				...tr2Unshaken,
				content: [{ type: "text", text: "TAMPERED-UNSHAKEN-BODY" }],
			};
			const tamperedRes = await runStep(
				restartedTamperedHost,
				{
					systemPrompt: ["main sys"],
					messages: [u1, aTool1, shakenTr1, aTool2, tamperedTr2, a2, u2, a3, u3, a4, handoffPrompt],
					tools: [readTool],
				},
				{ sessionId: "omp-main:side:restart-tampered", toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(tamperedRes.stopReason).toBe("error");
			expect(tamperedRes.errorMessage).toMatch(/context too large/i);
			expect(transports[2]?.forkSessionCalls.length ?? 0).toBe(0);

			// 3) Restarted main session resumes via session/load (zero cold replay!) on the mixed shaken+unshaken transcript
			const u4 = userMsg("Continue main session after restart", 7);
			const a5 = await runStep(
				restartedMainHost,
				{ systemPrompt: ["main sys"], messages: [...mixedPrefix, u4], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			expect(a5.stopReason).toBe("stop");
			expect(transports[3]?.loadSessionCalls.length).toBe(1);
			expect(transports[3]?.loadSessionCalls[0]?.sessionId).toBe(expectedConvId);
			expect(transports[3]?.newSessionCalls.length).toBe(0);
			expect(await Bun.file(ledgerFile).exists()).toBe(true);

			// 3b) Rewound transcript trying to fork OR main-session load at old `a4` digest after `a5` advanced the DB MUST fail closed!
			const rewoundProbeTracker = new ConversationTailTracker();
			const a4Digest = (a4 as unknown as { providerPayload: { digest: string } }).providerPayload.digest;
			const a5Digest = (a5 as unknown as { providerPayload: { digest: string } }).providerPayload.digest;
			expect(rewoundProbeTracker.canForkAt(expectedConvId, a4Digest, { allowParked: true, geminiDir: tempGemini })).toBe(false);
			expect(rewoundProbeTracker.canForkAt(expectedConvId, a5Digest, { allowParked: true, geminiDir: tempGemini })).toBe(true);
			const rewoundMainHost = new AgyAcpHost({
				geminiDir: tempGemini,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: new ConversationTailTracker(),
			});
			try {
				const aRewound = await runStep(
					rewoundMainHost,
					{ systemPrompt: ["main sys"], messages: [u1, aTool1, tr1, aTool2, tr2Unshaken, a2, u2, a3, u3, a4, userMsg("Rewound turn", 9)], tools: [readTool] },
					{ sessionId: "omp-main" },
				);
				expect(aRewound.stopReason).toBe("stop");
				expect(transports[4]?.loadSessionCalls.length).toBe(0);
				expect(transports[4]?.newSessionCalls.length).toBe(1);
			} finally {
				await rewoundMainHost.dispose();
			}

			// 4) Once an in-flight turn starts mutating the live conversation, the persisted ledger records fail-closed `"inflight"`,
			// recovers cleanly for peer trackers if committed, and records `"dirty"` on abort!
			holdNextPrompt = true;
			const firstInFlightPromise = runStep(
				restartedMainHost,
				{ systemPrompt: ["main sys"], messages: [...mixedPrefix, u4, a5, userMsg("In-flight turn A", 8)], tools: [readTool] },
				{ sessionId: "omp-main" },
			);
			while (!holdInFlightPrompt) {
				await flushMicrotasks();
			}
			expect(JSON.parse(await Bun.file(ledgerFile).text()).state).toBe("inflight");
			// Both an already-hydrated peer tracker (`rewoundProbeTracker`) and a fresh post-crash tracker reject forking while inflight!
			expect(rewoundProbeTracker.canForkAt(expectedConvId, a5Digest, { allowParked: true, geminiDir: tempGemini })).toBe(false);
			expect(new ConversationTailTracker().canForkAt(expectedConvId, a5Digest, { allowParked: true, geminiDir: tempGemini })).toBe(false);

			// Finish turn A cleanly and verify the peer tracker recovers from its observed non-local inflight state!
			transports[3]!.emitUpdate(expectedConvId, {
				sessionUpdate: "agent_message_chunk",
				content: { type: "text", text: "Turn A committed." },
			});
			holdInFlightPrompt.resolve({ stopReason: "end_turn" });
			const a6 = await firstInFlightPromise;
			expect(a6.stopReason).toBe("stop");
			const a6Digest = (a6 as unknown as { providerPayload: { digest: string } }).providerPayload.digest;
			expect(rewoundProbeTracker.canForkAt(expectedConvId, a6Digest, { allowParked: true, geminiDir: tempGemini })).toBe(true);

			// Start turn B and abort mid-flight -> persisted tombstone becomes `"dirty"`
			holdInFlightPrompt = undefined;
			const inFlightController = new AbortController();
			const secondInFlightPromise = runStep(
				restartedMainHost,
				{ systemPrompt: ["main sys"], messages: [...mixedPrefix, u4, a5, userMsg("In-flight turn A", 8), a6, userMsg("Aborted turn B", 10)], tools: [readTool] },
				{ sessionId: "omp-main", signal: inFlightController.signal },
			);
			while (!holdInFlightPrompt) {
				await flushMicrotasks();
			}
			inFlightController.abort(new Error("abort in-flight"));
			await secondInFlightPromise;
			expect(JSON.parse(await Bun.file(ledgerFile).text()).state).toBe("dirty");
			expect(rewoundProbeTracker.canForkAt(expectedConvId, a6Digest, { allowParked: true, geminiDir: tempGemini })).toBe(false);
			expect(new ConversationTailTracker().canForkAt(expectedConvId, a6Digest, { allowParked: true, geminiDir: tempGemini })).toBe(false);
		} finally {
			await mainHost1.dispose();
			await restartedHandoffHost.dispose();
			await restartedTamperedHost.dispose();
			await restartedMainHost.dispose();
			await rm(tempGemini, { recursive: true, force: true });
		}
	});

	test("13. guards session/fork against in-flight/parked or advanced parents, and falls back to fresh replay on fork error without dropping healthy transport", async () => {
		const clock = new VirtualClock();
		const tracker = new ConversationTailTracker();

		// 13a. While mainHost is parked mid-tool-call (inflight), ephemeral turn MUST NOT fork; uses fresh replay
		let callCount = 0;
		const { startTransport: startParked, transports: parkedTransports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				callCount++;
				if (callCount === 1) {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_read",
					});
					const out = await transport.callTool("read", { path: "a.ts" }, call.sessionId);
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: `Done: ${out.content[0]?.type === "text" ? out.content[0].text : ""}` },
					});
					call.resolve({ stopReason: "end_turn" });
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Side reply" },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const readTools = [
			{
				name: "read",
				description: "Read file",
				parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } as never,
			},
		];
		const mainHost = new AgyAcpHost({
			startTransport: startParked,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
		});
		const sideWhileParked = new AgyAcpHost({
			startTransport: startParked,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
			ephemeral: true,
		});
		const staleForkHost = new AgyAcpHost({
			startTransport: startParked,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
		});

		try {
			const u1 = userMsg("Read a.ts", 1);
			const a1Tool = await runStep(
				mainHost,
				{ systemPrompt: ["sys"], messages: [u1], tools: readTools },
				{ sessionId: "omp-main" },
			);
			expect(a1Tool.stopReason).toBe("toolUse");
			const tc = a1Tool.content.find(b => b.type === "toolCall")!;
			expect(tc.type).toBe("toolCall");

			// Side turn (`:side:`) arrives while mainHost is parked mid-tool -> forks mainHost's parked session cleanly without disturbing mainHost!
			const mainConvId = parkedTransports[0]?.newSessionCalls[0]
				? (a1Tool as { providerPayload?: { conversationId?: string } }).providerPayload?.conversationId
				: undefined;
			expect(mainConvId).toBeTruthy();
			const sideRes = await runStep(
				sideWhileParked,
				{ systemPrompt: ["sys"], messages: [u1, a1Tool, userMsg("btw?", 2)], tools: readTools },
				{ sessionId: "omp-main:side:1", parentSessionId: "omp-main" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(sideRes.stopReason).toBe("stop");
			expect(parkedTransports[1]?.forkSessionCalls.length).toBe(1);
			expect(parkedTransports[1]?.forkSessionCalls[0]?.sessionId).toBe(mainConvId);
			expect(parkedTransports[1]?.newSessionCalls.length).toBe(0);

			// 13a-ii. Mid-turn read-only compaction handoff (toolChoice="none") arriving while mainHost is parked mid-tool
			// MUST fork mainHost's conversationId (passing the new toolResult metadata + handoff prompt as delta) without disturbing mainHost!
			const tr1 = toolResultMsg((tc as { id: string }).id, "read", [{ type: "text", text: "file-body" }], false, 3);
			const handoffWhileParked = new AgyAcpHost({
				startTransport: startParked,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: tracker,
				ephemeral: true,
			});
			try {
				const handoffRes = await runStep(
					handoffWhileParked,
					{ systemPrompt: ["sys"], messages: [u1, a1Tool, tr1, userMsg("Create handoff summary", 4)] },
					{ sessionId: "omp-main:side:handoff", toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
				);
				expect(handoffRes.stopReason).toBe("stop");
				expect(parkedTransports[2]?.forkSessionCalls.length).toBe(1);
				expect(parkedTransports[2]?.forkSessionCalls[0]?.sessionId).toBe(mainConvId);
				expect(parkedTransports[2]?.newSessionCalls.length).toBe(0);
				const handoffPrompt = JSON.stringify(parkedTransports[2]?.prompts[0]?.prompt);
				expect(handoffPrompt).toContain(`<tool_result id=\\"${(tc as { id: string }).id}\\" name=\\"read\\" error=false>`);
				expect(handoffPrompt).toContain("file-body");
				expect(handoffPrompt).toContain("Create handoff summary");
				expect(handoffPrompt).not.toContain("Read a.ts");
			} finally {
				await handoffWhileParked.dispose();
			}

			// Main finishes turn 1 (commits D1) with its original parked MCP call intact and no cancel/replay!
			const a1Done = await runStep(
				mainHost,
				{ systemPrompt: ["sys"], messages: [u1, a1Tool, tr1], tools: readTools },
				{ sessionId: "omp-main" },
			);
			expect(a1Done.stopReason).toBe("stop");
			expect(a1Done.content.some(b => b.type === "text" && b.text.includes("Done: file-body"))).toBe(true);
			expect(parkedTransports[0]?.cancelCalls.length).toBe(0);
			expect(parkedTransports[0]?.newSessionCalls.length).toBe(1);

			const u2 = userMsg("Second turn", 5);
			const a2Done = await runStep(
				mainHost,
				{ systemPrompt: ["sys"], messages: [u1, a1Tool, tr1, a1Done, u2], tools: readTools },
				{ sessionId: "omp-main" },
			);
			expect(a2Done.stopReason).toBe("stop");

			// 13b. /fork anchored at Turn 1 (a1Done) AFTER main already advanced to Turn 2 (a2Done):
			// tracker sees digest mismatch -> MUST NOT fork (would leak Turn 2), uses fresh replay instead!
			const staleRes = await runStep(
				staleForkHost,
				{ systemPrompt: ["sys"], messages: [u1, a1Tool, tr1, a1Done, userMsg("Rewind fork", 6)], tools: readTools },
				{ sessionId: "omp-fork-old" },
			);
			expect(staleRes.stopReason).toBe("stop");
			expect(parkedTransports[3]?.forkSessionCalls.length).toBe(0);
			expect(parkedTransports[3]?.newSessionCalls.length).toBe(1);
			expect(JSON.stringify(parkedTransports[3]?.prompts[0]?.prompt)).toContain("Rewind fork");
			expect(JSON.stringify(parkedTransports[3]?.prompts[0]?.prompt)).not.toContain("Second turn");
		} finally {
			await mainHost.dispose();
			await sideWhileParked.dispose();
			await staleForkHost.dispose();
		}

		// 13c. When session/fork fails with -32601 (older agy) or returns the same sessionId,
		// host falls back cleanly to newSession + fresh replay on the SAME healthy transport!
		for (const harnessOpts of [
			{ forkError: Object.assign(new Error("Method not found"), { code: -32601 }) },
			{ forkReturnsSameId: true },
			{ omitForkSession: true },
		]) {
			const fallbackTracker = new ConversationTailTracker();
			const { startTransport: startFb, transports: fbTransports } = createMockTransportFactory({
				...harnessOpts,
				onPrompt(transport, call) {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "Fallback OK" },
					});
					call.resolve({ stopReason: "end_turn" });
				},
			});
			const parentHost = new AgyAcpHost({
				startTransport: startFb,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: fallbackTracker,
			});
			const childHost = new AgyAcpHost({
				startTransport: startFb,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: fallbackTracker,
				ephemeral: true,
			});
			try {
				const u1 = userMsg("Parent turn", 1);
				const a1 = await runStep(parentHost, { systemPrompt: ["sys"], messages: [u1] }, { sessionId: "p1" });
				const res = await runStep(
					childHost,
					{ systemPrompt: ["sys"], messages: [u1, a1, userMsg("Side question", 2)] },
					{ sessionId: "p1:side:99", parentSessionId: "p1" } as Parameters<AgyAcpHost["step"]>[2],
				);
				expect(res.stopReason).toBe("stop");
				// Only 2 transports total (1 for parent, 1 for child — child reused its healthy transport!)
				expect(fbTransports.length).toBe(2);
				expect(fbTransports[1]?.newSessionCalls.length).toBe(1);
				expect(JSON.stringify(fbTransports[1]?.prompts[0]?.prompt)).toContain("Parent turn");
				expect(JSON.stringify(fbTransports[1]?.prompts[0]?.prompt)).toContain("Side question");
			} finally {
				await parentHost.dispose();
				await childHost.dispose();
			}
		}
	});

	test("14. preserves live agy conversationId across mid-turn and cross-turn OMP shake (toolCallArg + compacted prose + unpruned compacted toolResult)", async () => {
		const readConversationId = (msg: unknown): string | undefined => {
			if (!msg || typeof msg !== "object" || !("providerPayload" in msg)) return undefined;
			const payload = msg.providerPayload;
			if (!payload || typeof payload !== "object" || !("conversationId" in payload)) return undefined;
			return typeof payload.conversationId === "string" ? payload.conversationId : undefined;
		};
		const clock = new VirtualClock();
		const sendTools = [
			{
				name: "vibe_send",
				description: "send message",
				parameters: { type: "object", properties: { message: { type: "string" } }, required: ["message"] },
			},
		] as unknown as Context["tools"];
		const longArg = "~~~\nLine 1\nLine 2\nLine 3\nLine 4\nLine 5\n~~~";
		const longReply = [
			"~~~",
			"## Summary",
			"detail A",
			"detail B",
			"detail C",
			"Conclusion.",
			"~~~",
		].join("\n");

		let promptIdx = 0;
		const { startTransport, transports } = createMockTransportFactory({
			onPrompt(transport, call) {
				promptIdx++;
				if (promptIdx === 1) {
					void (async () => {
						transport.emitUpdate(call.sessionId, {
							sessionUpdate: "tool_call",
							title: "mcp_omp_vibe_send",
						});
						await transport.callTool("vibe_send", { message: longArg }, call.sessionId);
						transport.emitUpdate(call.sessionId, {
							sessionUpdate: "tool_call",
							title: "mcp_omp_vibe_send",
						});
						await transport.callTool("vibe_send", { message: "second call" }, call.sessionId);
						transport.emitUpdate(call.sessionId, {
							sessionUpdate: "agent_message_chunk",
							content: { type: "text", text: longReply },
						});
						call.resolve({ stopReason: "end_turn" });
					})();
				} else {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "Resumed cleanly" },
					});
					call.resolve({ stopReason: "end_turn" });
				}
			},
		});

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});

		try {
			const u1 = userMsg("run workflow", 1);
			const a1 = await runStep(host, { systemPrompt: ["sys"], messages: [u1], tools: sendTools });
			expect(a1.stopReason).toBe("toolUse");
			const tc1 = a1.content.find(b => b.type === "toolCall");
			const tc1Id = tc1 && tc1.type === "toolCall" ? tc1.id : undefined;
			expect(tc1Id).toBeDefined();
			const cid1 = readConversationId(a1);
			expect(cid1).toBeDefined();

			const tr1 = toolResultMsg(tc1Id!, "vibe_send", [{ type: "text", text: "first output\na\nb\nc" }], false, 3);
			const a2 = await runStep(host, { systemPrompt: ["sys"], messages: [u1, a1, tr1], tools: sendTools });
			expect(a2.stopReason).toBe("toolUse");
			const tc2 = a2.content.find(b => b.type === "toolCall");
			const tc2Id = tc2 && tc2.type === "toolCall" ? tc2.id : undefined;
			expect(tc2Id).toBeDefined();

			// Mid-turn shake rewrites earlier toolCall arg and compacts tr1 WITHOUT prunedAt.
			const a1Shaken = {
				...a1,
				content: a1.content.map(b =>
					b.type === "toolCall"
						? { ...b, arguments: { message: "[shaken ~423 tokens — recover: local://459.log (region 15)]" } }
						: b,
				),
			} as unknown as Message;
			const tr1Compacted = toolResultMsg(
				tc1Id!,
				"vibe_send",
				[
					{
						type: "text",
						text: "first output\n… [2 lines omitted]\nc\n[… 2 lines compacted (~40 tokens) — recover: local://612.log (region 1)]",
					},
				],
				false,
				3,
			);
			const tr2 = toolResultMsg(tc2Id!, "vibe_send", [{ type: "text", text: "second ok" }], false, 5);

			const a3 = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Shaken, tr1Compacted, a2, tr2],
				tools: sendTools,
			});
			expect(a3.stopReason).toBe("stop");
			expect(readConversationId(a3)).toBe(cid1);

			// Cross-turn shake compacts assistant prose in a3 before next user turn.
			const a3Compacted = {
				...a3,
				content: [
					{
						type: "text",
						text: "[shaken ~50 tokens — recover: local://473.log (region 2)]",
					},
				],
			} as unknown as Message;
			const a4 = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Shaken, tr1Compacted, a2, tr2, a3Compacted, userMsg("next turn", 7)],
				tools: sendTools,
			});
			expect(a4.stopReason).toBe("stop");
			expect(readConversationId(a4)).toBe(cid1);
			// Single transport, single newSession, zero cold replays.
			expect(transports.length).toBe(1);
			expect(transports[0]?.newSessionCalls.length).toBe(1);
			expect(transports[0]?.prompts.length).toBe(2);
		} finally {
			await host.dispose();
		}
	});

	test("15. syncs >=16KB OMP shake into Copy-on-Write SQLite DB clone across post-turn and mid-turn parked states without restarting transport", async () => {
		const tempGemini = await mkdtemp(path.join(tmpdir(), "agy-cow-host-"));
		const convDir = path.join(tempGemini, "antigravity-cli", "conversations");
		await mkdir(convDir, { recursive: true });

		function protoVarint(n: number): Uint8Array {
			const out: number[] = [];
			let v = n >>> 0;
			while (v >= 0x80) {
				out.push((v & 0x7f) | 0x80);
				v >>>= 7;
			}
			out.push(v);
			return new Uint8Array(out);
		}
		function protoField2(fieldNo: number, data: Uint8Array | string): Uint8Array {
			const b = typeof data === "string" ? new TextEncoder().encode(data) : data;
			const t = protoVarint((fieldNo << 3) | 2);
			const l = protoVarint(b.length);
			const res = new Uint8Array(t.length + l.length + b.length);
			res.set(t, 0);
			res.set(l, t.length);
			res.set(b, t.length + l.length);
			return res;
		}
		function writeSessionDb(sessionId: string, toolCallId: string, bigBody: string) {
			const trajId = randomUUID();
			const db = new Database(path.join(convDir, `${sessionId}.db`));
			db.exec(`
				CREATE TABLE IF NOT EXISTS trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text);
				CREATE TABLE IF NOT EXISTS steps (idx integer PRIMARY KEY, step_type integer, step_payload blob);
				DELETE FROM trajectory_meta;
				DELETE FROM steps;
			`);
			db.query("INSERT INTO trajectory_meta VALUES (?, ?)").run(trajId, sessionId);
			const inner = new Uint8Array([
				...protoField2(1, trajId),
				...protoField2(2, sessionId),
				...protoField2(4, `<tool_result id=${JSON.stringify(toolCallId)} name="read">\n${bigBody}\n</tool_result>`),
			]);
			const step14 = new Uint8Array([0x08, 14, ...protoField2(5, inner)]);
			db.query("INSERT INTO steps VALUES (0, 14, ?)").run(step14);
			db.close();
		}

		const clock = new VirtualClock();
		let pendingToolPrompt: MockPromptCall | undefined;
		let steeringCall: MockPromptCall | undefined;
		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				const text = JSON.stringify(call.prompt);
				// Superseding >8KB steering prompt while a tool call is parked
				if (pendingToolPrompt && text.includes("<tool_result") && !text.includes("cancelled before the tool transport deadline")) {
					const prior = pendingToolPrompt;
					pendingToolPrompt = undefined;
					steeringCall = call;
					prior.resolve({ stopReason: "end_turn" });
					return;
				}
				if (text.includes("Read a.ts") || text.includes("Read b.ts") || text.includes("Read c.ts")) {
					pendingToolPrompt = call;
					steeringCall = undefined;
					transport.emitUpdate(call.sessionId, { sessionUpdate: "tool_call", title: "mcp_omp_read" });
					const out = await transport.callTool("read", { path: "f.ts" }, call.sessionId);
					if (call.cancelled) {
						if (pendingToolPrompt === call) pendingToolPrompt = undefined;
						return;
					}
					const active = steeringCall ?? call;
					steeringCall = undefined;
					if (pendingToolPrompt === call) pendingToolPrompt = undefined;
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: `read:${out.content[0]?.type === "text" ? out.content[0].text.slice(0, 20) : ""}` },
					});
					active.resolve({ stopReason: "end_turn" });
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "done" },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const readTools = [
			{
				name: "read",
				description: "Read file",
				parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } as never,
			},
		];
		const host = new AgyAcpHost({
			geminiDir: tempGemini,
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});

		try {
			// 1. Initial tool call + >20KB steered toolResult commits initialConvId
			const u1 = userMsg("Read a.ts", 1);
			const a1Tool = await runStep(host, { systemPrompt: ["sys"], messages: [u1], tools: readTools });
			const tc1 = a1Tool.content.find(b => b.type === "toolCall") as { id: string };
			const initialConvId = (a1Tool as { providerPayload?: { conversationId?: string } }).providerPayload!.conversationId!;
			const big1 = "alpha_payload_".repeat(1500); // ~21KB
			const tr1 = toolResultMsg(tc1.id, "read", [{ type: "text", text: big1 }], false, 2);
			const a1Done = await runStep(host, { systemPrompt: ["sys"], messages: [u1, a1Tool, tr1], tools: readTools });
			expect(a1Done.stopReason).toBe("stop");
			writeSessionDb(initialConvId, tc1.id, big1);

			// 2. Post-turn shake (>=16KB) clones initialConvId.db -> cowId1.db and resumes on the SAME transport!
			const tr1Shaken = toolResultMsg(tc1.id, "read", [{ type: "text", text: "[shaken ~5200 tokens]" }], false, 2);
			const u2 = userMsg("Summarize", 3);
			const a2Done = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Tool, tr1Shaken, a1Done, u2],
				tools: readTools,
			});
			expect(a2Done.stopReason).toBe("stop");
			const cowId1 = (a2Done as { providerPayload?: { conversationId?: string } }).providerPayload!.conversationId!;
			expect(cowId1).not.toBe(initialConvId);
			expect(transports).toHaveLength(1);
			expect(transports[0]?.closeSessionCalls).toContain(initialConvId);
			expect(transports[0]?.loadSessionCalls.map(c => c.sessionId)).toContain(cowId1);

			// 3. Next turn without additional shake MUST NOT re-clone!
			const u3 = userMsg("Read b.ts", 4);
			const a3Tool = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Tool, tr1Shaken, a1Done, u2, a2Done, u3],
				tools: readTools,
			});
			expect(a3Tool.stopReason).toBe("toolUse");
			expect((a3Tool as { providerPayload?: { conversationId?: string } }).providerPayload?.conversationId).toBe(cowId1);
			expect(transports[0]?.loadSessionCalls).toHaveLength(1);

			const tc3 = a3Tool.content.find(b => b.type === "toolCall") as { id: string };
			const big2 = "beta_payload_".repeat(1600); // ~20.8KB
			const tr3Big = toolResultMsg(tc3.id, "read", [{ type: "text", text: big2 }], false, 5);
			const a3Done = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Tool, tr1Shaken, a1Done, u2, a2Done, u3, a3Tool, tr3Big],
				tools: readTools,
			});
			expect(a3Done.stopReason).toBe("stop");
			writeSessionDb(cowId1, tc3.id, big2);

			// 4. Mid-turn parked shake preflight guard: if DB lacks matching payload (cannot reach 16KB actual savings),
			// MUST NOT cancel/detach the live parked MCP call!
			const u4 = userMsg("Read c.ts", 6);
			const a4Tool = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Tool, tr1Shaken, a1Done, u2, a2Done, u3, a3Tool, tr3Big, a3Done, u4],
				tools: readTools,
			});
			expect(a4Tool.stopReason).toBe("toolUse");
			const tc4 = a4Tool.content.find(b => b.type === "toolCall") as { id: string };
			const tr4 = toolResultMsg(tc4.id, "read", [{ type: "text", text: "c-final-body" }], false, 7);
			const tr3Shaken = toolResultMsg(tc3.id, "read", [{ type: "text", text: "[shaken ~5100 tokens]" }], false, 5);

			// First overwrite cowId1.db with unrelated toolCallId -> preflight returns false -> 0 cancelCalls!
			writeSessionDb(cowId1, "unrelated_call_id", "other".repeat(100));
			const a4NoCow = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Tool, tr1Shaken, a1Done, u2, a2Done, u3, a3Tool, tr3Shaken, a3Done, u4, a4Tool, tr4],
				tools: readTools,
			});
			expect(a4NoCow.stopReason).toBe("stop");
			expect(transports[0]?.cancelCalls).toHaveLength(0);
			expect((a4NoCow as { providerPayload?: { conversationId?: string } }).providerPayload?.conversationId).toBe(cowId1);

			// 5. Real mid-turn parked shake when DB matches >=16KB: detaches cleanly, COW-clones, and resumes cowId2!
			const big3 = "gamma_payload_".repeat(1600);
			const u5 = userMsg("Read b.ts", 8);
			const a5Tool = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Tool, tr1Shaken, a1Done, u2, a2Done, u3, a3Tool, tr3Shaken, a3Done, u4, a4Tool, tr4, a4NoCow, u5],
				tools: readTools,
			});
			const tc5 = a5Tool.content.find(b => b.type === "toolCall") as { id: string };
			const tr5Big = toolResultMsg(tc5.id, "read", [{ type: "text", text: big3 }], false, 9);
			const a5Done = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Tool, tr1Shaken, a1Done, u2, a2Done, u3, a3Tool, tr3Shaken, a3Done, u4, a4Tool, tr4, a4NoCow, u5, a5Tool, tr5Big],
				tools: readTools,
			});
			expect(a5Done.stopReason).toBe("stop");
			writeSessionDb(cowId1, tc5.id, big3);

			const u6 = userMsg("Read c.ts", 10);
			const a6Tool = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Tool, tr1Shaken, a1Done, u2, a2Done, u3, a3Tool, tr3Shaken, a3Done, u4, a4Tool, tr4, a4NoCow, u5, a5Tool, tr5Big, a5Done, u6],
				tools: readTools,
			});
			expect(a6Tool.stopReason).toBe("toolUse");
			const tc6 = a6Tool.content.find(b => b.type === "toolCall") as { id: string };
			const tr6 = toolResultMsg(tc6.id, "read", [{ type: "text", text: "c2-final-body" }], false, 11);
			const tr5Shaken = toolResultMsg(tc5.id, "read", [{ type: "text", text: "[shaken ~5400 tokens]" }], false, 9);

			const a6Done = await runStep(host, {
				systemPrompt: ["sys"],
				messages: [u1, a1Tool, tr1Shaken, a1Done, u2, a2Done, u3, a3Tool, tr3Shaken, a3Done, u4, a4Tool, tr4, a4NoCow, u5, a5Tool, tr5Shaken, a5Done, u6, a6Tool, tr6],
				tools: readTools,
			});
			expect(a6Done.stopReason).toBe("stop");
			const cowId2 = (a6Done as { providerPayload?: { conversationId?: string } }).providerPayload!.conversationId!;
			expect(cowId2).not.toBe(cowId1);
			expect(transports).toHaveLength(1);
			expect(transports[0]?.cancelCalls).toContain(cowId1);
			expect(transports[0]?.loadSessionCalls.map(c => c.sessionId)).toContain(cowId2);
			expect(JSON.stringify(transports[0]?.prompts.at(-1)?.prompt)).toContain("c2-final-body");

			// 6. Cross-restart `resume_session` COW DB shake + clone cleanup on attach failure!
			const uR = userMsg("Read b.ts", 20);
			const rTracker1 = new ConversationTailTracker();
			const rHost1 = new AgyAcpHost({
				geminiDir: tempGemini,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: rTracker1,
			});
			const rTool = await runStep(rHost1, { systemPrompt: ["sys"], messages: [uR], tools: readTools }, { sessionId: "r-main" });
			const rTc = rTool.content.find(b => b.type === "toolCall") as { id: string };
			const rSourceConv = (rTool as { providerPayload?: { conversationId?: string } }).providerPayload!.conversationId!;
			const bigRestart = "restart_payload_".repeat(1400);
			writeSessionDb(rSourceConv, rTc.id, bigRestart);
			const rTr = toolResultMsg(rTc.id, "read", [{ type: "text", text: bigRestart }], false, 21);
			const rDone1 = await runStep(rHost1, { systemPrompt: ["sys"], messages: [uR, rTool, rTr], tools: readTools }, { sessionId: "r-main" });
			expect(rDone1.stopReason).toBe("stop");
			writeSessionDb(rSourceConv, rTc.id, bigRestart);
			const rSourceSizeBefore = (await stat(path.join(convDir, `${rSourceConv}.db`))).size;
			await rHost1.dispose();

			const rTrShaken = toolResultMsg(rTc.id, "read", [{ type: "text", text: "[shaken ~5000 tokens]" }], false, 21);
			const rTracker2 = new ConversationTailTracker();
			const rHost2 = new AgyAcpHost({
				geminiDir: tempGemini,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: rTracker2,
			});
			const rDone2 = await runStep(
				rHost2,
				{ systemPrompt: ["sys"], messages: [uR, rTool, rTrShaken, rDone1, userMsg("After restart", 22)], tools: readTools },
				{ sessionId: "r-main" },
			);
			expect(rDone2.stopReason).toBe("stop");
			const cowRestartId = (rDone2 as { providerPayload?: { conversationId?: string } }).providerPayload!.conversationId!;
			expect(cowRestartId).not.toBe(rSourceConv);
			expect(existsSync(path.join(convDir, `${cowRestartId}.db`))).toBe(true);
			expect((await stat(path.join(convDir, `${rSourceConv}.db`))).size).toBe(rSourceSizeBefore);
			await rHost2.dispose();

			// Also verify failed loadSession on a restart COW clone deletes the orphan clone `.db` and falls back cleanly:
			const { readdir } = await import("node:fs/promises");
			const dbsBeforeFail = (await readdir(convDir)).filter(f => f.endsWith(".db")).sort();
			const { startTransport: startRejectLoad } = createMockTransportFactory({
				loadError: new SessionUnavailableError("simulated load failure"),
				async onPrompt(transport, call) {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "recovered fresh" },
					});
					call.resolve({ stopReason: "end_turn" });
				},
			});
			const rHostFail = new AgyAcpHost({
				geminiDir: tempGemini,
				startTransport: startRejectLoad,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: new ConversationTailTracker(),
			});
			const rFailRes = await runStep(
				rHostFail,
				{ systemPrompt: ["sys"], messages: [uR, rTool, rTrShaken, rDone1, userMsg("After restart fail", 23)], tools: readTools },
				{ sessionId: "r-main" },
			);
			expect(rFailRes.stopReason).toBe("stop");
			const dbsAfterFail = (await readdir(convDir)).filter(f => f.endsWith(".db")).sort();
			expect(dbsAfterFail).toEqual(dbsBeforeFail);
			await rHostFail.dispose();
		} finally {
			await host.dispose();
			await rm(tempGemini, { recursive: true, force: true });
		}
	});

	test("16. ephemeral handoff cold-replay error includes exact fork-skip diagnostic reason", async () => {
		const clock = new VirtualClock();
		const tracker = new ConversationTailTracker();
		const { startTransport } = createMockTransportFactory({
			onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Done." },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const mainHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
		});
		const ephemeralHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
			ephemeral: true,
			maxReplayBytes: 4000,
		});

		try {
			const bigText = "X".repeat(5000);
			const u1 = userMsg(bigText, 1);
			const a1 = await runStep(mainHost, { systemPrompt: ["sys"], messages: [u1] }, { sessionId: "omp-main" });
			expect(a1.stopReason).toBe("stop");
			const convId = (a1 as { providerPayload?: { conversationId?: string } }).providerPayload!.conversationId!;

			// Case A: tampered prefix entry -> entry_mismatch diagnostic
			const tamperedU1 = userMsg(`${bigText}-edited`, 1);
			const errMismatch = await runStep(
				ephemeralHost,
				{ systemPrompt: ["sys"], messages: [tamperedU1, a1, userMsg("handoff", 2)] },
				{ sessionId: "omp-main:side:1", toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(errMismatch.stopReason).toBe("error");
			expect(errMismatch.errorMessage).toContain("ACP context too large:");
			expect(errMismatch.errorMessage).toContain("[fork skipped: entry_mismatch(idx=n0,prefix=n2,recRole=user,curRole=user");

			// Case B: parent conversation is inflight -> canForkAt_false diagnostic
			tracker.markInFlight(convId);
			const errInFlight = await runStep(
				ephemeralHost,
				{ systemPrompt: ["sys"], messages: [u1, a1, userMsg("handoff", 3)] },
				{ sessionId: "omp-main:side:2", toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(errInFlight.stopReason).toBe("error");
			expect(errInFlight.errorMessage).toContain("ACP context too large:");
			expect(errInFlight.errorMessage).toContain("[fork skipped: canForkAt_false(inflight,allowParked=true)]");

			// Case C: valid payload with no trailing messages reports empty_tail (not no_payload)
			const { reconcileConversation } = await import("../src/reconcile.ts");
			const { isQuotaOrAuthError } = await import("../src/utils.ts");
			let emptyTailReason = "";
			reconcileConversation([u1, a1], undefined, undefined, {
				onFallback: r => {
					emptyTailReason = r;
				},
			});
			expect(emptyTailReason).toBe("empty_tail(lastResponse=n1,msgs=n2)");

			// Case D: budget errors never misclassify as quota/auth errors (both n-prefixed diagnostics and bare 401/403/429 byte counts)
			expect(
				isQuotaOrAuthError(
					new Error(
						"ACP context too large: 429000 UTF-8 bytes exceed the 180000-byte prompt budget. [fork skipped: prefix_len_mismatch(prefix=n429,synced=n403)]",
					),
				),
			).toBe(false);
			for (const bytes of [401, 403, 429]) {
				expect(
					isQuotaOrAuthError(new Error(`ACP context too large: ${bytes} UTF-8 bytes exceed the 100-byte prompt budget.`)),
				).toBe(false);
			}
		} finally {
			await mainHost.dispose();
			await ephemeralHost.dispose();
		}
	});

	test("17. holdLimitMs detach restores parked fork eligibility for mid-turn handoff once cancellation settles", async () => {
		const clock = new VirtualClock();
		const tracker = new ConversationTailTracker();
		let mainTurn = 0;
		const detachedReply = Promise.withResolvers<McpToolOutput>();
		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				if (transport === transports[0]) {
					mainTurn++;
					if (mainTurn === 1) {
						transport.emitUpdate(call.sessionId, {
							sessionUpdate: "tool_call",
							title: "mcp_omp_wait",
						});
						detachedReply.resolve(await transport.callTool("wait", { seconds: 170 }, call.sessionId));
						return;
					}
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Handoff summary after long tool." },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const waitTools: Context["tools"] = [
			{
				name: "wait",
				description: "Wait for background job",
				parameters: { type: "object", properties: { seconds: { type: "number" } } } as never,
			},
		];
		const mainHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
			holdLimitMs: 1000,
			cancelTimeoutMs: 500,
		});
		const handoffHost = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
			ephemeral: true,
			maxReplayBytes: 4000,
		});

		try {
			const bigText = "W".repeat(5000);
			const u1 = userMsg(bigText, 1);
			const a1Tool = await runStep(
				mainHost,
				{ systemPrompt: ["sys"], messages: [u1], tools: waitTools },
				{ sessionId: "omp-main" },
			);
			expect(a1Tool.stopReason).toBe("toolUse");
			const payload = (a1Tool as { providerPayload?: { conversationId?: string; digest?: string } }).providerPayload!;
			const tc = a1Tool.content.find(b => b.type === "toolCall") as { id: string };

			// Trigger holdLimitMs expiry -> #detachParked marks dirty while cancelling, then restores parked once settled
			clock.advance(1000);
			// Immediately after triggering cancel (before microtasks settle), fork MUST be blocked
			expect(tracker.canForkAt(payload.conversationId!, payload.digest!, { allowParked: true })).toBe(false);
			const reply = await detachedReply.promise;
			expect(reply.isError).toBe(true);
			await flushMicrotasks();

			// After clean detach, parked fork eligibility is restored for toolChoice="none" handoff (not for regular forks)
			expect(tracker.canForkAt(payload.conversationId!, payload.digest!, { allowParked: true })).toBe(true);
			expect(tracker.canForkAt(payload.conversationId!, payload.digest!, { allowParked: false })).toBe(false);

			// Ephemeral handoff (>4000B history) forks cleanly instead of falling back to cold replay
			const tr1 = toolResultMsg(tc.id, "wait", [{ type: "text", text: "job done" }], false, 2);
			const handoffRes = await runStep(
				handoffHost,
				{ systemPrompt: ["sys"], messages: [u1, a1Tool, tr1, userMsg("Generate handoff", 3)] },
				{ sessionId: "omp-main:side:1", toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(handoffRes.stopReason).toBe("stop");
			expect(transports[1]?.forkSessionCalls.length).toBe(1);
			expect(transports[1]?.forkSessionCalls[0]?.sessionId).toBe(payload.conversationId);
			expect(transports[1]?.newSessionCalls.length).toBe(0);

			// Negative tracker invariants: missing entry cannot beginControlledDetach, and intervening markDirty blocks restore
			expect(tracker.beginControlledDetach("missing-conv-id", "any-digest")).toBeUndefined();
			const dummySynced = { entries: [], pendingToolCallIds: [], digest: payload.digest! };
			const token = tracker.beginControlledDetach(payload.conversationId!, payload.digest!);
			expect(token).toBeDefined();
			expect(tracker.canForkAt(payload.conversationId!, payload.digest!, { allowParked: true })).toBe(false);
			tracker.markDirty(payload.conversationId!);
			expect(tracker.restoreParkedAfterDetach(payload.conversationId!, payload.digest!, dummySynced, token!)).toBe(false);
			expect(tracker.canForkAt(payload.conversationId!, payload.digest!, { allowParked: true })).toBe(false);
		} finally {
			await mainHost.dispose();
			await handoffHost.dispose();
		}
	});

	test("18. mid-turn systemPrompt change while parked detaches and resumes same conversationId without cold replay", async () => {
		const clock = new VirtualClock();
		let promptNum = 0;
		const detachedReply = Promise.withResolvers<McpToolOutput>();
		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				promptNum++;
				if (promptNum === 1) {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_web_search",
					});
					detachedReply.resolve(await transport.callTool("web_search", { query: "test" }, call.sessionId));
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Continued with updated system prompt." },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const searchTools: Context["tools"] = [
			{
				name: "web_search",
				description: "Search web",
				parameters: { type: "object", properties: { query: { type: "string" } } } as never,
			},
		];
		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});

		try {
			const u1 = userMsg("Search something", 1);
			const a1Tool = await runStep(host, {
				systemPrompt: ["sys-v1"],
				messages: [u1],
				tools: searchTools,
			});
			expect(a1Tool.stopReason).toBe("toolUse");
			const convId = (a1Tool as { providerPayload?: { conversationId?: string } }).providerPayload!.conversationId!;
			const tc = a1Tool.content.find(b => b.type === "toolCall") as { id: string };

			// Mid-turn systemPrompt change (e.g. OMP committed-head refresh) while parked on web_search
			const tr1 = toolResultMsg(tc.id, "web_search", [{ type: "text", text: "search result body" }], false, 2);
			const a2 = await runStep(host, {
				systemPrompt: ["sys-v2-committed-head"],
				messages: [u1, a1Tool, tr1],
				tools: searchTools,
			});
			expect(a2.stopReason).toBe("stop");
			expect((await detachedReply.promise).isError).toBe(true);
			expect((a2 as { providerPayload?: { conversationId?: string } }).providerPayload?.conversationId).toBe(convId);
			expect(transports).toHaveLength(1);
			expect(transports[0]?.newSessionCalls).toHaveLength(1);
			expect(transports[0]?.loadSessionCalls).toHaveLength(1);
			expect(transports[0]?.loadSessionCalls[0]?.sessionId).toBe(convId);
			expect(transports[0]?.loadSessionCalls[0]?.systemPrompt).toBe("sys-v2-committed-head");
			const continuationPrompt = JSON.stringify(transports[0]?.prompts.at(-1)?.prompt);
			expect(continuationPrompt).toContain("search result body");
			expect(continuationPrompt).not.toContain("Search something");
		} finally {
			await host.dispose();
		}
	});

	test("25. _meta.antigravity.turnUsage attributes per-step deltas across inline and detached tool calls without double-counting res.usage", async () => {
		const clock = new VirtualClock();
		let promptNum = 0;
		let prompt4Call: MockPromptCall | undefined;
		let steering5Call: MockPromptCall | undefined;
		const { startTransport } = createMockTransportFactory({
			async onPrompt(transport, call) {
				promptNum++;
				if (promptNum === 1) {
					// Initial session occupancy update (used: 0) followed by step 1 cumulative turnUsage
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						used: 0,
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_thought_chunk",
						messageId: "step-2",
						content: { type: "text", text: "Checking step 1" },
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						used: 20957,
						_meta: {
							antigravity: {
								turnUsage: {
									inputTokens: 20866,
									outputTokens: 91,
									cachedReadTokens: 0,
									cachedWriteTokens: 100,
									thoughtTokens: 65,
									totalTokens: 21057,
								},
							},
						},
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_ping",
					});
					const mcpOut = await transport.callTool("ping", {}, call.sessionId);
					expect(mcpOut.isError).toBeFalsy();

					// Step 2 inline continuation emits two incremental cumulative turnUsage updates WITHOUT `used`
					// to verify stepEst accumulates within one step and overrides stale step 1 occupancy
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						messageId: "step-4",
						content: { type: "text", text: "Inline done." },
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						_meta: {
							antigravity: {
								turnUsage: {
									inputTokens: 22000,
									outputTokens: 100,
									cachedReadTokens: 10000,
									cachedWriteTokens: 150,
									thoughtTokens: 70,
								},
							},
						},
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						_meta: {
							antigravity: {
								turnUsage: {
									inputTokens: 23044,
									outputTokens: 109,
									cachedReadTokens: 18809,
									cachedWriteTokens: 250,
									thoughtTokens: 81,
									totalTokens: 42212,
								},
							},
						},
					});
					call.resolve({
						stopReason: "end_turn",
						usage: {
							inputTokens: 23044,
							outputTokens: 109,
							cachedReadTokens: 18809,
							cachedWriteTokens: 250,
							thoughtTokens: 81,
							totalTokens: 42212,
						},
					});
					return;
				}
				if (promptNum === 2) {
					// Step 1 of turn 2 emits a mid-turn messageId ("step-6"), parks on tool call, then detaches
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_thought_chunk",
						messageId: "step-6",
						content: { type: "text", text: "Thinking before detach" },
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						used: 22000,
						_meta: {
							antigravity: {
								turnUsage: {
									inputTokens: 1500,
									outputTokens: 50,
									cachedReadTokens: 20450,
									cachedWriteTokens: 0,
									thoughtTokens: 20,
								},
							},
						},
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_ping",
					});
					await transport.callTool("ping", {}, call.sessionId);
					return;
				}
				if (promptNum === 3) {
					// Prompt 3 after #detachParked cancel
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						messageId: "step-8",
						content: { type: "text", text: "Detached done." },
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						used: 25000,
						_meta: {
							antigravity: {
								turnUsage: {
									inputTokens: 3100,
									outputTokens: 40,
									cachedReadTokens: 21860,
									cachedWriteTokens: 0,
									thoughtTokens: 10,
								},
							},
						},
					});
					call.resolve({
						stopReason: "end_turn",
						usage: {
							inputTokens: 3100,
							outputTokens: 40,
							cachedReadTokens: 21860,
							cachedWriteTokens: 0,
							thoughtTokens: 10,
						},
					});
					return;
				}
				if (promptNum === 4) {
					prompt4Call = call;
					// Step 1 of turn 3 emits a mid-turn messageId ("step-10"), parks on tool call, and final step omits messageId
					// to prove #parkAndYield cleared the stale mid-turn messageId!
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_thought_chunk",
						messageId: "step-10",
						content: { type: "text", text: "Mid-turn thought" },
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						used: 26000,
						_meta: {
							antigravity: {
								turnUsage: {
									inputTokens: 1200,
									outputTokens: 30,
									cachedReadTokens: 24770,
									cachedWriteTokens: 0,
									thoughtTokens: 12,
								},
							},
						},
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_ping",
					});
					await transport.callTool("ping", {}, call.sessionId);
					const active = steering5Call ?? call;
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "Steered done." },
					});
					// Omit `used` on prompt 5 so stepEst (4000 + 24940 = 28940) proves late prompt 4 `used: 12345` was ignored!
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						_meta: {
							antigravity: {
								turnUsage: {
									inputTokens: 4000,
									outputTokens: 60,
									cachedReadTokens: 24940,
									cachedWriteTokens: 0,
									thoughtTokens: 15,
								},
							},
						},
					});
					active.resolve({
						stopReason: "end_turn",
						usage: {
							inputTokens: 4000,
							outputTokens: 60,
							cachedReadTokens: 24940,
							cachedWriteTokens: 0,
							thoughtTokens: 15,
						},
					});
					return;
				}
				// Prompt 5 (>8KB steering supersedes prompt 4; emit a late duplicate turnUsage WITH stale `used: 12345` BEFORE prompt 4 resolves!)
				if (promptNum === 5) {
					steering5Call = call;
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						used: 12345,
						_meta: {
							antigravity: {
								turnUsage: {
									inputTokens: 1200,
									outputTokens: 30,
									cachedReadTokens: 24770,
									cachedWriteTokens: 0,
									thoughtTokens: 12,
								},
							},
						},
					});
					prompt4Call?.resolve({
						stopReason: "end_turn",
						usage: {
							inputTokens: 1200,
							outputTokens: 30,
							cachedReadTokens: 24770,
							cachedWriteTokens: 0,
							thoughtTokens: 12,
						},
					});
					return;
				}
				// Prompt 6: inline <=8KB tool call on a SINGLE ActivePrompt where step 1 emits messageId ("step-14")
				// and step 2 omits messageId — proving #parkAndYield cleared lastMessageId on the same ActivePrompt!
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_thought_chunk",
					messageId: "step-14",
					content: { type: "text", text: "Pre-tool thought" },
				});
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "tool_call",
					title: "mcp_omp_ping",
				});
				await transport.callTool("ping", {}, call.sessionId);
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					content: { type: "text", text: "Final without messageId." },
				});
				call.resolve({ stopReason: "end_turn" });
			},
			cancelUsage: {
				// Cancelled prompt 2 echoes its cumulative step 1 usage on cancel completion
				inputTokens: 1500,
				outputTokens: 50,
				cachedReadTokens: 20450,
				cachedWriteTokens: 0,
				thoughtTokens: 20,
			},
		});

		const pingTools: Context["tools"] = [
			{
				name: "ping",
				description: "Ping",
				parameters: { type: "object", properties: {} } as never,
			},
		];
		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});

		try {
			const u1 = userMsg("Run ping", 1);
			const a1Tool = await runStep(host, { messages: [u1], tools: pingTools });
			expect(a1Tool.stopReason).toBe("toolUse");
			// Step 1 immediately reports its own tokens and context occupancy, with NO forkMessageId on mid-turn toolUse
			expect(a1Tool.usage.input).toBe(20866);
			expect(a1Tool.usage.output).toBe(91);
			expect(a1Tool.usage.cacheRead).toBe(0);
			expect(a1Tool.usage.cacheWrite).toBe(100);
			expect((a1Tool.usage as { contextTokens?: number }).contextTokens).toBe(20957);
			expect((a1Tool.usage as { reasoningTokens?: number }).reasoningTokens).toBe(65);
			expect(a1Tool.usage.totalTokens).toBe(21057);
			expect((a1Tool as { providerPayload?: { forkMessageId?: string } }).providerPayload?.forkMessageId).toBeUndefined();

			const tc1 = a1Tool.content.find(b => b.type === "toolCall") as { id: string };
			const tr1 = toolResultMsg(tc1.id, "ping", [{ type: "text", text: "pong" }], false, 2);
			const a1End = await runStep(host, { messages: [u1, a1Tool, tr1], tools: pingTools });
			expect(a1End.stopReason).toBe("stop");
			// Step 2 reports ONLY step 2's delta (2178, 18, 18809, cacheWrite 250-100=150, thought 16)
			// and uses stepEst (2178 + 18809 + 150 = 21137) instead of stale step 1 occupancy (20957)!
			expect(a1End.usage.input).toBe(2178);
			expect(a1End.usage.output).toBe(18);
			expect(a1End.usage.cacheRead).toBe(18809);
			expect(a1End.usage.cacheWrite).toBe(150);
			expect((a1End.usage as { contextTokens?: number }).contextTokens).toBe(21137);
			expect((a1End.usage as { reasoningTokens?: number }).reasoningTokens).toBe(16);
			expect(a1End.usage.totalTokens).toBe(21155);
			expect((a1End as { providerPayload?: { forkMessageId?: string } }).providerPayload?.forkMessageId).toBe("step-4");

			// Turn 2: systemPrompt update while parked forces #detachParked cancel after step 1 already emitted turnUsage
			const u2 = userMsg("Run detached ping", 3);
			const a2Tool = await runStep(host, {
				systemPrompt: ["sys-v1"],
				messages: [u1, a1Tool, tr1, a1End, u2],
				tools: pingTools,
			});
			expect(a2Tool.stopReason).toBe("toolUse");
			expect(a2Tool.usage.input).toBe(1500);
			expect(a2Tool.usage.output).toBe(50);
			expect(a2Tool.usage.cacheRead).toBe(20450);
			expect((a2Tool.usage as { contextTokens?: number }).contextTokens).toBe(22000);

			const tc2 = a2Tool.content.find(b => b.type === "toolCall") as { id: string };
			const tr2 = toolResultMsg(tc2.id, "ping", [{ type: "text", text: "detached-pong" }], false, 4);
			const a2End = await runStep(host, {
				systemPrompt: ["sys-v2"],
				messages: [u1, a1Tool, tr1, a1End, u2, a2Tool, tr2],
				tools: pingTools,
			});
			expect(a2End.stopReason).toBe("stop");
			// Cancelled prompt 2's res.usage is NOT double-counted into prompt 3!
			expect(a2End.usage.input).toBe(3100);
			expect(a2End.usage.output).toBe(40);
			expect(a2End.usage.cacheRead).toBe(21860);
			expect((a2End.usage as { contextTokens?: number }).contextTokens).toBe(25000);
			expect((a2End as { providerPayload?: { forkMessageId?: string } }).providerPayload?.forkMessageId).toBe("step-8");

			// Turn 3: >8KB tool output triggers steering prompt superseding parked prompt 4
			const u3 = userMsg("Run steered ping", 5);
			const a3Tool = await runStep(host, {
				systemPrompt: ["sys-v2"],
				messages: [u1, a1Tool, tr1, a1End, u2, a2Tool, tr2, a2End, u3],
				tools: pingTools,
			});
			expect(a3Tool.stopReason).toBe("toolUse");
			expect(a3Tool.usage.input).toBe(1200);
			expect(a3Tool.usage.output).toBe(30);
			expect(a3Tool.usage.cacheRead).toBe(24770);
			expect((a3Tool.usage as { contextTokens?: number }).contextTokens).toBe(26000);

			const tc3 = a3Tool.content.find(b => b.type === "toolCall") as { id: string };
			const bigText = "X".repeat(MCP_INLINE_TOOL_RESULT_BYTES + 256);
			const tr3 = toolResultMsg(tc3.id, "ping", [{ type: "text", text: bigText }], false, 6);
			const a3End = await runStep(host, {
				systemPrompt: ["sys-v2"],
				messages: [u1, a1Tool, tr1, a1End, u2, a2Tool, tr2, a2End, u3, a3Tool, tr3],
				tools: pingTools,
			});
			expect(a3End.stopReason).toBe("stop");
			// Superseded prompt 4's res.usage, late `used: 12345`, and parked mid-turn `messageId` ("step-10") are NOT inherited!
			expect(a3End.usage.input).toBe(4000);
			expect(a3End.usage.output).toBe(60);
			expect(a3End.usage.cacheRead).toBe(24940);
			expect((a3End.usage as { contextTokens?: number }).contextTokens).toBe(28940);
			expect((a3End as { providerPayload?: { forkMessageId?: string } }).providerPayload?.forkMessageId).toBeUndefined();

			// Turn 4: inline <=8KB continuation on the SAME ActivePrompt clears step 1's mid-turn messageId ("step-14")
			const u4 = userMsg("Run inline without final messageId", 7);
			const a4Tool = await runStep(host, {
				systemPrompt: ["sys-v2"],
				messages: [u1, a1Tool, tr1, a1End, u2, a2Tool, tr2, a2End, u3, a3Tool, tr3, a3End, u4],
				tools: pingTools,
			});
			expect(a4Tool.stopReason).toBe("toolUse");
			const tc4 = a4Tool.content.find(b => b.type === "toolCall") as { id: string };
			const tr4 = toolResultMsg(tc4.id, "ping", [{ type: "text", text: "inline-pong" }], false, 8);
			const a4End = await runStep(host, {
				systemPrompt: ["sys-v2"],
				messages: [u1, a1Tool, tr1, a1End, u2, a2Tool, tr2, a2End, u3, a3Tool, tr3, a3End, u4, a4Tool, tr4],
				tools: pingTools,
			});
			expect(a4End.stopReason).toBe("stop");
			expect((a4End as { providerPayload?: { forkMessageId?: string } }).providerPayload?.forkMessageId).toBeUndefined();
		} finally {
			await host.dispose();
		}
	});

	test("26. historical per-turn session/fork branches natively via forkMessageId across /fork and same-owner /tree rewind (including shaken prefixes and fail-closed fallback)", async () => {
		const clock = new VirtualClock();
		const tmpGeminiDir = await mkdtemp(path.join(tmpdir(), "agy-hist-fork-"));
		const convDir = path.join(tmpGeminiDir, "antigravity-cli", "conversations");
		await mkdir(convDir, { recursive: true });

		let promptCount = 0;
		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				promptCount++;
				await writeFile(path.join(convDir, `${call.sessionId}.db`), "stub-db");
				if (promptCount === 1) {
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_thought_chunk",
						messageId: "step-2",
						content: { type: "text", text: "Calling read" },
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "tool_call",
						title: "mcp_omp_read",
					});
					await transport.callTool("read", { path: "a.txt" }, call.sessionId);
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						messageId: "step-429",
						content: { type: "text", text: "Turn 1 complete." },
					});
					call.resolve({ stopReason: "end_turn" });
					return;
				}
				const stepId = `step-${promptCount * 2 + 2}`;
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					messageId: stepId,
					content: { type: "text", text: `Reply #${promptCount}` },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const readTools: Context["tools"] = [
			{
				name: "read",
				description: "Read file",
				parameters: { type: "object", properties: { path: { type: "string" } } } as never,
			},
		];
		const sharedTracker = new ConversationTailTracker();
		const mainHost = new AgyAcpHost({
			geminiDir: tmpGeminiDir,
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: sharedTracker,
		});
		const forkPaneHost = new AgyAcpHost({
			geminiDir: tmpGeminiDir,
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: sharedTracker,
		});

		try {
			// Turn 1 (with tool call -> turn-end forkMessageId = "step-4")
			const u1 = userMsg("Read a.txt", 1);
			const a1Tool = await runStep(
				mainHost,
				{ messages: [u1], tools: readTools },
				{ sessionId: "omp-main" },
			);
			const tc1 = a1Tool.content.find(b => b.type === "toolCall") as { id: string };
			const tr1Full = toolResultMsg(tc1.id, "read", [{ type: "text", text: "line1\nline2\nline3\nline4" }], false, 2);
			const a1End = await runStep(
				mainHost,
				{ messages: [u1, a1Tool, tr1Full], tools: readTools },
				{ sessionId: "omp-main" },
			);
			const origConvId = (a1End as { providerPayload?: { conversationId?: string; forkMessageId?: string } }).providerPayload!.conversationId!;
			expect((a1End as { providerPayload?: { forkMessageId?: string } }).providerPayload?.forkMessageId).toBe("step-429");

			// Turn 2 advances origConvId past Turn 1
			const u2 = userMsg("Continue to turn 2", 3);
			const a2End = await runStep(
				mainHost,
				{ messages: [u1, a1Tool, tr1Full, a1End, u2], tools: readTools },
				{ sessionId: "omp-main" },
			);
			expect(a2End.stopReason).toBe("stop");
			expect((a2End as { providerPayload?: { conversationId?: string } }).providerPayload?.conversationId).toBe(origConvId);

			// Simulate OMP shaking Turn 1's toolResult AND process restart (clearing in-memory tracker so disk ledger is used)
			const tr1Shaken = toolResultMsg(
				tc1.id,
				"read",
				[{ type: "text", text: "[shaken ~12 tokens]" }],
				false,
				2,
			);
			sharedTracker.clear();

			// (A) Cross-pane /fork from Turn 1's shaken historical prefix uses native session/fork with forkMessageId="step-4"
			const uBranchPane = userMsg("Branch in new pane from turn 1", 4);
			const aPane = await runStep(
				forkPaneHost,
				{ messages: [u1, a1Tool, tr1Shaken, a1End, uBranchPane], tools: readTools },
				{ sessionId: "omp-fork-pane" },
			);
			expect(aPane.stopReason).toBe("stop");
			expect(transports[1]?.newSessionCalls).toHaveLength(0);
			expect(transports[1]?.forkSessionCalls).toHaveLength(1);
			expect(transports[1]?.forkSessionCalls[0]?.sessionId).toBe(origConvId);
			expect(transports[1]?.forkSessionCalls[0]?.forkMessageId).toBe("step-429");

			// (B) Same-owner /tree rewind inside live mainHost back to Turn 1 branches via session/fork(forkMessageId="step-4")
			// instead of failing sameLiveSession -> cold replay, while keeping origConvId's Turn 2 tail intact!
			const uTreeRewind = userMsg("Rewind main session to turn 1", 5);
			const aRewound = await runStep(
				mainHost,
				{ messages: [u1, a1Tool, tr1Shaken, a1End, uTreeRewind], tools: readTools },
				{ sessionId: "omp-main" },
			);
			expect(aRewound.stopReason).toBe("stop");
			const rewoundConvId = (aRewound as { providerPayload?: { conversationId?: string } }).providerPayload?.conversationId;
			expect(rewoundConvId).toBeDefined();
			expect(rewoundConvId).not.toBe(origConvId);
			expect(transports[0]?.forkSessionCalls).toHaveLength(1);
			expect(transports[0]?.forkSessionCalls[0]?.sessionId).toBe(origConvId);
			expect(transports[0]?.forkSessionCalls[0]?.forkMessageId).toBe("step-429");

			// (C) Mid-turn toolUse message has NO forkMessageId in the ledger; even if a payload forged forkMessageId onto a1Tool
			// and toolChoice: "none" allowed trailing toolResults so reconcileConversation selected forgedTool,
			// resolveForkEligibility rejects it fail-closed and falls back to fresh replay.
			const forgedPayload = {
				...(a1Tool as { providerPayload: { digest: string } }).providerPayload,
				forkMessageId: "step-2",
			};
			const forgedTool = {
				...a1Tool,
				providerPayload: forgedPayload,
			} as AssistantMessage;
			expect(
				sharedTracker.resolveForkEligibility(origConvId, forgedPayload.digest, {
					allowParked: true,
					geminiDir: tmpGeminiDir,
					forkMessageId: "step-2",
					prefix: [u1, forgedTool],
				}),
			).toBe(false);
			const midToolHost = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: sharedTracker,
				ephemeral: true,
			});
			const aMidFallback = await runStep(
				midToolHost,
				{ messages: [u1, forgedTool, tr1Shaken, userMsg("Interrupt mid-turn", 6)], tools: [] },
				{ sessionId: "omp-mid-branch", toolChoice: "none" } as SimpleStreamOptions,
			);
			expect(aMidFallback.stopReason).toBe("stop");
			expect(transports[2]?.forkSessionCalls).toHaveLength(0);
			expect(transports[2]?.newSessionCalls).toHaveLength(1);
			await midToolHost.dispose();

			// (D) Fail-closed: if agent rejects forkMessageId (even step-429 containing "429"!), host falls back cleanly to cold replay
			const { startTransport: rejectingTransport, transports: rejectingTransports } = createMockTransportFactory({
				sessionIdPrefix: "33333333-3333-4333-8333",
				forkError: new SessionUnavailableError("ACP session/fork rejected historical fork target"),
				async onPrompt(transport, call) {
					await writeFile(path.join(convDir, `${call.sessionId}.db`), "stub-db");
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "Recovered via fresh replay." },
					});
					call.resolve({ stopReason: "end_turn" });
				},
			});
			const fallbackHost = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport: rejectingTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: sharedTracker,
			});
			const aRecovered = await runStep(
				fallbackHost,
				{ messages: [u1, a1Tool, tr1Shaken, a1End, userMsg("Try rejected forkMessageId", 7)], tools: readTools },
				{ sessionId: "omp-rejected-fork" },
			);
			expect(aRecovered.stopReason).toBe("stop");
			expect(rejectingTransports[0]?.forkSessionCalls).toHaveLength(1);
			expect(rejectingTransports[0]?.newSessionCalls).toHaveLength(1);
			// Cold replay into a fresh `.db` must NOT import old `forkMessageId` ("step-429") onto its collapsed prefix!
			const freshConvId = (aRecovered as { providerPayload?: { conversationId?: string } }).providerPayload!.conversationId!;
			expect(
				sharedTracker.resolveForkEligibility(freshConvId, (a1End as { providerPayload: { digest: string } }).providerPayload.digest, {
					geminiDir: tmpGeminiDir,
					forkMessageId: "step-429",
					prefix: [u1, a1Tool, tr1Shaken, a1End],
				}),
			).toBe(false);
			await fallbackHost.dispose();

			// (E) Confirm origConvId is currently `"historical"`-eligible (and cached in sharedTracker), then delete its persisted ledger
			// and verify rewinding with `forkMessageId` fails closed even with the warm in-memory tracker cache.
			const turn1Digest = (a1End as { providerPayload: { digest: string } }).providerPayload.digest;
			expect(
				sharedTracker.resolveForkEligibility(origConvId, turn1Digest, {
					geminiDir: tmpGeminiDir,
					forkMessageId: "step-429",
					prefix: [u1, a1Tool, tr1Shaken, a1End],
				}),
			).toBe("historical");
			await rm(path.join(tmpGeminiDir, "antigravity-cli", "omp-synced-ledgers", `${origConvId}.json`), { force: true });
			expect(
				sharedTracker.resolveForkEligibility(origConvId, turn1Digest, {
					geminiDir: tmpGeminiDir,
					forkMessageId: "step-429",
					prefix: [u1, a1Tool, tr1Shaken, a1End],
				}),
			).toBe(false);
		} finally {
			await mainHost.dispose();
			await forkPaneHost.dispose();
			await rm(tmpGeminiDir, { recursive: true, force: true });
		}
	});

	test("27. OMP 19.8.14 end-to-end gaps: cross-restart parked tool continuation, partial mid-tool aside fork, backward anchor delta replay, Worker yield fast-detach, live thinking TKS, refusal/overflow flags, minimizeEffort, and ephemeral .db cleanup", async () => {
		const tmpGeminiDir = await mkdtemp(path.join(tmpdir(), "agy-omp19-gaps-"));
		const convDir = path.join(tmpGeminiDir, "antigravity-cli", "conversations");
		await mkdir(convDir, { recursive: true });
		const clock = new VirtualClock();
		const sharedTracker = new ConversationTailTracker();

		let mode: "normal" | "refusal" = "normal";
		let lastForkedSessionId = "";
		const { startTransport, transports } = createMockTransportFactory({
			configOptions: [
				{
					id: "model",
					currentValue: TEST_MODEL.id,
					options: [{ value: TEST_MODEL.id }],
				},
				{
					id: "thought_level",
					currentValue: "high",
					options: [{ value: "low" }, { value: "medium" }, { value: "high" }],
				},
			],
			async onPrompt(transport, call) {
				await writeFile(path.join(convDir, `${call.sessionId}.db`), "sqlite-stub");
				if (call.sessionId.startsWith("22222222-")) {
					lastForkedSessionId = call.sessionId;
				}
				if (mode === "refusal") {
					call.resolve({ stopReason: "refusal" as never });
					return;
				}
				const promptStr = JSON.stringify(call.prompt);
				if (promptStr.includes("Call two tools")) {
					transport.emitUpdate(call.sessionId, { sessionUpdate: "tool_call", title: "mcp_omp_read" });
					transport.emitUpdate(call.sessionId, { sessionUpdate: "tool_call", title: "mcp_omp_read" });
					void transport.callTool("read", { path: "one.ts" }, call.sessionId);
					void transport.callTool("read", { path: "two.ts" }, call.sessionId);
					return;
				}
				if (promptStr.includes("Call yield")) {
					transport.emitUpdate(call.sessionId, { sessionUpdate: "tool_call", title: "mcp_omp_yield" });
					void transport.callTool("yield", { summary: "done" }, call.sessionId);
					return;
				}
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_thought_chunk",
					messageId: "msg-final",
					content: { type: "text", text: "Thinking deeply about the solution..." },
				});
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "usage_update",
					_meta: {
						antigravity: {
							turnUsage: {
								inputTokens: 1500,
								outputTokens: 120,
								cachedReadTokens: 500,
								thoughtTokens: 42,
							},
						},
					},
				} as never);
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "agent_message_chunk",
					messageId: "msg-final",
					content: { type: "text", text: `Answered: ${promptStr.slice(0, 60)}` },
				});
				call.resolve({ stopReason: "end_turn" });
			},
		});

		const twoTools: Context["tools"] = [
			{
				name: "read",
				description: "Read file",
				parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } as never,
			},
		];
		const yieldTools: Context["tools"] = [
			{
				name: "yield",
				description: "Finish structured task",
				parameters: { type: "object", properties: { summary: { type: "string" } }, required: ["summary"] } as never,
			},
		];

		const host1 = new AgyAcpHost({
			geminiDir: tmpGeminiDir,
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
			conversationTailTracker: sharedTracker,
		});

		try {
			// (A) Main turn parks on 2 parallel tool calls; mid-tool `aside` arrives when 1 of 2 finished -> forks cleanly!
			const u1 = userMsg("Call two tools", 1);
			const a1Parked = await runStep(host1, { messages: [u1], tools: twoTools }, { sessionId: "main-s" });
			expect(a1Parked.stopReason).toBe("toolUse");
			const tcs = a1Parked.content.filter(b => b.type === "toolCall") as Array<{ id: string }>;
			expect(tcs).toHaveLength(2);
			const mainConvId = (a1Parked as { providerPayload?: { conversationId?: string } }).providerPayload!.conversationId!;
			expect(existsSync(path.join(convDir, `${mainConvId}.db`))).toBe(true);

			const tr1 = toolResultMsg(tcs[0]!.id, "read", [{ type: "text", text: "body-1" }], false, 2);
			const asideHost = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: sharedTracker,
				ephemeral: true,
			});
			const modelWithEfforts = {
				...TEST_MODEL,
				thinking: { mode: "effort", minLevel: "low", maxLevel: "high", efforts: ["low", "medium", "high"] },
			} as unknown as Model<Api>;
			const asideStream = new TestEventStream();
			await asideHost.step(
				modelWithEfforts,
				{ messages: [u1, a1Parked, tr1, userMsg("aside progress?", 3)], tools: twoTools },
				{ sessionId: "main-s:side:1", parentSessionId: "main-s", reasoning: "high", minimizeEffort: true } as never,
				asideStream as unknown as AssistantMessageEventStream,
			);
			const asideRes = await asideStream.result();
			expect(asideRes.stopReason).toBe("stop");
			expect(transports[1]?.forkSessionCalls).toHaveLength(1);
			expect(transports[1]?.forkSessionCalls[0]?.sessionId).toBe(mainConvId);
			// minimizeEffort clamped "high" down to model.thinking.minLevel ("low")
			expect(
				transports[1]?.setConfigCalls.some(c => c.configId === "thought_level" && c.value === "low"),
			).toBe(true);
			await asideHost.dispose();
			// Ephemeral forked `.db` cleaned up while parent `.db` remains untouched!
			expect(lastForkedSessionId.length).toBeGreaterThan(0);
			expect(existsSync(path.join(convDir, `${lastForkedSessionId}.db`))).toBe(false);
			expect(existsSync(path.join(convDir, `${mainConvId}.db`))).toBe(true);

			// (B) Simulate OMP SIGKILL & restart (`turn-recovery` / `resumedToolsMs`): brand-new tracker + brand-new host
			// resumes `mainConvId` from persisted `"parked"` ledger with detached tool results (zero cold replay)!
			const restartedTracker = new ConversationTailTracker();
			const hostAfterRestart = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: restartedTracker,
			});
			const tr2 = toolResultMsg(tcs[1]!.id, "read", [{ type: "text", text: "body-2" }], false, 4);
			const thinkingPartials: number[] = [];
			const streamEvents = new TestEventStream();
			const origPush = streamEvents.push.bind(streamEvents);
			streamEvents.push = (ev: unknown) => {
				const typed = ev as { type?: string; partial?: AssistantMessage };
				if (typed.type === "thinking_delta" && typed.partial) {
					const rt = (typed.partial.usage as { reasoningTokens?: number }).reasoningTokens;
					if (typeof rt === "number") thinkingPartials.push(rt);
				}
				origPush(ev);
			};
			await hostAfterRestart.step(
				TEST_MODEL,
				{ messages: [u1, a1Parked, tr1, tr2], tools: twoTools },
				{ sessionId: "main-s" },
				streamEvents as unknown as AssistantMessageEventStream,
			);
			const a1Recovered = await streamEvents.result();
			expect(a1Recovered.stopReason).toBe("stop");
			expect(transports[2]?.loadSessionCalls.length ?? 0).toBe(1);
			expect(transports[2]?.loadSessionCalls[0]?.sessionId).toBe(mainConvId);
			expect(transports[2]?.newSessionCalls).toHaveLength(0);
			// Live thinking TKS populated `reasoningTokens` during `thinking_delta`, then settled to authoritative `42`!
			expect(thinkingPartials.length).toBeGreaterThan(0);
			expect(thinkingPartials[0]).toBeGreaterThan(0);
			expect((a1Recovered.usage as { reasoningTokens?: number }).reasoningTokens).toBe(42);
			// Context occupancy fell back cleanly to input + cacheRead (1500 + 500 = 2000), NOT poisoned by `used: 0`!
			expect((a1Recovered.usage as { contextTokens?: number }).contextTokens).toBe(2000);

			// (C) `branchFromBtw` / foreign `modelFallback` turn without AgyProviderPayload resumes `mainConvId` with checkpoint delta!
			const foreignU = userMsg("foreign turn question", 5);
			const foreignA = {
				role: "assistant",
				content: [{ type: "text", text: "foreign answer" }],
				api: "other",
				provider: "other",
				model: "other",
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "stop",
				timestamp: 6,
			} as unknown as AssistantMessage;
			const uNext = userMsg("back on antigravity", 7);
			const hostAfterFallback = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				conversationTailTracker: restartedTracker,
			});
			const aAfterFallback = await runStep(
				hostAfterFallback,
				{ messages: [u1, a1Parked, tr1, tr2, a1Recovered, foreignU, foreignA, uNext], tools: twoTools },
				{ sessionId: "main-s" },
			);
			expect(aAfterFallback.stopReason).toBe("stop");
			expect(transports[3]?.loadSessionCalls).toHaveLength(1);
			expect(transports[3]?.loadSessionCalls[0]?.sessionId).toBe(mainConvId);
			const deltaPrompt = JSON.stringify(transports[3]?.prompts[0]?.prompt);
			expect(deltaPrompt).toContain("<conversation-checkpoint>");
			expect(deltaPrompt).toContain("foreign answer");
			expect(deltaPrompt).not.toContain("Call two tools");
			await hostAfterRestart.dispose();
			await hostAfterFallback.dispose();

			// (D) Worker subagent `yield` fast-detaches at 5s, clears `hasPendingTurn` & `pendingToolIds`, fires `onParkedDetached`, and schedules idle stop!
			let detachedCallbacks = 0;
			let idleStops = 0;
			const workerHost = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				workerFallback: true,
				idleStopMs: 60_000,
				onParkedDetached: () => {
					detachedCallbacks++;
				},
				onIdleStop: () => {
					idleStops++;
				},
			});
			const yStep = await runStep(workerHost, { messages: [userMsg("Call yield", 8)], tools: yieldTools }, { sessionId: "worker-1" });
			expect(yStep.stopReason).toBe("toolUse");
			expect(workerHost.hasPendingTurn).toBe(true);
			expect(workerHost.pendingToolIds?.length).toBe(1);
			// Advance 5s (YIELD_WORKER_HOLD_MS) — NOT 165s!
			clock.advance(5_000);
			await flushMicrotasks();
			expect(detachedCallbacks).toBe(1);
			expect(workerHost.hasPendingTurn).toBe(false);
			expect(workerHost.pendingToolIds).toBeUndefined();
			// Advance 60s idle -> transport stops and `onIdleStop` evicts host!
			clock.advance(60_000);
			await flushMicrotasks();
			expect(idleStops).toBe(1);
			expect(workerHost.isAlive).toBe(false);
			await workerHost.dispose();

			// (E) Refusal sets `stopDetails: { type: "refusal" }` & `ContentBlocked`, and ContextOverflow sets `errorRequiresCompaction: true`
			mode = "refusal";
			const refusalHost = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
			});
			const refusalMsg = await runStep(refusalHost, { messages: [userMsg("refuse me", 9)] });
			expect(refusalMsg.stopReason).toBe("error");
			expect((refusalMsg as { stopDetails?: { type?: string } }).stopDetails).toEqual({ type: "refusal" });
			expect(((refusalMsg.errorId ?? 0) & 32768) !== 0).toBe(true);
			await refusalHost.dispose();

			mode = "normal";
			const overflowHost = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport,
				schedule: clock.schedule,
				disableAccountWatch: true,
				ephemeral: true,
				maxReplayBytes: 200,
			});
			const overflowMsg = await runStep(overflowHost, {
				messages: [
					userMsg("x".repeat(300), 10),
					{
						role: "assistant",
						content: [{ type: "text", text: "y".repeat(300) }],
						api: "other",
						provider: "other",
						model: "other",
						usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
						stopReason: "stop",
						timestamp: 11,
					} as unknown as AssistantMessage,
					userMsg("short", 12),
				],
			});
			expect(overflowMsg.stopReason).toBe("error");
			expect((overflowMsg as { errorRequiresCompaction?: boolean }).errorRequiresCompaction).toBe(true);
			await overflowHost.dispose();

			// (F) turnUsage omitting `thoughtTokens` clears temporary streaming `reasoningTokens` estimate instead of fabricating `0`,
			// and end-of-prompt `res.usage` without `used` / input-delta does NOT inherit stale `#lastUsedContextTokens`!
			let stepNum = 0;
			const { startTransport: startUsageEdge } = createMockTransportFactory({
				async onPrompt(transport, call) {
					stepNum++;
					if (stepNum === 1) {
						transport.emitUpdate(call.sessionId, { sessionUpdate: "usage_update", used: 9999 } as never);
						transport.emitUpdate(call.sessionId, {
							sessionUpdate: "agent_message_chunk",
							content: { type: "text", text: "first" },
						});
						call.resolve({ stopReason: "end_turn" });
						return;
					}
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_thought_chunk",
						content: { type: "text", text: "streaming thought without thoughtTokens counter" },
					});
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "usage_update",
						_meta: { antigravity: { turnUsage: { inputTokens: 0, outputTokens: 15 } } },
					} as never);
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "second" },
					});
					call.resolve({ stopReason: "end_turn", usage: { inputTokens: 0, outputTokens: 15 } });
				},
			});
			const usageEdgeHost = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport: startUsageEdge,
				schedule: clock.schedule,
				disableAccountWatch: true,
			});
			const uEdge1 = userMsg("edge 1", 20);
			const aEdge1 = await runStep(usageEdgeHost, { messages: [uEdge1] }, { sessionId: "edge-s" });
			expect((aEdge1.usage as { contextTokens?: number }).contextTokens).toBe(9999);
			const aEdge2 = await runStep(
				usageEdgeHost,
				{ messages: [uEdge1, aEdge1, userMsg("edge 2", 21)] },
				{ sessionId: "edge-s" },
			);
			expect((aEdge2.usage as { reasoningTokens?: number }).reasoningTokens).toBeUndefined();
			expect((aEdge2.usage as { contextTokens?: number }).contextTokens).toBeUndefined();
			// Even when `res.usage` is completely omitted on a subsequent turn, stale `#lastUsedContextTokens` (9999) is NOT inherited!
			const { startTransport: startNoUsage } = createMockTransportFactory({
				async onPrompt(transport, call) {
					if (call.prompt[0]?.type === "text" && call.prompt[0].text.includes("first-measured")) {
						transport.emitUpdate(call.sessionId, { sessionUpdate: "usage_update", used: 7777 } as never);
					}
					transport.emitUpdate(call.sessionId, {
						sessionUpdate: "agent_message_chunk",
						content: { type: "text", text: "ok" },
					});
					call.resolve({ stopReason: "end_turn" });
				},
			});
			const noUsageHost = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				startTransport: startNoUsage,
				schedule: clock.schedule,
				disableAccountWatch: true,
			});
			const aNu1 = await runStep(noUsageHost, { messages: [userMsg("first-measured", 30)] }, { sessionId: "nu" });
			expect((aNu1.usage as { contextTokens?: number }).contextTokens).toBe(7777);
			const aNu2 = await runStep(noUsageHost, { messages: [userMsg("first-measured", 30), aNu1, userMsg("second-unmeasured", 31)] }, { sessionId: "nu" });
			expect((aNu2.usage as { contextTokens?: number }).contextTokens).toBeUndefined();
			await noUsageHost.dispose();
			await usageEdgeHost.dispose();

			// (G) Delayed `newSession()` resolving AFTER request abort on an ephemeral host closes the orphaned session and deletes its `.db`!
			const lateNewGate = Promise.withResolvers<AcpSessionInfo>();
			const closedLateIds: string[] = [];
			const lateHost = new AgyAcpHost({
				geminiDir: tmpGeminiDir,
				schedule: clock.schedule,
				disableAccountWatch: true,
				ephemeral: true,
				startTransport: async () => {
					const closedDeferred = Promise.withResolvers<void>();
					return {
						closed: closedDeferred.promise,
						close() {
							closedDeferred.resolve();
						},
						client: {
							promptCapabilities: { image: true, audio: false },
							initialize: async () => ({}),
							newSession: () => lateNewGate.promise,
							loadSession: async p => ({ sessionId: p.sessionId }),
							closeSession: async p => {
								closedLateIds.push(p.sessionId);
							},
							setConfigOption: async () => ({}),
							prompt: async () => ({ stopReason: "end_turn" }),
							cancel: async () => {},
							close() {
								closedDeferred.resolve();
							},
						},
					};
				},
			});
			const abortCtrl = new AbortController();
			const lateStream = new TestEventStream();
			const lateStepPromise = lateHost.step(
				TEST_MODEL,
				{ messages: [userMsg("ephemeral late newSession", 40)] },
				{ sessionId: "late:side:1", signal: abortCtrl.signal },
				lateStream as unknown as AssistantMessageEventStream,
			);
			await flushMicrotasks();
			abortCtrl.abort();
			const lateRes = await lateStream.result();
			await lateStepPromise;
			expect(lateRes.stopReason).toBe("aborted");
			const lateId = "99999999-9999-4999-8999-000000000099";
			await writeFile(path.join(convDir, `${lateId}.db`), "late-ephemeral-db");
			expect(existsSync(path.join(convDir, `${lateId}.db`))).toBe(true);
			lateNewGate.resolve({ sessionId: lateId });
			await flushMicrotasks();
			expect(closedLateIds).toContain(lateId);
			expect(existsSync(path.join(convDir, `${lateId}.db`))).toBe(false);
			await lateHost.dispose();
		} finally {
			await host1.dispose();
			await rm(tmpGeminiDir, { recursive: true, force: true });
		}
	});
});
