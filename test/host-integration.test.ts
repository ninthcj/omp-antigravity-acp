import { describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type {
	Api,
	AssistantMessage,
	AssistantMessageEventStream,
	Context,
	Message,
	Model,
	ToolResultMessage,
} from "@oh-my-pi/pi-ai";
import { AgyAccountMonitor } from "../src/account-switch.ts";
import type {
	AcpConfigOption,
	AcpPromptResponse,
	AcpSessionInfo,
	AcpSessionUpdate,
} from "../src/acp-client.ts";
import {
	AgyAcpHost,
	type AcpClientLike,
	type AgyTransport,
	type StartTransportParams,
} from "../src/host.ts";
import type { McpToolOutput } from "../src/mcp-bridge.ts";
import { MCP_INLINE_TOOL_RESULT_BYTES, PROVIDER_PAYLOAD_TYPE } from "../src/reconcile.ts";
import type { AcpPromptBlock } from "../src/reconcile.ts";
import type { ScheduledTimer, TimerScheduler } from "../src/utils.ts";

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
	readonly closeSessionCalls: string[];
	readonly cancelCalls: string[];
	readonly setConfigCalls: Array<{ sessionId: string; configId: string; value: string }>;
	readonly prompts: MockPromptCall[];
	closed: boolean;
	emitUpdate: (sessionId: string, update: Record<string, unknown>) => void;
	callTool: (name: string, args: unknown, conversationId?: string) => Promise<McpToolOutput>;
	crash: (reason: string) => void;
}

interface MockHarnessOptions {
	failLoadSession?: boolean;
	hangInitialize?: boolean;
	onStartTransportEnter?: () => void;
	onPrompt?: (
		transport: MockTransportRecord,
		call: MockPromptCall,
	) => void | Promise<void>;
}

const TEST_MODEL: Model<Api> = {
	id: "gemini-4-neon",
	name: "Gemini 4 Neon",
	api: "antigravity-acp" as Api,
	provider: "antigravity-acp",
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
				const sessionId = `11111111-1111-4111-8111-${String(sessionCounter).padStart(12, "0")}`;
				return { sessionId, configOptions: DEFAULT_CONFIG_OPTIONS };
			},
			async loadSession(req): Promise<AcpSessionInfo> {
				record.loadSessionCalls.push(req);
				if (options.failLoadSession) {
					throw new Error("Simulated session/load failure");
				}
				return { sessionId: req.sessionId, configOptions: DEFAULT_CONFIG_OPTIONS };
			},
			async closeSession(req) {
				record.closeSessionCalls.push(req.sessionId);
			},
			async setConfigOption(req) {
				record.setConfigCalls.push(req);
				return { configOptions: DEFAULT_CONFIG_OPTIONS };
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
					active.resolve({ stopReason: "cancelled" });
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
				systemPrompt: "Be helpful.",
				messages: [userMsg("hello")],
			});
			expect(res.stopReason).toBe("error");
			expect(res.errorMessage).toMatch(/rate limit|RESOURCE_EXHAUSTED|429/i);
			// Raw warning text must NOT leak into content blocks
			const textBlocks = res.content.filter(b => b.type === "text");
			expect(textBlocks.length).toBe(0);
			expect(transports[0]?.closed).toBe(true);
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
			const turn1 = await runStep(host, { systemPrompt: "sys", messages: [m0], tools });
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
				systemPrompt: "sys",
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
			const m0 = userMsg("run 200s build", 1);
			const turn1 = await runStep(host, { systemPrompt: "sys", messages: [m0], tools });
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
				systemPrompt: "sys",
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
					active.resolve({ stopReason: "end_turn" });
				} else {
					// Real agy accepts steering by immediately resolving the superseded prior prompt
					steeringPromptBlocks = call.prompt;
					steeringCall = call;
					transport.prompts[0]?.resolve({ stopReason: "end_turn" });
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
			const turn1 = await runStep(host, { systemPrompt: "sys", messages: [m0], tools });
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
				systemPrompt: "sys",
				messages: [m0, turn1, tr],
				tools,
			});

			expect(turn2.stopReason).toBe("stop");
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

	test("4. queues concurrent MCP tool calls and yields them sequentially without loss", async () => {
		const clock = new VirtualClock();
		const settled: Array<{ name: string; text: string }> = [];

		const { startTransport } = createMockTransportFactory({
			async onPrompt(transport, call) {
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "tool_call",
					title: "mcp_ide-tools_read",
				});
				transport.emitUpdate(call.sessionId, {
					sessionUpdate: "tool_call",
					title: "mcp_ide-tools_grep",
				});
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

		const host = new AgyAcpHost({
			startTransport,
			schedule: clock.schedule,
			disableAccountWatch: true,
		});
		const tools = [
			{ name: "read", description: "Read", parameters: { type: "object", properties: {} } as never },
			{ name: "grep", description: "Grep", parameters: { type: "object", properties: {} } as never },
		];
		try {
			const m0 = userMsg("read and grep", 1);
			const turn1 = await runStep(host, { systemPrompt: "sys", messages: [m0], tools });
			const tc1 = turn1.content.find(b => b.type === "toolCall");
			if (!tc1 || tc1.type !== "toolCall") throw new Error("Expected first toolCall");
			expect(tc1.name).toBe("read");

			const tr1 = toolResultMsg(tc1.id, "read", [{ type: "text", text: "CONTENT_A" }], false, 3);
			const turn2 = await runStep(host, {
				systemPrompt: "sys",
				messages: [m0, turn1, tr1],
				tools,
			});
			expect(turn2.stopReason).toBe("toolUse");
			const tc2 = turn2.content.find(b => b.type === "toolCall");
			if (!tc2 || tc2.type !== "toolCall") throw new Error("Expected second toolCall");
			expect(tc2.name).toBe("grep");

			const tr2 = toolResultMsg(tc2.id, "grep", [{ type: "text", text: "MATCH_FOO" }], false, 5);
			const turn3 = await runStep(host, {
				systemPrompt: "sys",
				messages: [m0, turn1, tr1, turn2, tr2],
				tools,
			});
			expect(turn3.stopReason).toBe("stop");
			expect(settled).toEqual([
				{ name: "read", text: "CONTENT_A" },
				{ name: "grep", text: "MATCH_FOO" },
			]);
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
			const a1 = await runStep(host, { systemPrompt: "sys", messages: [m0] });
			expect(a1.stopReason).toBe("stop");
			const payload1 = (a1 as AssistantMessage & { providerPayload?: Record<string, unknown> })
				.providerPayload;
			expect(payload1?.type).toBe(PROVIDER_PAYLOAD_TYPE);
			expect(typeof payload1?.conversationId).toBe("string");

			// 5a. Restarted host resumes persisted conversationId directly via session/resume
			const m1Restart = userMsg("Resumed Turn 2 prompt", 2);
			const a2Restart = await runStep(restartedHost, {
				systemPrompt: "sys",
				messages: [m0, a1, m1Restart],
			});
			expect(a2Restart.stopReason).toBe("stop");
			expect(transports[1]?.loadSessionCalls.length).toBe(1);
			expect(transports[1]?.loadSessionCalls[0]?.sessionId).toBe(payload1?.conversationId);
			expect(JSON.stringify(transports[1]?.prompts[0]?.prompt)).toContain("Resumed Turn 2 prompt");

			const m1 = userMsg("Turn 2 prompt", 3);
			const a2 = await runStep(host, { systemPrompt: "sys", messages: [m0, a1, m1] });
			expect(a2.stopReason).toBe("stop");
			expect(transports[0]?.loadSessionCalls.length).toBe(0);

			// 5b. In-session rewind back to [m0, a1] must NOT dirty-resume the session that already ran Turn 2;
			// instead it starts a clean session with Turn 1 replayed in USER_INPUT (never in systemPrompt).
			const m1Branch = userMsg("Branched Turn 2 prompt", 5);
			const a2Branch = await runStep(host, { systemPrompt: "sys", messages: [m0, a1, m1Branch] });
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

	test("6. defers account switch during active turn, restarts transport on next turn, and refuses cross-account checkpoint", async () => {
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

		const { startTransport, transports } = createMockTransportFactory({
			async onPrompt(transport, call) {
				if (transport.index === 0) {
					// Simulate external account switch mid-turn!
					currentSub = "sub:acct-B";
					await monitor.probe();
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
			const m0 = userMsg("hello acct A", 1);
			const a1 = await runStep(host, { systemPrompt: "sys", messages: [m0] });
			// Turn 1 finished cleanly despite mid-turn account switch!
			expect(a1.stopReason).toBe("stop");
			expect(transports.length).toBe(1);

			// Turn 2 must restart transport under new account AND NOT load acct A's checkpoint!
			const m1 = userMsg("hello acct B", 3);
			const a2 = await runStep(host, { systemPrompt: "sys", messages: [m0, a1, m1] });
			expect(a2.stopReason).toBe("stop");
			expect(transports.length).toBe(2);
			expect(transports[0]?.closed).toBe(true);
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
				{ systemPrompt: "sys", messages: [userMsg("hi")] },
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
			const res = await runStep(crashHost, { systemPrompt: "sys", messages: [userMsg("crash me")] });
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
				{ systemPrompt: "sys", messages: [userMsg("abort me")] },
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

	test("8. overrides system prompt on toolChoice='none' handoff requests and falls back to fresh replay if session/load fails", async () => {
		const clock = new VirtualClock();

		const { startTransport, transports } = createMockTransportFactory({
			failLoadSession: true,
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
			// Handoff with toolChoice: "none" must replace coding-agent system prompt
			const m0 = userMsg("Work on feature", 1);
			const m1 = userMsg("Write a handoff document\n<output>\n## Goal\n</output>", 2);
			const handoffRes = await runStep(
				host,
				{
					systemPrompt: "Follow AGENTS.md. Always use tools.",
					messages: [m0, m1],
				},
				{ toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(handoffRes.stopReason).toBe("stop");
			expect(transports[0]?.newSessionCalls[0]?.systemPrompt).toContain("NEVER call tools");

			// Restarted host attempts session/resume on handoffRes's conversationId;
			// when resume fails, it restarts transport and succeeds via fresh USER_INPUT replay.
			const resumeRes = await runStep(restartedHost, {
				systemPrompt: "sys",
				messages: [m0, m1, handoffRes, userMsg("branch", 5)],
			});
			expect(resumeRes.stopReason).toBe("stop");
			expect(transports[1]?.loadSessionCalls.length).toBe(1);
			expect(transports.length).toBe(3);
			expect(transports[2]?.newSessionCalls[0]?.systemPrompt).toBe("sys");
			const fallbackPrompt = JSON.stringify(transports[2]?.prompts[0]?.prompt);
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
			const tr0 = toolResultMsg("tc-9", "read", "file contents here", false, 3);

			const res = await runStep(host, {
				systemPrompt: "sys",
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
			const a1 = await runStep(mainHost, { systemPrompt: "coding sys", messages: [u1] });
			expect(a1.stopReason).toBe("stop");
			expect(mainHost.conversationId).toBeDefined();

			// Ephemeral side-channel request (e.g. compaction:handoff / composer-prediction / recap)
			// carrying main session messages MUST NOT call session/resume on mainHost's conversationId!
			const handoffReq = userMsg("Write a handoff document\n<output>\n## Goal\n</output>", 2);
			const ephRes = await runStep(
				ephemeralHost,
				{ systemPrompt: "coding sys", messages: [u1, a1, handoffReq] },
				{ toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(ephRes.stopReason).toBe("stop");
			expect((ephRes as unknown as { providerPayload?: unknown }).providerPayload).toBeUndefined();
			expect(transports[1]?.loadSessionCalls.length).toBe(0);
			expect(transports[1]?.newSessionCalls.length).toBe(1);
			expect(transports[1]?.newSessionCalls[0]?.systemPrompt).not.toContain("Implement slice 2");
			expect(JSON.stringify(transports[1]?.prompts[0]?.prompt)).toContain("Implement slice 2");

			// Even a non-ephemeral host receiving toolChoice="none" MUST NOT session/resume an existing conversation
			const recapReq = userMsg("Recap this session", 3);
			const recapRes = await runStep(
				toolChoiceNoneHost,
				{ systemPrompt: "recap sys", messages: [u1, a1, recapReq] },
				{ toolChoice: "none" } as Parameters<AgyAcpHost["step"]>[2],
			);
			expect(recapRes.stopReason).toBe("stop");
			expect(transports[2]?.loadSessionCalls.length).toBe(0);
			expect(transports[2]?.newSessionCalls.length).toBe(1);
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
			{ systemPrompt: "Extract deltas", messages: [userMsg("use sqlite")], tools },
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
			const rlRes = await runStep(host1, { systemPrompt: "sys", messages: [userMsg("hi")] });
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
			const a1 = await runStep(host1, { systemPrompt: "sys-v1", messages: [u1, aCall, trOriginal] });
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
				systemPrompt: "sys-v2-updated-agents",
				messages: [u1, aCall, trSuperseded, a1, userMsg("after restart", 5)],
			});
			expect(a2.stopReason).toBe("stop");
			const restartTransport = transports[transports.length - 1]!;
			expect(restartTransport.loadSessionCalls.length).toBe(1);
			expect(restartTransport.loadSessionCalls[0]?.sessionId).toBe(payload!.conversationId);
			expect(restartTransport.loadSessionCalls[0]?.systemPrompt).toBe("sys-v2-updated-agents");
			expect(restartTransport.newSessionCalls.length).toBe(0);
		} finally {
			await host1.dispose();
			await host2.dispose();
		}
	});
});
