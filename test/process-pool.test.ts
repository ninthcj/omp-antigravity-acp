import { describe, expect, test } from "bun:test";
import type {
	Api,
	AssistantMessage,
	AssistantMessageEventStream,
	Context,
	Message,
	Model,
	SimpleStreamOptions,
} from "@oh-my-pi/pi-ai";
import { AgyAccountMonitor, type AgyAccountFingerprint } from "../src/account-switch.ts";
import type { AcpPromptResponse, AcpSessionInfo, AcpSessionUpdate } from "../src/acp-client.ts";
import { AgyAcpHost, ConversationTailTracker, type AcpClientLike } from "../src/host.ts";
import {
	IsolatedAgyAgentPool,
	type IsolatedLiveTransport,
} from "../src/isolated-agent.ts";
import {
	AgyProcessPool,
	type BackingProcess,
	type SpawnBackingProcessParams,
} from "../src/process-pool.ts";
import type { AcpPromptBlock } from "../src/reconcile.ts";
import { createAgyUsageProvider } from "../src/usage.ts";
import {
	AccountAvailability,
	detachedSpawnOption,
	killProcessTree,
	RateLimitError,
	type ScheduledTimer,
	type TimerScheduler,
} from "../src/utils.ts";

class VirtualClock {
	now = 0;
	#nextId = 1;
	readonly #timers = new Map<number, { fireAt: number; fn: () => void }>();

	readonly schedule: TimerScheduler = (ms, fn): ScheduledTimer => {
		const id = this.#nextId++;
		this.#timers.set(id, { fireAt: this.now + Math.max(0, ms), fn });
		return {
			cancel: () => {
				this.#timers.delete(id);
			},
		};
	};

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

class FakeStream {
	readonly events: Array<Record<string, unknown>> = [];
	finalMessage: AssistantMessage | undefined;

	push(event: Record<string, unknown>): void {
		this.events.push(event);
		if (event.type === "done") this.finalMessage = event.message as AssistantMessage;
		if (event.type === "error") this.finalMessage = event.error as AssistantMessage;
	}

	end(msg?: AssistantMessage): void {
		if (msg && !this.finalMessage) this.finalMessage = msg;
	}
}

const TEST_MODEL = {
	id: "gemini-4-neon",
	name: "Gemini 4 Neon",
	api: "antigravity-acp",
	provider: "antigravity-acp",
	baseUrl: "http://127.0.0.1",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65_536,
} as unknown as Model<Api>;

function userMessage(text: string): Message {
	return { role: "user", content: text, timestamp: Date.now() };
}

interface MockPromptRecord {
	sessionId: string;
	prompt: AcpPromptBlock[];
	resolve: (res: AcpPromptResponse) => void;
	reject: (err: Error) => void;
}

interface MockBackingRecord {
	readonly index: number;
	readonly params: SpawnBackingProcessParams;
	readonly newSessions: string[];
	readonly newSessionCwds: string[];
	readonly resumeSessions: string[];
	readonly forkSessions: Array<{ from: string; to: string }>;
	readonly closedSessions: string[];
	readonly cancelledSessions: string[];
	readonly configCalls: Array<{ sessionId: string; configId: string; value: string }>;
	readonly prompts: MockPromptRecord[];
	closed: boolean;
	emitUpdate(update: AcpSessionUpdate): void;
	invokeTool(name: string, args: Record<string, unknown>, conversationId?: string): ReturnType<SpawnBackingProcessParams["onCall"]>;
	waitForPrompt(sessionId: string): Promise<MockPromptRecord>;
}

function createMockProcessFactory() {
	const records: MockBackingRecord[] = [];
	let sessionCounter = 0;

	const spawnProcess = async (params: SpawnBackingProcessParams): Promise<BackingProcess> => {
		const index = records.length + 1;
		const closedDeferred = Promise.withResolvers<void>();
		const promptWaiters = new Map<string, Array<(rec: MockPromptRecord) => void>>();

		const record: MockBackingRecord = {
			index,
			params,
			newSessions: [],
			newSessionCwds: [],
			resumeSessions: [],
			forkSessions: [],
			closedSessions: [],
			cancelledSessions: [],
			configCalls: [],
			prompts: [],
			closed: false,
			emitUpdate: update => params.onUpdate(update),
			invokeTool: (name, args, cid) => params.onCall(name, args, cid),
			waitForPrompt: sessionId => {
				const existing = record.prompts.find(p => p.sessionId === sessionId);
				if (existing) return Promise.resolve(existing);
				return new Promise(resolve => {
					const list = promptWaiters.get(sessionId) ?? [];
					list.push(resolve);
					promptWaiters.set(sessionId, list);
				});
			},
		};
		records.push(record);

		const client: AcpClientLike = {
			initialize: async () => ({}),
			newSession: async (p): Promise<AcpSessionInfo> => {
				const sid = `conv-p${index}-s${++sessionCounter}`;
				record.newSessions.push(sid);
				record.newSessionCwds.push(p.cwd);
				return {
					sessionId: sid,
					configOptions: [{ id: "model", options: [{ value: "gemini-4-neon" }] }],
				};
			},
			resumeSession: async p => {
				record.resumeSessions.push(p.sessionId);
				return {
					sessionId: p.sessionId,
					configOptions: [{ id: "model", options: [{ value: "gemini-4-neon" }] }],
				};
			},
			loadSession: async p => {
				record.resumeSessions.push(p.sessionId);
				return {
					sessionId: p.sessionId,
					configOptions: [{ id: "model", options: [{ value: "gemini-4-neon" }] }],
				};
			},
			forkSession: async p => {
				const sid = `fork-p${index}-s${++sessionCounter}`;
				record.forkSessions.push({ from: p.sessionId, to: sid });
				return {
					sessionId: sid,
					configOptions: [{ id: "model", options: [{ value: "gemini-4-neon" }] }],
				};
			},
			closeSession: async p => {
				record.closedSessions.push(p.sessionId);
			},
			setConfigOption: async p => {
				record.configCalls.push(p);
				return {};
			},
			prompt: p => {
				const deferred = Promise.withResolvers<AcpPromptResponse>();
				const rec: MockPromptRecord = {
					sessionId: p.sessionId,
					prompt: p.prompt,
					resolve: deferred.resolve,
					reject: deferred.reject,
				};
				record.prompts.push(rec);
				const waiters = promptWaiters.get(p.sessionId);
				if (waiters) {
					promptWaiters.delete(p.sessionId);
					for (const w of waiters) w(rec);
				}
				return deferred.promise;
			},
			cancel: async p => {
				record.cancelledSessions.push(p.sessionId);
			},
			close: () => {
				record.closed = true;
				closedDeferred.resolve();
			},
		};

		return {
			client,
			mcpServers: [],
			additionalDirectories: [],
			closed: closedDeferred.promise,
			close: () => {
				record.closed = true;
				closedDeferred.resolve();
			},
		};
	};

	return { records, spawnProcess };
}

test("last cancelled startup waits for the backing process to exit even when it finishes the handshake late", async () => {
	const spawn = createMockProcessFactory();
	const started = Promise.withResolvers<void>(), handshake = Promise.withResolvers<void>();
	const closing = Promise.withResolvers<void>(), exited = Promise.withResolvers<void>();
	const pool = new AgyProcessPool({ disableAccountWatch: true, spawnProcess: async params => {
		const backing = await spawn.spawnProcess(params);
		started.resolve(); await handshake.promise;
		return { ...backing, closed: exited.promise, close() { backing.close(); closing.resolve(); } };
	} });
	const controller = new AbortController();
	try {
		const result = pool.acquire({ binary: "fixture", geminiDir: "/tmp", cwd: "/tmp", tools: [], signal: controller.signal, onCall: async () => ({content:[]}), onUpdate() {}, onDisconnect() {} });
		let finished = false;
		const rejected = result.catch(error => { finished = true; return error; });
		await started.promise; controller.abort(); handshake.resolve(); await closing.promise;
		expect(finished).toBe(false);
		exited.resolve(); expect((await rejected).name).toBe("AbortError");
		expect(pool.activeProcessCount).toBe(0);
	} finally { handshake.resolve(); exited.resolve(); pool.dispose(); }
});

describe("AgyProcessPool multiplexing and isolation", () => {
	test("multiplexes session/fork onto the SAME pooled process without disturbing the parent session route", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			disableAccountWatch: true,
		});
		const starter = pool.createTransportStarter();
		const tracker = new ConversationTailTracker();

		const mainHost = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
		});
		const sideHost = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
			conversationTailTracker: tracker,
			ephemeral: true,
		});

		try {
			const tools: Context["tools"] = [
				{
					name: "read",
					description: "Read file",
					parameters: { type: "object", properties: { path: { type: "string" } } } as never,
				},
			];

			// Turn 1 on mainHost spawns ONE pooled process
			const u1 = userMessage("Remember secret=ORCHID");
			const sMain1 = new FakeStream();
			const rMain1 = mainHost.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [u1], tools },
				{ cwd: "/tmp", sessionId: "omp-main" } as never,
				sMain1 as unknown as AssistantMessageEventStream,
			);
			while (records.length === 0 || records[0]!.prompts.length < 1) await Bun.sleep(5);
			const mainSid = records[0]!.newSessions[0]!;
			records[0]!.emitUpdate({
				sessionId: mainSid,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Noted." } },
			});
			records[0]!.prompts[0]!.resolve({ stopReason: "end_turn" });
			await rMain1;
			expect(sMain1.finalMessage?.stopReason).toBe("stop");
			expect(records).toHaveLength(1);

			// Ephemeral sideHost shares the EXACT SAME backing process and calls session/fork(mainSid)
			const sSide = new FakeStream();
			const rSide = sideHost.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [u1, sMain1.finalMessage!, userMessage("What is secret?")], tools },
				{ cwd: "/tmp", sessionId: "omp-main:side:42", parentSessionId: "omp-main" } as never,
				sSide as unknown as AssistantMessageEventStream,
			);
			while (records[0]!.prompts.length < 2) await Bun.sleep(5);
			expect(records).toHaveLength(1);
			expect(records[0]!.forkSessions).toHaveLength(1);
			const forkSid = records[0]!.forkSessions[0]!.to;
			expect(records[0]!.forkSessions[0]!.from).toBe(mainSid);
			expect(forkSid).not.toBe(mainSid);

			// Updates for forkSid route exclusively to sideHost
			records[0]!.emitUpdate({
				sessionId: forkSid,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ORCHID" } },
			});
			records[0]!.prompts[1]!.resolve({ stopReason: "end_turn" });
			await rSide;
			expect(sSide.finalMessage?.stopReason).toBe("stop");
			expect(
				sSide.finalMessage?.content.find(b => b.type === "text" && b.text.includes("ORCHID")),
			).toBeDefined();
			expect((sSide.finalMessage as unknown as { providerPayload?: unknown })?.providerPayload).toBeUndefined();

			// Closing sideHost closes ONLY forkSid, NEVER mainSid!
			await sideHost.dispose();
			expect(records[0]!.closedSessions).toContain(forkSid);
			expect(records[0]!.closedSessions).not.toContain(mainSid);
			expect(records[0]!.closed).toBe(false);

			// MainHost Turn 2 continues cleanly on mainSid on the SAME process!
			const sMain2 = new FakeStream();
			const rMain2 = mainHost.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [u1, sMain1.finalMessage!, userMessage("Turn 2")], tools },
				{ cwd: "/tmp", sessionId: "omp-main" } as never,
				sMain2 as unknown as AssistantMessageEventStream,
			);
			while (records[0]!.prompts.length < 3) await Bun.sleep(5);
			expect(records[0]!.prompts[2]!.sessionId).toBe(mainSid);
			records[0]!.emitUpdate({
				sessionId: mainSid,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Turn 2 OK" } },
			});
			records[0]!.prompts[2]!.resolve({ stopReason: "end_turn" });
			await rMain2;
			expect(sMain2.finalMessage?.stopReason).toBe("stop");
		} finally {
			await Promise.all([mainHost.dispose(), sideHost.dispose()]);
			pool.dispose();
		}
	});

	test("multiplexes concurrent hosts with identical toolsKey onto ONE process and routes MCP calls by conversationId", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			disableAccountWatch: true,
			idleStopMs: 60_000,
		});
		const starter = pool.createTransportStarter();

		const hostA = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
			requireToolAnnouncement: false,
		});
		const hostB = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
			requireToolAnnouncement: false,
		});

		const sharedTools = [
			{
				name: "echo_tool",
				description: "Echo input",
				parameters: { type: "object", properties: { tag: { type: "string" } } } as never,
			},
		];
		const ctxA: Context = { systemPrompt: ["Agent A"], messages: [userMessage("call A")], tools: sharedTools };
		const ctxB: Context = { systemPrompt: ["Agent B"], messages: [userMessage("call B")], tools: sharedTools };

		const streamA = new FakeStream();
		const streamB = new FakeStream();

		// Launch BOTH hosts simultaneously -> single-flight spawn must create only 1 backing process!
		const stepA = hostA.step(TEST_MODEL, ctxA, { cwd: "/tmp" } as never, streamA as unknown as AssistantMessageEventStream);
		const stepB = hostB.step(TEST_MODEL, ctxB, { cwd: "/tmp" } as never, streamB as unknown as AssistantMessageEventStream);

		// Wait for both prompts to land on process #1
		while (records.length === 0 || records[0]!.prompts.length < 2) {
			await Bun.sleep(5);
		}
		expect(records).toHaveLength(1);
		const proc = records[0]!;
		const sidA = proc.prompts[0]!.sessionId;
		const sidB = proc.prompts[1]!.sessionId;
		expect(sidA).not.toBe(sidB);

		// Route MCP tool calls concurrently to each host by conversationId
		const callA = proc.invokeTool("echo_tool", { tag: "from-A" }, sidA);
		const callB = proc.invokeTool("echo_tool", { tag: "from-B" }, sidB);

		await Promise.all([stepA, stepB]);

		expect(streamA.finalMessage?.stopReason).toBe("toolUse");
		expect(streamB.finalMessage?.stopReason).toBe("toolUse");
		const tcA = streamA.finalMessage?.content.find(c => c.type === "toolCall");
		const tcB = streamB.finalMessage?.content.find(c => c.type === "toolCall");
		expect((tcA as { arguments?: Record<string, unknown> })?.arguments).toEqual({ tag: "from-A" });
		expect((tcB as { arguments?: Record<string, unknown> })?.arguments).toEqual({ tag: "from-B" });

		await Promise.all([hostA.dispose(), hostB.dispose()]);
		await Promise.all([callA, callB]);
		pool.dispose();
	});

	test("isolates distinct toolsKeys onto separate backing processes (no cross-session MCP leakage)", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			disableAccountWatch: true,
		});
		const starter = pool.createTransportStarter();

		const readOnlyHost = new AgyAcpHost({ startTransport: starter, disableAccountWatch: true });
		const writeHost = new AgyAcpHost({ startTransport: starter, disableAccountWatch: true });

		const readCtx: Context = {
			systemPrompt: ["Scout"],
			messages: [userMessage("hi")],
			tools: [{ name: "read", description: "Read", parameters: { type: "object", properties: {} } as never }],
		};
		const writeCtx: Context = {
			systemPrompt: ["Main"],
			messages: [userMessage("hi")],
			tools: [
				{ name: "read", description: "Read", parameters: { type: "object", properties: {} } as never },
				{ name: "bash", description: "Bash", parameters: { type: "object", properties: {} } as never },
			],
		};

		const s1 = new FakeStream();
		const s2 = new FakeStream();
		const p1 = readOnlyHost.step(TEST_MODEL, readCtx, { cwd: "/tmp" } as never, s1 as unknown as AssistantMessageEventStream);
		const p2 = writeHost.step(TEST_MODEL, writeCtx, { cwd: "/tmp" } as never, s2 as unknown as AssistantMessageEventStream);

		while (records.length < 2 || records[0]!.prompts.length === 0 || records[1]!.prompts.length === 0) {
			await Bun.sleep(5);
		}
		expect(records).toHaveLength(2);

		for (const rec of records) {
			const prompt = rec.prompts[0]!;
			rec.emitUpdate({
				sessionId: prompt.sessionId,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
			});
			prompt.resolve({ stopReason: "end_turn" });
		}
		await Promise.all([p1, p2]);
		await Promise.all([readOnlyHost.dispose(), writeHost.dispose()]);
		pool.dispose();
	});

	test("revives an idle subagent via session/resume on the existing shared process without spawning a second process", async () => {
		const clock = new VirtualClock();
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			disableAccountWatch: true,
			idleStopMs: 300_000,
			schedule: clock.schedule,
		});
		const starter = pool.createTransportStarter();

		const subHost1 = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
			idleStopMs: 60_000,
			schedule: clock.schedule,
		});
		const msg1 = userMessage("first subagent task");
		const s1 = new FakeStream();
		const run1 = subHost1.step(TEST_MODEL, { systemPrompt: ["Sub"], messages: [msg1] }, { cwd: "/tmp" } as never, s1 as unknown as AssistantMessageEventStream);
		while (records.length === 0 || records[0]!.prompts.length === 0) await Bun.sleep(5);
		const sid1 = records[0]!.prompts[0]!.sessionId;
		records[0]!.emitUpdate({
			sessionId: sid1,
			update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "done 1" } },
		});
		records[0]!.prompts[0]!.resolve({ stopReason: "end_turn" });
		await run1;

		// Subagent goes idle and releases its lease after 60s, but pool stays warm (300s idle)
		clock.advance(60_000);
		expect(records[0]!.closed).toBe(false);
		expect(records[0]!.closedSessions).toContain(sid1);

		// Revive subagent in a brand-new AgyAcpHost carrying the saved assistant providerPayload
		const subHost2 = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
			schedule: clock.schedule,
		});
		const s2 = new FakeStream();
		const run2 = subHost2.step(
			TEST_MODEL,
			{ systemPrompt: ["Sub"], messages: [msg1, s1.finalMessage!, userMessage("follow up")] },
			{ cwd: "/tmp" } as never,
			s2 as unknown as AssistantMessageEventStream,
		);
		while (records[0]!.prompts.length < 2) await Bun.sleep(5);
		expect(records).toHaveLength(1); // Still ONE backing process!
		expect(records[0]!.resumeSessions).toEqual([sid1]);

		records[0]!.emitUpdate({
			sessionId: sid1,
			update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "done 2" } },
		});
		records[0]!.prompts[1]!.resolve({ stopReason: "end_turn" });
		await run2;

		await Promise.all([subHost1.dispose(), subHost2.dispose()]);
		// Pool reaps idle backing process after pool idleStopMs
		clock.advance(300_000);
		expect(records[0]!.closed).toBe(true);
		pool.dispose();
	});
});

describe("request-local refusals and shared process retirement", () => {
	test("a 429 leaves both the committed session prefix and streaming sibling on their original process", async () => {
		const currentFp: AgyAccountFingerprint = { id: "acct-1", email: "one@example.com" };
		let probeCalls = 0;
		const monitor = new AgyAccountMonitor({
			disableFsWatch: true,
			keyringPollMs: 0,
			readFingerprint: async () => {
				probeCalls++;
				return currentFp;
			},
		});
		await monitor.probe();

		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			accountMonitor: monitor,
		});
		const starter = pool.createTransportStarter();

		const hostA = new AgyAcpHost({ startTransport: starter, accountMonitor: monitor });
		const hostB = new AgyAcpHost({ startTransport: starter, accountMonitor: monitor });

		// Turn 1 on hostA succeeds so hostA has a resumable providerPayload conversationId
		const u1 = userMessage("hello A");
		const sA1 = new FakeStream();
		const rA1 = hostA.step(TEST_MODEL, { systemPrompt: ["S"], messages: [u1] }, { cwd: "/tmp" } as never, sA1 as unknown as AssistantMessageEventStream);
		while (records.length === 0 || records[0]!.prompts.length < 1) await Bun.sleep(5);
		const sidA = records[0]!.prompts[0]!.sessionId;
		records[0]!.emitUpdate({
			sessionId: sidA,
			update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "hi A" } },
		});
		records[0]!.prompts[0]!.resolve({ stopReason: "end_turn" });
		await rA1;

		// Turn 2: hostA and hostB run concurrently on Process #1
		const uA2 = userMessage("next A");
		const sA2 = new FakeStream();
		const sB1 = new FakeStream();
		const rA2 = hostA.step(
			TEST_MODEL,
			{ systemPrompt: ["S"], messages: [u1, sA1.finalMessage!, uA2] },
			{ cwd: "/tmp" } as never,
			sA2 as unknown as AssistantMessageEventStream,
		);
		const rB1 = hostB.step(
			TEST_MODEL,
			{ systemPrompt: ["S"], messages: [userMessage("hello B")] },
			{ cwd: "/tmp" } as never,
			sB1 as unknown as AssistantMessageEventStream,
		);
		while (records[0]!.prompts.length < 3) await Bun.sleep(5);
		expect(records).toHaveLength(1);
		const promptA2 = records[0]!.prompts[1]!;
		const promptB1 = records[0]!.prompts[2]!;

		// hostA hits live 429 API error while hostB is still streaming!
		const baselineProbes = probeCalls;
		records[0]!.emitUpdate({
			sessionId: promptA2.sessionId,
			update: {
				sessionUpdate: "agent_message_chunk",
				content: { type: "text", text: "⚠️ API error (attempt 1): RESOURCE_EXHAUSTED code 429" },
			},
		});
		promptA2.resolve({ stopReason: "cancelled" });
		await rA2;

		expect(sA2.finalMessage?.stopReason).toBe("error");
		expect(sA2.finalMessage?.errorMessage).toContain("429");
		expect(probeCalls).toBe(baselineProbes);
		expect(records[0]!.closed).toBe(false);
		expect(records[0]!.prompts).toHaveLength(3);
		expect(pool.activeProcessCount).toBe(1);
		expect(pool.retiringProcessCount).toBe(0);

		// Only OMP may decide when to retry. The bridge sends just the outstanding input.
		const sA3 = new FakeStream();
		const rA3 = hostA.step(
			TEST_MODEL,
			{ systemPrompt: ["S"], messages: [u1, sA1.finalMessage!, uA2] },
			{ cwd: "/tmp" } as never,
			sA3 as unknown as AssistantMessageEventStream,
		);
		while (records[0]!.prompts.length < 4 && records.length === 1) await Bun.sleep(5);
		expect(records).toHaveLength(1);
		expect(records[0]!.resumeSessions).toHaveLength(0);
		expect(records[0]!.newSessions).toHaveLength(2);
		const promptA3 = records[0]!.prompts[3]!;
		expect(promptA3.sessionId).toBe(sidA);
		expect(promptA3.prompt).toEqual([{ type: "text", text: "next A" }]);

		records[0]!.emitUpdate({
			sessionId: promptB1.sessionId,
			update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "B finished cleanly" } },
		});
		promptB1.resolve({ stopReason: "end_turn" });
		await rB1;
		expect(sB1.finalMessage?.stopReason).toBe("stop");
		expect(records[0]!.closed).toBe(false);
		expect(pool.retiringProcessCount).toBe(0);

		records[0]!.emitUpdate({
			sessionId: promptA3.sessionId,
			update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "recovered A" } },
		});
		promptA3.resolve({ stopReason: "end_turn" });
		await rA3;
		expect(sA3.finalMessage?.stopReason).toBe("stop");

		await Promise.all([hostA.dispose(), hostB.dispose()]);
		pool.dispose();
		monitor.dispose();
	});

	test("refused reattachments do not drop the existing session's update and MCP routes", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			disableAccountWatch: true,
			async spawnProcess(params) {
				const backing = await spawnProcess(params);
				const refused = async () => { throw new Error("429: retry later"); };
				backing.client.resumeSession = refused;
				backing.client.loadSession = refused;
				return backing;
			},
		});
		try {
			const calls: string[] = [];
			const transport = await pool.acquire({
				geminiDir: "/tmp/fake", binary: "agy", cwd: "/project", tools: [], signal: new AbortController().signal,
				onUpdate: event => calls.push(event.sessionId), onDisconnect: () => {},
				onCall: async name => { calls.push(name); return { content: [] }; },
			});
			const { sessionId } = await transport.client.newSession({ cwd: "/project" });
			for (const method of ["resumeSession", "loadSession"] as const) {
				await expect(transport.client[method]!({ cwd: "/project", sessionId, systemPrompt: "changed" })).rejects.toThrow("429");
				records[0]!.emitUpdate({ sessionId, update: { sessionUpdate: "agent_message_chunk" } });
				await records[0]!.invokeTool("read", {}, sessionId);
			}
			expect(calls).toEqual([sessionId, "read", sessionId, "read"]);
			transport.close();
		} finally {
			pool.dispose();
		}
	});

	test("exclusive routes reject competing attaches and close late creations", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({ spawnProcess, disableAccountWatch: true });
		const acquire = () => pool.acquire({ binary: "fixture", geminiDir: "/tmp", cwd: "/tmp", tools: [],
			signal: new AbortController().signal, onUpdate() {}, onDisconnect() {}, onCall: async () => ({ content: [] }) });
		try {
			const a = await acquire(), b = await acquire();
			const { sessionId } = await a.client.newSession({ cwd: "/tmp" });
			await expect(b.client.resumeSession!({ sessionId, cwd: "/tmp" })).rejects.toThrow("already in use");
			await b.client.cancel({ sessionId });
			await b.client.closeSession({ sessionId });
			const late = b.client.newSession({ cwd: "/tmp" });
			b.close();
			await expect(late).rejects.toThrow("lease closed");
			expect(records[0]!.resumeSessions).toEqual([]);
			expect(records[0]!.cancelledSessions).toEqual([]);
			expect(records[0]!.closedSessions).toEqual([records[0]!.newSessions[1]!]);
			a.close();
		} finally { pool.dispose(); }
	});

	test("an unrelated 429 never detaches a tool waiting for OMP or replays its result", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({ spawnProcess, disableAccountWatch: true });
		const options = { startTransport: pool.createTransportStarter(), disableAccountWatch: true, requireToolAnnouncement: false };
		const working = new AgyAcpHost(options);
		const limited = new AgyAcpHost(options);
		const tools = [{ name: "read", description: "read", parameters: { type: "object" } as never }];
		const ask = userMessage("read a file");
		const step = (host: AgyAcpHost, messages: Message[], out: FakeStream) => host.step(
			TEST_MODEL, { messages, tools }, undefined, out as unknown as AssistantMessageEventStream,
		);
		try {
			const output = new FakeStream();
			const pending = step(working, [ask], output);
			while (!records[0]?.prompts.length) await Bun.sleep(5);
			const process = records[0]!;
			const first = process.prompts[0]!;
			const mcp = process.invokeTool("read", {}, first.sessionId);
			await pending;
			const tool = output.finalMessage!.content.find(block => block.type === "toolCall")!;
			const err = new FakeStream();
			const other = step(limited, [userMessage("other")], err);
			while (process.prompts.length < 2) await Bun.sleep(5);
			process.prompts[1]!.reject(Object.assign(new Error("rejected"), { data: { status: 429 } }));
			await other;
			expect(err.finalMessage?.stopReason).toBe("error");
			expect(working.pendingToolIds).toEqual([tool.id]);
			const done = new FakeStream();
			const continuation = step(working, [ask, output.finalMessage!, {
				role: "toolResult", toolName: "read", toolCallId: tool.id, timestamp: 2,
				content: [{ type: "text", text: "result" }], isError: false,
			}], done);
			expect((await mcp).content).toEqual([{ type: "text", text: "result" }]);
			process.emitUpdate({ sessionId: first.sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } } });
			first.resolve({ stopReason: "end_turn" });
			await continuation;
			expect(done.finalMessage?.stopReason).toBe("stop");
			expect(process.prompts).toHaveLength(2);
			expect(records).toHaveLength(1);
		} finally {
			await Promise.all([working.dispose(), limited.dispose()]);
			pool.dispose();
		}
	});

	test("idle sibling host releases its lease immediately when backing process retires", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			disableAccountWatch: true,
		});
		const starter = pool.createTransportStarter();

		const idleSibling = new AgyAcpHost({ startTransport: starter, disableAccountWatch: true });
		const s1 = new FakeStream();
		const r1 = idleSibling.step(
			TEST_MODEL,
			{ systemPrompt: ["S"], messages: [userMessage("hi")] },
			{ cwd: "/tmp" } as never,
			s1 as unknown as AssistantMessageEventStream,
		);
		while (records.length === 0 || records[0]!.prompts.length < 1) await Bun.sleep(5);
		records[0]!.emitUpdate({
			sessionId: records[0]!.prompts[0]!.sessionId,
			update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
		});
		records[0]!.prompts[0]!.resolve({ stopReason: "end_turn" });
		await r1;
		expect(records[0]!.closed).toBe(false);

		// Graceful retire while idleSibling is parked between turns -> releases immediately
		pool.retireAll();
		expect(records[0]!.closed).toBe(true);
		expect(pool.activeProcessCount).toBe(0);
		expect(pool.retiringProcessCount).toBe(0);

		await idleSibling.dispose();
		pool.dispose();
	});

	test("account switch force-kills EVEN busy and parked-on-tool pooled processes immediately (zero old-account survivors)", async () => {
		let fp: AgyAccountFingerprint = { id: "acct-A", email: "a@example.com" };
		const monitor = new AgyAccountMonitor({
			disableFsWatch: true,
			keyringPollMs: 0,
			readFingerprint: async () => fp,
		});
		await monitor.probe();

		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			accountMonitor: monitor,
		});
		const starter = pool.createTransportStarter();

		const busyHost = new AgyAcpHost({
			startTransport: starter,
			accountMonitor: monitor,
			requireToolAnnouncement: false,
		});
		const parkedHost = new AgyAcpHost({
			startTransport: starter,
			accountMonitor: monitor,
			requireToolAnnouncement: false,
		});

		const tools = [
			{
				name: "long_tool",
				description: "Long tool",
				parameters: { type: "object", properties: {} } as never,
			},
		];

		// parkedHost yields a toolCall and sits parked waiting for OMP to finish executing the tool
		const sParked = new FakeStream();
		const pParked = parkedHost.step(
			TEST_MODEL,
			{ systemPrompt: ["P"], messages: [userMessage("run tool")], tools },
			{ cwd: "/tmp" } as never,
			sParked as unknown as AssistantMessageEventStream,
		);
		while (records.length === 0 || records[0]!.prompts.length < 1) await Bun.sleep(5);
		const parkedSid = records[0]!.prompts[0]!.sessionId;
		const mcpCall = records[0]!.invokeTool("long_tool", {}, parkedSid);
		await pParked;
		expect(sParked.finalMessage?.stopReason).toBe("toolUse");

		// busyHost is actively mid-stream on the SAME backing process #1
		const sBusy = new FakeStream();
		const pBusy = busyHost.step(
			TEST_MODEL,
			{ systemPrompt: ["B"], messages: [userMessage("stream")], tools },
			{ cwd: "/tmp" } as never,
			sBusy as unknown as AssistantMessageEventStream,
		);
		while (records[0]!.prompts.length < 2) await Bun.sleep(5);
		expect(records).toHaveLength(1);
		expect(records[0]!.closed).toBe(false);

		// External account switch happens while one host is busy and another is parked on a tool!
		fp = { id: "acct-B", email: "b@example.com" };
		await monitor.probe();

		// ZERO surviving old-account processes: Process #1 MUST be killed immediately!
		expect(records[0]!.closed).toBe(true);
		expect(pool.activeProcessCount).toBe(0);
		expect(pool.retiringProcessCount).toBe(0);

		await pBusy;
		await mcpCall;
		expect(sBusy.finalMessage?.stopReason).toBe("error");
		expect(sBusy.finalMessage?.errorMessage).toContain("connection reset");

		// Next turn on parkedHost (delivering toolResult) spawns Process #2 cleanly under new account!
		const sParkedNext = new FakeStream();
		const toolCallBlock = sParked.finalMessage!.content.find(c => c.type === "toolCall") as { id: string; name: string };
		const pParkedNext = parkedHost.step(
			TEST_MODEL,
			{
				systemPrompt: ["P"],
				messages: [
					userMessage("run tool"),
					sParked.finalMessage!,
					{
						role: "toolResult",
						toolCallId: toolCallBlock.id,
						toolName: toolCallBlock.name,
						content: [{ type: "text", text: "tool done" }],
						isError: false,
						timestamp: Date.now(),
					} as Message,
				],
				tools,
			},
			{ cwd: "/tmp" } as never,
			sParkedNext as unknown as AssistantMessageEventStream,
		);
		while (records.length < 2 || records[1]!.prompts.length < 1) await Bun.sleep(5);
		expect(records).toHaveLength(2);
		expect(records[1]!.resumeSessions).toHaveLength(0);
		const p2 = records[1]!.prompts[0]!;
		records[1]!.emitUpdate({
			sessionId: p2.sessionId,
			update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "finished on acct B" } },
		});
		p2.resolve({ stopReason: "end_turn" });
		await pParkedNext;
		expect(sParkedNext.finalMessage?.stopReason).toBe("stop");

		await Promise.all([busyHost.dispose(), parkedHost.dispose()]);
		pool.dispose();
		monitor.dispose();
	});
});

describe("IsolatedAgyAgentPool account-switch and 429/quota hardening", () => {
	function createFakeIsolatedTransportFactory(
		onPrompt: (
			sessionId: string,
			emit: (ev: AcpSessionUpdate) => void,
			promptText: string,
			transportIndex: number,
		) => Promise<AcpPromptResponse>,
		configOptions: AcpSessionInfo["configOptions"] = [],
		setConfigOption: IsolatedLiveTransport["client"]["setConfigOption"] = async () => ({}),
	) {
		const closedSessions: string[] = [];
		const transports: Array<{ index: number; killed: boolean; closed: boolean; cancelled: string[] }> = [];
		const spawnTransport = async (): Promise<IsolatedLiveTransport> => {
			const index = transports.length + 1;
			const state = { index, killed: false, closed: false, cancelled: [] as string[] };
			transports.push(state);
			let handler: ((ev: AcpSessionUpdate) => void) | undefined;
			const closeDeferred = Promise.withResolvers<Error>();
			let sidCounter = 0;

			return {
				client: {
					get closed() {
						return state.closed;
					},
					initialize: async () => ({ protocolVersion: 1, agentCapabilities: {} }),
					newSession: async () => ({ sessionId: `iso-t${index}-s${++sidCounter}`, configOptions }),
					setConfigOption,
					prompt: async p => {
						const text = String((p.prompt[0] as { text?: string })?.text ?? "");
						return onPrompt(p.sessionId, ev => handler?.(ev), text, index);
					},
					cancel: async p => {
						state.cancelled.push(p.sessionId);
					},
					closeSession: async p => {
						closedSessions.push(p.sessionId);
					},
					close: () => {
						state.closed = true;
						closeDeferred.resolve(new Error("closed"));
					},
				},
				kill: () => {
					state.killed = true;
					state.closed = true;
				},
				setUpdateHandler: h => {
					handler = h;
				},
				onClosePromise: closeDeferred.promise,
			};
		};
		return { transports, spawnTransport, closedSessions };
	}

	test("isolated inference and quota polling share the same local account observation", async () => {
		const accountAvailability = new AccountAvailability();
		const readFingerprint = async () => ({ id: "test-account" });
		const monitor = new AgyAccountMonitor({ disableFsWatch: true, keyringPollMs: 0, readFingerprint });
		const { transports, spawnTransport } = createFakeIsolatedTransportFactory(async () => {
			throw new Error("This service has been disabled in this account");
		});
		let commands = 0;
		const usage = createAgyUsageProvider({ accountAvailability, readAccountFingerprint: readFingerprint, runCommand: async () => {
			commands++;
			return { exitCode: 1, stdout: "", stderr: "" };
		} });
		const pool = new IsolatedAgyAgentPool({ name: "test", description: "test", tools: [] }, { accountMonitor: monitor, accountAvailability, spawnTransport });
		try {
			await expect(pool.runTurn({ promptText: "first" })).rejects.toThrow("disabled");
			await expect(pool.runTurn({ promptText: "second" })).rejects.toThrow("Request not sent");
			expect(transports).toHaveLength(1);
			await usage.fetchUsage({ provider: "antigravity-acp", credential: { type: "api_key", apiKey: "external" } }, { fetch });
			expect(commands).toBe(0);
		} finally {
			pool.dispose();
			monitor.dispose();
		}
	});

	test("force-kills warm and busy transports immediately on account switch (zero old-account survivors)", async () => {
		let fp: AgyAccountFingerprint = { id: "acct-1", email: "a@example.com" };
		const monitor = new AgyAccountMonitor({
			disableFsWatch: true,
			keyringPollMs: 0,
			readFingerprint: async () => fp,
		});
		await monitor.probe();

		const holdTurn2 = Promise.withResolvers<void>();
		const { transports, spawnTransport } = createFakeIsolatedTransportFactory(
			async (sid, emit, promptText) => {
				if (promptText === "hold") await holdTurn2.promise;
				emit({
					sessionId: sid,
					update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: `reply:${promptText}` } },
				});
				return { stopReason: "end_turn" };
			},
		);

		const pool = new IsolatedAgyAgentPool(
			{ name: "test-iso", description: "test", tools: ["search_web"] },
			{ accountMonitor: monitor, spawnTransport, idleStopMs: 60_000 },
		);

		// Turn 1 warms transport #1
		const r1 = await pool.runTurn({ promptText: "t1" });
		expect(r1.text).toBe("reply:t1");
		expect(transports).toHaveLength(1);
		expect(transports[0]!.killed).toBe(false);

		// Switch account while IDLE -> transport #1 must be killed immediately
		fp = { id: "acct-2", email: "b@example.com" };
		await monitor.probe();
		expect(transports[0]!.killed).toBe(true);

		// Turn 2 spawns transport #2 and holds mid-flight
		const r2Promise = pool.runTurn({ promptText: "hold" });
		while (transports.length < 2) await Bun.sleep(5);

		// Switch account while BUSY -> transport #2 MUST ALSO be killed immediately (zero old-account survivors!)
		fp = { id: "acct-3", email: "c@example.com" };
		await monitor.probe();
		expect(transports[1]!.killed).toBe(true);

		holdTurn2.resolve();
		await r2Promise.catch(() => undefined);

		// Turn 3 spawns fresh transport #3 under acct-3
		const r3 = await pool.runTurn({ promptText: "t3" });
		expect(r3.text).toBe("reply:t3");
		expect(transports).toHaveLength(3);

		pool.dispose();
		monitor.dispose();
	});

	test("quota bursts close sessions without extra probes or respawns; account switches still retire the transport", async () => {
		let probeCalls = 0;
		let account = "acct-1";
		const monitor = new AgyAccountMonitor({
			disableFsWatch: true,
			keyringPollMs: 0,
			readFingerprint: async () => {
				probeCalls++;
				return { id: account };
			},
		});

		const { transports, spawnTransport, closedSessions } = createFakeIsolatedTransportFactory(
			async (sid, emit, promptText) => {
				if (promptText === "stream-429") {
					emit({
						sessionId: sid,
						update: {
							sessionUpdate: "agent_message_chunk",
							content: { type: "text", text: "⚠️ API error (attempt 1): RESOURCE_EXHAUSTED code 429" },
						},
					});
					return { stopReason: "cancelled" };
				}
				if (promptText === "trailing-quota") {
					emit({
						sessionId: sid,
						update: {
							sessionUpdate: "agent_message_chunk",
							content: { type: "text", text: "⚠️ Quota reached for this model" },
						},
					});
					return { stopReason: "end_turn" };
				}
				emit({
					sessionId: sid,
					update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
				});
				return { stopReason: "end_turn" };
			},
		);

		const pool = new IsolatedAgyAgentPool(
			{ name: "test-iso-err", description: "test", tools: ["search_web"] },
			{ accountMonitor: monitor, spawnTransport, idleStopMs: 60_000 },
		);

		try {
			await monitor.probe();
			const probesBefore = probeCalls;
			await expect(pool.runTurn({ promptText: "stream-429" })).rejects.toBeInstanceOf(RateLimitError);
			await expect(pool.runTurn({ promptText: "trailing-quota" })).rejects.toBeInstanceOf(RateLimitError);
			expect(probeCalls - probesBefore).toBe(2); // One account check per acquire, none on refusal.
			expect(transports[0]!.cancelled).toEqual(["iso-t1-s1"]);
			expect(closedSessions).toEqual(["iso-t1-s1", "iso-t1-s2"]);
			expect((await pool.runTurn({ promptText: "good" })).text).toBe("ok");
			expect(transports).toHaveLength(1);
			expect(transports[0]!.killed).toBe(false);

			account = "acct-2";
			expect((await pool.runTurn({ promptText: "next" })).sessionId).toBe("iso-t2-s1");
			expect(transports[0]!.killed).toBe(true);
		} finally {
			pool.dispose();
			monitor.dispose();
		}
	});

	for (const stopReason of ["refusal", "max_turn_requests", "cancelled"] as const) {
		test(`isolated ${stopReason} must not be reported as a completed result`, async () => {
			const { spawnTransport } = createFakeIsolatedTransportFactory(async () => ({ stopReason }));
			const pool = new IsolatedAgyAgentPool({ name: "isolated", description: "test", tools: [] }, { disableAccountWatch: true, spawnTransport });
			try { await expect(pool.runTurn({ promptText: "test" })).rejects.toThrow(stopReason); }
			finally { pool.dispose(); }
		});
	}

	test("cancelling an isolated tool before configuration completes prevents its model prompt", async () => {
		const controller = new AbortController();
		const started = Promise.withResolvers<void>();
		const pending = Promise.withResolvers<{}>();
		const prompts: string[] = [];
		const { spawnTransport, transports } = createFakeIsolatedTransportFactory(
			async sid => { prompts.push(sid); return { stopReason: "end_turn" }; },
			[{ id: "model", options: [{ value: "other" }] }],
			async () => { started.resolve(); return pending.promise; },
		);
		const pool = new IsolatedAgyAgentPool(
			{ name: "test-cancel", description: "test", tools: [] }, { disableAccountWatch: true, spawnTransport },
		);
		try {
			const run = pool.runTurn({ promptText: "cancelled", preferredModel: "other", signal: controller.signal });
			await started.promise;
			controller.abort();
			await expect(run).rejects.toMatchObject({ name: "AbortError" });
			expect(prompts).toEqual([]);
			expect(transports[0]?.killed).toBe(true);
		} finally {
			pending.resolve({});
			pool.dispose();
		}
	});

	test("model and effort refusals stop before prompt and use the model's replacement options", async () => {
		const calls: string[] = [];
		const prompts: string[] = [];
		const { spawnTransport, transports, closedSessions } = createFakeIsolatedTransportFactory(
			async sid => {
				prompts.push(sid);
				return { stopReason: "end_turn" };
			},
			[
				{ id: "model", currentValue: "default", options: [{ value: "default" }, { value: "carrier" }] },
				{ id: "thought_level", currentValue: "low", options: [{ value: "low" }] },
			],
			async ({ sessionId, configId, value }) => {
				calls.push(`${configId}:${value}`);
				if (sessionId === "iso-t1-s1") throw new Error("HTTP 403: model access denied");
				if (sessionId === "iso-t1-s4") return { configOptions: [{ id: "model", currentValue: "default" }] };
				if (configId === "model") {
					return {
						configOptions: [
							{ id: "model", currentValue: "carrier" },
							{ id: "thought_level", currentValue: "high", options: [{ value: "minimal" }, { value: "high" }] },
						],
					};
				}
				if (sessionId === "iso-t1-s2") throw new RateLimitError("429: effort refused");
				return {};
			},
		);
		const pool = new IsolatedAgyAgentPool(
			{ name: "test-carrier", description: "test", tools: [] },
			{ disableAccountWatch: true, spawnTransport },
		);
		const req = { promptText: "test", preferredModel: "carrier", preferredEffort: "low" };
		try {
			await expect(pool.runTurn(req)).rejects.toThrow("model access denied");
			await expect(pool.runTurn(req)).rejects.toThrow("effort refused");
			expect(closedSessions).toEqual(["iso-t1-s1", "iso-t1-s2"]);
			expect(prompts).toEqual([]);
			expect((await pool.runTurn(req)).selectedModel).toBe("carrier");
			await expect(pool.runTurn(req)).rejects.toThrow("default instead of carrier");
			expect(prompts).toEqual(["iso-t1-s3"]);
			expect(transports).toHaveLength(1);
			expect(calls).toEqual([
				"model:carrier",
				"model:carrier", "thought_level:minimal",
				"model:carrier", "thought_level:minimal",
				"model:carrier",
			]);
		} finally {
			pool.dispose();
		}
	});

	test("keeps the default or matching current model without guessing an unadvertised model", async () => {
		const calls: string[] = [];
		const { spawnTransport } = createFakeIsolatedTransportFactory(
			async (_sid, _emit, text) => {
				calls.push(text);
				return { stopReason: "end_turn" };
			},
			[{ id: "model", currentValue: "default" }],
			async ({ value }) => {
				calls.push(`set:${value}`);
				return {};
			},
		);
		const pool = new IsolatedAgyAgentPool(
			{ name: "test-default", description: "test", tools: [] },
			{ disableAccountWatch: true, spawnTransport },
		);
		try {
			expect((await pool.runTurn({ promptText: "implicit" })).selectedModel).toBe("default");
			await pool.runTurn({ promptText: "explicit", preferredModel: "default" });
			await expect(pool.runTurn({ promptText: "wrong", preferredModel: "missing" })).rejects.toThrow();
			expect(calls).toEqual(["implicit", "explicit"]);
		} finally {
			pool.dispose();
		}
	});

	test("force-kills warm isolated transport on monitor switch even when initial baseline probe returned undefined", async () => {
		let currentFp: { id: string } | undefined;
		const monitor = new AgyAccountMonitor({
			disableFsWatch: true,
			keyringPollMs: 0,
			readFingerprint: async () => currentFp,
		});
		const { transports, spawnTransport } = createFakeIsolatedTransportFactory(
			async (sid, emit) => {
				emit({
					sessionId: sid,
					update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
				});
				return { stopReason: "end_turn" };
			},
		);
		const pool = new IsolatedAgyAgentPool(
			{ name: "test-isolated-first-switch", description: "test", tools: [] },
			{
				accountMonitor: monitor,
				spawnTransport,
			},
		);

		try {
			// Turn 1 happens while initial fingerprint read fails (returns undefined) -> #boundAccountId stays undefined
			await pool.runTurn({ promptText: "first" });
			expect(transports).toHaveLength(1);
			expect(transports[0]!.killed).toBe(false);

			// Monitor subsequently establishes baseline A, then switches to B
			currentFp = { id: "kr:sub:acct-a" };
			await monitor.probe();
			currentFp = { id: "kr:sub:acct-b" };
			await monitor.probe();

			// Warm transport #1 MUST be killed immediately on switch broadcast!
			expect(transports[0]!.killed).toBe(true);
		} finally {
			pool.dispose();
			monitor.dispose();
		}
	});
});

describe("AgyProcessPool warm-reuse verification & stale external agy diagnostic", () => {
	test("probes account fingerprint before reusing warm pooled process and kills stale process immediately", async () => {
		let nowMs = 10_000;
		let currentAccount = "kr:sub:acct-1";
		const monitor = new AgyAccountMonitor({
			disableFsWatch: true,
			keyringPollMs: 0,
			now: () => nowMs,
			readFingerprint: async () => ({ id: currentAccount }),
		});
		await monitor.probe();

		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			accountMonitor: monitor,
		});
		const starter = pool.createTransportStarter();
		const hostA = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
		});
		const hostB = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
		});

		try {
			// Turn 1 warms process #1 on acct-1
			const s1 = new FakeStream();
			const r1 = hostA.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [userMessage("hi")] },
				{ cwd: "/tmp", sessionId: "s-1" },
				s1 as unknown as AssistantMessageEventStream,
			);
			while (records.length === 0 || records[0]!.prompts.length < 1) await Bun.sleep(5);
			records[0]!.emitUpdate({
				sessionId: records[0]!.newSessions[0]!,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok1" } },
			});
			records[0]!.prompts[0]!.resolve({ stopReason: "end_turn" });
			await r1;
			expect(records).toHaveLength(1);
			expect(records[0]!.closed).toBe(false);

			// External switch happens >1.5s later without waiting for the 5s keyring poll
			nowMs = 12_000;
			currentAccount = "kr:sub:acct-2";

			// A brand-new host acquires from pool -> acquire() probes live, kills process #1, spawns process #2
			const s2 = new FakeStream();
			const r2 = hostB.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [userMessage("hi2")] },
				{ cwd: "/tmp", sessionId: "s-2" },
				s2 as unknown as AssistantMessageEventStream,
			);
			while (records.length < 2 || records[1]!.prompts.length < 1) await Bun.sleep(5);
			expect(records[0]!.closed).toBe(true);
			expect(records).toHaveLength(2);
			records[1]!.emitUpdate({
				sessionId: records[1]!.newSessions[0]!,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok2" } },
			});
			records[1]!.prompts[0]!.resolve({ stopReason: "end_turn" });
			await r2;
			expect(s2.finalMessage?.stopReason).toBe("stop");
		} finally {
			await Promise.all([hostA.dispose(), hostB.dispose()]);
			pool.dispose();
			monitor.dispose();
		}
	});

	test("credits exhaustion does not cause credential scans, retries or shared retirement", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			disableAccountWatch: true,
		});
		const starter = pool.createTransportStarter();
		let scanCalls = 0;
		const host = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
			findExternalStaleAcp: async () => {
				scanCalls++;
				return [
					{
						pid: 777777,
						ppid: 7635,
						startedAtMs: Date.now() - 10 * 60_000,
						command: "/usr/bin/agy acp --agent omp-antigravity-acp --gemini-dir /home/u/.gemini",
					},
					{
						pid: 2650168,
						ppid: 2638522,
						startedAtMs: Date.UTC(2026, 11, 9, 15, 37, 35),
						command: "/usr/bin/agy acp --agent pi-tools-2638522",
					},
				];
			},
		});

		try {
			const sQuota = new FakeStream();
			const rQuota = host.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [userMessage("hello")] },
				{ cwd: "/tmp", sessionId: "s-quota" },
				sQuota as unknown as AssistantMessageEventStream,
			);
			while (records.length === 0 || records[0]!.prompts.length < 1) await Bun.sleep(5);
			records[0]!.prompts[0]!.reject(new Error("Your AI credits balance is too low to continue."));
			await rQuota;
			expect(sQuota.finalMessage?.stopReason).toBe("error");
			expect(sQuota.finalMessage?.errorMessage).toContain("Your AI credits balance is too low to continue.");
			expect(sQuota.finalMessage?.errorMessage).not.toContain("PID");
			expect(scanCalls).toBe(0);
			expect(records[0]!.prompts).toHaveLength(1);

			// Non-quota errors must NOT scan or append the stale-process hint
			const sOther = new FakeStream();
			const rOther = host.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [userMessage("hello2")] },
				{ cwd: "/tmp", sessionId: "s-other" },
				sOther as unknown as AssistantMessageEventStream,
			);
			while (records[0]!.prompts.length < 2 && records.length === 1) await Bun.sleep(5);
			expect(records).toHaveLength(1);
			records[0]!.prompts[1]!.reject(new Error("Synthetic internal parser failure"));
			await rOther;
			expect(sOther.finalMessage?.errorMessage).toBe("Synthetic internal parser failure");
			expect(scanCalls).toBe(0);
		} finally {
			await host.dispose();
			pool.dispose();
		}
	});

	test("reuses one backing agy acp process across different cwds with the same toolsKey and skips redundant setConfigOption", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const configCalls: Array<{ sessionId: string; configId: string; value: string }> = [];
		const pool = new AgyProcessPool({
			disableAccountWatch: true,
			spawnProcess: async params => {
				const backing = await spawnProcess(params);
				const baseNewSession = backing.client.newSession.bind(backing.client);
				backing.client.newSession = async p => {
					const info = await baseNewSession(p);
					return {
						...info,
						configOptions: [
							{
								id: "model",
								currentValue: "gemini-4-neon",
								options: [{ value: "gemini-4-neon" }],
							},
							{
								id: "thought_level",
								currentValue: "high",
								options: [{ value: "low" }, { value: "medium" }, { value: "high" }],
							},
						],
					};
				};
				backing.client.setConfigOption = async p => {
					configCalls.push(p);
					return {};
				};
				return backing;
			},
		});
		const starter = pool.createTransportStarter();
		const hostA = new AgyAcpHost({ startTransport: starter, disableAccountWatch: true });
		const hostB = new AgyAcpHost({ startTransport: starter, disableAccountWatch: true });

		try {
			const reasoning = "high" as SimpleStreamOptions["reasoning"];
			const s1 = new FakeStream();
			const r1 = hostA.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [userMessage("hi-a")] },
				{ cwd: "/repo-a", sessionId: "s-cwd-a", reasoning },
				s1 as unknown as AssistantMessageEventStream,
			);
			while (records.length === 0 || records[0]!.prompts.length < 1) await Bun.sleep(5);
			records[0]!.emitUpdate({
				sessionId: records[0]!.newSessions[0]!,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok-a" } },
			});
			records[0]!.prompts[0]!.resolve({ stopReason: "end_turn" });
			await r1;

			// Different cwd (e.g. git worktree) with identical toolset MUST reuse backing process #1
			const s2 = new FakeStream();
			const r2 = hostB.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [userMessage("hi-b")] },
				{ cwd: "/repo-a/.worktrees/wt-1", sessionId: "s-cwd-b", reasoning },
				s2 as unknown as AssistantMessageEventStream,
			);
			while (records[0]!.prompts.length < 2) await Bun.sleep(5);
			records[0]!.emitUpdate({
				sessionId: records[0]!.newSessions[1]!,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok-b" } },
			});
			records[0]!.prompts[1]!.resolve({ stopReason: "end_turn" });
			await r2;

			expect(records).toHaveLength(1);
			expect(records[0]!.newSessionCwds).toEqual(["/repo-a", "/repo-a/.worktrees/wt-1"]);
			// Because session/new already advertised currentValue="gemini-4-neon" & "high", 0 redundant RPCs!
			expect(configCalls).toEqual([]);
		} finally {
			await Promise.all([hostA.dispose(), hostB.dispose()]);
			pool.dispose();
		}
	});

	test("hard-stops immediately with stopReason=error and errorStatus=403 on multiline agy ToS appeal banner (never stopReason=stop)", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			disableAccountWatch: true,
		});
		const starter = pool.createTransportStarter();
		let staleScanCalls = 0;
		const host = new AgyAcpHost({
			startTransport: starter,
			disableAccountWatch: true,
			findExternalStaleAcp: async () => {
				staleScanCalls++;
				return [];
			},
		});

		try {
			const stream = new FakeStream();
			const run = host.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [userMessage("continue")] },
				{ cwd: "/tmp", sessionId: "s-tos-ban" },
				stream as unknown as AssistantMessageEventStream,
			);
			while (records.length === 0 || records[0]!.prompts.length < 1) await Bun.sleep(5);

			const sid = records[0]!.newSessions[0]!;
			// Simulate the exact multi-chunk multiline banner agy emitted in production
			records[0]!.emitUpdate({
				sessionId: sid,
				update: {
					sessionUpdate: "agent_message_chunk",
					content: {
						type: "text",
						text: "\n\u26A0 This service has been disabled in this account for violation of Terms of Service. Please submit an appeal to continue using this product.",
					},
				},
			});
			records[0]!.emitUpdate({
				sessionId: sid,
				update: {
					sessionUpdate: "agent_message_chunk",
					content: {
						type: "text",
						text: "\n\nSubmit Appeal: https://antigravity.google.com/appeal\n",
					},
				},
			});
			records[0]!.prompts[0]!.resolve({ stopReason: "end_turn" });
			await run;

			const finalMsg = stream.finalMessage as
				| (AssistantMessage & { errorStatus?: number })
				| undefined;
			expect(finalMsg?.stopReason).toBe("error");
			expect(finalMsg?.errorStatus).toBe(403);
			expect(finalMsg?.content).toEqual([]);
			expect(finalMsg?.errorMessage).toContain("HTTP 403");
			expect(finalMsg?.errorMessage).toContain("violation of Terms of Service");
			expect(finalMsg?.errorMessage).toContain("https://antigravity.google.com/appeal");
			// Must not pollute a clear ToS suspension error with unrelated stale-process notes
			expect(staleScanCalls).toBe(0);
		} finally {
			await host.dispose();
			pool.dispose();
		}
	});

	test("drain() on session_shutdown preserves in-flight turns, destroys idle processes, and allows subsequent acquires without bricking the pool", async () => {
		const { records, spawnProcess } = createMockProcessFactory();
		const pool = new AgyProcessPool({
			spawnProcess,
			disableAccountWatch: true,
		});
		const starter = pool.createTransportStarter();
		const hostMain = new AgyAcpHost({ startTransport: starter, disableAccountWatch: true });
		const hostAfter = new AgyAcpHost({ startTransport: starter, disableAccountWatch: true });

		try {
			// Start an in-flight main turn
			const s1 = new FakeStream();
			const r1 = hostMain.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [userMessage("working")] },
				{ cwd: "/tmp", sessionId: "s-main-live" },
				s1 as unknown as AssistantMessageEventStream,
			);
			while (records.length === 0 || records[0]!.prompts.length < 1) await Bun.sleep(5);

			// Simulate `/tan` or subagent firing `{ type: "session_shutdown" }` -> pool.drain()
			pool.drain();

			// Active main turn MUST NOT be killed mid-flight
			expect(records[0]!.closed).toBe(false);
			records[0]!.emitUpdate({
				sessionId: records[0]!.newSessions[0]!,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "still-alive" } },
			});
			records[0]!.prompts[0]!.resolve({ stopReason: "end_turn" });
			await r1;
			expect(s1.finalMessage?.stopReason).toBe("stop");

			// Once main host releases its retiring lease (or on next turn), old backing process is torn down
			await hostMain.dispose();
			expect(records[0]!.closed).toBe(true);

			// Subsequent request MUST seamlessly spawn backing process #2 instead of throwing "pool has been disposed"
			const s2 = new FakeStream();
			const r2 = hostAfter.step(
				TEST_MODEL,
				{ systemPrompt: ["S"], messages: [userMessage("after-shutdown")] },
				{ cwd: "/tmp", sessionId: "s-after-drain" },
				s2 as unknown as AssistantMessageEventStream,
			);
			while (records.length < 2 || records[1]!.prompts.length < 1) await Bun.sleep(5);
			records[1]!.emitUpdate({
				sessionId: records[1]!.newSessions[0]!,
				update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "recovered" } },
			});
			records[1]!.prompts[0]!.resolve({ stopReason: "end_turn" });
			await r2;

			expect(records).toHaveLength(2);
			expect(s2.finalMessage?.stopReason).toBe("stop");
		} finally {
			await Promise.all([hostMain.dispose(), hostAfter.dispose()]);
			pool.dispose();
		}
	});
});

describe("killProcessTree", () => {
	test("terminates both detached parent and spawned grandchild on POSIX", async () => {
		if (process.platform === "win32") return;
		const spawnOpts = detachedSpawnOption();
		const proc = Bun.spawn(["sh", "-c", "sleep 30 & echo $!; wait"], {
			stdout: "pipe",
			stderr: "pipe",
			...spawnOpts,
		});
		const reader = proc.stdout.getReader();
		const { value } = await reader.read();
		reader.releaseLock();
		const childPid = Number(new TextDecoder().decode(value).trim());
		const isAlive = (pid: number): boolean => {
			try {
				process.kill(pid, 0);
				return true;
			} catch {
				return false;
			}
		};
		expect(childPid).toBeGreaterThan(0);
		expect(isAlive(childPid)).toBe(true);

		killProcessTree(proc, Boolean(spawnOpts.detached));
		await proc.exited;
		await Bun.sleep(50);
		expect(isAlive(childPid)).toBe(false);
	});
});
