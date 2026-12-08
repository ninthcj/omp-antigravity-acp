import { describe, expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type { Message, ToolResultMessage } from "@oh-my-pi/pi-ai";
import { AcpClient } from "../src/acp-client.ts";
import {
	AgyAccountMonitor,
	AgyAccountTracker,
	readAgyAccountFingerprint,
} from "../src/account-switch.ts";
import {
	cloneConversationAtCheckpoint,
	conversationDbPath,
	recordConversationCheckpoint,
	removeConversationFiles,
} from "../src/conversation-store.ts";
import {
	applyAcpUsageToOutput,
	ensureBridgeAgent,
	resolveEffectiveSystemPrompt,
} from "../src/host.ts";
import { McpBridge } from "../src/mcp-bridge.ts";
import { parseAgyModelsOutput } from "../src/models.ts";
import {
	buildDetachedToolResultBlocks,
	buildReplayPromptBlocks,
	buildToolResultDelivery,
	computeTranscriptDigest,
	isTextElisionMatch,
	MCP_INLINE_TOOL_RESULT_BYTES,
	PROVIDER_PAYLOAD_TYPE,
	reconcileConversation,
	snapshotSyncedHistory,
} from "../src/reconcile.ts";

function fakeJwt(payload: Record<string, unknown>): string {
	const header = Buffer.from(JSON.stringify({ alg: "RS256" })).toString("base64url");
	const body = Buffer.from(JSON.stringify(payload)).toString("base64url");
	return `${header}.${body}.sig`;
}

function userMsg(content: string | Array<Record<string, unknown>>, timestamp = 1): Message {
	return { role: "user", content, timestamp } as unknown as Message;
}

function assistantMsg(
	content: Array<Record<string, unknown>>,
	providerPayload?: Record<string, unknown>,
	timestamp = 2,
): Message {
	return {
		role: "assistant",
		content,
		...(providerPayload ? { providerPayload } : {}),
		timestamp,
	} as unknown as Message;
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

describe("parseAgyModelsOutput", () => {
	test("groups effort-suffixed models into canonical effort models", () => {
		const raw = [
			"Fetching available models...",
			"gemini-4-neon-low\tGemini 4 Neon (Low)",
			"gemini-4-neon-medium\tGemini 4 Neon (Medium)",
			"gemini-4-neon-high\tGemini 4 Neon (High)",
			"gemini-4-neon-xhigh\tGemini 4 Neon (XHigh)",
			"claude-opus-5-5-high\tClaude Opus 5.5 (High)",
			"gemini-pro-orchestrator\tOrchestrator (Carbon)",
		].join("\n");

		const models = parseAgyModelsOutput(raw);
		expect(models.length).toBe(3);

		const neon = models.find(m => m.id === "gemini-4-neon");
		expect(neon?.name).toBe("Gemini 4 Neon");
		expect(neon?.contextWindow).toBe(1_000_000);
		const neonThinking = neon?.thinking;
		const neonEfforts =
			neonThinking && typeof neonThinking === "object" && "efforts" in neonThinking
				? neonThinking.efforts
				: undefined;
		expect(neonEfforts).toEqual([
			"low",
			"medium",
			"high",
			"xhigh",
		]);

		const claude = models.find(m => m.id === "claude-opus-5-5");
		expect(claude?.contextWindow).toBe(200_000);
	});
});

describe("AgyAccountTracker & AgyAccountMonitor", () => {
	test("ignores same-account access_token refresh and detects real account switch", async () => {
		const dir = await mkdtemp(path.join(tmpdir(), "omp-agy-test-"));
		const tokenFile = path.join(dir, "token.json");
		try {
			await writeFile(
				tokenFile,
				JSON.stringify({
					id_token: fakeJwt({ sub: "user-1", email: "a@example.com" }),
					token: { access_token: "acc-1", refresh_token: "rt-1" },
				}),
			);
			const tracker = new AgyAccountTracker([tokenFile], null);
			expect(await tracker.detectSwitch()).toBeUndefined();

			// Routine access token refresh — same sub
			await writeFile(
				tokenFile,
				JSON.stringify({
					id_token: fakeJwt({ sub: "user-1", email: "a@example.com" }),
					token: { access_token: "acc-2", refresh_token: "rt-1" },
				}),
			);
			expect(await tracker.detectSwitch()).toBeUndefined();

			// Real switch to user-2
			await writeFile(
				tokenFile,
				JSON.stringify({
					id_token: fakeJwt({ sub: "user-2", email: "b@example.com" }),
					token: { access_token: "acc-3", refresh_token: "rt-2" },
				}),
			);
			const ev = await tracker.detectSwitch();
			expect(ev?.nextEmail).toBe("b@example.com");
			expect(ev?.nextId).toBe("sub:user-2");

			const fp = await readAgyAccountFingerprint([tokenFile], null, { includeKeyring: false });
			expect(fp?.email).toBe("b@example.com");
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	});

	test("deduplicates watchers across multiple subscribers and notifies on account switch", async () => {
		let activeSub = "sub:user-1";
		let reads = 0;
		const monitor = new AgyAccountMonitor({
			keyringPollMs: 100_000,
			disableFsWatch: true,
			readFingerprint: async () => {
				reads++;
				return {
					id: activeSub,
					email: activeSub === "sub:user-1" ? "a@example.com" : "b@example.com",
				};
			},
		});

		const seen1: string[] = [];
		const seen2: string[] = [];
		const unsub1 = monitor.subscribe(fp => seen1.push(fp.id));
		const unsub2 = monitor.subscribe(fp => seen2.push(fp.id));
		try {
			expect(monitor.subscriberCount).toBe(2);
			await monitor.probe();
			expect(seen1).toEqual([]);
			expect(seen2).toEqual([]);

			activeSub = "sub:user-2";
			await monitor.probe();
			expect(seen1).toEqual(["sub:user-2"]);
			expect(seen2).toEqual(["sub:user-2"]);
			expect(reads).toBeLessThanOrEqual(4);
		} finally {
			unsub1();
			unsub2();
			expect(monitor.subscriberCount).toBe(0);
		}
	});
});

describe("reconcileConversation, elision tolerance & replay/steering", () => {
	test("matches OMP [shaken ~N tokens] elided text and image omission without false divergence", () => {
		const original =
			"Header section.\n" +
			"Alpha beta gamma delta epsilon zeta eta theta.\n" +
			"Footer section.";
		const elided =
			"Header section.\n[shaken ~42 tokens — recover: read src/a.ts (region 1)]\nFooter section.";
		expect(isTextElisionMatch(original, elided)).toBe(true);
		expect(isTextElisionMatch(original, "Completely different content.")).toBe(false);

		const turn1 = [
			userMsg([
				{ type: "text", text: original },
				{ type: "image", data: "AAAA", mimeType: "image/png" },
			]),
			assistantMsg([{ type: "text", text: "Understood." }]),
		];
		const synced = snapshotSyncedHistory(turn1);

		const turn2WithElision = [
			userMsg([
				{ type: "text", text: elided },
				{ type: "text", text: "[image omitted: provider image limit]" },
			]),
			assistantMsg([{ type: "text", text: "Understood." }]),
			userMsg("Next question"),
		];
		const plan = reconcileConversation(turn2WithElision, synced);
		expect(plan.kind).toBe("resume");
		if (plan.kind === "resume") {
			expect(plan.input.length).toBe(1);
			expect(plan.input[0]?.content).toBe("Next question");
		}
	});

	test("preserves pending toolResult + trailing steering messages on resume", () => {
		const m0 = userMsg("run checks", 1);
		const m1 = assistantMsg([{ type: "toolCall", id: "agy_1", name: "bash", arguments: { cmd: "ls" } }], undefined, 2);
		const synced = snapshotSyncedHistory([m0, m1], "agy_1");

		const m2 = toolResultMsg("agy_1", "bash", [{ type: "text", text: "ok" }], false, 3);
		const m3 = userMsg("<system-notice>Background job finished</system-notice>", 4);
		const plan = reconcileConversation([m0, m1, m2, m3], synced);
		expect(plan.kind).toBe("resume");
		if (plan.kind === "resume") {
			expect(plan.toolResult?.toolCallId).toBe("agy_1");
			expect(plan.input.map(m => m.content)).toEqual([
				"<system-notice>Background job finished</system-notice>",
			]);
		}
	});

	test("detects rewind/compaction divergence and selects SQLite restore when checkpoint digest matches", () => {
		const m0 = userMsg("step 1", 1);
		const baseA1 = assistantMsg([{ type: "text", text: "done 1" }], undefined, 2);
		const digest1 = computeTranscriptDigest([m0, baseA1]);
		const a1 = assistantMsg(
			[{ type: "text", text: "done 1" }],
			{
				type: PROVIDER_PAYLOAD_TYPE,
				conversationId: "11111111-1111-4111-8111-111111111111",
				digest: digest1,
				checkpoint: { steps: 2, generations: 1, executions: 1 },
				accountHash: "abc123",
			},
			2,
		);
		const m2 = userMsg("step 2", 3);
		const a2 = assistantMsg([{ type: "text", text: "done 2" }], undefined, 4);
		const synced = snapshotSyncedHistory([m0, a1, m2, a2]);

		// Rewind to m0, a1 and ask a different follow-up
		const rewound = [m0, a1, userMsg("different step 2", 5)];
		const plan = reconcileConversation(rewound, synced);
		expect(plan.kind).toBe("restore");
		if (plan.kind === "restore") {
			expect(plan.conversationId).toBe("11111111-1111-4111-8111-111111111111");
			expect(plan.accountHash).toBe("abc123");
			expect(plan.replay.length).toBe(1);
			expect(plan.replay[0]?.content).toBe("different step 2");
		}
	});

	test("buildToolResultDelivery keeps <=8KB inline and steers >8KB or images via ACP prompt", () => {
		const small = toolResultMsg("tc_s", "read", [{ type: "text", text: "small output" }]);
		const smallDelivery = buildToolResultDelivery(small);
		expect(smallDelivery.prompt).toEqual([]);
		const smallFirst = smallDelivery.mcp.content[0];
		expect(smallFirst?.type === "text" ? smallFirst.text : undefined).toBe("small output");

		const largeText = "x".repeat(MCP_INLINE_TOOL_RESULT_BYTES + 2048);
		const large = toolResultMsg("tc_l", "read", [{ type: "text", text: largeText }]);
		const largeDelivery = buildToolResultDelivery(large);
		const largeFirst = largeDelivery.mcp.content[0];
		const largeMcpText = largeFirst?.type === "text" ? largeFirst.text : "";
		expect(largeMcpText).toContain("tc_l");
		expect(Buffer.byteLength(largeMcpText, "utf8")).toBeLessThan(512);
		expect(largeDelivery.prompt.length).toBeGreaterThan(0);
		expect(largeDelivery.prompt.map(b => (b.type === "text" ? b.text : "")).join("\n")).toContain(
			largeText,
		);

		const withImage = toolResultMsg("tc_img", "screenshot", [
			{ type: "text", text: "captured" },
			{ type: "image", data: "iVBORw0KGgo=", mimeType: "image/png" },
		]);
		const imgDelivery = buildToolResultDelivery(withImage);
		expect(imgDelivery.prompt.some(b => b.type === "image")).toBe(true);

		const detached = buildDetachedToolResultBlocks(withImage);
		expect(detached.some(b => b.type === "image")).toBe(true);
		expect(detached[0]?.type).toBe("text");
	});

	test("buildReplayPromptBlocks bounds <conversation-checkpoint> while keeping newest turns & current request", () => {
		const messages: Message[] = [
			userMsg(`old-1 ${"a".repeat(6000)}`, 1),
			assistantMsg([{ type: "text", text: `old-2 ${"b".repeat(6000)}` }], undefined, 2),
			userMsg(`recent-1 ${"c".repeat(1000)}`, 3),
			assistantMsg([{ type: "text", text: `recent-2 ${"d".repeat(1000)}` }], undefined, 4),
			userMsg("current prompt", 5),
		];
		const { blocks, omittedBytes } = buildReplayPromptBlocks(messages, 4500);
		expect(omittedBytes).toBeGreaterThan(0);
		const joined = blocks.map(b => (b.type === "text" ? b.text : "[img]")).join("\n");
		expect(joined).toContain("<conversation-checkpoint>");
		expect(joined).toContain("earlier message(s) omitted");
		expect(joined).toContain("recent-2");
		expect(joined).toContain("current prompt");
	});

	test("buildReplayPromptBlocks keeps combined checkpoint + trailing prompt strictly below agy 192,000-byte cap", () => {
		const messages: Message[] = [];
		for (let i = 0; i < 40; i++) {
			messages.push(userMsg(`历史消息-${i}: ${"测试历史内容".repeat(400)}`, i * 2 + 1));
			messages.push(
				assistantMsg([{ type: "text", text: `历史回复-${i}: ${"结果数据".repeat(400)}` }], undefined, i * 2 + 2),
			);
		}
		const latestPrompt = `第一段：Slice 2.5 源头快修并重跑 runs/slice2_ja/\n${"关键约束条件。".repeat(2500)}END_MARKER`;
		messages.push(userMsg(latestPrompt, 999));

		const { blocks, totalBytes, omittedBytes } = buildReplayPromptBlocks(messages);
		expect(omittedBytes).toBeGreaterThan(0);
		expect(totalBytes).toBeLessThanOrEqual(180_000);
		const joined = blocks.map(b => (b.type === "text" ? b.text : "")).join("\n");
		expect(Buffer.byteLength(joined, "utf8")).toBeLessThan(192_000);
		expect(joined).toContain("第一段：Slice 2.5 源头快修并重跑 runs/slice2_ja/");
		expect(joined).toContain("END_MARKER");
		expect(joined).not.toContain("\uFFFD");
	});

	test("buildToolResultDelivery and buildDetachedToolResultBlocks bound >200KB outputs below agy 192KB cap cleanly", () => {
		const hugeToolResult: ToolResultMessage = {
			role: "toolResult",
			toolCallId: "tc-huge",
			toolName: "read",
			content: [{ type: "text", text: `HEAD_MARKER\n${"中文输出内容".repeat(20_000)}\nTAIL_MARKER` }],
			isError: false,
			timestamp: 10,
		};
		const steered = buildToolResultDelivery(hugeToolResult);
		const steeredJoined = steered.prompt.map(b => (b.type === "text" ? b.text : "")).join("\n");
		expect(Buffer.byteLength(steeredJoined, "utf8")).toBeLessThan(192_000);
		expect(steeredJoined).toContain("HEAD_MARKER");
		expect(steeredJoined).toContain("TAIL_MARKER");
		expect(steeredJoined.endsWith("</tool_result>")).toBe(true);
		expect(steeredJoined).not.toContain("\uFFFD");

		const detached = buildDetachedToolResultBlocks(hugeToolResult);
		const detachedJoined = detached.map(b => (b.type === "text" ? b.text : "")).join("\n");
		expect(Buffer.byteLength(detachedJoined, "utf8")).toBeLessThan(192_000);
		expect(detachedJoined).toContain("HEAD_MARKER");
		expect(detachedJoined).toContain("TAIL_MARKER");
		expect(detachedJoined.endsWith("</tool_result>")).toBe(true);
		expect(detachedJoined).not.toContain("\uFFFD");
	});
});

describe("conversation-store SQLite checkpoint & VACUUM INTO clone", () => {
	function createMockAgyDb(geminiDir: string, id: string): string {
		const dbPath = conversationDbPath(geminiDir, id);
		const db = new Database(dbPath);
		try {
			db.exec(`
				CREATE TABLE trajectory_meta (
					cascade_id TEXT PRIMARY KEY,
					trajectory_id TEXT
				);
				CREATE TABLE steps (
					idx INTEGER PRIMARY KEY,
					data BLOB NOT NULL
				);
				CREATE TABLE parent_references (
					idx INTEGER PRIMARY KEY,
					parent_idx INTEGER
				);
				CREATE TABLE gen_metadata (
					idx INTEGER PRIMARY KEY,
					data BLOB NOT NULL
				);
				CREATE TABLE executor_metadata (
					idx INTEGER PRIMARY KEY,
					data BLOB NOT NULL
				);
			`);
			db.query("INSERT INTO trajectory_meta (cascade_id, trajectory_id) VALUES (?, ?)").run(id, id);
			db.query("INSERT INTO steps (idx, data) VALUES (0, ?), (1, ?)").run(
				Buffer.from("step-0"),
				Buffer.from("step-1"),
			);
			db.query("INSERT INTO parent_references (idx, parent_idx) VALUES (0, NULL), (1, 0)").run();
			db.query("INSERT INTO gen_metadata (idx, data) VALUES (0, ?)").run(
				Buffer.from("gen-0"),
			);
			db.query("INSERT INTO executor_metadata (idx, data) VALUES (0, ?)").run(
				Buffer.from("exec-0"),
			);
		} finally {
			db.close();
		}
		return dbPath;
	}

	test("records checkpoint, clones via VACUUM INTO, truncates later rows, and rejects tampered DBs", async () => {
		const geminiDir = await mkdtemp(path.join(tmpdir(), "omp-agy-sqlite-"));
		await mkdir(path.join(geminiDir, "antigravity-cli", "conversations"), { recursive: true });
		const sourceId = "11111111-1111-4111-8111-111111111111";
		const digest = "a".repeat(64);
		let clonedId: string | undefined;
		try {
			const dbPath = createMockAgyDb(geminiDir, sourceId);
			const cp = recordConversationCheckpoint(geminiDir, sourceId, digest);
			expect(cp).toEqual({ steps: 2, generations: 1, executions: 1 });

			// Simulate Turn 2 appending new rows after checkpoint
			const db = new Database(dbPath);
			try {
				db.query("INSERT INTO steps (idx, data) VALUES (2, ?), (3, ?)").run(
					Buffer.from("step-2-future"),
					Buffer.from("step-3-future"),
				);
				db.query("INSERT INTO parent_references (idx, parent_idx) VALUES (2, 1), (3, 2)").run();
				db.query("INSERT INTO gen_metadata (idx, data) VALUES (1, ?)").run(
					Buffer.from("gen-1-future"),
				);
				db.query("INSERT INTO executor_metadata (idx, data) VALUES (1, ?)").run(
					Buffer.from("exec-1-future"),
				);
			} finally {
				db.close();
			}

			// Clone at Turn 1 checkpoint
			clonedId = cloneConversationAtCheckpoint(geminiDir, sourceId, cp, digest);
			expect(clonedId).not.toBe(sourceId);
			const clonedPath = conversationDbPath(geminiDir, clonedId);
			expect(existsSync(clonedPath)).toBe(true);

			const clonedDb = new Database(clonedPath, { readonly: true });
			try {
				const meta = clonedDb
					.query("SELECT cascade_id, trajectory_id FROM trajectory_meta")
					.get() as { cascade_id: string; trajectory_id: string };
				expect(meta.cascade_id).toBe(clonedId);
				expect(meta.trajectory_id).not.toBe(sourceId);
				expect(meta.trajectory_id.length).toBe(36);
				const stepRows = clonedDb.query("SELECT idx FROM steps ORDER BY idx").all() as Array<{ idx: number }>;
				expect(stepRows.map(r => r.idx)).toEqual([0, 1]);
				const genRows = clonedDb
					.query("SELECT idx FROM gen_metadata ORDER BY idx")
					.all() as Array<{ idx: number }>;
				expect(genRows.map(r => r.idx)).toEqual([0]);
				const execRows = clonedDb
					.query("SELECT idx FROM executor_metadata ORDER BY idx")
					.all() as Array<{ idx: number }>;
				expect(execRows.map(r => r.idx)).toEqual([0]);
			} finally {
				clonedDb.close();
			}

			// Tampering with step 0 must fail fingerprint verification
			const tamperDb = new Database(dbPath);
			try {
				tamperDb.query("UPDATE steps SET data = ? WHERE idx = 0").run(Buffer.from("tampered"));
			} finally {
				tamperDb.close();
			}
			expect(() => cloneConversationAtCheckpoint(geminiDir, sourceId, cp, digest)).toThrow(
				/no longer matches/i,
			);

			// Cleanup removes cloned DB files
			await removeConversationFiles(geminiDir, clonedId);
			expect(existsSync(clonedPath)).toBe(false);
		} finally {
			await rm(geminiDir, { recursive: true, force: true });
		}
	});
});

describe("applyAcpUsageToOutput & resolveEffectiveSystemPrompt", () => {
	test("maps usage_update.used to contextTokens, forwards cacheRead/reasoningTokens, and delegates cost", () => {
		const usage = {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		} as {
			input: number;
			output: number;
			cacheRead: number;
			cacheWrite: number;
			totalTokens: number;
			contextTokens?: number;
			reasoningTokens?: number;
			cost: { input: number; output: number; cacheRead: number; cacheWrite: number; total: number };
		};

		applyAcpUsageToOutput(usage, { used: 42_000, size: 1_048_576 });
		expect(usage.contextTokens).toBe(42_000);

		let costCalls = 0;
		const fakeModel = { id: "gemini-4-neon" } as never;
		applyAcpUsageToOutput(
			usage,
			{
				inputTokens: 10_000,
				outputTokens: 500,
				cachedReadTokens: 90_000,
				cachedWriteTokens: 0,
				thoughtTokens: 120,
			},
			fakeModel,
			(_m, u) => {
				costCalls++;
				u.cost.total = 0.044;
			},
		);
		expect(usage.input).toBe(10_000);
		expect(usage.cacheRead).toBe(90_000);
		expect(usage.reasoningTokens).toBe(120);
		expect(usage.totalTokens).toBe(100_500);
		expect(costCalls).toBe(1);
		expect(usage.cost.total).toBe(0.044);
	});

	test("replaces coding-agent system prompt on toolChoice='none' handoff requests while preserving dedicated summary prompts", () => {
		const agentPrompt = "Follow AGENTS.md strictly. Always call read before editing.";
		const handoffMsgs = [
			userMsg("Inspect Lattice docs", 1),
			assistantMsg([{ type: "text", text: "Inspected." }], undefined, 2),
			userMsg(
				"<critical>\nWrite a handoff document for another instance of yourself.\n</critical>\n<output>\n## Goal\n</output>",
				3,
			),
		];

		const resolvedHandoff = resolveEffectiveSystemPrompt(agentPrompt, "none", handoffMsgs);
		expect(resolvedHandoff).not.toBe(agentPrompt);
		expect(resolvedHandoff).toContain("NEVER call tools");
		expect(resolvedHandoff).toContain("## Goal");

		expect(resolveEffectiveSystemPrompt(agentPrompt, undefined, handoffMsgs)).toBe(agentPrompt);

		const summaryPrompt = "Summarize conversations. NEVER continue the conversation.";
		expect(resolveEffectiveSystemPrompt(summaryPrompt, "none", handoffMsgs)).toBe(summaryPrompt);
	});
});

describe("McpBridge framing, backpressure & disconnect propagation", () => {
	test("handles initialize, tools/list, large >512KB responses, conversation_id extraction, and onDisconnect", async () => {
		const bigPayload = "Z".repeat(600_000);
		const seenCalls: Array<{ name: string; conversationId?: string }> = [];
		const disconnected = Promise.withResolvers<void>();
		const bridge = new McpBridge(
			[
				{ name: "read", description: "read file", inputSchema: { type: "object", properties: {} } },
				{ name: "big", description: "big response", inputSchema: { type: "object", properties: {} } },
			],
			async (name, _args, conversationId) => {
				seenCalls.push({ name, conversationId });
				return {
					content: [{ type: "text", text: name === "big" ? bigPayload : `called:${name}` }],
				};
			},
			() => disconnected.resolve(),
		);
		const received: Record<string, unknown>[] = [];
		let buffer = "";
		let waiter: { target: number; resolve: () => void } | undefined;
		const waitForCount = (target: number): Promise<void> => {
			if (received.length >= target) return Promise.resolve();
			const deferred = Promise.withResolvers<void>();
			waiter = { target, resolve: deferred.resolve };
			return deferred.promise;
		};

		const socket = await Bun.connect({
			hostname: "127.0.0.1",
			port: bridge.port,
			socket: {
				data(_sock, chunk) {
					buffer += new TextDecoder().decode(chunk);
					for (let nl = buffer.indexOf("\n"); nl >= 0; nl = buffer.indexOf("\n")) {
						const line = buffer.slice(0, nl).trim();
						buffer = buffer.slice(nl + 1);
						if (!line) continue;
						received.push(JSON.parse(line) as Record<string, unknown>);
						if (waiter && received.length >= waiter.target) {
							const done = waiter.resolve;
							waiter = undefined;
							done();
						}
					}
				},
			},
		});

		try {
			socket.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize" })}\n`);
			await waitForCount(1);
			const initFrame = received[0];
			expect(initFrame?.id).toBe(1);
			expect(initFrame && "result" in initFrame).toBe(true);

			socket.write(`${JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" })}\n`);
			await waitForCount(2);
			expect(JSON.stringify(received[1])).toContain("\"big\"");

			socket.write(
				`${JSON.stringify({
					jsonrpc: "2.0",
					id: 3,
					method: "tools/call",
					params: {
						name: "big",
						arguments: {},
						_meta: { "antigravity.google/conversation_id": "conv-42" },
					},
				})}\n`,
			);
			await waitForCount(3);
			expect(seenCalls).toEqual([{ name: "big", conversationId: "conv-42" }]);
			expect(JSON.stringify(received[2])).toContain(bigPayload);

			socket.write(`${JSON.stringify({ jsonrpc: "2.0", id: 4, method: "unknown/method" })}\n`);
			await waitForCount(4);
			expect(JSON.stringify(received[3])).toContain("-32601");

			socket.end();
			await disconnected.promise;
		} finally {
			bridge.close();
		}
	});
});

describe("AcpClient JSON-RPC protocol & EOF rejection", () => {
	test("handles session/close -32601, server requests, session/update routing, and rejects pending RPCs on stdout EOF", async () => {
		const encoder = new TextEncoder();
		const sent: Array<Record<string, unknown>> = [];
		let stdinBuf = "";
		let stdoutController: ReadableStreamDefaultController<Uint8Array> | undefined;
		const stdout = new ReadableStream<Uint8Array>({
			start(controller) {
				stdoutController = controller;
			},
		});
		const pushStdout = (msg: Record<string, unknown>) => {
			stdoutController?.enqueue(encoder.encode(`${JSON.stringify(msg)}\n`));
		};
		let replyWaiter: { count: number; resolve: () => void } | undefined;
		const waitForSent = (count: number): Promise<void> => {
			if (sent.length >= count) return Promise.resolve();
			const deferred = Promise.withResolvers<void>();
			replyWaiter = { count, resolve: deferred.resolve };
			return deferred.promise;
		};
		const exited = Promise.withResolvers<number>();
		const fakeProc = {
			stdin: {
				write(chunk: string | Uint8Array) {
					const text = typeof chunk === "string" ? chunk : new TextDecoder().decode(chunk);
					stdinBuf += text;
					for (let nl = stdinBuf.indexOf("\n"); nl >= 0; nl = stdinBuf.indexOf("\n")) {
						const line = stdinBuf.slice(0, nl).trim();
						stdinBuf = stdinBuf.slice(nl + 1);
						if (!line) continue;
						const req = JSON.parse(line) as Record<string, unknown>;
						sent.push(req);
						if (replyWaiter && sent.length >= replyWaiter.count) {
							const done = replyWaiter.resolve;
							replyWaiter = undefined;
							done();
						}
						if (req.method === "session/close") {
							pushStdout({
								jsonrpc: "2.0",
								id: req.id,
								error: { code: -32601, message: "Method not found" },
							});
						}
					}
					return text.length;
				},
				async flush() {
					return 0;
				},
				end() {
					return 0;
				},
			},
			stdout,
			exited: exited.promise,
			kill() {
				exited.resolve(0);
			},
		};

		const updates: unknown[] = [];
		const updateReceived = Promise.withResolvers<void>();
		let disconnected: Error | undefined;
		// Structural fake Subprocess for deterministic unit testing without spawning a real OS child.
		const client = new AcpClient(
			fakeProc as unknown as ConstructorParameters<typeof AcpClient>[0],
			u => {
				updates.push(u);
				updateReceived.resolve();
			},
			err => {
				disconnected = err;
			},
		);

		// session/close with -32601 must resolve cleanly (unsupported on older agy builds)
		await expect(client.closeSession({ sessionId: "s-1" })).resolves.toBeUndefined();

		// Incoming notification routes to onSessionUpdate
		pushStdout({
			jsonrpc: "2.0",
			method: "session/update",
			params: { sessionId: "s-1", update: { sessionUpdate: "usage_update", used: 123 } },
		});
		await updateReceived.promise;
		expect(updates.length).toBe(1);

		// Server-to-client permission request gets cancelled; unknown server request gets -32601
		const beforeCount = sent.length;
		pushStdout({ jsonrpc: "2.0", id: 900, method: "session/request_permission", params: {} });
		pushStdout({ jsonrpc: "2.0", id: 901, method: "unknown/server_rpc", params: {} });
		await waitForSent(beforeCount + 2);
		expect(JSON.stringify(sent[beforeCount])).toContain("cancelled");
		expect(JSON.stringify(sent[beforeCount + 1])).toContain("-32601");

		// Pending RPC rejects immediately on EOF
		const pending = client.prompt({
			sessionId: "s-1",
			prompt: [{ type: "text", text: "hi" }],
		});
		stdoutController?.close();
		await expect(pending).rejects.toThrow(/closed|EOF|disconnected|ended/i);
		expect(disconnected).toBeDefined();
	});
});

describe("bridge agent anti-pollution definition", () => {
	test("writes canonical config/agents/<name>.md with default components & customizations disabled and removes stale locations", async () => {
		const dir = await mkdtemp(path.join(tmpdir(), "agy-agent-def-"));
		try {
			const legacyDir = path.join(dir, "config", "agents", "omp-antigravity-acp");
			const strayDir = path.join(dir, "antigravity-cli", "agents");
			await mkdir(legacyDir, { recursive: true });
			await mkdir(strayDir, { recursive: true });
			await writeFile(path.join(legacyDir, "agent.md"), "stale", "utf8");
			await writeFile(path.join(strayDir, "omp-antigravity-acp.md"), "stray", "utf8");

			const writtenPath = await ensureBridgeAgent(dir);
			expect(writtenPath).toBe(path.join(dir, "config", "agents", "omp-antigravity-acp.md"));
			expect(existsSync(writtenPath)).toBe(true);
			expect(existsSync(legacyDir)).toBe(false);
			expect(existsSync(path.join(strayDir, "omp-antigravity-acp.md"))).toBe(false);

			const content = await Bun.file(writtenPath).text();
			expect(content).toContain("tools: []");
			expect(content).toContain("inheritCustomizations: false");
			expect(content).toContain("excludeDefaultComponents: true");
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	});
});
