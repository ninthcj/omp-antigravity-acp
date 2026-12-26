import { describe, expect, test } from "bun:test";
import { compactShakeText, shakeCompactFooter } from "@oh-my-pi/pi-utils/shake-text";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type { Message, ToolResultMessage } from "@oh-my-pi/pi-ai";
import { AcpClient } from "../src/acp-client.ts";
import {
	AgyAccountMonitor,
	AgyAccountTracker,
	defaultAgyOauthTokenPaths,
	formatStaleExternalAgyAcpHint,
	isAgyAcpArgv,
	parseDarwinPsOutput,
	parseLinuxBootTimeSec,
	parseLinuxProcStat,
	parseLinuxStatusRealUid,
	pruneStaleExternalAgyAcp,
	readAgyAccountFingerprint,
	shouldPruneStaleAcpOnSwitch,
} from "../src/account-switch.ts";
import {
	applyAcpUsageToOutput,
	ensureBridgeAgent,
	extractForcedToolName,
	isEphemeralRequest,
	normalizeTools,
	resolveAgyModelValue,
	resolveEffectiveSystemPrompt,
} from "../src/host.ts";
import { McpBridge } from "../src/mcp-bridge.ts";
import { defaultGeminiDir as isolatedDefaultGeminiDir } from "../src/isolated-agent.ts";
import { parseAgyModelsOutput } from "../src/models.ts";
import {
	AccountBlockedError,
	defaultGeminiDir,
	extractAgyWarningBanner,
	extractErrorHttpStatus,
	isAccountBlockedError,
	toAgyProviderError,
} from "../src/utils.ts";
import {
	buildDetachedToolResultBlocks,
	buildReplayPromptBlocks,
	buildToolResultDelivery,
	buildToolContinuation,
	coalescePromptBlocks,
	computeStructuralTranscriptDigest,
	computeTranscriptDigest,
	entryMatchesMessage,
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
		expect(neonEfforts?.map(String)).toEqual([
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
			"~~~text\nAlpha beta gamma delta epsilon zeta eta theta.\n~~~\n" +
			"Footer section.";
		const elided =
			"Header section.\n[shaken ~42 tokens — recover: local://42.log (region 1)]\nFooter section.";
		expect(isTextElisionMatch(original, elided.replace("local://42.log", "read src/a.ts"))).toBe(false);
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

	test("matches OMP line-compacted prose, shaken/compacted toolCall args, and unpruned compacted toolResults without resetting session", () => {
		const body = ["~~~", ...Array.from({length: 80}, (_, i) => `row ${i}: ${"data".repeat(12)}`), "~~~"].join("\n");
		const originalProse = `intro\n${body}`;
		const compacted = compactShakeText(body, { footer: n => shakeCompactFooter(n, 900, 1, undefined) });
		expect(compacted).toBeDefined();
		const compactedProse = `intro\n${compacted}`;
		expect(isTextElisionMatch(originalProse, compactedProse)).toBe(true);
		// Edits outside the compacted block must not match.
		expect(
			isTextElisionMatch(originalProse, compactedProse.replace("intro", "edited")),
		).toBe(false);
		// Modified prose with a fabricated footer must not match.
		expect(
			isTextElisionMatch(
				originalProse,
				"Completely different line\n[… 5 lines compacted (~312 tokens) — recover: local://473.log (region 2)]",
			),
		).toBe(false);

		// Mixed whole-line [shaken ~...] and compacted block in the same message.
		const mixedOriginal = ["intro", "~~~", "old block 1", "old block 2", "~~~", originalProse].join("\n");
		const mixedCandidate = [
			"intro",
			"[shaken ~120 tokens — recover: local://580.log (region 1)]",
			compactedProse,
		].join("\n");
		expect(isTextElisionMatch(mixedOriginal, mixedCandidate)).toBe(true);

		const originalArg = "~~~\nLine A\nLine B\nLine C\nLine D\nLine E\n~~~";
		const shakenArg = "[shaken ~423 tokens — recover: local://459.log (region 15)]";
		const compactedArg = "[shaken ~20 tokens]";

		const u0 = userMsg("start task", 1);
		const a0 = assistantMsg(
			[
				{ type: "text", text: originalProse },
				{
					type: "toolCall",
					id: "agy_call_1",
					name: "vibe_send",
					arguments: { target: "worker", message: originalArg, note: originalArg },
				},
			],
			undefined,
			2,
		);
		const tr0 = toolResultMsg(
			"agy_call_1",
			"vibe_send",
			[{ type: "text", text: "huge tool output\nline 2\nline 3\nline 4" }],
			false,
			3,
		);
		const a1 = assistantMsg([{ type: "text", text: "done" }], undefined, 4);

		const synced = snapshotSyncedHistory([u0, a0, tr0, a1]);

		const a0Shaken = assistantMsg(
			[
				{ type: "text", text: compactedProse },
				{
					type: "toolCall",
					id: "agy_call_1",
					name: "vibe_send",
					arguments: { target: "worker", message: shakenArg, note: compactedArg },
				},
			],
			undefined,
			2,
		);
		// OMP's level="compact" toolResult rewrite omits `prunedAt`.
		const tr0Compacted = toolResultMsg(
			"agy_call_1",
			"vibe_send",
			[
				{
					type: "text",
					text: "huge tool output\n… [2 lines omitted]\nline 4\n[… 2 lines compacted (~80 tokens) — recover: local://612.log (region 9)]",
				},
			],
			false,
			3,
		);

		const resumed = reconcileConversation([u0, a0Shaken, tr0Compacted, a1, userMsg("continue", 5)], synced);
		expect(resumed.kind).toBe("resume");
		if (resumed.kind === "resume") {
			expect(resumed.input.map(m => m.content)).toEqual(["continue"]);
		}

		// Unrelated edit to a toolCall argument (no shake/compact elision) MUST diverge.
		const a0Tampered = assistantMsg(
			[
				{ type: "text", text: originalProse },
				{
					type: "toolCall",
					id: "agy_call_1",
					name: "vibe_send",
					arguments: { target: "worker", message: "different message", note: originalArg },
				},
			],
			undefined,
			2,
		);
		const diverged = reconcileConversation([u0, a0Tampered, tr0, a1, userMsg("continue", 5)], synced);
		expect(diverged.kind).toBe("fresh");

		// After restart the original argument text is unavailable to validate an elision.
		const baseDigest = computeStructuralTranscriptDigest([u0, a0, tr0, a1]);
		const a0ArgShakenOnly = assistantMsg(
			[
				{ type: "text", text: originalProse },
				{
					type: "toolCall",
					id: "agy_call_1",
					name: "vibe_send",
					arguments: { target: "worker", message: shakenArg, note: compactedArg },
				},
			],
			undefined,
			2,
		);
		expect(computeStructuralTranscriptDigest([u0, a0ArgShakenOnly, tr0Compacted, a1])).not.toBe(baseDigest);
	});

	test("snapshot owns nested tool arguments and preserves persistent digest formats", () => {
		const args = { files: [{ path: "a.ts" }] };
		const history = [userMsg("read"), assistantMsg([{ type: "toolCall", id: "r", name: "read", arguments: args }])];
		const snapshot = snapshotSyncedHistory(history, ["r"]);
		expect(snapshot.digest).toBe(computeTranscriptDigest(history));
		expect(snapshot.structureDigest).toBe(computeStructuralTranscriptDigest(history));
		expect(snapshotSyncedHistory(history, [], false).structureDigest).toBeUndefined();
		args.files[0]!.path = "b.ts";
		expect(reconcileConversation([...history, toolResultMsg("r", "read", [{ type: "text", text: "ok" }])], snapshot).kind).toBe("fresh");
	});

	test("preserves pending toolResult + trailing steering messages on resume", () => {
		const m0 = userMsg("run checks", 1);
		const m1 = assistantMsg([{ type: "toolCall", id: "agy_1", name: "bash", arguments: { cmd: "ls" } }], undefined, 2);
		const synced = snapshotSyncedHistory([m0, m1], ["agy_1"]);

		const m2 = toolResultMsg("agy_1", "bash", [{ type: "text", text: "ok" }], false, 3);
		const m3 = userMsg("<system-notice>Background job finished</system-notice>", 4);
		const plan = reconcileConversation([m0, m1, m2, m3], synced);
		expect(plan.kind).toBe("resume");
		if (plan.kind === "resume") {
			expect(plan.toolResults.map(result => result.toolCallId)).toEqual(["agy_1"]);
			expect(plan.input.map(m => m.content)).toEqual([
				"<system-notice>Background job finished</system-notice>",
			]);
		}
	});

	test("allowTrailingToolResults validates toolCallId completeness and stays opt-in", () => {
		const m0 = userMsg("read two files", 1);
		const rawA1 = assistantMsg(
			[
				{ type: "toolCall", id: "c1", name: "read", arguments: { path: "a.ts" } },
				{ type: "toolCall", id: "c2", name: "read", arguments: { path: "b.ts" } },
			],
			undefined,
			2,
		);
		const digest = computeTranscriptDigest([m0, rawA1]);
		const a1 = { ...rawA1, providerPayload: { type: PROVIDER_PAYLOAD_TYPE, conversationId: "conv-parked", digest } } as AssistantMessage;
		const r1 = toolResultMsg("c1", "read", [{ type: "text", text: "A" }], false, 3);
		const r2 = toolResultMsg("c2", "read", [{ type: "text", text: "B" }], false, 4);
		const handoff = userMsg("summarize", 5);

		// Opt-in: ordinary calls without allowTrailingToolResults do not anchor past trailing toolResults
		expect(reconcileConversation([m0, a1, r1, r2, handoff], undefined).kind).toBe("fresh");
		// Complete matching set succeeds
		const ok = reconcileConversation([m0, a1, r1, r2, handoff], undefined, undefined, { allowTrailingToolResults: true });
		expect(ok.kind).toBe("resume_session");
		if (ok.kind === "resume_session") expect(ok.input).toHaveLength(3);
		// Missing, duplicate, or unknown toolCallId falls back to fresh
		expect(reconcileConversation([m0, a1, r1, handoff], undefined, undefined, { allowTrailingToolResults: true }).kind).toBe("fresh");
		expect(reconcileConversation([m0, a1, r1, r1, handoff], undefined, undefined, { allowTrailingToolResults: true }).kind).toBe("fresh");
		const bad = toolResultMsg("c3", "read", [{ type: "text", text: "X" }], false, 4);
		expect(reconcileConversation([m0, a1, r1, bad, handoff], undefined, undefined, { allowTrailingToolResults: true }).kind).toBe("fresh");
	});

	test("detects restart/divergence and selects resume_session when conversationId digest matches", () => {
		const m0 = userMsg("step 1", 1);
		const baseA1 = assistantMsg([{ type: "text", text: "done 1" }], undefined, 2);
		const digest1 = computeTranscriptDigest([m0, baseA1]);
		const a1 = assistantMsg(
			[{ type: "text", text: "done 1" }],
			{
				type: PROVIDER_PAYLOAD_TYPE,
				conversationId: "11111111-1111-4111-8111-111111111111",
				digest: digest1,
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
		expect(plan.kind).toBe("resume_session");
		if (plan.kind === "resume_session") {
			expect(plan.conversationId).toBe("11111111-1111-4111-8111-111111111111");
			expect(plan.accountHash).toBe("abc123");
			expect(plan.input.length).toBe(1);
			expect(plan.input[0]?.content).toBe("different step 2");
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

	test("cold replay preserves instructions, final answers and the active exchange without replaying private thinking", () => {
		const call = (id: string) => assistantMsg([{ type: "toolCall", id, name: "read", arguments: { path: id } }]);
		const messages = [
			userMsg("Keep this constraint"), call("old"), toolResultMsg("old", "read", [{ type: "text", text: "irrelevant".repeat(5000) }]),
			assistantMsg([{ type: "thinking", thinking: "old speculation".repeat(5000) }, { type: "text", text: "Confirmed answer" }]),
			call("pending"), toolResultMsg("pending", "read", [{ type: "text", text: "ACTIVE RESULT" }]), userMsg("Continue"),
		];
		const { blocks, totalBytes, omittedBytes } = buildReplayPromptBlocks(messages, 1024);
		const text = blocks.flatMap(b => b.type === "text" ? [b.text] : []).join("\n");
		expect(text).toMatch(/Keep this constraint[\s\S]+Confirmed answer[\s\S]+<tool_call id="pending"[\s\S]+ACTIVE RESULT[\s\S]+Continue/);
		expect(text).not.toContain("old speculation");
		expect(text).not.toContain('id="old"');
		expect(omittedBytes).toBeGreaterThan(0);
		expect(totalBytes).toBeLessThanOrEqual(1024);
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

	test("one ACP budget covers every result frame and the trailing instruction", () => {
		const results = ["first", "second"].map(id => toolResultMsg(id, "read", [{ type: "text", text: `start:${id}${"数据".repeat(60000)}end:${id}` }]));
		for (const detached of [false, true]) {
			const { prompt } = buildToolContinuation(results, [userMsg("new instruction")], detached);
			const text = prompt.flatMap(b => b.type === "text" ? [b.text] : []).join("\n");
			expect(Buffer.byteLength(text)).toBeLessThanOrEqual(180_000);
			for (const result of results) {
				expect(text).toContain(`id="${result.toolCallId}"`);
				expect(text).toContain(`start:${result.toolCallId}`);
				expect(text).toContain(`end:${result.toolCallId}`);
			}
			expect(text.endsWith("new instruction")).toBe(true);
		}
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

describe("reconcileConversation read-supersede & cross-restart structural digest", () => {
	test("tolerates [Superseded by a newer read of this file] in-memory without dropping warm resume", () => {
		const m0 = userMsg("read AGENTS.md", 1);
		const a0 = assistantMsg([{ type: "toolCall", id: "tc-r1", name: "read", arguments: { path: "AGENTS.md" } }], undefined, 2);
		const tr0 = toolResultMsg("tc-r1", "read", [{ type: "text", text: "1. Original AGENTS content" }], false, 3);
		const a1 = assistantMsg([{ type: "text", text: "Read it." }], undefined, 4);
		const synced = snapshotSyncedHistory([m0, a0, tr0, a1]);

		// OMP replaces earlier read of the same file in-place without setting prunedAt
		const supersededTr0 = toolResultMsg(
			"tc-r1",
			"read",
			[{ type: "text", text: "[Superseded by a newer read of this file]" }],
			false,
			3,
		);
		const plan = reconcileConversation([m0, a0, supersededTr0, a1, userMsg("next turn", 5)], synced);
		expect(plan.kind).toBe("resume");
		if (plan.kind === "resume") {
			expect(plan.input.map(m => m.content)).toEqual(["next turn"]);
		}
	});

	test("resumes session across restart via structureDigest after prunedAt, read-supersede, thinking strip, and image omission, while rejecting edited history", () => {
		const m0 = userMsg([
			{ type: "text", text: "inspect file" },
			{ type: "image", data: "AAAA", mimeType: "image/png" },
		], 1);
		const a0 = assistantMsg(
			[
				{ type: "thinking", thinking: "internal chain of thought" },
				{ type: "toolCall", id: "tc-1", name: "read", arguments: { path: "a.ts" } },
			],
			undefined,
			2,
		);
		const tr0 = toolResultMsg("tc-1", "read", [{ type: "text", text: "huge file body" }], false, 3);
		const body = [{ type: "thinking", thinking: "more thought" }, { type: "text", text: "Analysis complete." }];
		const baseA1 = assistantMsg(body, undefined, 4);
		const originalPrefix = [m0, a0, tr0, baseA1];
		const a1 = assistantMsg(
			body,
			{
				type: PROVIDER_PAYLOAD_TYPE,
				conversationId: "22222222-2222-4222-8222-222222222222",
				digest: computeTranscriptDigest(originalPrefix),
				structureDigest: computeStructuralTranscriptDigest(originalPrefix),
				accountHash: "acct1",
			},
			4,
		);

		// Simulate /restart where OMP stripped thinking, omitted old image, and superseded/pruned toolResult
		const restoredM0 = userMsg([
			{ type: "text", text: "inspect file" },
			{ type: "text", text: "[image omitted: provider image limit]" },
		], 1);
		const restoredA0 = assistantMsg(
			[{ type: "toolCall", id: "tc-1", name: "read", arguments: { path: "a.ts" } }],
			undefined,
			2,
		);
		const restoredTr0 = toolResultMsg(
			"tc-1",
			"read",
			[{ type: "text", text: "[Superseded by a newer read of this file]" }],
			false,
			3,
		);
		const restoredA1 = assistantMsg(
			[{ type: "text", text: "Analysis complete." }],
			(a1 as unknown as { providerPayload: Record<string, unknown> }).providerPayload,
			4,
		);

		const plan = reconcileConversation(
			[restoredM0, restoredA0, restoredTr0, restoredA1, userMsg("follow up after restart", 5)],
			undefined,
		);
		expect(plan.kind).toBe("resume_session");
		if (plan.kind === "resume_session") {
			expect(plan.conversationId).toBe("22222222-2222-4222-8222-222222222222");
			expect(plan.input.map(m => m.content)).toEqual(["follow up after restart"]);
		}

		const shakenTr0 = toolResultMsg(
			"tc-1",
			"read",
			[{ type: "text", text: "head\n[… 80 lines compacted (~1200 tokens)]" }],
			false,
			3,
		);
		expect(
			reconcileConversation(
				[restoredM0, restoredA0, shakenTr0, restoredA1, userMsg("follow up after shake", 5)],
				undefined,
			).kind,
		).toBe("resume_session");

		// Spoofed tool result with trailing `[shaken ...]` line MUST be rejected across both tracked and structural paths
		const spoofedShakenTr0 = toolResultMsg(
			"tc-1",
			"read",
			[{ type: "text", text: "TAMPERED\n[shaken ~1 tokens]" }],
			false,
			3,
		);
		const tracked = snapshotSyncedHistory(originalPrefix);
		expect(
			reconcileConversation(
				[restoredM0, restoredA0, spoofedShakenTr0, restoredA1, userMsg("follow up", 5)],
				undefined,
				() => tracked,
			).kind,
		).toBe("fresh");
		expect(
			reconcileConversation(
				[restoredM0, restoredA0, spoofedShakenTr0, restoredA1, userMsg("follow up", 5)],
				undefined,
			).kind,
		).toBe("fresh");

		const editedCall = assistantMsg([{ type: "toolCall", id: "tc-1", name: "read", arguments: { path: "b.ts" } }], undefined, 2);
		expect(reconcileConversation([restoredM0, editedCall, restoredTr0, restoredA1, userMsg("follow up", 5)], undefined).kind).toBe("fresh");

		const editedResult = toolResultMsg("tc-1", "read", [{ type: "text", text: "edited contents" }], false, 3);
		const editedImage = userMsg([{ type: "text", text: "inspect file" }, { type: "image", data: "BBBB", mimeType: "image/png" }], 1);
		for (const prefix of [[m0, a0, editedResult, a1], [editedImage, a0, tr0, a1]]) {
			for (const synced of [undefined, snapshotSyncedHistory(originalPrefix)]) {
				expect(reconcileConversation([...prefix, userMsg("next", 5)], synced).kind).toBe("fresh");
			}
		}

		// Real divergence (edited user prompt) MUST NOT match structureDigest
		const editedM0 = userMsg([{ type: "text", text: "inspect DIFFERENT file" }], 1);
		const diverged = reconcileConversation(
			[editedM0, restoredA0, restoredTr0, restoredA1, userMsg("follow up", 5)],
			undefined,
		);
		expect(diverged.kind).toBe("fresh");
	});

	test("keeps live resume and digests invariant when OMP rewrites $$SEC<N>$$ aliases to keyed secret placeholders", () => {
		const m0 = userMsg("upload code", 1);
		const a0Wire = assistantMsg(
			[
				{
					type: "toolCall",
					id: "tc-sec",
					name: "bash",
					arguments: { command: 'TOKEN="$$SEC14$$" curl -H "X: $$SEC2$$"', env: ["$$SEC14$$"] },
				},
			],
			undefined,
			2,
		);
		const synced = snapshotSyncedHistory([m0, a0Wire], ["tc-sec"]);

		// OMP persists and replays the same toolCall with canonical keyed secret placeholders
		const a0Persisted = assistantMsg(
			[
				{
					type: "toolCall",
					id: "tc-sec",
					name: "bash",
					arguments: {
						command: 'TOKEN="$$JWT_6QL9DDIMM8CL:M$$" curl -H "X: $$ABCD1234EFGH$$"',
						env: ["$$JWT_6QL9DDIMM8CL:M$$"],
					},
				},
			],
			undefined,
			2,
		);
		const tr0 = toolResultMsg("tc-sec", "bash", [{ type: "text", text: "Uploaded ok" }], false, 3);

		const plan = reconcileConversation([m0, a0Persisted, tr0], synced);
		expect(plan.kind).toBe("resume");
		if (plan.kind === "resume") {
			expect(plan.toolResults).toHaveLength(1);
			expect(plan.toolResults[0]!.toolCallId).toBe("tc-sec");
		}
		expect(computeTranscriptDigest([m0, a0Wire])).toBe(computeTranscriptDigest([m0, a0Persisted]));
		expect(computeStructuralTranscriptDigest([m0, a0Wire])).toBe(
			computeStructuralTranscriptDigest([m0, a0Persisted]),
		);

		// Non-SEC wire refs, short/numeric LaTeX, literal `$SEC$`, and own `__proto__` keys must stay distinct
		expect(computeTranscriptDigest([userMsg("compare $$IMG1$$", 1)])).not.toBe(
			computeTranscriptDigest([userMsg("compare $$IMG2$$", 1)]),
		);
		expect(computeTranscriptDigest([userMsg("compare $$IMG123456789$$", 1)])).not.toBe(
			computeTranscriptDigest([userMsg("compare $$IMG123456788$$", 1)]),
		);
		expect(computeTranscriptDigest([userMsg("num $$123456789012$$", 1)])).not.toBe(
			computeTranscriptDigest([userMsg("num $$123456789013$$", 1)]),
		);
		expect(computeTranscriptDigest([userMsg("math $$x^2$$", 1)])).not.toBe(
			computeTranscriptDigest([userMsg("math $$y^2$$", 1)]),
		);
		expect(computeTranscriptDigest([userMsg("year $$2025$$", 1)])).not.toBe(
			computeTranscriptDigest([userMsg("year $$2026$$", 1)]),
		);
		expect(computeTranscriptDigest([userMsg("code $$ABCD$$", 1)])).not.toBe(
			computeTranscriptDigest([userMsg("code $$WXYZ$$", 1)]),
		);
		expect(computeTranscriptDigest([userMsg("literal $SEC$", 1)])).not.toBe(
			computeTranscriptDigest([userMsg("literal $$SEC14$$", 1)]),
		);
		const protoCall = assistantMsg(
			[{ type: "toolCall", id: "tc-p", name: "eval", arguments: JSON.parse('{"__proto__":1}') }],
			undefined,
			2,
		);
		const emptyCall = assistantMsg(
			[{ type: "toolCall", id: "tc-p", name: "eval", arguments: {} }],
			undefined,
			2,
		);
		expect(computeTranscriptDigest([protoCall])).not.toBe(computeTranscriptDigest([emptyCall]));
		expect(computeStructuralTranscriptDigest([protoCall])).not.toBe(
			computeStructuralTranscriptDigest([emptyCall]),
		);

		// Nested array arguments still match when thinking is stripped (forcing matchParts / toolCallArgValueMatch)
		const withThinking = assistantMsg(
			[
				{ type: "thinking", thinking: "plan" },
				{ type: "toolCall", id: "tc-arr", name: "bash", arguments: { args: ["ok", "$$SEC14$$"] } },
			],
			undefined,
			2,
		);
		const withoutThinking = assistantMsg(
			[{ type: "toolCall", id: "tc-arr", name: "bash", arguments: { args: ["ok", "$$JWT_6QL9DDIMM8CL:M$$"] } }],
			undefined,
			2,
		);
		const arrSynced = snapshotSyncedHistory([m0, withThinking], ["tc-arr"]);
		const arrTr = toolResultMsg("tc-arr", "bash", [{ type: "text", text: "done" }], false, 3);
		expect(reconcileConversation([m0, withoutThinking, arrTr], arrSynced).kind).toBe("resume");
		const mutatedArray = assistantMsg(
			[{ type: "toolCall", id: "tc-arr", name: "bash", arguments: { args: ["changed", "$$JWT_6QL9DDIMM8CL:M$$"] } }],
			undefined,
			2,
		);
		expect(reconcileConversation([m0, mutatedArray, arrTr], arrSynced).kind).toBe("fresh");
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

	test("system instructions survive independent of OMP identity, language or task wording", () => {
		for (const prompt of ["You are omp's trusted coding assistant.\n\n# Engineering\n- Correctness.",
			"Summarize conversations. NEVER continue the conversation.", "按新模板提供下一轮的决策。", ""]) {
			expect(resolveEffectiveSystemPrompt(prompt, "none")).toBe(prompt);
			expect(resolveEffectiveSystemPrompt(prompt, undefined)).toBe(prompt);
		}
	});
});

describe("McpBridge Streamable HTTP MCP server & SSE progress keepalive", () => {
	test("enforces token auth, serves initialize/tools/list/tools/call, and streams SSE notifications/progress", async () => {
		const seenCalls: Array<{ name: string; conversationId?: string }> = [];
		const bridge = new McpBridge(
			[{ name: "big", description: "big tool", inputSchema: { type: "object", properties: {} } }],
			async (name, _args, conversationId) => {
				seenCalls.push({ name, conversationId });
				await Bun.sleep(60);
				return { content: [{ type: "text", text: `called:${name}` }] };
			},
			{ progressKeepaliveMs: 25 },
		);

		const authHeaders = {
			"content-type": "application/json",
			"x-omp-bridge-token": bridge.token,
		};

		try {
			const unauth = await fetch(bridge.url, {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize" }),
			});
			expect(unauth.status).toBe(403);

			const initRes = await fetch(bridge.url, {
				method: "POST",
				headers: authHeaders,
				body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize" }),
			});
			expect(initRes.status).toBe(200);
			const initJson = (await initRes.json()) as { id: number; result: { capabilities: unknown } };
			expect(initJson.id).toBe(1);
			expect(initJson.result.capabilities).toBeDefined();

			const listRes = await fetch(bridge.url, {
				method: "POST",
				headers: authHeaders,
				body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }),
			});
			expect(await listRes.text()).toContain("\"big\"");

			const callRes = await fetch(bridge.url, {
				method: "POST",
				headers: { ...authHeaders, accept: "application/json, text/event-stream" },
				body: JSON.stringify({
					jsonrpc: "2.0",
					id: 3,
					method: "tools/call",
					params: {
						name: "big",
						arguments: {},
						_meta: {
							"antigravity.google/conversation_id": "conv-42",
							progressToken: "pt-1",
						},
					},
				}),
			});
			expect(callRes.headers.get("content-type")).toContain("text/event-stream");
			const sseBody = await callRes.text();
			expect(seenCalls).toEqual([{ name: "big", conversationId: "conv-42" }]);
			expect(sseBody).toContain("notifications/progress");
			expect(sseBody).toContain("pt-1");
			expect(sseBody).toContain("called:big");

			const unknownRes = await fetch(bridge.url, {
				method: "POST",
				headers: authHeaders,
				body: JSON.stringify({ jsonrpc: "2.0", id: 4, method: "unknown/method" }),
			});
			expect(await unknownRes.text()).toContain("-32601");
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
						if (req.method === "initialize") {
							pushStdout({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { close: {} } } } });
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

		await client.initialize();
		// A stale capability declaration must not cause further probes.
		await expect(client.closeSession({ sessionId: "s-1" })).resolves.toBeUndefined();
		await client.closeSession({ sessionId: "s-2" });
		expect(sent.filter(r => r.method === "session/close")).toHaveLength(1);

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

			// Concurrent cold-start calls (e.g. parallel subagents) coalesce cleanly without corruption
			const concurrent = await Promise.all([
				ensureBridgeAgent(dir),
				ensureBridgeAgent(dir),
				ensureBridgeAgent(dir),
				ensureBridgeAgent(dir),
			]);
			expect(new Set(concurrent).size).toBe(1);
			expect(await Bun.file(writtenPath).text()).toBe(content);
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	});
});

describe("OMP feature compatibility fixes", () => {
	test("buildReplayPromptBlocks emits continuation prompt in USER_INPUT when transcript ends with toolResult", () => {
		const messages: Message[] = [
			userMsg("Check status", 1),
			assistantMsg([{ type: "toolCall", id: "tc-1", name: "bash", arguments: { command: "git status" } }], undefined, 2),
			toolResultMsg("tc-1", "bash", [{ type: "text", text: "clean working tree" }], false, 3),
		];
		const replay = buildReplayPromptBlocks(messages);
		const joined = replay.blocks.map(b => (b.type === "text" ? b.text : "")).join("\n");
		expect(joined).toContain("<conversation-checkpoint>");
		expect(joined).toContain("clean working tree");
		expect(joined).toContain("Continue from the latest tool result");
		expect(replay.totalBytes).toBeLessThan(192_000);
	});

	test("resolveAgyModelValue clamps effort levels and falls back to defaultLevel on suffixed rosters", () => {
		const carbonModel = {
			id: "gemini-4-carbon",
			thinking: { defaultLevel: "medium" },
		} as unknown as Parameters<typeof resolveAgyModelValue>[0];
		const suffixed = ["gemini-4-carbon-low", "gemini-4-carbon-medium", "gemini-4-carbon-high"];

		expect(resolveAgyModelValue(carbonModel, undefined, suffixed)).toBe("gemini-4-carbon-medium");
		expect(resolveAgyModelValue(carbonModel, "max", suffixed)).toBe("gemini-4-carbon-high");
		expect(resolveAgyModelValue(carbonModel, "xhigh", suffixed)).toBe("gemini-4-carbon-high");
		expect(resolveAgyModelValue(carbonModel, "minimal", suffixed)).toBe("gemini-4-carbon-low");
		expect(() => resolveAgyModelValue(carbonModel, "high", ["gemini-4-carbon-preview"])).toThrow("did not advertise");
		expect(() => resolveAgyModelValue(carbonModel, "low", [])).toThrow("did not advertise");
		expect(resolveAgyModelValue(carbonModel, "high", ["gemini-4-carbon", "gemini-4-carbon-high"])).toBe(
			"gemini-4-carbon",
		);
	});

	test("forced toolChoice narrows advertised tools, strips $schema, and appends directive", () => {
		const context = {
			messages: [userMsg("Judge this", 1)],
			tools: [
				{
					name: "read",
					description: "Read file",
					parameters: { $schema: "https://json-schema.org/draft/2020-12/schema", type: "object", properties: { path: { type: "string" } } },
				},
				{
					name: "respond",
					description: "Structured answer",
					parameters: { $schema: "https://json-schema.org/draft/2020-12/schema", type: "object", properties: { ok: { type: "boolean" } }, required: ["ok"] },
				},
			],
		} as unknown as Parameters<typeof normalizeTools>[0];

		expect(extractForcedToolName({ type: "tool", name: "respond" })).toBe("respond");
		expect(extractForcedToolName({ type: "function", name: "submit_judgment" })).toBe("submit_judgment");
		expect(extractForcedToolName({ type: "function", function: { name: "yield" } })).toBe("yield");

		expect(() => normalizeTools(context, { type: "tool", name: "unavailable" })).toThrow("unavailable");
		const narrowed = normalizeTools(context, { type: "tool", name: "respond" });
		expect(narrowed.map(t => t.name)).toEqual(["respond"]);
		expect("$schema" in narrowed[0]!.inputSchema).toBe(false);

		const sys = resolveEffectiveSystemPrompt("Base prompt", { type: "tool", name: "respond" }, narrowed);
		expect(sys).toContain("MUST respond by calling the `respond` tool");

		const reqSys = resolveEffectiveSystemPrompt("Base prompt", "required", narrowed);
		expect(reqSys).toContain("MUST call at least one available tool");
	});

	test("isEphemeralRequest isolates one-shot helper calls without providerSessionState while preserving stateful sessions", () => {
		const dummyTool = {
			name: "record_deltas",
			description: "Record deltas",
			parameters: { type: "object", properties: {} },
		};
		const withTool = { messages: [userMsg("extract", 1)], tools: [dummyTool] } as unknown as Parameters<
			typeof isEphemeralRequest
		>[0];
		const textOnlyFirst = { messages: [userMsg("summarize", 1)] } as unknown as Parameters<
			typeof isEphemeralRequest
		>[0];
		const textOnlyMulti = {
			messages: [userMsg("hi", 1), assistantMsg([{ type: "text", text: "hello" }], undefined, 2), userMsg("next", 3)],
		} as unknown as Parameters<typeof isEphemeralRequest>[0];

		// Sharpshooter extract/consolidate & forced-tool completeSimple calls (no providerSessionState)
		expect(isEphemeralRequest(withTool, { sessionId: "sess-1", toolChoice: "required" })).toBe(true);
		expect(isEphemeralRequest(withTool, { sessionId: "sess-1", toolChoice: "any" })).toBe(true);
		expect(
			isEphemeralRequest(withTool, { sessionId: "sess-1", toolChoice: { type: "tool", name: "record_deltas" } }),
		).toBe(true);

		// Mnemopi extract / text-only one-shot helpers (no tools, no assistant history, no providerSessionState)
		expect(isEphemeralRequest(textOnlyFirst, { sessionId: "sess-1" })).toBe(true);
		// Multi-turn text-only session with prior assistant history stays stateful
		expect(isEphemeralRequest(textOnlyMulti, { sessionId: "sess-1" })).toBe(false);

		// Subagent or tool-enabled loop without providerSessionState and non-forced toolChoice stays stateful
		expect(isEphemeralRequest(withTool, { sessionId: "sub-1" })).toBe(false);

		// Main agent session with providerSessionState stays stateful even with forced toolChoice
		const stateMap = new Map<string, never>();
		expect(isEphemeralRequest(withTool, { sessionId: "main:side:once", providerSessionState: stateMap })).toBe(true);
		expect(isEphemeralRequest(withTool, { sessionId: "main:side:conversation:thread", providerSessionState: stateMap })).toBe(false);
		// oneOff: true is always ephemeral (even with tools or assistant prefill)
		expect(isEphemeralRequest(withTool, { sessionId: "sess-1", oneOff: true })).toBe(true);
		expect(isEphemeralRequest(textOnlyMulti, { sessionId: "sess-1:title", oneOff: true })).toBe(true);
		// Main soft compaction summarizer (vt/Zt): main sessionId + main Map + cursorRole="fork" -> ephemeral!
		expect(
			isEphemeralRequest(textOnlyFirst, {
				sessionId: "sess-1",
				providerSessionState: stateMap,
				cursorRole: "fork",
			}),
		).toBe(true);
		// /btw thread (`:side:conversation:`) with cursorRole="fork" stays stateful
		expect(
			isEphemeralRequest(withTool, {
				sessionId: "sess-1:side:conversation:btw:1:0",
				providerSessionState: stateMap,
				cursorRole: "fork",
			}),
		).toBe(false);
		// Tool-less Worker subagent Turn 1 (providerSessionState stripped by RPC mirror, parentSessionId set) stays stateful
		expect(
			isEphemeralRequest(textOnlyFirst, {
				sessionId: "worker-sub-1",
				parentSessionId: "sess-1",
			}),
		).toBe(false);
		expect(
			isEphemeralRequest(withTool, {
				sessionId: "sess-1",
				providerSessionState: stateMap,
				toolChoice: "required",
			}),
		).toBe(false);
		// toolChoice: "none" is always ephemeral even with providerSessionState
		expect(
			isEphemeralRequest(textOnlyMulti, {
				sessionId: "sess-1",
				providerSessionState: stateMap,
				toolChoice: "none",
			}),
		).toBe(true);
	});

	test("defaultGeminiDir and defaultAgyOauthTokenPaths consistently honor PI_AGY_GEMINI_DIR", () => {
		const prev = process.env.PI_AGY_GEMINI_DIR;
		try {
			process.env.PI_AGY_GEMINI_DIR = "  /tmp/custom-gemini-dir  ";
			expect(defaultGeminiDir()).toBe("/tmp/custom-gemini-dir");
			expect(isolatedDefaultGeminiDir()).toBe("/tmp/custom-gemini-dir");
			expect(defaultAgyOauthTokenPaths()).toEqual([
				path.join("/tmp/custom-gemini-dir", "antigravity-cli", "antigravity-oauth-token"),
				path.join("/tmp/custom-gemini-dir", "jetski-standalone-oauth-token"),
			]);

			process.env.PI_AGY_GEMINI_DIR = "   ";
			expect(defaultGeminiDir().endsWith(`${path.sep}.gemini`)).toBe(true);
		} finally {
			if (prev === undefined) {
				delete process.env.PI_AGY_GEMINI_DIR;
			} else {
				process.env.PI_AGY_GEMINI_DIR = prev;
			}
		}
	});

	test("isAgyAcpArgv and OS process parsers match only agy acp processes", () => {
		expect(isAgyAcpArgv(["/usr/bin/agy", "acp", "--agent", "omp-antigravity-acp"])).toBe(true);
		expect(isAgyAcpArgv(["agy", "--gemini-dir", "/tmp/g", "acp", "--disable-telemetry"])).toBe(true);
		expect(isAgyAcpArgv(["C:\\bin\\agy.exe", "acp"])).toBe(true);
		expect(isAgyAcpArgv(["/usr/bin/agy", "usage", "--json"])).toBe(false);
		expect(isAgyAcpArgv(["/usr/bin/agy", "models"])).toBe(false);
		expect(isAgyAcpArgv(["/usr/bin/agy"])).toBe(false);
		expect(isAgyAcpArgv(["/opt/Antigravity/resources/bin/language_server", "acp"])).toBe(false);
		expect(isAgyAcpArgv(["/usr/bin/agy", "--", "acp"])).toBe(false);

		const bootSec = parseLinuxBootTimeSec("cpu 1 2 3\nbtime 1700000000\nprocesses 99\n");
		expect(bootSec).toBe(1700000000);
		// Comm containing spaces and parentheses must be parsed via lastIndexOf(")")
		const statLine =
			"2650168 (agy (acp) worker) S 2638522 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 12345 999";
		expect(parseLinuxProcStat(statLine, 1700000000, 100)).toEqual({
			ppid: 2638522,
			startedAtMs: 1700000000 * 1000 + 123450,
		});
		expect(parseLinuxStatusRealUid("Name:\tagy\nUid:\t1000\t1000\t1000\t1000\n")).toBe(1000);

		const darwin = parseDarwinPsOutput(
			[
				" 100 1 Thu Dec 10 12:00:00 2026 /usr/local/bin/agy acp --agent pi-tools",
				" 101 999 Thu Dec 10 12:05:00 2026 /usr/local/bin/agy acp --agent omp-antigravity-acp",
				" 102 1 Thu Dec 10 12:00:00 2026 /usr/local/bin/agy usage --json",
			].join("\n"),
			999,
		);
		expect(darwin).toHaveLength(1);
		expect(darwin[0]!.pid).toBe(100);
	});

	test("shouldPruneStaleAcpOnSwitch defaults true and honors opt-out values", () => {
		expect(shouldPruneStaleAcpOnSwitch({})).toBe(true);
		expect(shouldPruneStaleAcpOnSwitch({ PI_AGY_PRUNE_STALE_ACP: "1" })).toBe(true);
		expect(shouldPruneStaleAcpOnSwitch({ PI_AGY_PRUNE_STALE_ACP: "0" })).toBe(false);
		expect(shouldPruneStaleAcpOnSwitch({ PI_AGY_PRUNE_STALE_ACP: "false" })).toBe(false);
		expect(shouldPruneStaleAcpOnSwitch({ PI_AGY_PRUNE_STALE_ACP: "OFF" })).toBe(false);
	});

	test("pruneStaleExternalAgyAcp signals only processes strictly older than cutoffMs", async () => {
		const signaled: Array<{ pid: number; sig: NodeJS.Signals }> = [];
		const pruned = await pruneStaleExternalAgyAcp(10_000, {
			listProcesses: async () => [
				{ pid: 1001, ppid: 500, startedAtMs: 5_000, command: "/usr/bin/agy acp --agent old-pi" },
				{ pid: 1002, ppid: 501, startedAtMs: 9_999, command: "/usr/bin/agy acp --agent excluded" },
				{ pid: 1003, ppid: 502, startedAtMs: 10_000, command: "/usr/bin/agy acp --agent boundary" },
				{ pid: 1004, ppid: 503, startedAtMs: 12_000, command: "/usr/bin/agy acp --agent fresh-omp" },
			],
			excludePids: new Set([1002]),
			signalProcess: (pid, sig) => signaled.push({ pid, sig }),
		});
		expect(pruned).toEqual([1001]);
		expect(signaled).toEqual([{ pid: 1001, sig: "SIGTERM" }]);

		const hint = formatStaleExternalAgyAcpHint([
			{ pid: 2650168, startedAtMs: Date.UTC(2026, 11, 9, 15, 37, 35), command: "/usr/bin/agy acp" },
		]);
		expect(hint).toContain("PID 2650168");
		expect(hint).toContain("overwrite shared OAuth credentials");
	});

	test("AgyAccountMonitor triggers external stale prune with previousObservedAt cutoff only on real switches", async () => {
		let nowMs = 100_000;
		let currentId = "kr:sub:account-a";
		let reads = 0;
		const pruneCutoffs: number[] = [];
		const monitor = new AgyAccountMonitor({
			disableFsWatch: true,
			keyringPollMs: 0,
			now: () => nowMs,
			readFingerprint: async () => {
				reads++;
				return { id: currentId };
			},
			pruneExternalStaleAcp: async cutoffMs => {
				pruneCutoffs.push(cutoffMs);
				return [];
			},
		});

		try {
			await monitor.probe();
			expect(pruneCutoffs).toEqual([]);
			expect(reads).toBe(1);

			// Within maxAgeMs, probeIfStale uses cached value without hitting reader
			nowMs = 100_500;
			await monitor.probeIfStale(1_500);
			expect(reads).toBe(1);

			// Same account refresh after maxAgeMs advances previousObservedAt without pruning
			nowMs = 105_000;
			await monitor.probeIfStale(1_500);
			expect(reads).toBe(2);
			expect(pruneCutoffs).toEqual([]);

			// Account switches at 110_000 -> cutoff must be <= previousObservedAt (105_000)
			nowMs = 110_000;
			currentId = "kr:sub:account-b";
			await monitor.probe();
			expect(pruneCutoffs).toEqual([105_000]);
			expect(monitor.lastSwitchAt).toBe(110_000);
			expect(monitor.lastPreviousAccountObservedAt).toBe(105_000);
		} finally {
			monitor.dispose();
		}
	});

	test("coalescePromptBlocks collapses adjacent text blocks into one item while preserving image positions", () => {
		const mixed = coalescePromptBlocks([
			{ type: "text", text: "line-1" },
			{ type: "text", text: "" },
			{ type: "text", text: "line-2" },
			{ type: "image", data: "QUJD", mimeType: "image/png" },
			{ type: "text", text: "after-1" },
			{ type: "text", text: "after-2" },
		]);
		expect(mixed).toEqual([
			{ type: "text", text: "line-1\nline-2" },
			{ type: "image", data: "QUJD", mimeType: "image/png" },
			{ type: "text", text: "after-1\nafter-2" },
		]);

		// Large text-only tool result delivery collapses [header, body, footer] into 1 block
		const largeDelivery = buildToolResultDelivery({
			role: "toolResult",
			toolCallId: "tc-big",
			toolName: "read",
			content: [{ type: "text", text: "x".repeat(12_000) }],
			isError: false,
			timestamp: Date.now(),
		});
		expect(largeDelivery.prompt).toHaveLength(1);
		expect(largeDelivery.prompt[0]?.type).toBe("text");

		// Multi-turn text-only replay collapses into 1 prompt item (eliminating items=1122)
		const replay = buildReplayPromptBlocks([
			{ role: "user", content: "q1", timestamp: 1 },
			{
				role: "assistant",
				content: [{ type: "text", text: "a1" }],
				api: "omp-antigravity-acp",
				provider: "antigravity-acp",
				model: "gemini-4-neon",
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
				stopReason: "stop",
				timestamp: 2,
			},
			{ role: "user", content: "q2", timestamp: 3 },
		]);
		expect(replay.blocks).toHaveLength(1);
		expect(replay.blocks[0]?.type).toBe("text");
	});

	test("extractAgyWarningBanner & toAgyProviderError map multiline ToS appeal and Verify Account banners to non-retryable HTTP 403", () => {
		const realTosBanner =
			"\n\u26A0 This service has been disabled in this account for violation of Terms of Service. Please submit an appeal to continue using this product.\n\nSubmit Appeal: https://antigravity.google.com/appeal\n";
		const extracted = extractAgyWarningBanner(realTosBanner);
		expect(extracted).toContain("violation of Terms of Service");
		expect(extracted).toContain("https://antigravity.google.com/appeal");

		const err = toAgyProviderError(extracted!);
		expect(err).toBeInstanceOf(AccountBlockedError);
		expect(isAccountBlockedError(err)).toBe(true);
		expect(extractErrorHttpStatus(err)).toBe(403);
		expect(err.message).toContain("HTTP 403");
		expect(err.message).toContain("https://antigravity.google.com/appeal");
		// Must NOT look like a retryable 429/transient error to OMP's classifier
		expect(err.message).not.toMatch(/\b429\b|stream stall|connection reset|rate.?limit/i);

		const verifyBanner =
			"\n\u26A0 Verify your account to continue.\n\nVerify Account: https://accounts.google.com/verify\n";
		const verifyExtracted = extractAgyWarningBanner(verifyBanner);
		expect(verifyExtracted).toContain("Verify your account to continue.");
		const verifyErr = toAgyProviderError(verifyExtracted!);
		expect(verifyErr).toBeInstanceOf(AccountBlockedError);
		expect(extractErrorHttpStatus(verifyErr)).toBe(403);

		// Normal multi-line assistant prose starting with ⚠ must NOT be misclassified as an agy system banner
		const normalProse =
			"\u26A0\uFE0F 注意事项：\n1. 修改配置前先备份数据库\n2. 重启服务让改动生效";
		expect(extractAgyWarningBanner(normalProse)).toBeUndefined();

		// 429 quota error wrapper MUST NOT contain literal "rate limit" (which hijacks OMP's QUOTA_EXHAUSTED classifier)
		const quotaErr = toAgyProviderError("Quota reached for model gemini-4-neon (RESOURCE_EXHAUSTED)");
		expect(extractErrorHttpStatus(quotaErr)).toBe(429);
		expect(quotaErr.message.toLowerCase()).not.toContain("rate limit");
		expect(quotaErr.message).toContain("HTTP 429");
	});

	test("entryMatchesMessage & reconcileConversation match OMP 19.8.14 compactedAt, Stage 4 prose shakeRewriteAt, /drop-images, and backward anchors", () => {
		const imgBlock = { type: "image", data: "YWJj", mimeType: "image/png" };
		const u1 = userMsg(
			[
				{ type: "text", text: "Line 1\nLine 2\nLine 3\nLine 4" },
				imgBlock,
			],
			1,
		);
		const a1Call = assistantMsg(
			[{ type: "toolCall", id: "tc-m", name: "read", arguments: { path: "img.png" } }],
			undefined,
			2,
		);
		const tr1Media = toolResultMsg(
			"tc-m",
			"read",
			[{ type: "text", text: "Row A\nRow B\nRow C\nRow D" }, imgBlock],
			false,
			3,
		);
		const rawA1End = assistantMsg(
			[{ type: "text", text: "Paragraph one.\nParagraph two.\nParagraph three." }],
			undefined,
			4,
		);
		const snapshot = snapshotSyncedHistory([u1, a1Call, tr1Media, rawA1End], [], true, "msg-turn-1");
		const a1End = assistantMsg(rawA1End.content, {
			type: PROVIDER_PAYLOAD_TYPE,
			conversationId: "conv-omp-19",
			digest: snapshot.digest,
			structureDigest: snapshot.structureDigest,
			forkMessageId: "msg-turn-1",
		}, 4);

		// 1. Stage 4 prose line-compaction + /drop-images on u1 (shakeRewriteAt set, image block dropped without marker)
		const u1Mutated = {
			...userMsg([{ type: "text", text: "Line 1\nLine 4\n[… 2 lines compacted (~40 tokens)]" }], 1),
			shakeRewriteAt: 100,
		};
		// Without shakeRewriteAt, unfenced whole-prose compaction MUST NOT match
		const u1Unflagged = userMsg([{ type: "text", text: "Line 1\nLine 4\n[… 2 lines compacted (~40 tokens)]" }], 1);
		expect(entryMatchesMessage(snapshot.entries[0]!, u1Unflagged)).toBe(false);
		expect(entryMatchesMessage(snapshot.entries[0]!, u1Mutated)).toBe(true);

		// 2. Media-bearing toolResult compacted via Stage 2 `shake("compact")` (`compactedAt` without `prunedAt`)
		const tr1Compacted = {
			...toolResultMsg(
				"tc-m",
				"read",
				[{ type: "text", text: "Row A\n[… 3 lines compacted (~20 tokens)]" }, imgBlock],
				false,
				3,
			),
			compactedAt: 101,
		};
		expect(entryMatchesMessage(snapshot.entries[2]!, tr1Compacted)).toBe(true);
		// Adversarial compactedAt probes: changed toolName, flipped isError, or uncompacted arbitrary body MUST fail!
		expect(
			entryMatchesMessage(snapshot.entries[2]!, { ...tr1Compacted, toolName: "write" }),
		).toBe(false);
		expect(
			entryMatchesMessage(snapshot.entries[2]!, { ...tr1Compacted, isError: true }),
		).toBe(false);
		expect(
			entryMatchesMessage(snapshot.entries[2]!, {
				...toolResultMsg("tc-m", "read", [{ type: "text", text: "TAMPERED BODY" }, imgBlock], false, 3),
				compactedAt: 101,
			}),
		).toBe(false);

		// 3. Stage 4 whole-prose elision on assistant message (`shakeRewriteAt` set)
		const a1Shaken = {
			...assistantMsg([{ type: "text", text: "[shaken ~620 tokens — recover: read shake://1 (region 2)]" }], (a1End as unknown as { providerPayload: Record<string, unknown> }).providerPayload, 4),
			shakeRewriteAt: 102,
		};
		expect(entryMatchesMessage(snapshot.entries[3]!, a1Shaken)).toBe(true);

		// 4. Image-only user message after `/drop-images` (`[image removed]`), undecodable marker, and exact snapcompact middle omission
		const imgOnly = userMsg([imgBlock], 10);
		const imgOnlySnap = snapshotSyncedHistory([imgOnly]);
		expect(entryMatchesMessage(imgOnlySnap.entries[0]!, userMsg([{ type: "text", text: "[image removed]" }], 10))).toBe(true);
		expect(
			entryMatchesMessage(
				imgOnlySnap.entries[0]!,
				userMsg([{ type: "text", text: "[image omitted: undecodable image/png data (corrupt)]" }], 10),
			),
		).toBe(true);
		expect(
			entryMatchesMessage(
				imgOnlySnap.entries[0]!,
				userMsg([{ type: "text", text: "[image omitted: undecodable image data (unresolved blob reference)]" }], 10),
			),
		).toBe(true);
		for (const badMime of ["/", "image//png", "notamime"]) {
			expect(
				entryMatchesMessage(
					imgOnlySnap.entries[0]!,
					userMsg([{ type: "text", text: `[image omitted: undecodable ${badMime} data (corrupt)]` }], 10),
				),
			).toBe(false);
		}
		expect(
			entryMatchesMessage(
				imgOnlySnap.entries[0]!,
				userMsg([{ type: "text", text: "[image omitted: undecodable image/png data (corrupt)\nNEW USER INSTRUCTION]" }], 10),
			),
		).toBe(false);
		const validSnapMiddle = [
			"-------------- snapcompact image middle omitted",
			"1 archived image frame could not be included. 42 KB of base64 exceeded the per-request snapcompact payload budget. The compacted summary and visible text edges remain available.",
			"--------------",
		].join("\n");
		expect(entryMatchesMessage(imgOnlySnap.entries[0]!, userMsg([{ type: "text", text: validSnapMiddle }], 10))).toBe(true);
		// Appending trailing user instructions or wrong omitted frame count MUST fail!
		expect(
			entryMatchesMessage(
				imgOnlySnap.entries[0]!,
				userMsg([{ type: "text", text: `${validSnapMiddle}\nNEW USER INSTRUCTION` }], 10),
			),
		).toBe(false);
		expect(
			entryMatchesMessage(
				imgOnlySnap.entries[0]!,
				userMsg([{ type: "text", text: validSnapMiddle.replace("1 archived image frame", ",1,, archived image frame") }], 10),
			),
		).toBe(false);
		// Injecting arbitrary prose inside the snapcompact middle notice OR bypassing count via `shakeRewriteAt` MUST fail!
		expect(
			entryMatchesMessage(
				imgOnlySnap.entries[0]!,
				userMsg(
					[
						{
							type: "text",
							text: validSnapMiddle.replace(
								"42 KB of base64 exceeded the per-request snapcompact payload budget.",
								"INJECTED USER INSTRUCTION.",
							),
						},
					],
					10,
				),
			),
		).toBe(false);
		expect(
			entryMatchesMessage(imgOnlySnap.entries[0]!, {
				...userMsg([{ type: "text", text: "[2 images omitted: provider image limit]" }], 10),
				shakeRewriteAt: 200,
			}),
		).toBe(false);

		// 5. Backward anchor scan across unanchored `/btw` (`branchFromBtw`) or foreign fallback turn
		const btwQ = userMsg("quick side question", 5);
		const btwA = assistantMsg([{ type: "text", text: "side answer without payload" }], undefined, 6);
		const nextUser = userMsg("continue main task", 7);
		const plan = reconcileConversation(
			[u1Mutated, a1Call, tr1Compacted, a1Shaken, btwQ, btwA, nextUser],
			undefined,
			() => snapshot,
		);
		expect(plan.kind).toBe("resume_session");
		if (plan.kind === "resume_session") {
			expect(plan.conversationId).toBe("conv-omp-19");
			expect(plan.hasIntermediateTurns).toBe(true);
			expect(plan.input).toHaveLength(3);
		}
	});
});
