import { describe, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { AgyAccountTracker, readAgyAccountFingerprint } from "../src/account-switch.ts";
import { parseAgyModelsOutput } from "../src/models.ts";
import type { Message } from "@oh-my-pi/pi-ai";
import { applyAcpUsageToOutput, buildPromptBlocks, computeHistoryFingerprints, extractTrailingParkedStep, hasHistoryDiverged, sanitizeSystemPrompt } from "../src/host.ts";

function fakeJwt(payload: Record<string, unknown>): string {
	const header = Buffer.from(JSON.stringify({ alg: "RS256" })).toString("base64url");
	const body = Buffer.from(JSON.stringify(payload)).toString("base64url");
	return `${header}.${body}.sig`;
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
		expect((neon?.thinking as { efforts?: string[] } | undefined)?.efforts).toEqual([
			"low",
			"medium",
			"high",
			"xhigh",
		]);

		const claude = models.find(m => m.id === "claude-opus-5-5");
		expect(claude?.contextWindow).toBe(200_000);
	});
});

describe("AgyAccountTracker", () => {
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

			const fp = await readAgyAccountFingerprint([tokenFile], null);
			expect(fp?.email).toBe("b@example.com");
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	});
});


describe("host history sync & stdin budget", () => {
	const userMsg = (text: string): Message =>
		({ role: "user", content: text, timestamp: Date.now() }) as unknown as Message;
	const assistantMsg = (text: string): Message =>
		({ role: "assistant", content: [{ type: "text", text }], timestamp: Date.now() }) as unknown as Message;

	test("detects compaction/rewind/fork divergence without false positives on normal append", () => {
		const turn1 = [userMsg("hello"), assistantMsg("hi")];
		const fp1 = computeHistoryFingerprints(turn1);

		// Normal multi-turn append — should NOT diverge
		const turn2 = [...turn1, userMsg("next"), assistantMsg("ok")];
		expect(hasHistoryDiverged(fp1, computeHistoryFingerprints(turn2))).toBe(false);

		// Rewind (shorter history) — MUST diverge
		expect(hasHistoryDiverged(fp1, computeHistoryFingerprints([userMsg("hello")]))).toBe(true);

		// Compaction (summary replaced earlier messages) — MUST diverge
		const compacted = [userMsg("<summary>compacted</summary>"), assistantMsg("ack")];
		expect(hasHistoryDiverged(fp1, computeHistoryFingerprints(compacted))).toBe(true);
	});

	test("bounds <prior_conversation> below ACP stdin byte limit while keeping latest turns", () => {
		const messages: Message[] = [
			userMsg("old-1 " + "a".repeat(5000)),
			assistantMsg("old-2 " + "b".repeat(5000)),
			userMsg("recent-1 " + "c".repeat(1000)),
			assistantMsg("recent-2 " + "d".repeat(1000)),
			userMsg("current prompt"),
		];
		const blocks = buildPromptBlocks(messages, true, 4000);
		expect(blocks.length).toBe(2);
		const historyText = String(blocks[0]?.text ?? "");
		expect(Buffer.byteLength(historyText, "utf8")).toBeLessThanOrEqual(4200);
		expect(historyText).toContain("[Earlier messages omitted to fit ACP stdin limit]");
		expect(historyText).toContain("recent-2");
		expect(String(blocks[1]?.text ?? "")).toBe("current prompt");
	});
});


describe("sanitizeSystemPrompt", () => {
	test("strips default OMP/Pi identity sentences while preserving user instructions", () => {
		const input = "You are omp's trusted coding assistant. Follow AGENTS.md strictly.";
		expect(sanitizeSystemPrompt(input)).toBe("Follow AGENTS.md strictly.");
	});
});


describe("mid-turn parked resumption & replay safety", () => {
	test("extractTrailingParkedStep preserves toolResult when followed by async-result/steering user messages", () => {
		const messages = [
			{ role: "user", content: "implement feature", timestamp: 1 },
			{ role: "assistant", content: [{ type: "toolCall", id: "tc_1", name: "vibe_wait", arguments: {} }], timestamp: 2 },
			{ role: "toolResult", toolCallId: "tc_1", toolName: "vibe_wait", content: [{ type: "text", text: "done" }], isError: false, timestamp: 3 },
			{ role: "user", content: "<system-notice>Background job finished</system-notice>", timestamp: 4 },
		] as unknown as Message[];

		const step = extractTrailingParkedStep(messages);
		expect(step.results.map(r => r.toolCallId)).toEqual(["tc_1"]);
		expect(step.trailingUserTexts).toEqual(["<system-notice>Background job finished</system-notice>"]);
	});

	test("buildPromptBlocks never drops post-user tool progress or replays stale user prompt on mid-turn restart", () => {
		const messages = [
			{ role: "user", content: "Original 20-minute-old request", timestamp: 1 },
			{ role: "assistant", content: [{ type: "toolCall", id: "tc_1", name: "todo", arguments: { op: "done" } }], timestamp: 2 },
			{ role: "toolResult", toolCallId: "tc_1", toolName: "todo", content: [{ type: "text", text: "Remaining items (2)" }], isError: false, timestamp: 3 },
		] as unknown as Message[];

		const blocks = buildPromptBlocks(messages, true);
		const joined = blocks.map(b => String(b.text ?? "")).join("\n");
		expect(joined).toContain("Remaining items (2)");
		expect(blocks[blocks.length - 1]?.text).toContain("Continue from the latest tool results");
		expect(blocks[blocks.length - 1]?.text).not.toContain("Original 20-minute-old request");
	});

	test("buildPromptBlocks forwards all consecutive trailing user messages on warm turns", () => {
		const messages = [
			{ role: "user", content: "initial", timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: "working" }], timestamp: 2 },
			{ role: "user", content: "async-result-1", timestamp: 3 },
			{ role: "user", content: "async-result-2", timestamp: 4 },
		] as unknown as Message[];

		const blocks = buildPromptBlocks(messages, false);
		expect(blocks.map(b => b.text)).toEqual(["async-result-1", "async-result-2"]);
	});
});


describe("applyAcpUsageToOutput", () => {
	test("maps usage_update.used to contextTokens, forwards cacheRead/reasoningTokens, and delegates cost to OMP", () => {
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

		applyAcpUsageToOutput(usage, { sessionUpdate: "usage_update", used: 42_000, size: 1_048_576 });
		expect(usage.contextTokens).toBe(42_000);

		let costCalls = 0;
		const fakeModel = { id: "gemini-4-neon" } as never;
		applyAcpUsageToOutput(
			usage,
			{ inputTokens: 10_000, outputTokens: 500, cachedReadTokens: 90_000, cachedWriteTokens: 0, thoughtTokens: 120 },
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
});


describe("ephemeral injection resilience", () => {
	test("dropping or replacing transient <memories>/reminder user messages does not trigger false historyDiverged", () => {
		const turn1 = [
			{ role: "user", content: "first question", timestamp: 1 },
			{ role: "user", content: "<memories>recalled fact A</memories>", timestamp: 2 },
		] as unknown as Message[];
		const turn2Prior = [
			{ role: "user", content: "first question", timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: "first answer" }], timestamp: 3 },
		] as unknown as Message[];

		const prevFp = computeHistoryFingerprints(turn1);
		const nextFp = computeHistoryFingerprints(turn2Prior);
		expect(hasHistoryDiverged(prevFp, nextFp)).toBe(false);
	});
});


describe("1 MiB ACP frame ceiling protection", () => {
	test("caps a single 2 MB soft-compaction user message safely below the 1 MiB JSON-RPC scanner limit while keeping tail instructions", () => {
		const huge = "HEADER_ANCHOR\n" + "long transcript line\n".repeat(100_000) + "\n## Goal\nTAIL_INSTRUCTION";
		const messages = [{ role: "user", content: huge, timestamp: 1 }] as unknown as Message[];
		const blocks = buildPromptBlocks(messages, false);
		const jsonBytes = Buffer.byteLength(JSON.stringify(blocks), "utf8");
		expect(jsonBytes).toBeLessThan(900_000);
		expect(String(blocks[0]?.text)).toContain("HEADER_ANCHOR");
		expect(String(blocks[0]?.text)).toContain("TAIL_INSTRUCTION");
	});
});
