import { describe, expect, test } from "bun:test";
import type { Message, ToolResultMessage } from "@oh-my-pi/pi-ai";
import {
	assertPromptBudget,
	buildReplayPromptBlocks,
	buildToolContinuation,
	DEFAULT_MAX_REPLAY_BYTES,
	type AcpPromptBlock,
} from "../src/reconcile.ts";

const text = (text: string) => ({ type: "text" as const, text });
const user = (content: string): Message => ({ role: "user", content, timestamp: 1 });
const developer = (content: string) => ({ role: "developer", content, timestamp: 1 }) as unknown as Message;
const assistant = (...content: Record<string, unknown>[]) => ({ role: "assistant", content, timestamp: 2 }) as unknown as Message;
const result = (id: string): ToolResultMessage => ({
	role: "toolResult", toolCallId: id, toolName: "read", isError: false, timestamp: 3,
	content: [text(`start:${id}${"资料".repeat(4000)}end:${id}`)],
});
const joined = (blocks: AcpPromptBlock[]) => blocks.flatMap(b => b.type === "text" ? [b.text] : []).join("\n");

describe("ACP prompt budget", () => {
	test("cold and hot input share the coalesced UTF-8 boundary including all trailing instructions", () => {
		const live = [developer("约束"), user("continue\n ")];
		const expected = "约束\ncontinue\n ";
		const bytes = Buffer.byteLength(expected) + 2;
		const replay = buildReplayPromptBlocks([assistant(text("old")), ...live], bytes);
		expect(replay.blocks).toEqual([text(expected)]);
		expect(replay.totalBytes).toBe(bytes);
		expect(replay.omittedBytes).toBeGreaterThan(0);
		expect(() => buildReplayPromptBlocks(live, bytes - 1)).toThrow(/input too large.*split/i);
		const blocks = [text("约束"), text("continue\n ")];
		assertPromptBudget(blocks, bytes);
		expect(() => assertPromptBudget(blocks, bytes - 1)).toThrow(/input too large/i);
	});

	test("images interrupt text coalescing without spending their binary size on USER_INPUT", () => {
		const image = { type: "image" as const, mimeType: "image/png", data: "AAAA" };
		const blocks = [text("a"), image, text("b")];
		assertPromptBudget(blocks, 6);
		expect(() => assertPromptBudget(blocks, 5)).toThrow(/input too large/i);
	});

	test("a configured budget cannot bypass the provider cap", () => {
		const input = "x".repeat(DEFAULT_MAX_REPLAY_BYTES - 2);
		expect(buildReplayPromptBlocks([user(input)]).blocks).toEqual([text(input)]);
		expect(() => assertPromptBudget([text(`${input}!`)])).toThrow(/input too large/i);
		expect(() => buildReplayPromptBlocks([user(`${input}!`)], Infinity)).toThrow(/input too large/i);
	});

	test("one-shot history is complete at the exact boundary or explicitly rejected", () => {
		const history = [user("source"), assistant({ type: "thinking", thinking: "private" }, text("答复")), user("next")];
		const strict = { requireFullHistory: true };
		const full = buildReplayPromptBlocks(history, undefined, strict);
		expect(joined(full.blocks)).toMatch(/source[\s\S]*答复[\s\S]*next$/);
		expect(joined(full.blocks)).not.toContain("private");
		expect(full.omittedBytes).toBe(0);
		expect(buildReplayPromptBlocks(history, full.totalBytes, strict)).toEqual(full);
		expect(buildReplayPromptBlocks(history, full.totalBytes)).toEqual(full);
		expect(() => buildReplayPromptBlocks(history, full.totalBytes - 1, strict)).toThrow(/context too large.*OMP/i);
		expect(() => buildReplayPromptBlocks(history, 5, strict)).toThrow(/input too large/i);
	});

	test("the newest parallel exchange gets space before older turns, never splitting its call labels", () => {
		const ids = ["first", "second"];
		const input = "next\n";
		const replay = buildReplayPromptBlocks([
			user("old".repeat(400)),
			assistant(...ids.map(id => ({ type: "toolCall", name: "read", id, arguments: { path: id } }))),
			...ids.map(result), user(input),
		], 1800);
		const body = joined(replay.blocks);
		expect(replay.totalBytes).toBeLessThanOrEqual(1800);
		expect(body.endsWith(input)).toBe(true);
		expect(body).not.toContain("\uFFFD");
		for (const id of ids) {
			expect(body).toContain(`<tool_call id="${id}"`);
			expect(body).toContain(`<tool_result id="${id}"`);
			expect(body).toContain(`start:${id}`);
			expect(body).toContain(`end:${id}`);
		}
	});

	test("a result-only continuation cannot evict the task that requested the tool", () => {
		const messages = [user("审计但不改动"), developer("Preserve all signatures"),
			assistant({ type: "toolCall", name: "read", id: "live", arguments: {} }), result("live")];
		const replay = buildReplayPromptBlocks(messages, 1200);
		expect(joined(replay.blocks)).toMatch(/审计但不改动[\s\S]*Preserve all signatures[\s\S]*start:live[\s\S]*end:live/);
		expect(replay.totalBytes).toBeLessThanOrEqual(1200);
		expect(() => buildReplayPromptBlocks(messages, 160)).toThrow(/context too large/i);
	});

	for (const detached of [false, true]) {
		test(`${detached ? "detached" : "steered"} results never take bytes from live input`, () => {
			const results = [result("first"), result("second")];
			const input = "约".repeat(59000);
			const { prompt } = buildToolContinuation(results, [developer("keep"), user(input)], detached);
			assertPromptBudget(prompt);
			expect(joined(prompt).endsWith(`keep\n${input}`)).toBe(true);
			const exact = "a".repeat(DEFAULT_MAX_REPLAY_BYTES - 2);
			expect(() => buildToolContinuation(results, [user(exact)], detached)).toThrow(/context too large/i);
			expect(() => buildToolContinuation(results, [user(`${exact}!`)], detached)).toThrow(/input too large/i);
		});
	}
});
