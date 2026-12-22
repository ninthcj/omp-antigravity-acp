import { Database } from "bun:sqlite";
import { describe, expect, test } from "bun:test";
import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import type { ToolResultMessage } from "@oh-my-pi/pi-ai";
import {
	cloneShakenConversationDb,
	collectShakenToolReplacements,
	rewriteSteeredToolResultText,
	sha256Hex,
	transformStepProtoBytes,
	type ShakenToolReplacement,
} from "../src/db-shake.ts";
import { snapshotSyncedHistory } from "../src/reconcile.ts";

function protoVarintBig(n: bigint): Uint8Array {
	const out: number[] = [];
	let v = BigInt.asUintN(64, n);
	while (v >= 0x80n) {
		out.push(Number(v & 0x7fn) | 0x80);
		v >>= 7n;
	}
	out.push(Number(v));
	return new Uint8Array(out);
}

function protoVarint(n: number): Uint8Array {
	return protoVarintBig(BigInt(n));
}

function protoBytesField(fieldNumber: number, payload: Uint8Array | string): Uint8Array {
	const data = typeof payload === "string" ? new TextEncoder().encode(payload) : payload;
	const tag = protoVarint((fieldNumber << 3) | 2);
	const len = protoVarint(data.length);
	const out = new Uint8Array(tag.length + len.length + data.length);
	out.set(tag, 0);
	out.set(len, tag.length);
	out.set(data, tag.length + len.length);
	return out;
}

function protoVarintField(fieldNumber: number, value: number): Uint8Array {
	const tag = protoVarint((fieldNumber << 3) | 0);
	const val = protoVarint(value);
	const out = new Uint8Array(tag.length + val.length);
	out.set(tag, 0);
	out.set(val, tag.length);
	return out;
}

function concatBytes(...parts: Uint8Array[]): Uint8Array {
	const total = parts.reduce((s, p) => s + p.length, 0);
	const out = new Uint8Array(total);
	let off = 0;
	for (const p of parts) {
		out.set(p, off);
		off += p.length;
	}
	return out;
}

function toolResultMsg(id: string, name: string, text: string, isError = false): ToolResultMessage {
	return {
		role: "toolResult",
		toolCallId: id,
		toolName: name,
		content: [{ type: "text", text }],
		isError,
		timestamp: 1,
	};
}

describe("db-shake Copy-on-Write trajectory compaction", () => {
	test("rewriteSteeredToolResultText preserves literal </tool_result> inside source code and untouched sibling blocks", () => {
			const codeWithLiteralClose = [
			"export function example() {",
			'  const open = "<tool_result id=\\"fake\\" name=\\"read\\">";',
			'  const footer = "</tool_result>";',
			"  return (open + footer).repeat(400);",
			"}",
			"x".repeat(20_000),
		].join("\n");
		const siblingBody = "untouched sibling output";
		const steeredInput = [
			`<tool_result id="c1" name="read">`,
			codeWithLiteralClose,
			`</tool_result>`,
			`<tool_result id="c2" name="bash">`,
			siblingBody,
			`</tool_result>`,
			"Explain </tool_result> here.",
		].join("\n");

		const replacements = new Map<string, ShakenToolReplacement>([
			[
				"c1",
				{
					toolCallId: "c1",
					toolName: "read",
					isError: false,
					originalTextSha256: sha256Hex(codeWithLiteralClose),
					originalTextBytes: Buffer.byteLength(codeWithLiteralClose),
					currentText: "[shaken ~5200 tokens]",
					currentTextBytes: Buffer.byteLength("[shaken ~5200 tokens]"),
				},
			],
		]);

		const res = rewriteSteeredToolResultText(steeredInput, replacements);
		expect(res.changed).toBe(true);
		expect(res.text).toBe(
			[
				`<tool_result id="c1" name="read">`,
				"[shaken ~5200 tokens]",
				`</tool_result>`,
				`<tool_result id="c2" name="bash">`,
				siblingBody,
				`</tool_result>`,
				"Explain </tool_result> here.",
			].join("\n"),
		);
	});

	test("handles 64-bit/10-byte varints, FIFO duplicate inline outputs, minimum actual savings, and never corrupts nested binary messages", () => {
		const tempGemini = mkdtempSync(path.join(tmpdir(), "agy-db-edge-"));
		try {
			const convDir = path.join(tempGemini, "antigravity-cli", "conversations");
			mkdirSync(convDir, { recursive: true });
			const srcConvId = randomUUID();
			const srcTrajId = randomUUID();
			const srcDbPath = path.join(convDir, `${srcConvId}.db`);

			const dupInline = "dup_inline_output_".repeat(600); // ~10.8KB each
			// Include a 64-bit timestamp > 2^35 and a 10-byte negative int64 (-1n) varint!
			const ts64 = concatBytes(protoVarint((2 << 3) | 0), protoVarintBig(1n << 40n));
			const neg64 = concatBytes(protoVarint((3 << 3) | 0), protoVarintBig(-1n));

			const makeInlineStep = () =>
				concatBytes(
					protoVarintField(1, 132),
					ts64,
					neg64,
					protoBytesField(5, concatBytes(protoBytesField(1, srcTrajId), protoBytesField(2, srcConvId), protoBytesField(3, dupInline))),
				);

			// Construct a valid nested binary protobuf message that contains `<tool_result id="c_bad">` inside a sub-field
			// plus binary control tag bytes (field 1 varint 0x08 0x01) — must recurse cleanly and NEVER corrupt inner length prefix!
			const badSteeredBody = "z".repeat(18_000);
			const validNestedStep14 = concatBytes(
				protoVarintField(1, 14),
				ts64,
				protoBytesField(
					5,
					concatBytes(
						protoVarintField(1, 1), // 0x08 0x01 binary tag inside nested message
						protoBytesField(2, `<tool_result id="c_steered" name="read">\n${badSteeredBody}\n</tool_result>\nExplain </tool_result> here`),
					),
				),
			);

			const db = new Database(srcDbPath);
			db.exec(`
				CREATE TABLE trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text);
				CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer, step_payload blob);
			`);
			db.query("INSERT INTO trajectory_meta VALUES (?, ?)").run(srcTrajId, srcConvId);
			db.query("INSERT INTO steps VALUES (0, 132, ?)").run(makeInlineStep());
			db.query("INSERT INTO steps VALUES (1, 132, ?)").run(makeInlineStep());
			db.query("INSERT INTO steps VALUES (2, 14, ?)").run(validNestedStep14);
			db.close();

			// OMP leaves the FIRST duplicate intact and shakes the LAST TWO duplicates (adversarial positional order!)
			const synced = snapshotSyncedHistory([
				toolResultMsg("call_dup_1", "bash", dupInline),
				toolResultMsg("call_dup_2", "bash", dupInline),
				toolResultMsg("c_steered", "read", badSteeredBody),
			]);
			const afterShake = [
				toolResultMsg("call_dup_1", "bash", dupInline), // FIRST stays UNTOUCHED!
				toolResultMsg("call_dup_2", "bash", "[shaken ~2700 tokens]"), // SECOND is shaken!
				toolResultMsg("c_steered", "read", "[shaken ~4500 tokens]"),
			];
			const collected = collectShakenToolReplacements(synced, afterShake);
			expect(collected.replacements).toHaveLength(2);

			const newId = cloneShakenConversationDb({
				geminiDir: tempGemini,
				sourceConversationId: srcConvId,
				replacements: collected.replacements,
				inlineFifoBySha256: collected.inlineFifoBySha256,
			});
			expect(newId).toBeTruthy();

			const dstDb = new Database(path.join(convDir, `${newId}.db`), { readonly: true });
			const rows = dstDb.query("SELECT idx, step_type, step_payload FROM steps ORDER BY idx").all() as Array<{
				idx: number;
				step_type: number;
				step_payload: Uint8Array;
			}>;
			dstDb.close();

			// First duplicate remained full length; second duplicate was shaken!
			expect(Buffer.from(rows[0]!.step_payload).toString("utf8")).toContain(dupInline);
			expect(Buffer.from(rows[1]!.step_payload).toString("utf8")).toContain("[shaken ~2700 tokens]");

			// Step 2 (nested protobuf with 64-bit varint + trailing `Explain </tool_result> here`) remains a 100% valid nested protobuf message!
			const reparsed = transformStepProtoBytes(new Uint8Array(rows[2]!.step_payload), {
				stepType: 14,
				uuidPairs: [{ from: new TextEncoder().encode(newId!), to: new TextEncoder().encode(srcConvId) }],
				bySha256Queues: new Map(),
				byToolCallId: new Map([["probe_id", collected.replacements[1]!]]),
			});
			expect(reparsed).not.toBeNull();
			expect(Buffer.from(rows[2]!.step_payload).toString("utf8")).toContain("Explain </tool_result> here");

			// Partial compaction below minSavedBytes rejects and cleans up clone file!
			const unshakenAttempt = cloneShakenConversationDb({
				geminiDir: tempGemini,
				sourceConversationId: srcConvId,
				minSavedBytes: 16 * 1024,
				replacements: [
					{
						toolCallId: "non_existent_id",
						toolName: "read",
						isError: false,
						originalTextSha256: sha256Hex("not_in_db".repeat(3000)),
						originalTextBytes: 27_000,
						currentText: "[shaken]",
						currentTextBytes: 8,
					},
				],
			});
			expect(unshakenAttempt).toBeUndefined();
			expect(readdirSync(convDir).sort()).toEqual([`${newId}.db`, `${srcConvId}.db`].sort());
		} finally {
			rmSync(tempGemini, { recursive: true, force: true });
		}
	});

	test("cloneShakenConversationDb compacts step_type 14 & 132 without mutating source DB or step_type 15 signatures", () => {
		const tempGemini = mkdtempSync(path.join(tmpdir(), "agy-db-shake-"));
		try {
			const convDir = path.join(tempGemini, "antigravity-cli", "conversations");
			mkdirSync(convDir, { recursive: true });
			const srcConvId = randomUUID();
			const srcTrajId = randomUUID();
			const srcDbPath = path.join(convDir, `${srcConvId}.db`);

			const inlineBig = "inline_line\n".repeat(600); // ~7.2KB inline MCP result
			const steeredBig = "steered_payload_".repeat(1200); // ~19.2KB steered result
			const signatureBytes = new Uint8Array([0x58, 0x45, 0x63, 0x71, 0x61, 0xff, 0x00, 0x9a, 0xbb]);

			const step132 = concatBytes(
				protoVarintField(1, 132),
				protoBytesField(
					5,
					concatBytes(
						protoBytesField(1, srcTrajId),
						protoBytesField(2, srcConvId),
						protoBytesField(3, protoBytesField(1, inlineBig)),
					),
				),
			);
			const step14 = concatBytes(
				protoVarintField(1, 14),
				protoBytesField(
					5,
					concatBytes(
						protoBytesField(1, srcTrajId),
						protoBytesField(2, srcConvId),
						protoBytesField(
							4,
							`<tool_result id="call_big" name="read">\n${steeredBig}\n</tool_result>\nNext question`,
						),
					),
				),
			);
			const step15 = concatBytes(
				protoVarintField(1, 15),
				protoBytesField(
					5,
					concatBytes(
						protoBytesField(1, srcTrajId),
						protoBytesField(2, srcConvId),
						protoBytesField(6, signatureBytes),
						protoBytesField(7, `Model mentions ${inlineBig.slice(0, 20)}`),
					),
				),
			);

			const db = new Database(srcDbPath);
			db.exec(`
				CREATE TABLE trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text, trajectory_type integer, source integer);
				CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0, step_payload blob);
			`);
			db.query("INSERT INTO trajectory_meta VALUES (?, ?, 4, 17)").run(srcTrajId, srcConvId);
			db.query("INSERT INTO steps VALUES (0, 132, ?)").run(step132);
			db.query("INSERT INTO steps VALUES (1, 14, ?)").run(step14);
			db.query("INSERT INTO steps VALUES (2, 15, ?)").run(step15);
			db.close();

			const srcBytesBefore = readFileSync(srcDbPath);

			const synced = snapshotSyncedHistory([
				toolResultMsg("call_inline", "bash", inlineBig),
				toolResultMsg("call_big", "read", steeredBig),
			]);
			const shakenMessages = [
				toolResultMsg("call_inline", "bash", "[shaken ~1800 tokens]"),
				toolResultMsg("call_big", "read", "[shaken ~4800 tokens]"),
			];
			const collected = collectShakenToolReplacements(synced, shakenMessages);
			expect(collected.replacements).toHaveLength(2);
			expect(collected.savedBytes).toBeGreaterThan(20_000);

			const newConvId = cloneShakenConversationDb({
				geminiDir: tempGemini,
				sourceConversationId: srcConvId,
				replacements: collected.replacements,
			});
			expect(newConvId).toBeTruthy();
			expect(newConvId).not.toBe(srcConvId);

			// Source DB is 100% byte-identical (untouched)
			expect(Buffer.compare(readFileSync(srcDbPath), srcBytesBefore)).toBe(0);

			const dstDbPath = path.join(convDir, `${newConvId}.db`);
			expect(existsSync(dstDbPath)).toBe(true);
			const dstDb = new Database(dstDbPath, { readonly: true });
			const meta = dstDb.query("SELECT trajectory_id, cascade_id FROM trajectory_meta").get() as {
				trajectory_id: string;
				cascade_id: string;
			};
			expect(meta.cascade_id).toBe(newConvId!);
			expect(meta.trajectory_id).not.toBe(srcTrajId);

			const rows = dstDb.query("SELECT idx, step_type, step_payload FROM steps ORDER BY idx").all() as Array<{
				idx: number;
				step_type: number;
				step_payload: Uint8Array;
			}>;
			dstDb.close();

			// Step 0 (132) & Step 1 (14) shrank dramatically and contain shaken markers + new UUIDs
			expect(rows[0]!.step_payload.byteLength).toBeLessThan(300);
			expect(Buffer.from(rows[0]!.step_payload).toString("utf8")).toContain("[shaken ~1800 tokens]");
			expect(Buffer.from(rows[0]!.step_payload).toString("utf8")).toContain(newConvId!);

			expect(rows[1]!.step_payload.byteLength).toBeLessThan(300);
			expect(Buffer.from(rows[1]!.step_payload).toString("utf8")).toContain("[shaken ~4800 tokens]");
			expect(Buffer.from(rows[1]!.step_payload).toString("utf8")).toContain("Next question");

			// Step 2 (15, model response) retains exact binary thought signature bytes and same byte length!
			expect(rows[2]!.step_payload.byteLength).toBe(step15.byteLength);
			expect(Buffer.from(rows[2]!.step_payload).includes(Buffer.from(signatureBytes))).toBe(true);
		} finally {
			rmSync(tempGemini, { recursive: true, force: true });
		}
	});

	test("cloneShakenConversationDb rolls back and deletes clone if any step contains corrupt protobuf", () => {
		const tempGemini = mkdtempSync(path.join(tmpdir(), "agy-db-corrupt-"));
		try {
			const convDir = path.join(tempGemini, "antigravity-cli", "conversations");
			mkdirSync(convDir, { recursive: true });
			const srcConvId = randomUUID();
			const srcTrajId = randomUUID();
			const srcDbPath = path.join(convDir, `${srcConvId}.db`);

			const db = new Database(srcDbPath);
			db.exec(`
				CREATE TABLE trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text);
				CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer, step_payload blob);
			`);
			db.query("INSERT INTO trajectory_meta VALUES (?, ?)").run(srcTrajId, srcConvId);
			db.query("INSERT INTO steps VALUES (0, 14, ?)").run(new Uint8Array([0xff, 0xff, 0xff, 0xff, 0xff, 0x7f]));
			db.close();

			const result = cloneShakenConversationDb({
				geminiDir: tempGemini,
				sourceConversationId: srcConvId,
				minSavedBytes: 10,
				replacements: [
					{
						toolCallId: "c1",
						toolName: "read",
						isError: false,
						originalTextSha256: sha256Hex("x".repeat(100)),
						originalTextBytes: 100,
						currentText: "[shaken]",
						currentTextBytes: 8,
					},
				],
			});
			expect(result).toBeUndefined();
			expect(readdirSync(convDir)).toEqual([`${srcConvId}.db`]);
		} finally {
			rmSync(tempGemini, { recursive: true, force: true });
		}
	});
});
