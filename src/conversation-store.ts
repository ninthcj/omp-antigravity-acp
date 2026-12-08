import { Database } from "bun:sqlite";
import { createHash, randomUUID } from "node:crypto";
import { appendFileSync, readFileSync, rmSync } from "node:fs";
import { rm } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { isPlainObject } from "./utils.ts";

export interface ConversationCheckpoint {
	steps: number;
	generations: number;
	executions: number;
}

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const SHA256_RE = /^[0-9a-f]{64}$/;
const FINGERPRINT_PREFIX = "v2:";

export function defaultGeminiDir(): string {
	return path.join(homedir(), ".gemini");
}

export function conversationDbPath(geminiDir: string, conversationId: string): string {
	if (!UUID_RE.test(conversationId)) {
		throw new Error("Invalid Antigravity CLI conversation id");
	}
	return path.join(geminiDir, "antigravity-cli", "conversations", `${conversationId}.db`);
}

function assertValidCheckpoint(checkpoint: ConversationCheckpoint): void {
	if (
		![checkpoint.steps, checkpoint.generations, checkpoint.executions].every(
			n => Number.isSafeInteger(n) && n > 0,
		)
	) {
		throw new Error("Antigravity CLI checkpoint must contain completed conversation rows");
	}
}

function assertConversationIdentity(db: Database, conversationId: string): void {
	const rows = db.query("SELECT cascade_id FROM trajectory_meta").all() as Array<{
		cascade_id?: unknown;
	}>;
	if (rows.length !== 1 || rows[0]?.cascade_id !== conversationId) {
		throw new Error("Antigravity CLI conversation identity mismatch");
	}
}

function nextTableIndex(db: Database, table: string): number {
	const row = db.query(`SELECT coalesce(max(idx) + 1, 0) AS next FROM ${table}`).get() as {
		next?: unknown;
	} | null;
	return typeof row?.next === "number" ? row.next : 0;
}

function readCurrentCounts(db: Database): ConversationCheckpoint {
	return {
		steps: nextTableIndex(db, "steps"),
		generations: nextTableIndex(db, "gen_metadata"),
		executions: nextTableIndex(db, "executor_metadata"),
	};
}

function computePrefixFingerprint(db: Database, checkpoint: ConversationCheckpoint): string {
	const hash = createHash("sha256");
	const tables: Array<[string, number]> = [
		["steps", checkpoint.steps],
		["parent_references", checkpoint.steps],
		["gen_metadata", checkpoint.generations],
		["executor_metadata", checkpoint.executions],
	];
	for (const [table, limit] of tables) {
		hash.update(table);
		const columns = table === "gen_metadata" ? "idx" : "*";
		for (const row of db
			.query(`SELECT ${columns} FROM ${table} WHERE idx < ? ORDER BY idx`)
			.iterate(limit) as Iterable<Record<string, unknown>>) {
			for (const key of Object.keys(row).sort()) {
				hash.update(JSON.stringify(key));
				const val = row[key];
				if (val instanceof Uint8Array) {
					hash.update(`blob:${val.byteLength}:`);
					hash.update(val);
				} else {
					const serialized = val === null ? "null" : String(val);
					hash.update(`${typeof val}:${serialized.length}:${serialized}`);
				}
			}
			hash.update("\n");
		}
	}
	return FINGERPRINT_PREFIX + hash.digest("hex");
}

function findRecordedFingerprint(
	dbPath: string,
	checkpoint: ConversationCheckpoint,
	digest: string,
): string | undefined {
	let raw: string;
	try {
		raw = readFileSync(`${dbPath}.checkpoints`, "utf8");
	} catch {
		return undefined;
	}
	const lines = raw.split("\n");
	for (let i = lines.length - 1; i >= 0; i--) {
		const line = lines[i];
		if (!line) continue;
		try {
			const parsed: unknown = JSON.parse(line);
			if (
				!isPlainObject(parsed) ||
				parsed.digest !== digest ||
				!isPlainObject(parsed.checkpoint) ||
				typeof parsed.fingerprint !== "string" ||
				!parsed.fingerprint.startsWith(FINGERPRINT_PREFIX)
			) {
				continue;
			}
			if (
				parsed.checkpoint.steps === checkpoint.steps &&
				parsed.checkpoint.generations === checkpoint.generations &&
				parsed.checkpoint.executions === checkpoint.executions
			) {
				return parsed.fingerprint;
			}
		} catch {
			// Skip malformed JSONL line
		}
	}
	return undefined;
}

/**
 * Snapshot a durable turn checkpoint for an `agy` conversation SQLite DB and record its
 * content fingerprint in `<conversation>.db.checkpoints` for verified future cloning.
 */
export function recordConversationCheckpoint(
	geminiDir: string,
	conversationId: string,
	digest: string,
): ConversationCheckpoint {
	if (!SHA256_RE.test(digest)) {
		throw new Error("Invalid Antigravity CLI transcript digest");
	}
	const dbPath = conversationDbPath(geminiDir, conversationId);
	const db = new Database(dbPath, { readonly: true, create: false });
	let checkpoint: ConversationCheckpoint;
	let fingerprint: string;
	try {
		({ checkpoint, fingerprint } = db.transaction(() => {
			assertConversationIdentity(db, conversationId);
			const counts = readCurrentCounts(db);
			assertValidCheckpoint(counts);
			return { checkpoint: counts, fingerprint: computePrefixFingerprint(db, counts) };
		})());
	} finally {
		db.close();
	}
	appendFileSync(
		`${dbPath}.checkpoints`,
		`${JSON.stringify({ digest, checkpoint, fingerprint })}\n`,
		{ mode: 0o600 },
	);
	return checkpoint;
}

/**
 * Atomically clone an `agy` conversation DB via `VACUUM INTO`, verify its recorded
 * fingerprint, truncate rows after the checkpoint, and re-key `trajectory_meta` with a
 * fresh conversation UUID so `session/load` can resume cleanly without mutating the source.
 */
export function cloneConversationAtCheckpoint(
	geminiDir: string,
	conversationId: string,
	checkpoint: ConversationCheckpoint,
	digest: string,
): string {
	assertValidCheckpoint(checkpoint);
	const sourcePath = conversationDbPath(geminiDir, conversationId);
	const expectedFingerprint = findRecordedFingerprint(sourcePath, checkpoint, digest);
	if (!SHA256_RE.test(digest) || !expectedFingerprint) {
		throw new Error("Antigravity CLI checkpoint was not recorded for this transcript");
	}
	const clonedId = randomUUID();
	const clonedPath = conversationDbPath(geminiDir, clonedId);
	try {
		const src = new Database(sourcePath, { readonly: true, create: false });
		try {
			assertConversationIdentity(src, conversationId);
			src.run("VACUUM INTO ?", [clonedPath]);
		} finally {
			src.close();
		}

		const dst = new Database(clonedPath, { create: false });
		try {
			dst.transaction(() => {
				assertConversationIdentity(dst, conversationId);
				const current = readCurrentCounts(dst);
				if (
					checkpoint.steps > current.steps ||
					checkpoint.generations > current.generations ||
					checkpoint.executions > current.executions
				) {
					throw new Error("Antigravity CLI checkpoint exceeds its conversation store");
				}
				if (computePrefixFingerprint(dst, checkpoint) !== expectedFingerprint) {
					throw new Error("Antigravity CLI checkpoint history no longer matches its recorded state");
				}
				dst.run("DELETE FROM steps WHERE idx >= ?", [checkpoint.steps]);
				dst.run("DELETE FROM parent_references WHERE idx >= ?", [checkpoint.steps]);
				dst.run("DELETE FROM gen_metadata WHERE idx >= ?", [checkpoint.generations]);
				dst.run("DELETE FROM executor_metadata WHERE idx >= ?", [checkpoint.executions]);
				dst.run("UPDATE trajectory_meta SET cascade_id = ?, trajectory_id = ?", [
					clonedId,
					randomUUID(),
				]);
			})();
		} finally {
			dst.close();
		}

		appendFileSync(
			`${clonedPath}.checkpoints`,
			`${JSON.stringify({ digest, checkpoint, fingerprint: expectedFingerprint })}\n`,
			{ mode: 0o600 },
		);
		return clonedId;
	} catch (error) {
		for (const suffix of ["", "-wal", "-shm", ".checkpoints"]) {
			rmSync(`${clonedPath}${suffix}`, { force: true });
		}
		throw error;
	}
}

export async function removeConversationFiles(
	geminiDir: string,
	conversationId: string,
): Promise<void> {
	const dbPath = conversationDbPath(geminiDir, conversationId);
	const cliDir = path.join(geminiDir, "antigravity-cli");
	await Promise.all([
		...["", "-wal", "-shm", ".checkpoints"].map(suffix => rm(`${dbPath}${suffix}`, { force: true })),
		rm(path.join(cliDir, "brain", conversationId), { recursive: true, force: true }),
		rm(path.join(cliDir, "annotations", `${conversationId}.pbtxt`), { force: true }),
	]);
}
