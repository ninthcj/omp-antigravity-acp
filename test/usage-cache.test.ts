import { expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { isFileLockHeld } from "@oh-my-pi/pi-utils/file-lock";
import { PROVIDER_ID } from "../src/models.ts";
import { createAgyUsageProvider } from "../src/usage.ts";

const params = { provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } } as const;
function success(remaining: number) {
	const groups = [{ buckets: [{ remaining_fraction: remaining }] }];
	return { stdout: JSON.stringify({ command: { data: { groups } } }), stderr: "", exitCode: 0 };
}

test("external logins coalesce only within a fingerprint, even when the old command finishes last", async () => {
	let id = "a";
	let runs = 0;
	const entered = Promise.withResolvers<void>();
	const release = Promise.withResolvers<void>();
	const provider = createAgyUsageProvider({
		binary: "offline",
		cacheTtlMs: 60_000,
		readAccountFingerprint: async () => ({ id, email: `${id}@example.invalid` }),
		runCommand: async () => {
			runs++;
			if (id === "a") {
				entered.resolve();
				await release.promise;
				return success(0.25);
			}
			return success(0.75);
		},
	});
	expect(provider.onDemandOnly).toBe(true);
	expect(provider.minRefreshIntervalMs).toBe(0);
	expect(provider.retainLastGoodOnFailure).toBe(false);
	const read = () => provider.fetchUsage(params, { fetch });
	const a = read();
	await entered.promise;
	id = "b";
	try {
		const [b, duplicate] = await Promise.all([read(), read()]);
		expect(b?.metadata?.email).toBe("b@example.invalid");
		expect(duplicate?.limits[0]?.amount.remainingFraction).toBe(0.75);
	} finally {
		release.resolve();
	}
	expect((await a)?.metadata?.email).toBe("a@example.invalid");
	expect((await read())?.limits[0]?.amount.remainingFraction).toBe(0.75);
	expect(runs).toBe(2);
});

test("sibling providers share a native lease and recheck a cold cache before running agy", async () => {
	const root = await mkdtemp(path.join(tmpdir(), "agy-usage-lock-"));
	const cacheFilePath = path.join(root, "nested", "quota.json");
	const held: boolean[] = [];
	let now = 0;
	const create = () => createAgyUsageProvider({
		binary: "offline",
		cacheFilePath,
		cacheTtlMs: 60_000,
		now: () => now,
		readAccountFingerprint: async () => ({ id: "a" }),
		runCommand: async () => {
			held.push(isFileLockHeld(cacheFilePath));
			return success(0.5);
		},
	});
	const read = () => create().fetchUsage(params, { fetch });
	try {
		const reports = await Promise.all([read(), read(), read()]);
		expect(reports.map(r => r?.fetchedAt)).toEqual([0, 0, 0]);
		expect(held).toEqual([true]);
		expect(isFileLockHeld(cacheFilePath)).toBe(false);
		now = 60_000;
		expect((await read())?.fetchedAt).toBe(now);
		expect(held).toEqual([true, true]);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});
