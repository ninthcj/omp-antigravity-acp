import { describe, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { AgyAccountTracker, readAgyAccountFingerprint } from "../src/account-switch.ts";
import { parseAgyModelsOutput } from "../src/models.ts";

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
