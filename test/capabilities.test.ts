import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type { Api, Model } from "@oh-my-pi/pi-ai";
import type { SearchParams } from "@oh-my-pi/pi-coding-agent";
import {
	createAgyImageGenerator,
	detectImageMimeType,
	discoverBrainImages,
	extractImagePathsFromText,
	IMAGE_AGENT_SPEC,
	IMAGE_GENERATION_MODEL,
} from "../src/image-gen.ts";
import { ensureIsolatedAgent, formatIsolatedAgentMarkdown } from "../src/isolated-agent.ts";
import { API_ID, FULL_PROVIDER_RULES, IMAGE_MODEL_ID, PROVIDER_ID, PROVIDER_RULES } from "../src/models.ts";
import { createAgyUsageProvider, parseAgyUsageJson } from "../src/usage.ts";
import {
	createAgyWebSearch,
	isVertexGroundingRedirectUrl,
	parseSearchOutput,
	SEARCH_AGENT_SPEC,
	unwrapAndDedupeSources,
} from "../src/web-search.ts";

const SAMPLE_USAGE_JSON = JSON.stringify({
	conversation_id: "",
	status: "SUCCESS",
	command: {
		name: "usage",
		data: {
			description: "Account quota usage",
			groups: [
				{
					name: "Gemini Models",
					description: "Models within this group: Gemini 4 Neon, Gemini 4 Carbon, Gemini 4 Hydrogen",
					buckets: [
						{
							id: "gemini-weekly",
							name: "Weekly Limit Remaining",
							window: "weekly",
							remaining_fraction: 0.16776,
							reset_time: "2026-12-14T21:15:10Z",
						},
						{
							id: "gemini-5h",
							name: "Five Hour Limit Remaining",
							window: "5h",
							remaining_fraction: 0.05,
							reset_time: "2026-12-09T18:55:09Z",
						},
					],
				},
				{
					name: "Claude and GPT models",
					description: "Models within this group: Claude Opus 5.5, Claude Sonnet 5.5",
					buckets: [
						{
							id: "3p-weekly",
							name: "Weekly Limit Remaining",
							window: "weekly",
							remaining_fraction: 1,
							reset_time: "1970-01-01T00:00:00Z",
						},
						{
							id: "3p-5h",
							name: "Five Hour Limit Remaining",
							window: "5h",
							remaining_fraction: 0,
							reset_time: "2026-12-09T20:00:00Z",
						},
					],
				},
			],
		},
	},
});

describe("agy usage provider", () => {
	test("parses agy usage --json into normalized OMP UsageReport and filters epoch-0 resets", () => {
		const report = parseAgyUsageJson(SAMPLE_USAGE_JSON, {
			now: 1_700_000_000_000,
			email: "dev@example.com",
		});
		expect(report).not.toBeNull();
		expect(report!.provider).toBe(PROVIDER_ID);
		expect(report!.fetchedAt).toBe(1_700_000_000_000);
		expect(report!.metadata?.email).toBe("dev@example.com");
		expect(report!.limits.length).toBe(4);

		const geminiWeekly = report!.limits.find(l => l.id === "gemini-weekly")!;
		expect(geminiWeekly.label).toBe("Gemini Models (Weekly)");
		expect(geminiWeekly.window?.id).toBe("7d");
		expect(geminiWeekly.window?.durationMs).toBe(7 * 24 * 60 * 60 * 1000);
		expect(geminiWeekly.window?.resetsAt).toBe(Date.parse("2026-12-14T21:15:10Z"));
		expect(geminiWeekly.amount.unit).toBe("percent");
		expect(geminiWeekly.amount.remainingFraction).toBeCloseTo(0.16776, 5);
		expect(geminiWeekly.amount.usedFraction).toBeCloseTo(1 - 0.16776, 5);
		expect(geminiWeekly.status).toBe("ok");

		const gemini5h = report!.limits.find(l => l.id === "gemini-5h")!;
		expect(gemini5h.window?.id).toBe("5h");
		expect(gemini5h.status).toBe("warning");

		const thirdPartyWeekly = report!.limits.find(l => l.id === "3p-weekly")!;
		expect(thirdPartyWeekly.window?.resetsAt).toBeUndefined();
		expect(thirdPartyWeekly.amount.used).toBe(0);
		expect(thirdPartyWeekly.amount.remaining).toBe(100);
		expect(thirdPartyWeekly.status).toBe("ok");

		const thirdParty5h = report!.limits.find(l => l.id === "3p-5h")!;
		expect(thirdParty5h.status).toBe("exhausted");
	});

	test("handles prefixed non-JSON lines and rejects non-SUCCESS payloads", () => {
		const prefixed = `Checking quota...\n${SAMPLE_USAGE_JSON}\n`;
		expect(parseAgyUsageJson(prefixed)?.limits.length).toBe(4);
		expect(parseAgyUsageJson(JSON.stringify({ status: "ERROR", command: { data: { groups: [] } } }))).toBeNull();
		expect(parseAgyUsageJson("not json at all")).toBeNull();
	});

	test("createAgyUsageProvider returns report on success and null on failure or abort", async () => {
		const provider = createAgyUsageProvider({
			runCommand: async () => ({ stdout: SAMPLE_USAGE_JSON, stderr: "", exitCode: 0 }),
			readAccountEmail: async () => "user@example.com",
		});
		expect(provider.id).toBe(PROVIDER_ID);
		expect(provider.supports?.({ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } })).toBe(
			true,
		);
		const report = await provider.fetchUsage(
			{ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } },
			{ fetch },
		);
		expect(report?.limits.length).toBe(4);
		expect(report?.metadata?.email).toBe("user@example.com");

		const failingProvider = createAgyUsageProvider({
			runCommand: async () => ({ stdout: "", stderr: "not logged in", exitCode: 1 }),
			readAccountEmail: async () => undefined,
		});
		expect(
			await failingProvider.fetchUsage(
				{ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } },
				{ fetch },
			),
		).toBeNull();

		const ac = new AbortController();
		ac.abort();
		expect(
			await provider.fetchUsage(
				{ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" }, signal: ac.signal },
				{ fetch },
			),
		).toBeNull();
	});

	test("createAgyUsageProvider shares disk cache across instances, coalesces singleflight, and invalidates on account switch", async () => {
		const dir = await mkdtemp(path.join(tmpdir(), "omp-agy-usage-cache-"));
		const cacheFilePath = path.join(dir, "usage-cache.json");
		let nowMs = 1_700_000_000_000;
		let account = { id: "kr:sub:acct-a", email: "a@example.com" };
		let cmdRunsA = 0;
		let cmdRunsB = 0;
		try {
			const providerA = createAgyUsageProvider({
				binary: "/usr/bin/agy",
				cacheFilePath,
				cacheTtlMs: 300_000,
				now: () => nowMs,
				readAccountFingerprint: async () => account,
				runCommand: async () => {
					cmdRunsA++;
					await Bun.sleep(15);
					return { stdout: SAMPLE_USAGE_JSON, stderr: "", exitCode: 0 };
				},
			});
			const providerB = createAgyUsageProvider({
				binary: "/usr/bin/agy",
				cacheFilePath,
				cacheTtlMs: 300_000,
				now: () => nowMs,
				readAccountFingerprint: async () => account,
				runCommand: async () => {
					cmdRunsB++;
					return { stdout: SAMPLE_USAGE_JSON, stderr: "", exitCode: 0 };
				},
			});

			// 1. Concurrent calls inside providerA coalesce via singleflight -> only 1 CLI spawn
			const [r1, r2, r3] = await Promise.all([
				providerA.fetchUsage({ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } }, { fetch }),
				providerA.fetchUsage({ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } }, { fetch }),
				providerA.fetchUsage({ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } }, { fetch }),
			]);
			expect(cmdRunsA).toBe(1);
			expect(r1?.metadata?.email).toBe("a@example.com");
			expect(r2?.limits.length).toBe(4);
			expect(r3?.limits.length).toBe(4);

			// 2. Sibling OMP window (providerB) hits shared disk cache within TTL -> 0 CLI spawns
			nowMs += 60_000;
			const rSibling = await providerB.fetchUsage(
				{ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } },
				{ fetch },
			);
			expect(cmdRunsB).toBe(0);
			expect(rSibling?.metadata?.email).toBe("a@example.com");

			// 3. External account switch invalidates both memory and disk cache immediately
			account = { id: "kr:sub:acct-b", email: "b@example.com" };
			const rSwitched = await providerB.fetchUsage(
				{ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } },
				{ fetch },
			);
			expect(cmdRunsB).toBe(1);
			expect(rSwitched?.metadata?.email).toBe("b@example.com");

			// 4. After TTL expiry, providerB refreshes again
			nowMs += 301_000;
			await providerB.fetchUsage(
				{ provider: PROVIDER_ID, credential: { type: "api_key", apiKey: "external" } },
				{ fetch },
			);
			expect(cmdRunsB).toBe(2);
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	});
});

describe("isolated agent definitions", () => {
	test("writes minimal capability-scoped agent markdown without inheriting customizations", async () => {
		const dir = await mkdtemp(path.join(tmpdir(), "omp-agy-isolated-"));
		try {
			const searchPath = await ensureIsolatedAgent(SEARCH_AGENT_SPEC, dir);
			const imagePath = await ensureIsolatedAgent(IMAGE_AGENT_SPEC, dir);

			const searchMd = await readFile(searchPath, "utf8");
			expect(searchMd).toBe(formatIsolatedAgentMarkdown(SEARCH_AGENT_SPEC));
			expect(searchMd).toContain("  - search_web");
			expect(searchMd).not.toContain("generate_image");
			expect(searchMd).toContain("inheritCustomizations: false");
			expect(searchMd).toContain("excludeDefaultComponents: true");

			const imageMd = await readFile(imagePath, "utf8");
			expect(imageMd).toBe(formatIsolatedAgentMarkdown(IMAGE_AGENT_SPEC));
			expect(imageMd).toContain("  - generate_image");
			expect(imageMd).not.toContain("search_web");
		} finally {
			await rm(dir, { recursive: true, force: true });
		}
	});
});

describe("agy webSearch hook", () => {
	test("parses structured JSON fenced search output and Markdown fallback", () => {
		const jsonOut = parseSearchOutput(
			"```json\n" +
				JSON.stringify({
					answer: "Bun 1.2 adds Bun.sql and Bun.s3.",
					sources: [
						{ title: "Bun 1.2 Blog", url: "https://bun.sh/blog/bun-v1.2", snippet: "Native Postgres & S3." },
						{ title: "Invalid", url: "javascript:alert(1)" },
					],
				}) +
				"\n```",
		);
		expect(jsonOut.answer).toBe("Bun 1.2 adds Bun.sql and Bun.s3.");
		expect(jsonOut.sources).toEqual([
			{ title: "Bun 1.2 Blog", url: "https://bun.sh/blog/bun-v1.2", snippet: "Native Postgres & S3." },
		]);

		const mdOut = parseSearchOutput(
			"Summary paragraph.\n\n### Sources\n* [Bun Docs](https://bun.sh/docs)\n* https://github.com/oven-sh/bun\n",
		);
		expect(mdOut.answer).toBe("Summary paragraph.");
		expect(mdOut.sources.map(s => s.url)).toEqual(["https://bun.sh/docs", "https://github.com/oven-sh/bun"]);
	});

	test("unwraps Vertex grounding redirect URLs, deduplicates sources, and rewrites answer links", async () => {
		const proxyA = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AAA";
		const proxyB = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/BBB";
		expect(isVertexGroundingRedirectUrl(proxyA)).toBe(true);
		expect(isVertexGroundingRedirectUrl("https://bun.sh/blog/bun-v1.2")).toBe(false);

		const fakeFetch = (async (input: string | URL | Request) => {
			const url = String(input);
			if (url === proxyA || url === proxyB) {
				return new Response(null, { status: 302, headers: { location: "https://bun.sh/blog/bun-v1.2" } });
			}
			return new Response(null, { status: 404 });
		}) as unknown as typeof fetch;

		const unwrapped = await unwrapAndDedupeSources(
			[
				{ title: "Bun 1.2", url: proxyA },
				{ title: "Duplicate Bun 1.2", url: proxyB, snippet: "Adds Bun.sql" },
			],
			`See [Bun](${proxyA}) for details.`,
			fakeFetch,
		);
		expect(unwrapped.sources).toEqual([
			{ title: "Bun 1.2", url: "https://bun.sh/blog/bun-v1.2", snippet: "Adds Bun.sql" },
		]);
		expect(unwrapped.answer).toBe("See [Bun](https://bun.sh/blog/bun-v1.2) for details.");
	});

	test("createAgyWebSearch preserves query verbatim on recency, extracts queries/usage, and limits sources", async () => {
		let capturedPrompt = "";
		let capturedModel: string | undefined;
		const proxyUrl = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/TOKEN";

		const handle = createAgyWebSearch({
			runTurn: async req => {
				capturedPrompt = req.promptText;
				capturedModel = req.preferredModel;
				return {
					sessionId: "sess-search-1",
					text:
						"```json\n" +
						JSON.stringify({
							answer: "Result text.",
							sources: [
								{ title: "Source 1", url: proxyUrl, snippet: "Snippet 1" },
								{ title: "Source 2", url: "https://example.com/2", snippet: "Snippet 2" },
								{ title: "Source 3", url: "https://example.com/3", snippet: "Snippet 3" },
							],
						}) +
						"\n```",
					thoughtText: "",
					toolCalls: [
						{ toolCallId: "c1", name: "search_web", args: { query: "site:bun.sh Bun 1.2" } },
						{ toolCallId: "c2", name: "search_web", args: { query: "site:bun.sh Bun 1.2" } },
					],
					usage: { inputTokens: 120, outputTokens: 80, totalTokens: 200 },
					selectedModel: "gemini-4-hydrogen",
				};
			},
			fetch: (async () =>
				new Response(null, { status: 302, headers: { location: "https://bun.sh/1.2" } })) as unknown as typeof fetch,
		});

		const res = await handle.search({
			query: "site:bun.sh Bun 1.2",
			recency: "week",
			limit: 2,
			systemPrompt: "",
			authStorage: {} as SearchParams["authStorage"],
			model: { id: "gemini-4-hydrogen", provider: PROVIDER_ID, api: API_ID } as unknown as Model<Api>,
			modelRegistry: {} as SearchParams["modelRegistry"],
		});

		// Must NOT rewrite query for recency.
		expect(capturedPrompt).toContain("site:bun.sh Bun 1.2");
		expect(capturedPrompt).not.toContain("week");
		expect(capturedModel).toBe("gemini-4-hydrogen");
		expect(res.provider).toBe("gemini");
		expect(res.answer).toBe("Result text.");
		expect(res.sources.length).toBe(2);
		expect(res.sources[0]?.url).toBe("https://bun.sh/1.2");
		expect(res.searchQueries).toEqual(["site:bun.sh Bun 1.2"]);
		expect(res.usage).toEqual({ inputTokens: 120, outputTokens: 80, totalTokens: 200 });
		expect(res.model).toBe("gemini-4-hydrogen");
	});
});

describe("agy generateImage hook", () => {
	test("detects image MIME types from magic bytes and parses paths from text", () => {
		expect(detectImageMimeType(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a]))).toBe("image/png");
		expect(detectImageMimeType(new Uint8Array([0xff, 0xd8, 0xff, 0xe0]))).toBe("image/jpeg");
		expect(
			detectImageMimeType(
				new Uint8Array([0x52, 0x49, 0x46, 0x46, 0x00, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50]),
			),
		).toBe("image/webp");
		expect(extractImagePathsFromText("Saved to `/tmp/out_123.jpg` and /tmp/other.png.")).toEqual([
			"/tmp/out_123.jpg",
			"/tmp/other.png",
		]);
	});

	test("discovers generated image in brain dir, stages input images, and cleans up artifacts", async () => {
		const geminiDir = await mkdtemp(path.join(tmpdir(), "omp-agy-img-test-"));
		const sessionId = "sess-img-42";
		const brainDir = path.join(geminiDir, "antigravity-cli", "brain", sessionId);
		const fakeJpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46]);
		const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
		let stagedDirDuringTurn: string | undefined;
		let stagedFilesExistedDuringTurn = false;

		try {
			const handle = createAgyImageGenerator({
				geminiDir,
				runTurn: async req => {
					stagedDirDuringTurn = req.additionalDirectories?.[0];
					if (stagedDirDuringTurn) {
						stagedFilesExistedDuringTurn = existsSync(path.join(stagedDirDuringTurn, "input_0.png"));
					}
					const prefixMatch = req.promptText.match(/ImageName:\s*(\S+)/);
					const prefix = prefixMatch?.[1] ?? "omp_img";
					await mkdir(brainDir, { recursive: true });
					const outPath = path.join(brainDir, `${prefix}_12345.jpg`);
					await writeFile(outPath, fakeJpeg);
					return {
						sessionId,
						text: `Generated image at \`${outPath}\`.`,
						thoughtText: "",
						toolCalls: [{ toolCallId: "t1", name: "generate_image", status: "completed" }],
						usage: { inputTokens: 200, outputTokens: 50, totalTokens: 250 },
					};
				},
			});

			const result = await handle.generate(
				{ ...IMAGE_GENERATION_MODEL, provider: PROVIDER_ID } as unknown as Model<Api>,
				{
					prompt: "A blue geometric cube",
					aspectRatio: "1:1",
					inputImages: [{ data: Buffer.from(fakePng).toString("base64"), mimeType: "image/png" }],
				},
				{ apiKey: "external" },
			);

			expect(stagedFilesExistedDuringTurn).toBe(true);
			expect(stagedDirDuringTurn && existsSync(stagedDirDuringTurn)).toBe(false);
			expect(result.images.length).toBe(1);
			expect(result.images[0]?.mimeType).toBe("image/jpeg");
			expect(Buffer.from(result.images[0]!.data, "base64")).toEqual(Buffer.from(fakeJpeg));
			expect(result.usage.totalTokens).toBe(250);
			expect(result.model).toBe(IMAGE_MODEL_ID);

			// Brain artifact file should have been cleaned up after reading into memory.
			expect(await discoverBrainImages(brainDir, "omp_img")).toEqual([]);
		} finally {
			await rm(geminiDir, { recursive: true, force: true });
		}
	});

	test("wraps non-abort image failures in OMP ProviderHttpError so fallback chains engage", async () => {
		const { RateLimitError } = await import("../src/utils.ts");
		const handle = createAgyImageGenerator({
			runTurn: async () => {
				throw new RateLimitError("Antigravity CLI rate limited (429): RESOURCE_EXHAUSTED");
			},
		});
		let caught: unknown;
		try {
			await handle.generate(
				{ ...IMAGE_GENERATION_MODEL, provider: PROVIDER_ID } as unknown as Model<Api>,
				{ prompt: "test" },
				{ apiKey: "external" },
			);
		} catch (error) {
			caught = error;
		}
		expect(caught).toBeInstanceOf(Error);
		// When @oh-my-pi/pi-ai/error is installed (OMP runtime), verify ProviderHttpError status=429
		try {
			const piErr = (await import("@oh-my-pi/pi-ai/error")) as { ProviderHttpError?: unknown };
			if (typeof piErr.ProviderHttpError === "function") {
				expect(caught).toBeInstanceOf(piErr.ProviderHttpError as never);
				expect((caught as { status?: number }).status).toBe(429);
			}
		} catch {
			// Standalone env without @oh-my-pi/pi-ai/error
		}
	});

	test("rejects empty web search response so OMP fallback chains engage", async () => {
		const emptyHandle = createAgyWebSearch({
			runTurn: async () => ({
				sessionId: "s-empty",
				text: "   ",
				thoughtText: "",
				toolCalls: [],
			}),
		});
		await expect(emptyHandle.search({ query: "empty test" } as never)).rejects.toThrow("empty response");
	});
});

describe("provider rules & image model metadata", () => {
	test("exposes valid PROVIDER_RULES and dedicated image-kind catalog model", () => {
		expect(PROVIDER_RULES).toEqual({ "preserves-max-output-tokens": false });
		expect(FULL_PROVIDER_RULES["web-search"]).toBe("openrouter");
		expect(FULL_PROVIDER_RULES["web-search-model"]).toBe(`${PROVIDER_ID}/gemini-4-hydrogen`);
		expect(FULL_PROVIDER_RULES["image-model"]).toBe(`${PROVIDER_ID}/${IMAGE_MODEL_ID}`);
		expect(IMAGE_GENERATION_MODEL.id).toBe(IMAGE_MODEL_ID);
		expect(IMAGE_GENERATION_MODEL.kind).toBe("image");
		expect(IMAGE_GENERATION_MODEL.api).toBe("google-generative-ai");
		expect(IMAGE_GENERATION_MODEL.input).toEqual(["text", "image"]);
	});
});
