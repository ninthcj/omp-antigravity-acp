import * as piAi from "@oh-my-pi/pi-ai";
import {
	AssistantMessageEventStream,
	type Api,
	type AssistantMessage,
	type Context,
	type Model,
	type SimpleStreamOptions,
} from "@oh-my-pi/pi-ai";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import { AgyAcpHost, ConversationTailTracker, isEphemeralRequest, type CostCalculator } from "./src/host.ts";
import { createAgyImageGenerator, IMAGE_GENERATION_MODEL } from "./src/image-gen.ts";
import { AgyProcessPool } from "./src/process-pool.ts";
import {
	API_ID,
	discoverAgyModels,
	FALLBACK_MODELS,
	type ModelMetadataReference,
	PROVIDER_ID,
	PROVIDER_RULES,
} from "./src/models.ts";
import { createAgyUsageProvider } from "./src/usage.ts";
import { extractErrorHttpStatus, isAccountBlockedError, toAgyProviderError } from "./src/utils.ts";
import { createAgyWebSearch } from "./src/web-search.ts";

const BUNDLED_CATALOG_PROVIDERS = [
	"antigravity-cli",
	"google-antigravity",
	"google",
	"anthropic",
	"openrouter",
] as const;

const SESSION_STATE_KEY_PREFIX = `${API_ID}:host:`;
const MAX_FALLBACK_IDLE_HOSTS = 6;
// Matches OMP SubagentWorker idle lifetime so worker-thread subagents without
// `providerSessionState` reclaim their ~340MB agy process promptly (resuming via
// ACP `session/resume` if woken later).
const FALLBACK_HOST_IDLE_MS = 60_000;

class StepSemaphore {
	#inFlight = 0;
	readonly #limit: number;
	readonly #waiters: Array<{ resolve: () => void; reject: (err: Error) => void }> = [];

	constructor(limit: number) {
		this.#limit = limit;
	}

	acquire(signal?: AbortSignal): Promise<void> {
		if (signal?.aborted) {
			const err = new Error("Request was aborted");
			err.name = "AbortError";
			return Promise.reject(err);
		}
		if (this.#inFlight < this.#limit) {
			this.#inFlight++;
			return Promise.resolve();
		}
		return new Promise<void>((resolve, reject) => {
			const waiter = {
				resolve: () => {
					signal?.removeEventListener("abort", onAbort);
					this.#inFlight++;
					resolve();
				},
				reject: (err: Error) => {
					signal?.removeEventListener("abort", onAbort);
					reject(err);
				},
			};
			const onAbort = () => {
				const idx = this.#waiters.indexOf(waiter);
				if (idx >= 0) this.#waiters.splice(idx, 1);
				const err = new Error("Request was aborted");
				err.name = "AbortError";
				reject(err);
			};
			signal?.addEventListener("abort", onAbort, { once: true });
			this.#waiters.push(waiter);
		});
	}

	release(): void {
		if (this.#inFlight > 0) this.#inFlight--;
		while (this.#inFlight < this.#limit && this.#waiters.length > 0) {
			const next = this.#waiters.shift()!;
			next.resolve();
		}
	}
}

function createOptionalConcurrencyGate(): StepSemaphore | undefined {
	const raw = process.env.PI_AGY_MAX_CONCURRENCY?.trim();
	if (!raw) return undefined;
	const parsed = Number.parseInt(raw, 10);
	if (!Number.isFinite(parsed) || parsed <= 0) return undefined;
	return new StepSemaphore(parsed);
}

type ProviderSessionStateMap = Map<string, unknown>;

type ExtendedStreamOptions = SimpleStreamOptions & {
	providerSessionState?: ProviderSessionStateMap;
	parentSessionId?: string;
	toolChoice?: unknown;
	cwd?: string;
};

type BundledModelGetter = (provider: string, modelId: string) => unknown;

interface CatalogHelpers {
	calculateCost: CostCalculator;
	getBundledModel?: BundledModelGetter;
}

function fallbackCalculateCost(model: Model<Api>, usage: AssistantMessage["usage"]): void {
	const cost = model.cost;
	if (!cost) return;
	const input = (usage.input * (cost.input ?? 0)) / 1_000_000;
	const output = (usage.output * (cost.output ?? 0)) / 1_000_000;
	const cacheRead = (usage.cacheRead * (cost.cacheRead ?? 0)) / 1_000_000;
	const cacheWrite = (usage.cacheWrite * (cost.cacheWrite ?? 0)) / 1_000_000;
	usage.cost = {
		input,
		output,
		cacheRead,
		cacheWrite,
		total: input + output + cacheRead + cacheWrite,
	};
}

let cachedCatalogHelpers: Promise<CatalogHelpers> | undefined;

function loadCatalogHelpers(): Promise<CatalogHelpers> {
	if (cachedCatalogHelpers) return cachedCatalogHelpers;
	cachedCatalogHelpers = (async () => {
		const piAiNs = piAi as Record<string, unknown>;
		let calc = typeof piAiNs.calculateCost === "function" ? (piAiNs.calculateCost as CostCalculator) : undefined;
		let getter =
			typeof piAiNs.getBundledModel === "function"
				? (piAiNs.getBundledModel as BundledModelGetter)
				: undefined;

		if (!calc || !getter) {
			try {
				// `@oh-my-pi/pi-catalog` only exists in newer OMP builds (older builds export these on `@oh-my-pi/pi-ai`),
				// so a static import would fail to load under older OMP versions.
				const catalog = (await import("@oh-my-pi/pi-catalog")) as Record<string, unknown>;
				if (!calc && typeof catalog.calculateCost === "function") {
					calc = catalog.calculateCost as CostCalculator;
				}
				if (!getter && typeof catalog.getBundledModel === "function") {
					getter = catalog.getBundledModel as BundledModelGetter;
				}
			} catch {
				// Older OMP or standalone test environment without @oh-my-pi/pi-catalog.
			}
		}
		return {
			calculateCost: calc ?? fallbackCalculateCost,
			...(getter ? { getBundledModel: getter } : {}),
		};
	})();
	return cachedCatalogHelpers;
}

function lookupOmpBundledMetadata(
	modelId: string,
	getBundledModelFn?: BundledModelGetter,
): ModelMetadataReference | undefined {
	if (!getBundledModelFn) return undefined;
	for (const provider of BUNDLED_CATALOG_PROVIDERS) {
		try {
			const match = getBundledModelFn(provider, modelId);
			if (match) {
				const copy: Record<string, unknown> = Object.assign({}, match);
				delete copy.id;
				delete copy.name;
				delete copy.api;
				delete copy.provider;
				delete copy.baseUrl;
				// Stateful agy ACP sessions must not receive OMP one-token cache-warming replays.
				delete copy.promptCache;
				// Let antigravity-acp's own PROVIDER_RULES govern webSearch and imageModel routing.
				delete copy.webSearch;
				delete copy.webSearchModel;
				delete copy.imageModel;
				delete copy.hostedImage;
				if (copy.thinking && typeof copy.thinking === "object") {
					const thinkingCopy = { ...(copy.thinking as Record<string, unknown>) };
					delete thinkingCopy.defaultLevel;
					copy.thinking = thinkingCopy;
				}
				return copy as ModelMetadataReference;
			}
		} catch {
			// Provider may be retired or absent in newer OMP builds; continue cleanly.
		}
	}
	return undefined;
}

function hasHashlineEditTool(context: Context): boolean {
	for (const tool of context.tools ?? []) {
		if (tool.name !== "edit") continue;
		const desc = tool.description ?? "";
		if (/\bhashline\b|PUT\s+N\.=M:/i.test(desc)) return true;
	}
	return false;
}

export default function (pi: ExtensionAPI) {
	const fallbackHosts = new Map<string, AgyAcpHost>();
	const pendingDispose = new WeakSet<AgyAcpHost>();
	const processPool = new AgyProcessPool();
	const sharedTransportStarter = processPool.createTransportStarter();
	const conversationTailTracker = new ConversationTailTracker();
	const concurrencyGate = createOptionalConcurrencyGate();
	const usageProvider = createAgyUsageProvider();
	const webSearchHandle = createAgyWebSearch();
	const imageGeneratorHandle = createAgyImageGenerator();
	let warnedHashline = false;
	let activeCalculateCost: CostCalculator = fallbackCalculateCost;
	void loadCatalogHelpers().then(helpers => {
		activeCalculateCost = helpers.calculateCost;
	});
	const calculateCostProxy: CostCalculator = (model, usage) => activeCalculateCost(model, usage);

	const evictFallbackIdleHosts = (preserveKey: string): void => {
		const idle: Array<[string, AgyAcpHost]> = [];
		for (const [k, h] of fallbackHosts) {
			if (k === preserveKey) continue;
			if (!h.hasPendingTurn && h.isAlive) {
				idle.push([k, h]);
			} else if (!h.hasPendingTurn && !h.isAlive) {
				fallbackHosts.delete(k);
			}
		}
		if (idle.length <= MAX_FALLBACK_IDLE_HOSTS) return;
		idle.sort((a, b) => a[1].lastUsedAt - b[1].lastUsedAt);
		const excess = idle.length - MAX_FALLBACK_IDLE_HOSTS;
		for (let i = 0; i < excess; i++) {
			const [k, h] = idle[i]!;
			void h.dispose();
			fallbackHosts.delete(k);
		}
	};

	const acquireHost = (
		context: Context,
		options: ExtendedStreamOptions | undefined,
	): { host: AgyAcpHost; ephemeral: boolean } => {
		const sessionId = options?.sessionId;
		const hasTools = options?.toolChoice !== "none" && (context.tools?.length ?? 0) > 0;

		if (isEphemeralRequest(context, options)) {
			evictFallbackIdleHosts("");
			return {
				host: new AgyAcpHost({
					calculateCost: calculateCostProxy,
					ephemeral: true,
					startTransport: sharedTransportStarter,
					conversationTailTracker,
				}),
				ephemeral: true,
			};
		}

		// Primary path: bind host lifecycle to OMP's per-session/per-subagent `providerSessionState`.
		// OMP automatically closes/disposes entries when the owning session or subagent terminates.
		const sessionState = options?.providerSessionState;
		if (sessionState instanceof Map) {
			const key = `${SESSION_STATE_KEY_PREFIX}${sessionId ?? "default"}`;
			const existing = sessionState.get(key);
			if (existing instanceof AgyAcpHost) {
				if (!hasTools && (existing.isBusy || existing.hasTools)) {
					return {
						host: new AgyAcpHost({
							calculateCost: calculateCostProxy,
							ephemeral: true,
							startTransport: sharedTransportStarter,
							conversationTailTracker,
						}),
						ephemeral: true,
					};
				}
				return { host: existing, ephemeral: false };
			}
			const host = new AgyAcpHost({
				calculateCost: calculateCostProxy,
				startTransport: sharedTransportStarter,
				conversationTailTracker,
			});
			sessionState.set(key, host);
			return { host, ephemeral: false };
		}

		// Fallback path when `providerSessionState` is not supplied (e.g. worker-thread subagents).
		const key = sessionId!;
		evictFallbackIdleHosts(key);
		const existing = fallbackHosts.get(key);
		if (existing) {
			if (!hasTools && (existing.isBusy || existing.hasTools)) {
				return {
					host: new AgyAcpHost({
						calculateCost: calculateCostProxy,
						ephemeral: true,
						startTransport: sharedTransportStarter,
						conversationTailTracker,
					}),
					ephemeral: true,
				};
			}
			return { host: existing, ephemeral: false };
		}
		const host: AgyAcpHost = new AgyAcpHost({
			calculateCost: calculateCostProxy,
			startTransport: sharedTransportStarter,
			conversationTailTracker,
			idleStopMs: FALLBACK_HOST_IDLE_MS,
			onIdleStop: () => {
				if (fallbackHosts.get(key) === host && !host.hasPendingTurn) {
					fallbackHosts.delete(key);
					void host.dispose();
				}
			},
		});
		fallbackHosts.set(key, host);
		return { host, ephemeral: false };
	};

	pi.registerProvider(PROVIDER_ID, {
		baseUrl: "http://127.0.0.1",
		apiKey: "external",
		api: API_ID as Api,
		rules: PROVIDER_RULES,
		usage: usageProvider,
		webSearch: webSearchHandle.search,
		generateImage: imageGeneratorHandle.generate,
		// Keep static models empty so OMP's startup fast-path uses the full cached
		// catalog in models.db (262K maxTokens, real cost, native rules) instead of
		// shadowing it with minimal placeholders; fetchDynamicModels still falls back
		// to FALLBACK_MODELS if `agy models` fails.
		models: [],
		fetchDynamicModels: async () => {
			const helpers = await loadCatalogHelpers();
			activeCalculateCost = helpers.calculateCost;
			const discovered = await discoverAgyModels(undefined, id =>
				lookupOmpBundledMetadata(id, helpers.getBundledModel),
			);
			const chatModels = discovered.length > 0 ? discovered : FALLBACK_MODELS;
			return chatModels.some(m => m.id === IMAGE_GENERATION_MODEL.id)
				? chatModels
				: [...chatModels, IMAGE_GENERATION_MODEL];
		},
		streamSimple: (model: Model<Api>, context: Context, options?: SimpleStreamOptions) => {
			if (!warnedHashline && hasHashlineEditTool(context)) {
				warnedHashline = true;
				console.warn(
					"[antigravity-acp] Detected OMP hashline edit mode, which Google Antigravity may reject with false 429 RESOURCE_EXHAUSTED. Set edit.modelVariants to sloppy (or apply_patch) for Antigravity models in ~/.omp/agent/config.yml.",
				);
			}
			const stream = new AssistantMessageEventStream();
			const extOptions = options as ExtendedStreamOptions | undefined;
			const { host, ephemeral } = acquireHost(context, extOptions);
			const run = (async () => {
				let acquired = false;
				try {
					if (concurrencyGate) {
						await concurrencyGate.acquire(extOptions?.signal);
						acquired = true;
					}
					await host.step(model, context, extOptions, stream);
				} catch (error) {
					const aborted =
						extOptions?.signal?.aborted ||
						(error instanceof Error && error.name === "AbortError");
					const normalizedErr =
						!aborted && isAccountBlockedError(error)
							? toAgyProviderError(error instanceof Error ? error.message : String(error))
							: error;
					const msg =
						normalizedErr instanceof Error ? normalizedErr.message : String(normalizedErr);
					const errorStatus = aborted ? undefined : extractErrorHttpStatus(normalizedErr);
					const failed: AssistantMessage & { errorStatus?: number } = {
						role: "assistant",
						content: [],
						api: model.api,
						provider: model.provider,
						model: model.id,
						usage: {
							input: 0,
							output: 0,
							cacheRead: 0,
							cacheWrite: 0,
							totalTokens: 0,
							cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
						},
						stopReason: aborted ? "aborted" : "error",
						errorMessage: msg,
						...(errorStatus !== undefined ? { errorStatus } : {}),
						timestamp: Date.now(),
					};
					stream.push({ type: "error", reason: aborted ? "aborted" : "error", error: failed });
					stream.end(failed);
				} finally {
					if (acquired) concurrencyGate?.release();
					if (ephemeral || pendingDispose.delete(host)) await host.dispose();
				}
			})();
			void run;
			return stream;
		},
	});

	const retireFallbackHost = (host: AgyAcpHost): void => {
		if (host.isBusy) {
			pendingDispose.add(host);
			return;
		}
		void host.dispose();
	};

	const drainSessionResources = (): void => {
		for (const host of fallbackHosts.values()) {
			retireFallbackHost(host);
		}
		fallbackHosts.clear();
		processPool.drain();
		webSearchHandle.drain();
		imageGeneratorHandle.drain();
	};

	const disposeAllResources = (): void => {
		for (const host of fallbackHosts.values()) {
			retireFallbackHost(host);
		}
		fallbackHosts.clear();
		conversationTailTracker.clear();
		processPool.dispose();
		webSearchHandle.dispose();
		imageGeneratorHandle.dispose();
	};

	process.once("exit", disposeAllResources);

	pi.on(
		"session_shutdown",
		(event: { sessionId?: string } | undefined) => {
			if (event?.sessionId) {
				const host = fallbackHosts.get(event.sessionId);
				if (host) {
					fallbackHosts.delete(event.sessionId);
					retireFallbackHost(host);
				}
				return;
			}
			// OMP emits `{ type: "session_shutdown" }` (without sessionId) whenever any session
			// disposes — including `/tan` clones, subagents, and session reloads — while the global
			// `streamSimple` provider closure may still serve live or future turns. Drain idle/retiring
			// processes without permanently bricking the pool (`dispose()` stays on `process.once("exit")`).
			drainSessionResources();
		},
	);
}
