import path from "node:path";
import * as piAi from "@oh-my-pi/pi-ai";
import {
	createAssistantMessageEventStream,
	type Api,
	type AssistantMessage,
	type Context,
	type Model,
	type SimpleStreamOptions,
} from "@oh-my-pi/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { AgyAccountMonitor, findStaleExternalAgyAcp, getSharedAccountMonitor } from "./src/account-switch.ts";
import { AgyAcpHost, ConversationTailTracker, DEFAULT_STARTUP_TIMEOUT_MS, StepWriter, isEphemeralRequest, type CostCalculator, type StartTransportParams } from "./src/host.ts";
import { PAUSE_NOTICE, REVIEW_NOTICE, StepRotation } from "./src/rotation.ts";
import { createAgyImageGenerator, IMAGE_GENERATION_MODEL } from "./src/image-gen.ts";
import { AgyProcessPool } from "./src/process-pool.ts";
import {
	API_ID,
	discoverAgyModels,
	FULL_PROVIDER_RULES,
	type ModelMetadataReference,
	PROVIDER_ID,
	PROVIDER_RULES,
} from "./src/models.ts";
import { createAgyUsageProvider } from "./src/usage.ts";
import { AccountAvailability, defaultGeminiDir, extractErrorHttpStatus, isAccountBlockedError, toAgyProviderError } from "./src/utils.ts";
import { createAgyWebSearch } from "./src/web-search.ts";

const BUNDLED_CATALOG_PROVIDERS = [
	"antigravity-cli",
	"google-antigravity",
	"google",
	"anthropic",
	"openrouter",
] as const;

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

/** One OMP provider state can own multiple independent conversations (e.g. /btw threads). */
class SessionHosts extends Map<string, AgyAcpHost> {
	constructor(readonly retire: (session: string, host: AgyAcpHost) => void) { super(); }

	releaseSession(session: string): void {
		const host = this.get(session);
		if (!host) return;
		this.delete(session);
		this.retire(session, host);
	}

	close(): void {
		for (const id of this.keys()) this.releaseSession(id);
	}
}

// OMP may bind the extension separately for child sessions in the same runtime.
const accountAvailability = new AccountAvailability();

export default function (pi: ExtensionAPI) {
	const toolOwners = new Map<string, AgyAcpHost>();
	const monitor = getSharedAccountMonitor();
	const processPool = new AgyProcessPool({ disableAccountWatch: true });
	const sharedTransportStarter = processPool.createTransportStarter();
	let shapes: Pick<StartTransportParams, "binary" | "geminiDir" | "cwd" | "tools">[] = [];
	let warmHelpers: ((signal: AbortSignal) => Promise<void>)[] = [];
	const conversationTailTracker = new ConversationTailTracker();
	const concurrencyGate = createOptionalConcurrencyGate();
	let owner: ExtensionContext | undefined;
	const exits = new Set<Promise<number>>();
	const rotation: StepRotation = new StepRotation(path.join(defaultGeminiDir(), ".omp-acp-peers"), monitor, {
		pause() {
			if (owner && !owner.isIdle()) pi.sendMessage({ customType: "omp-step-pause", content: PAUSE_NOTICE, display: true }, { deliverAs: "nextTurn", triggerTurn: false });
		},
		async close() {
			shapes = processPool.warmShapes;
			warmHelpers = extras ? [extras.web.restartWarm(), extras.image.restartWarm()].filter(r => r !== undefined) : [];
			extras?.web.drain(); extras?.image.drain();
			await Promise.all([processPool.closeForRotation(), ...exits]);
			conversationTailTracker.clear();
		},
		async checkClosed() {
			const cutoff = monitor.lastSwitchAt;
			if (cutoff && (await findStaleExternalAgyAcp(cutoff)).length) throw Error("仍有未退出的外部 ACP 进程；请在其工作收尾后关闭，再执行 /agy-recheck。");
		},
		async initialize(signal) {
			await accountMonitor.probe();
			const deadline = AbortSignal.any([signal, AbortSignal.timeout(DEFAULT_STARTUP_TIMEOUT_MS)]);
			const starts = shapes.map(async shape => {
				const lease = await processPool.acquire({ ...shape, signal: deadline, onCall: async () => ({ content: [], isError: true }), onUpdate() {}, onDisconnect() {} });
				lease.close();
			});
			await Promise.allSettled([...starts, ...warmHelpers.map(warm => warm(deadline))]);
			shapes = []; warmHelpers = [];
		},
		review() {
			if (owner?.agent.kind === "main") pi.sendMessage({ customType: "omp-work-review", content: REVIEW_NOTICE, display: true }, { triggerTurn: true, deliverAs: "followUp" });
		},
		failed(error) { if (owner?.agent.kind === "main") owner.ui.notify(`ACP 未就绪，任务保持暂停：${String(error)}`, "warning"); },
	});
	const accountMonitor = new AgyAccountMonitor({ readFingerprint: async () => rotation.fingerprint, disableFsWatch: true, keyringPollMs: 0 });
	const capabilityOptions = { accountAvailability, accountMonitor, trackExit(exit: Promise<number>) { exits.add(exit); void exit.finally(() => exits.delete(exit)); } };
	const extras = process.env.PI_AGY_MODE === "full" ? {
		usage: createAgyUsageProvider({ accountAvailability }),
		web: createAgyWebSearch(capabilityOptions), image: createAgyImageGenerator(capabilityOptions),
	} : undefined;
	async function guarded<T>(run: () => Promise<T>): Promise<T> {
		await rotation.connect();
		if (!rotation.enter()) throw Error(PAUSE_NOTICE);
		try { return await run(); } finally { rotation.leave(); }
	}
	pi.on("session_start", async (_event, ctx) => {
		owner = ctx;
		if (ctx.model?.provider === PROVIDER_ID) await rotation.connect();
	});
	pi.on("before_subagent_spawn", async (event, ctx) => {
		if (ctx.agent.kind === "main" && event.patterns.some(model => model.startsWith(`${PROVIDER_ID}/`))) await rotation.connect();
	});
	pi.on("turn_end", (event, ctx) => rotation.recorded(ctx.sessionManager.getSessionId(), event.toolResults));
	pi.on("agent_end", (_event, ctx) => {
		const session = ctx.sessionManager.getSessionId();
		toolOwners.get(session)?.abandonPendingTools();
		toolOwners.delete(session);
		rotation.settled(session);
	});
	let activeCalculateCost: CostCalculator = fallbackCalculateCost;
	void loadCatalogHelpers().then(helpers => {
		activeCalculateCost = helpers.calculateCost;
	});
	const calculateCostProxy: CostCalculator = (model, usage) => activeCalculateCost(model, usage);

	const retire = (session: string, host: AgyAcpHost) => {
		if (toolOwners.get(session) === host) {
			toolOwners.delete(session);
			rotation.settled(session);
		}
		void host.dispose();
	};
	const fallbackHosts = new SessionHosts(retire);

	const evictFallbackIdleHosts = (preserveKey: string): void => {
		const idle: Array<[string, AgyAcpHost]> = [];
		for (const [k, h] of fallbackHosts) {
			if (k === preserveKey) continue;
			if (!h.hasPendingTurn && h.isAlive) {
				idle.push([k, h]);
			} else if (!h.hasPendingTurn && !h.isAlive) {
				fallbackHosts.releaseSession(k);
			}
		}
		if (idle.length <= MAX_FALLBACK_IDLE_HOSTS) return;
		idle.sort((a, b) => a[1].lastUsedAt - b[1].lastUsedAt);
		const excess = idle.length - MAX_FALLBACK_IDLE_HOSTS;
		for (let i = 0; i < excess; i++) {
			fallbackHosts.releaseSession(idle[i]![0]);
		}
	};

	const hostOptions = {
		calculateCost: calculateCostProxy, startTransport: sharedTransportStarter, conversationTailTracker,
		accountAvailability, accountMonitor, readAccountFingerprint: async () => rotation.fingerprint,
		onNotice(message: string, level: "info" | "warning" | "error") {
			owner?.ui.notify(message, level);
		},
	};

	const acquireHost = (
		context: Context,
		options: ExtendedStreamOptions | undefined,
		key: string,
	): { host: AgyAcpHost; ephemeral: boolean } => {
		if (isEphemeralRequest(context, options)) {
			return { host: new AgyAcpHost({ ...hostOptions, ephemeral: true }), ephemeral: true };
		}
		const state = options?.providerSessionState;
		let hosts = fallbackHosts;
		if (state instanceof Map) {
			const retained = state.get(API_ID);
			hosts = retained instanceof SessionHosts ? retained : new SessionHosts(retire);
			if (hosts !== retained) state.set(API_ID, hosts);
		} else {
			evictFallbackIdleHosts(key);
		}
		const existing = hosts.get(key);
		if (existing) {
			if (!context.tools?.length && (existing.isBusy || existing.hasTools)) {
				return { host: new AgyAcpHost({ ...hostOptions, ephemeral: true }), ephemeral: true };
			}
			return { host: existing, ephemeral: false };
		}
		const host = new AgyAcpHost(hosts === fallbackHosts ? {
			...hostOptions,
			idleStopMs: FALLBACK_HOST_IDLE_MS,
			onIdleStop: () => {
				if (hosts.get(key) === host && !host.hasPendingTurn) hosts.releaseSession(key);
			},
		} : hostOptions);
		hosts.set(key, host);
		return { host, ephemeral: false };
	};

	pi.registerCommand("agy-recheck", {
		description: "Retry failed ACP readiness checks or clear a local suspension after reinstatement (no model prompt sent)",
		handler: async (_args, ctx) => {
			const fp = await getSharedAccountMonitor().probe();
			if (rotation.stage === "failed") {
				rotation.retry();
				ctx.ui.notify("已重新检查 ACP 就绪状态；确认前任务保持暂停。", "info");
				return;
			}
			const cleared = fp && accountAvailability.forget(fp.id);
			ctx.ui.notify(cleared ? "Local suspension cleared. Your next request will check access." : "No local suspension cleared.", "info");
		},
	});

	pi.registerProvider(PROVIDER_ID, {
		baseUrl: "http://127.0.0.1",
		apiKey: "external",
		api: API_ID as Api,
		rules: extras ? FULL_PROVIDER_RULES : PROVIDER_RULES,
		...(extras && {
			usage: { ...extras.usage, fetchUsage: (...args: Parameters<typeof extras.usage.fetchUsage>) => guarded(() => extras.usage.fetchUsage(...args)) },
			webSearch: (...args: Parameters<typeof extras.web.search>) => guarded(() => extras.web.search(...args)),
			generateImage: (...args: Parameters<typeof extras.image.generate>) => guarded(() => extras.image.generate(...args)),
		}),
		// OMP caches the dynamic roster by provider, not by mode.
		models: extras ? [IMAGE_GENERATION_MODEL] : [],
		fetchDynamicModels: async () => {
			const helpers = await loadCatalogHelpers();
			activeCalculateCost = helpers.calculateCost;
			return discoverAgyModels(undefined, id => lookupOmpBundledMetadata(id, helpers.getBundledModel));
		},
		streamSimple: (model: Model<Api>, context: Context, options?: SimpleStreamOptions) => {
			const stream = createAssistantMessageEventStream();
			const extOptions = options as ExtendedStreamOptions | undefined;
			const session = extOptions?.sessionId ?? owner?.sessionManager.getSessionId() ?? "default";
			const { host, ephemeral } = acquireHost(context, extOptions, session);
			const run = (async () => {
				let acquired = false;
				let admitted = false;
				try {
					if (concurrencyGate) {
						await concurrencyGate.acquire(extOptions?.signal);
						acquired = true;
					}
					await rotation.connect();
					if (session && !ephemeral && host.pendingToolIds) {
						const start = context.messages.findLastIndex(m => m.role === "assistant");
						rotation.recorded(session, context.messages.slice(start + 1).filter(m => m.role === "toolResult"));
					}
					admitted = rotation.enter();
					if (!admitted) {
						const local = new StepWriter(model, stream);
						local.text(PAUSE_NOTICE); local.finish("stop");
						return;
					}
					if (session && !ephemeral && !host.isBusy) toolOwners.set(session, host);
					await host.step(model, context, extOptions?.sessionId ? extOptions : { ...extOptions, sessionId: session }, stream);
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
					if (session && toolOwners.get(session) === host && !host.pendingToolIds && !host.isBusy) toolOwners.delete(session);
					try { if (ephemeral) await host.dispose(); }
					finally { if (admitted) rotation.leave(session, ephemeral ? undefined : host.pendingToolIds); }
				}
			})();
			void run;
			return stream;
		},
	});

	const disposeAllResources = (): void => {
		rotation.dispose();
		accountMonitor.dispose();
		fallbackHosts.close();
		toolOwners.clear();
		conversationTailTracker.clear();
		processPool.dispose();
		extras?.web.dispose();
		extras?.image.dispose();
	};

	process.once("exit", disposeAllResources);

	pi.on(
		"session_shutdown",
		(event, ctx) => {
			const session = ("sessionId" in event && typeof event.sessionId === "string" && event.sessionId) || ctx?.sessionManager?.getSessionId();
			if (!session) return;
			rotation.settled(session);
			if (owner?.sessionManager.getSessionId() === session) {
				process.off("exit", disposeAllResources);
				disposeAllResources(); owner = undefined;
			}
			fallbackHosts.releaseSession(session);
		},
	);
}
