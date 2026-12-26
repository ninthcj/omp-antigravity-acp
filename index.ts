import path from "node:path";
import { isMainThread } from "node:worker_threads";
import * as acp from "@oh-my-pi/pi-utils/acp";
import { finalize } from "@oh-my-pi/pi-ai/error";
import * as assistantStream from "@oh-my-pi/pi-ai/providers/assistant-stream";
import { withTimeout as ompTimeout } from "@oh-my-pi/pi-utils/async";
import { setHostTimeout } from "./src/utils.ts";
import { setAcpRuntime } from "./src/acp-client.ts";
import { calculateCost, getBundledModel } from "@oh-my-pi/pi-catalog";
import { matchesShakenText } from "@oh-my-pi/pi-utils/shake-text";
import { setShakeMatcher, setMediaFlattener } from "./src/reconcile.ts";
import { flattenFallbackMediaBlocks, NON_VISION_IMAGE_PLACEHOLDER } from "@oh-my-pi/pi-ai/providers/vision-guard";
import { withFileLock } from "@oh-my-pi/pi-utils/file-lock";
import { STANDARD_EFFORTS } from "@oh-my-pi/pi-catalog/effort";
import { collapseVariantId } from "@oh-my-pi/pi-catalog/compat/taxonomy";
import {
	createAssistantMessageEventStream,
	type Api,
	type Context,
	type Model,
	type SimpleStreamOptions,
} from "@oh-my-pi/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { AgyAccountMonitor, findStaleExternalAgyAcp, getSharedAccountMonitor } from "./src/account-switch.ts";
import { AgyAcpHost, ConversationTailTracker, DEFAULT_STARTUP_TIMEOUT_MS, StepWriter, isEphemeralRequest, type StartTransportParams } from "./src/host.ts";
import { PAUSE_NOTICE, REVIEW_NOTICE, StepRotation } from "./src/rotation.ts";
import { createAgyImageGenerator, IMAGE_GENERATION_MODEL, wrapAsImageProviderError } from "./src/image-gen.ts";
import { AgyProcessPool } from "./src/process-pool.ts";
import {
	API_ID,
	setModelCatalog,
	discoverAgyModels,
	FULL_PROVIDER_RULES,
	type ModelMetadataReference,
	OPTIONAL_PROVIDER_RULES,
	PROVIDER_ID,
	PROVIDER_RULES,
} from "./src/models.ts";
import { createAgyUsageProvider, setUsageFileLock } from "./src/usage.ts";
import { AccountAvailability, defaultGeminiDir } from "./src/utils.ts";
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

// OMP applies providers.maxInFlightRequests before dispatching custom providers.
type ProviderSessionStateMap = Map<string, unknown>;

type ExtendedStreamOptions = SimpleStreamOptions & {
	providerSessionState?: ProviderSessionStateMap;
	parentSessionId?: string;
	toolChoice?: unknown;
	cwd?: string;
	oneOff?: boolean;
	cursorRole?: unknown;
	minimizeEffort?: boolean;
};

function lookupOmpBundledMetadata(modelId: string): ModelMetadataReference | undefined {
	for (const provider of BUNDLED_CATALOG_PROVIDERS) {
		try {
			const match = getBundledModel(provider, modelId);
			if (match) {
				const copy: Record<string, unknown> = { ...match };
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

	/**
	 * Signals to OMP's compaction controller (`provider-session-state.ts`) that this session's
	 * trajectory is managed server-side by `agy`, so threshold checks use reported
	 * `usage.contextTokens` instead of the inflated local character heuristic.
	 */
	managesServerContext(params?: { model?: Model<Api>; sessionId?: string }): boolean {
		if (params?.model?.api !== API_ID) return false;
		const sessionId = params.sessionId;
		if (!sessionId) return this.size > 0;
		const host = this.get(sessionId);
		return host !== undefined && host.conversationId !== undefined;
	}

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
const conversationTailTracker = new ConversationTailTracker();

export default function (pi: ExtensionAPI) {
	// OMP SubagentWorker threads mirror `streamSimple`, `webSearch`, and `generateImage`
	// back to the main thread over RPC (`ModelRegistry.registerProvider` is a no-op on
	// mirror registries). Skipping worker-side setup prevents duplicate account monitors,
	// pools, and `.omp-acp-peers` files sharing Main's `process.pid` after worker termination.
	if (!isMainThread) return;
	setShakeMatcher(matchesShakenText);
	setMediaFlattener(flattenFallbackMediaBlocks, NON_VISION_IMAGE_PLACEHOLDER);
	setUsageFileLock(withFileLock);
	setModelCatalog(STANDARD_EFFORTS, collapseVariantId);
	setAcpRuntime(acp);
	StepWriter.finalize = finalize;
	StepWriter.lifecycle = assistantStream;
	setHostTimeout(ompTimeout);
	const toolOwners = new Map<string, AgyAcpHost>();
	const managerToStreamSessions = new Map<string, Set<string>>();
	const bindStreamSessionToManager = (managerSessionId: string | undefined, streamSessionId: string): void => {
		if (!managerSessionId || !streamSessionId || managerSessionId === streamSessionId) return;
		let set = managerToStreamSessions.get(managerSessionId);
		if (!set) {
			set = new Set<string>();
			managerToStreamSessions.set(managerSessionId, set);
		}
		set.add(streamSessionId);
	};
	const relatedSessionIds = (managerSessionId: string | undefined): string[] => {
		if (!managerSessionId) return [];
		const aliases = managerToStreamSessions.get(managerSessionId);
		return aliases ? [managerSessionId, ...aliases] : [managerSessionId];
	};
	const monitor = getSharedAccountMonitor();
	const processPool = new AgyProcessPool({ disableAccountWatch: true });
	const sharedTransportStarter = processPool.createTransportStarter();
	let shapes: Pick<StartTransportParams, "binary" | "geminiDir" | "cwd" | "tools">[] = [];
	let warmHelpers: ((signal: AbortSignal) => Promise<void>)[] = [];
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
		if (!owner || ctx.agent.kind === "main") owner = ctx;
		if (ctx.model?.provider === PROVIDER_ID) await rotation.connect();
	});
	pi.on("before_subagent_spawn", async (event, ctx) => {
		if (ctx.agent.kind === "main" && event.patterns.some(model => model.startsWith(`${PROVIDER_ID}/`))) await rotation.connect();
	});
	pi.on("turn_end", (event, ctx) => {
		for (const session of relatedSessionIds(ctx.sessionManager.getSessionId())) {
			rotation.recorded(session, event.toolResults);
		}
	});
	pi.on("agent_end", (_event, ctx) => {
		for (const session of relatedSessionIds(ctx.sessionManager.getSessionId())) {
			toolOwners.get(session)?.abandonPendingTools();
			toolOwners.delete(session);
			rotation.settled(session);
		}
	});

	const retire = (session: string, host: AgyAcpHost) => {
		if (toolOwners.get(session) === host) {
			toolOwners.delete(session);
		}
		rotation.settled(session);
		void host.dispose();
	};
	const fallbackHosts = new SessionHosts(retire);

	const evictIdleHostsInStore = (store: SessionHosts, preserveKey: string): void => {
		const idle: Array<[string, AgyAcpHost]> = [];
		for (const [k, h] of store) {
			if (k === preserveKey) continue;
			if (!h.hasPendingTurn && h.isAlive) {
				if (store === fallbackHosts || k.includes(":side:")) {
					idle.push([k, h]);
				}
			} else if (!h.hasPendingTurn && !h.isAlive) {
				if (store === fallbackHosts) {
					store.releaseSession(k);
				} else {
					idle.push([k, h]);
				}
			}
		}
		if (idle.length <= MAX_FALLBACK_IDLE_HOSTS) return;
		idle.sort((a, b) => a[1].lastUsedAt - b[1].lastUsedAt);
		const excess = idle.length - MAX_FALLBACK_IDLE_HOSTS;
		for (let i = 0; i < excess; i++) {
			store.releaseSession(idle[i]![0]);
		}
	};

	const hostOptions = {
		calculateCost, startTransport: sharedTransportStarter, conversationTailTracker,
		accountAvailability, accountMonitor, readAccountFingerprint: async () => rotation.fingerprint,
		onNotice(message: string, level: "info" | "warning" | "error") {
			owner?.ui.notify(message, level);
		},
	};

	const acquireHost = (
		context: Context,
		options: ExtendedStreamOptions | undefined,
		key: string,
	): { host: AgyAcpHost; ephemeral: boolean; hostStore?: SessionHosts } => {
		const state = options?.providerSessionState;
		let stateHosts: SessionHosts | undefined;
		if (state instanceof Map) {
			const retained = state.get(API_ID);
			stateHosts = retained instanceof SessionHosts ? retained : new SessionHosts(retire);
			if (stateHosts !== retained) state.set(API_ID, stateHosts);
		}
		if (isEphemeralRequest(context, options)) {
			// Multi-round `:side:<n>` turns with `readTools` park Round 0 in `stateHosts`
			// so Round 1 delivers the tool result on the same live ACP session before `releaseSideSession`.
			// Never match a non-ephemeral main session host when `soft` compaction passes `sessionId: mainId`!
			const existingSide = key.includes(":side:") ? stateHosts?.get(key) : undefined;
			if (existingSide?.isEphemeral) {
				return { host: existingSide, ephemeral: true, hostStore: stateHosts };
			}
			const retainSideHost = Boolean(
				stateHosts && key.includes(":side:") && (context.tools?.length ?? 0) > 0,
			);
			let ephemeralHost: AgyAcpHost;
			ephemeralHost = new AgyAcpHost({
				...hostOptions,
				ephemeral: true,
				...(retainSideHost
					? {
							idleStopMs: FALLBACK_HOST_IDLE_MS,
							onIdleStop: () => {
								if (stateHosts?.get(key) === ephemeralHost && !ephemeralHost.hasPendingTurn) {
									stateHosts.releaseSession(key);
								} else if (!ephemeralHost.hasPendingTurn) {
									void ephemeralHost.dispose();
								}
							},
						}
					: {}),
				onParkedDetached: () => {
					if (!ephemeralHost.isBusy && !ephemeralHost.pendingToolIds) {
						if (toolOwners.get(key) === ephemeralHost) toolOwners.delete(key);
						rotation.settled(key);
					}
				},
			});
			if (retainSideHost && stateHosts) {
				stateHosts.set(key, ephemeralHost);
			}
			return { host: ephemeralHost, ephemeral: true, hostStore: stateHosts };
		}
		const hosts = stateHosts ?? fallbackHosts;
		evictIdleHostsInStore(hosts, key);
		const existing = hosts.get(key);
		if (existing) {
			if (!context.tools?.length && (existing.isBusy || existing.hasTools)) {
				return { host: new AgyAcpHost({ ...hostOptions, ephemeral: true }), ephemeral: true };
			}
			return { host: existing, ephemeral: false, hostStore: hosts };
		}
		const useShortIdle = hosts === fallbackHosts || key.includes(":side:conversation:");
		let host: AgyAcpHost;
		host = new AgyAcpHost({
			...hostOptions,
			...(hosts === fallbackHosts ? { workerFallback: true } : {}),
			...(useShortIdle
				? {
						idleStopMs: FALLBACK_HOST_IDLE_MS,
						onIdleStop: () => {
							if (hosts.get(key) === host && !host.hasPendingTurn) hosts.releaseSession(key);
						},
					}
				: {}),
			onParkedDetached: () => {
				if (!host.isBusy && !host.pendingToolIds) {
					if (toolOwners.get(key) === host) toolOwners.delete(key);
					rotation.settled(key);
				}
			},
		});
		hosts.set(key, host);
		return { host, ephemeral: false, hostStore: hosts };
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
		optionalRules: OPTIONAL_PROVIDER_RULES,
		...(extras && {
			usage: { ...extras.usage, fetchUsage: (...args: Parameters<typeof extras.usage.fetchUsage>) => guarded(() => extras.usage.fetchUsage(...args)) },
			webSearch: (...args: Parameters<typeof extras.web.search>) => guarded(() => extras.web.search(...args)),
			generateImage: (...args: Parameters<typeof extras.image.generate>) =>
				guarded(() => extras.image.generate(...args)).catch(async error => {
					throw await wrapAsImageProviderError(error, args[2]?.signal);
				}),
		}),
		// OMP caches the dynamic roster by provider, not by mode.
		models: extras ? [IMAGE_GENERATION_MODEL] : [],
		fetchDynamicModels: () => discoverAgyModels(undefined, lookupOmpBundledMetadata),
		streamSimple: (model: Model<Api>, context: Context, options?: SimpleStreamOptions) => {
			const stream = createAssistantMessageEventStream();
			const extOptions = options as ExtendedStreamOptions | undefined;
			const session = extOptions?.sessionId ?? owner?.sessionManager.getSessionId() ?? "default";
			if (extOptions?.providerSessionState instanceof Map && !session.includes(":side:")) {
				bindStreamSessionToManager(owner?.sessionManager.getSessionId(), session);
			}
			const { host, ephemeral, hostStore } = acquireHost(context, extOptions, session);
			const run = (async () => {
				let admitted = false;
				const trackToolOwner = Boolean(session && (!ephemeral || session.includes(":side:")));
				try {
					extOptions?.signal?.throwIfAborted();
					await rotation.connect();
					if (session && (!ephemeral || host.pendingToolIds) && host.pendingToolIds) {
						const start = context.messages.findLastIndex(m => m.role === "assistant");
						rotation.recorded(session, context.messages.slice(start + 1).filter(m => m.role === "toolResult"));
					}
					admitted = rotation.enter();
					if (!admitted) {
						const local = new StepWriter(model, stream);
						// OMP ErrorFlag.Class (4096) | ErrorFlag.UserInterrupt (67108864):
						// stops the turn without triggering unexpected-stop / precise-stop judges,
						// structured subagent yield ladders, retry loops, or hard-error model fallback.
						local.output.errorId = (4096 | 67108864) >>> 0;
						local.fail("error", PAUSE_NOTICE);
						return;
					}
					if (trackToolOwner && !host.isBusy) toolOwners.set(session, host);
					await host.step(model, context, extOptions?.sessionId ? extOptions : { ...extOptions, sessionId: session }, stream);
				} catch (error) {
					const aborted =
						extOptions?.signal?.aborted ||
						(error instanceof Error && error.name === "AbortError");
					await new StepWriter(model, stream).failFrom(error, options?.signal, aborted);
				} finally {
					try {
						if (ephemeral) {
							const pendingBeforeDispose = host.pendingToolIds;
							if (pendingBeforeDispose?.length && hostStore && session.includes(":side:")) {
								hostStore.set(session, host);
							} else {
								if (hostStore?.get(session) === host) hostStore.delete(session);
								await host.dispose();
							}
						}
					} finally {
						const livePending = host.pendingToolIds;
						if (trackToolOwner && livePending?.length) {
							toolOwners.set(session, host);
						} else if (session && toolOwners.get(session) === host && !livePending && !host.isBusy) {
							toolOwners.delete(session);
						}
						if (admitted) rotation.leave(session, livePending);
					}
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
		managerToStreamSessions.clear();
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
			for (const id of relatedSessionIds(session)) {
				rotation.settled(id);
				fallbackHosts.releaseSession(id);
				toolOwners.delete(id);
			}
			managerToStreamSessions.delete(session);
			if (owner?.sessionManager.getSessionId() === session) {
				owner = undefined;
				processPool.drain();
			}
		},
	);
}
