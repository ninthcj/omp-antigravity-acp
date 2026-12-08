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
import { AgyAcpHost, type CostCalculator } from "./src/host.ts";
import {
	API_ID,
	discoverAgyModels,
	FALLBACK_MODELS,
	type ModelMetadataReference,
	PROVIDER_ID,
} from "./src/models.ts";

const BUNDLED_CATALOG_PROVIDERS = [
	"antigravity-cli",
	"google-antigravity",
	"google",
	"anthropic",
	"openrouter",
] as const;

const SESSION_STATE_KEY_PREFIX = `${API_ID}:host:`;
const MAX_FALLBACK_IDLE_HOSTS = 6;

type ProviderSessionStateMap = Map<string, unknown>;

type ExtendedStreamOptions = SimpleStreamOptions & {
	providerSessionState?: ProviderSessionStateMap;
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

function isEphemeralRequest(
	sessionId: string | undefined,
	options: ExtendedStreamOptions | undefined,
): boolean {
	if (options?.toolChoice === "none") return true;
	if (typeof sessionId === "string" && /:side:(?!conversation:)/.test(sessionId)) return true;
	return !sessionId && !options?.providerSessionState;
}

export default function (pi: ExtensionAPI) {
	const fallbackHosts = new Map<string, AgyAcpHost>();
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

		if (isEphemeralRequest(sessionId, options)) {
			evictFallbackIdleHosts("");
			return { host: new AgyAcpHost({ calculateCost: calculateCostProxy }), ephemeral: true };
		}

		// Primary path: bind host lifecycle to OMP's per-session/per-subagent `providerSessionState`.
		// OMP automatically closes/disposes entries when the owning session or subagent terminates.
		const sessionState = options?.providerSessionState;
		if (sessionState instanceof Map) {
			const key = `${SESSION_STATE_KEY_PREFIX}${sessionId ?? "default"}`;
			const existing = sessionState.get(key);
			if (existing instanceof AgyAcpHost) {
				if (!hasTools && existing.isBusy) {
					return { host: new AgyAcpHost({ calculateCost: calculateCostProxy }), ephemeral: true };
				}
				return { host: existing, ephemeral: false };
			}
			const host = new AgyAcpHost({ calculateCost: calculateCostProxy });
			sessionState.set(key, host);
			return { host, ephemeral: false };
		}

		// Fallback path when `providerSessionState` is not supplied by the caller.
		const key = sessionId!;
		evictFallbackIdleHosts(key);
		const existing = fallbackHosts.get(key);
		if (existing) {
			if (!hasTools && existing.isBusy) {
				return { host: new AgyAcpHost({ calculateCost: calculateCostProxy }), ephemeral: true };
			}
			return { host: existing, ephemeral: false };
		}
		const host = new AgyAcpHost({ calculateCost: calculateCostProxy });
		fallbackHosts.set(key, host);
		return { host, ephemeral: false };
	};

	pi.registerProvider(PROVIDER_ID, {
		baseUrl: "http://127.0.0.1",
		apiKey: "external",
		api: API_ID as Api,
		models: FALLBACK_MODELS,
		fetchDynamicModels: async () => {
			const helpers = await loadCatalogHelpers();
			activeCalculateCost = helpers.calculateCost;
			const discovered = await discoverAgyModels(undefined, id =>
				lookupOmpBundledMetadata(id, helpers.getBundledModel),
			);
			return discovered.length > 0 ? discovered : FALLBACK_MODELS;
		},
		streamSimple: (model: Model<Api>, context: Context, options?: SimpleStreamOptions) => {
			if (!warnedHashline && hasHashlineEditTool(context)) {
				warnedHashline = true;
				console.warn(
					"[antigravity-acp] Detected OMP hashline edit mode, which Google Antigravity may reject with false 429 RESOURCE_EXHAUSTED. Set edit.modelVariants to apply_patch for Antigravity models in ~/.omp/agent/config.yml.",
				);
			}
			const stream = new AssistantMessageEventStream();
			const extOptions = options as ExtendedStreamOptions | undefined;
			const { host, ephemeral } = acquireHost(context, extOptions);
			const run = host.step(model, context, extOptions, stream);
			if (ephemeral) {
				void run.finally(() => host.dispose());
			}
			return stream;
		},
	});

	pi.on(
		"session_shutdown",
		(
			event: { sessionId?: string } | undefined,
			ctx?: { sessionManager?: { getSessionId?: () => string | undefined } },
		) => {
			const targetSessionId = event?.sessionId ?? ctx?.sessionManager?.getSessionId?.();
			if (targetSessionId) {
				const host = fallbackHosts.get(targetSessionId);
				if (host) {
					fallbackHosts.delete(targetSessionId);
					void host.dispose();
				}
				return;
			}
			for (const host of fallbackHosts.values()) {
				void host.dispose();
			}
			fallbackHosts.clear();
		},
	);
}
