import {
	AssistantMessageEventStream,
	calculateCost,
	getBundledModel,
	type Api,
	type Context,
	type Model,
	type SimpleStreamOptions,
} from "@oh-my-pi/pi-ai";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import { watchAgyAccountChanges } from "./src/account-switch.ts";
import { AgyAcpHost } from "./src/host.ts";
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

function lookupOmpBundledMetadata(modelId: string): ModelMetadataReference | undefined {
	for (const provider of BUNDLED_CATALOG_PROVIDERS) {
		try {
			const match = getBundledModel(provider as never, modelId as never);
			if (match) {
				// Inherit the full OMP bundled model metadata directly (pricing tiers, capabilities,
				// snapcompactShape, compat, etc.) without hand-picking a partial allowlist.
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
const MAX_IDLE_HOSTS = 6;

function hasHashlineEditTool(context: Context): boolean {
	for (const tool of context.tools ?? []) {
		if (tool.name !== "edit") continue;
		const desc = tool.description ?? "";
		if (/\bhashline\b|PUT\s+N\.=M:/i.test(desc)) return true;
	}
	return false;
}

export default function (pi: ExtensionAPI) {
	const hosts = new Map<string, AgyAcpHost>();
	let warnedHashline = false;

	const evictIdleHosts = (preserveKey: string): void => {
		const idle: Array<[string, AgyAcpHost]> = [];
		for (const [k, h] of hosts) {
			if (k === preserveKey) continue;
			if (!h.isBusy && h.isAlive) {
				idle.push([k, h]);
			} else if (!h.isBusy && !h.isAlive) {
				hosts.delete(k);
			}
		}
		if (idle.length <= MAX_IDLE_HOSTS) return;
		idle.sort((a, b) => a[1].lastUsedAt - b[1].lastUsedAt);
		const excess = idle.length - MAX_IDLE_HOSTS;
		for (let i = 0; i < excess; i++) {
			const [k, h] = idle[i]!;
			h.close();
			hosts.delete(k);
		}
	};

	const acquireHost = (
		sessionId: string | undefined,
		context: Context,
		options?: SimpleStreamOptions,
	): { host: AgyAcpHost; ephemeral: boolean } => {
		const toolChoice = (options as { toolChoice?: unknown } | undefined)?.toolChoice;
		const hasTools = toolChoice !== "none" && (context.tools?.length ?? 0) > 0;
		if (!sessionId || (toolChoice === "none" && sessionId.includes(":side:"))) {
			evictIdleHosts("");
			return { host: new AgyAcpHost({ calculateCost }), ephemeral: true };
		}
		evictIdleHosts(sessionId);
		const existing = hosts.get(sessionId);
		if (existing) {
			// Only isolate tool-less auxiliary calls (e.g. split-turn compaction Promise.all,
			// title-generator, branch summary) when the primary session host is busy.
			// Tool-bearing turns for the same sessionId must ALWAYS stay on the primary slot so
			// an aborted tool call (e.g. streaming edit abort) resets cleanly instead of leaking
			// an ephemeral agy process on every subsequent step.
			if (!hasTools && existing.isBusy) {
				return { host: new AgyAcpHost({ calculateCost }), ephemeral: true };
			}
			return { host: existing, ephemeral: false };
		}
		// Tool-less one-shot calls with their own sessionId still close cleanly via 30s idle TTL.
		const host = new AgyAcpHost({ calculateCost });
		hosts.set(sessionId, host);
		return { host, ephemeral: false };
	};

	const stopAccountWatch = watchAgyAccountChanges(() => {
		for (const host of hosts.values()) {
			void host.checkAccountSwitch();
		}
	});

	pi.registerProvider(PROVIDER_ID, {
		baseUrl: "http://127.0.0.1",
		apiKey: "external",
		api: API_ID as Api,
		models: FALLBACK_MODELS,
		fetchDynamicModels: async () => {
			const discovered = await discoverAgyModels(undefined, lookupOmpBundledMetadata);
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
			const { host, ephemeral } = acquireHost(options?.sessionId, context, options);
			const run = host.step(model, context, options, stream);
			if (ephemeral) {
				void run.finally(() => host.close());
			}
			return stream;
		},
	});

	pi.on(
		"auto_retry_start",
		(
			event: { sessionId?: string } | undefined,
			ctx?: { model?: { provider?: string }; sessionManager?: { getSessionId?: () => string | undefined } },
		) => {
			if (ctx?.model && ctx.model.provider !== PROVIDER_ID) return;
			const targetSessionId = event?.sessionId ?? ctx?.sessionManager?.getSessionId?.();
			if (targetSessionId) {
				hosts.get(targetSessionId)?.close();
				return;
			}
			// Without an exact sessionId, never kill unrelated busy sessions/subagents.
			for (const host of hosts.values()) {
				if (!host.isBusy) {
					host.close();
				}
			}
		},
	);

	pi.on("auto_compaction_end", (_event: unknown, ctx?: { model?: { provider?: string } }) => {
		if (ctx?.model && ctx.model.provider !== PROVIDER_ID) return;
		for (const host of hosts.values()) {
			if (!host.isBusy) {
				host.close();
			}
		}
	});

	pi.on("session_shutdown", () => {
		stopAccountWatch();
		for (const host of hosts.values()) {
			host.close();
		}
		hosts.clear();
	});
}
