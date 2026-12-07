import {
	AssistantMessageEventStream,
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
				return {
					contextWindow: match.contextWindow,
					maxContextWindow: match.maxContextWindow,
					maxTokens: match.maxTokens,
					cost: match.cost,
					input: match.input,
					reasoning: match.reasoning,
					thinking: match.thinking,
					snapcompactShape: match.snapcompactShape,
				};
			}
		} catch {
			// Provider may be retired or absent in newer OMP builds; continue cleanly.
		}
	}
	return undefined;
}
export default function (pi: ExtensionAPI) {
	const hosts = new Map<string, AgyAcpHost>();

	const getHost = (sessionKey: string): AgyAcpHost => {
		let host = hosts.get(sessionKey);
		if (!host) {
			host = new AgyAcpHost();
			hosts.set(sessionKey, host);
		}
		return host;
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
			const stream = new AssistantMessageEventStream();
			const key = options?.sessionId ?? "default";
			const host = getHost(key);
			void host.step(model, context, options, stream);
			return stream;
		},
	});

	pi.on("auto_retry_start", (_event, ctx) => {
		if (ctx?.model && ctx.model.provider !== PROVIDER_ID) return;
		for (const host of hosts.values()) {
			host.close();
		}
	});

	pi.on("auto_compaction_end", (_event, ctx) => {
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
