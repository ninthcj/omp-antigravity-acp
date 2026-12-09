import type { ProviderModelConfig } from "@oh-my-pi/pi-coding-agent";
import { detachedSpawnOption, killProcessTree } from "./utils.ts";

export const PROVIDER_ID = "antigravity-acp";
export const API_ID = "omp-antigravity-acp";
export const IMAGE_MODEL_ID = "agy-image";

/**
 * OMP runtime KDL provider rules applied to `antigravity-acp` models:
 * - `preserves-max-output-tokens: false` because `agy acp` does not enforce a
 *   per-request output token cap.
 * - `web-search: "openrouter"` selects OMP's credential-presence grounded
 *   availability check (non-keyless, API-agnostic) while actual execution is
 *   owned by this provider's `webSearch` hook (isolated `agy` `search_web`).
 * - `web-search-model` prefers the fastest Gemini model when `web/hosted`
 *   expands on an `antigravity-acp` session.
 * - `image-model` links `antigravity-acp` chat sessions to the dedicated
 *   `antigravity-acp/agy-image` model when no explicit `modelRoles.image` wins.
 */
export const PROVIDER_RULES: Readonly<Record<string, unknown>> = {
	"preserves-max-output-tokens": false,
	"web-search": "openrouter",
	"web-search-model": `${PROVIDER_ID}/gemini-4-hydrogen`,
	"image-model": `${PROVIDER_ID}/${IMAGE_MODEL_ID}`,
};

const EFFORT_ORDER = ["minimal", "low", "medium", "high", "xhigh"] as const;
type EffortLevel = (typeof EFFORT_ORDER)[number];

const EFFORT_SUFFIX_RE = /^(.+)-(minimal|low|medium|high|xhigh)$/i;
const DISPLAY_SUFFIX_RE = /\s*\((?:minimal|low|medium|high|xhigh)\)\s*$/i;

export interface ParsedAgyModelEntry {
	id: string;
	name: string;
	baseId: string;
	effort?: EffortLevel;
}

export interface ModelMetadataReference {
	contextWindow?: number;
	maxContextWindow?: number;
	maxTokens?: number;
	cost?: { input: number; output: number; cacheRead: number; cacheWrite: number };
	input?: ("text" | "image")[];
	reasoning?: boolean;
	thinking?: ProviderModelConfig["thinking"];
	snapcompactShape?: ProviderModelConfig["snapcompactShape"];
}

export type ModelMetadataLookup = (modelId: string) => ModelMetadataReference | undefined;

export function resolveAgyBinary(): string {
	return process.env.PI_AGY_PATH?.trim() || "agy";
}

export function parseAgyModelsOutput(
	stdout: string,
	lookupMetadata?: ModelMetadataLookup,
): ProviderModelConfig[] {
	const entries: ParsedAgyModelEntry[] = [];
	for (const rawLine of stdout.split(/\r?\n/)) {
		const line = rawLine.trim();
		if (!line || line.startsWith("Fetching") || line.startsWith("Available")) continue;
		const tabIdx = line.indexOf("\t");
		let id: string;
		let name: string;
		if (tabIdx > 0) {
			id = line.slice(0, tabIdx).trim();
			name = line.slice(tabIdx + 1).trim();
		} else {
			const match = line.match(/^([a-zA-Z0-9._-]+)\s+(.+)$/);
			if (!match) continue;
			id = match[1];
			name = match[2].trim();
		}
		if (!id || !/^[a-zA-Z0-9._-]+$/.test(id)) continue;

		const suffixMatch = id.match(EFFORT_SUFFIX_RE);
		if (suffixMatch) {
			entries.push({
				id,
				name: name.replace(DISPLAY_SUFFIX_RE, "").trim() || suffixMatch[1],
				baseId: suffixMatch[1],
				effort: suffixMatch[2].toLowerCase() as EffortLevel,
			});
		} else {
			entries.push({ id, name: name || id, baseId: id });
		}
	}

	const grouped = new Map<string, { name: string; efforts: Set<EffortLevel>; rawIds: string[] }>();
	for (const entry of entries) {
		const existing = grouped.get(entry.baseId);
		if (existing) {
			existing.rawIds.push(entry.id);
			if (entry.effort) existing.efforts.add(entry.effort);
		} else {
			grouped.set(entry.baseId, {
				name: entry.name,
				efforts: entry.effort ? new Set([entry.effort]) : new Set(),
				rawIds: [entry.id],
			});
		}
	}

	const models: ProviderModelConfig[] = [];
	for (const [baseId, info] of grouped) {
		const sortedEfforts = EFFORT_ORDER.filter(level => info.efforts.has(level));
		const hasEffort = sortedEfforts.length > 0;
		const ref = lookupMetadata?.(baseId);
		const isClaude = baseId.toLowerCase().includes("claude");
		const contextWindow = ref?.contextWindow ?? (isClaude ? 200_000 : 1_000_000);
		const maxTokens = ref?.maxTokens ?? 65_536;
		const thinking =
			ref?.thinking ??
			(hasEffort
				? ({
						mode: "effort",
						minLevel: sortedEfforts[0],
						maxLevel: sortedEfforts[sortedEfforts.length - 1],
						efforts: [...sortedEfforts],
					} as ProviderModelConfig["thinking"])
				: undefined);

		models.push({
			...(ref ?? {}),
			id: baseId,
			name: info.name,
			api: API_ID as ProviderModelConfig["api"],
			reasoning: ref?.reasoning ?? (hasEffort || baseId.includes("orchestrator")),
			...(thinking ? { thinking } : {}),
			input: ref?.input ?? ["text", "image"],
			cost: ref?.cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow,
			maxTokens,
		});
	}

	return models;
}

export async function discoverAgyModels(binary = resolveAgyBinary(), lookupMetadata?: ModelMetadataLookup): Promise<ProviderModelConfig[]> {
	const spawnOpts = detachedSpawnOption();
	const proc = Bun.spawn([binary, "models"], {
		stdout: "pipe",
		stderr: "pipe",
		...spawnOpts,
		env: { ...process.env, AGY_CLI_DISABLE_AUTO_UPDATE: "1" },
	});
	const timer = setTimeout(() => {
		killProcessTree(proc, Boolean(spawnOpts.detached));
	}, 15_000);
	timer.unref?.();
	try {
		const [stdout, exitCode] = await Promise.all([new Response(proc.stdout).text(), proc.exited]);
		if (exitCode !== 0) return [];
		return parseAgyModelsOutput(stdout, lookupMetadata);
	} finally {
		clearTimeout(timer);
	}
}

export const FALLBACK_MODELS: ProviderModelConfig[] = [
	{
		id: "gemini-4-neon",
		name: "Gemini 4 Neon",
		api: API_ID as ProviderModelConfig["api"],
		reasoning: true,
		thinking: {
			mode: "effort",
			minLevel: "low",
			maxLevel: "xhigh",
			efforts: ["low", "medium", "high", "xhigh"],
		} as ProviderModelConfig["thinking"],
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 1_000_000,
		maxTokens: 65_536,
	},
	{
		id: "gemini-4-carbon",
		name: "Gemini 4 Carbon",
		api: API_ID as ProviderModelConfig["api"],
		reasoning: true,
		thinking: {
			mode: "effort",
			minLevel: "low",
			maxLevel: "high",
			efforts: ["low", "medium", "high"],
		} as ProviderModelConfig["thinking"],
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 1_000_000,
		maxTokens: 65_536,
	},
];
