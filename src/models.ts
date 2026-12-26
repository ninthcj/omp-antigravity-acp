import type { STANDARD_EFFORTS } from "@oh-my-pi/pi-catalog";
import type { CollapsedVariant, collapseVariantId as collapseCatalogVariant } from "@oh-my-pi/pi-catalog/compat/taxonomy";
import type { ProviderModelConfig } from "@oh-my-pi/pi-coding-agent";
import { type AcpConfigOption, extractConfigOptionCurrentValue, extractConfigOptionValues } from "./acp-client.ts";
import { detachedSpawnOption, isPlainObject, killProcessTree, withTimeout } from "./utils.ts";

export const PROVIDER_ID = "antigravity-acp";
export const API_ID = "omp-antigravity-acp";
export const IMAGE_MODEL_ID = "agy-image";

export const PROVIDER_RULES = {
	"preserves-max-output-tokens": false,
} as const;

export const OPTIONAL_PROVIDER_RULES = {
	"omit-max-output-tokens": true,
	"stops-output-at-context-window": true,
	"image-count-budget": 32,
} as const;

export const FULL_PROVIDER_RULES = {
	...PROVIDER_RULES,
	"web-search": "gemini",
	"web-search-model": `${PROVIDER_ID}/gemini-4-hydrogen`,
	"image-model": `${PROVIDER_ID}/${IMAGE_MODEL_ID}`,
} as const;

let effortOrder: typeof STANDARD_EFFORTS;
let collapseVariantId: typeof collapseCatalogVariant;

export function setModelCatalog(efforts: typeof STANDARD_EFFORTS, collapse: typeof collapseCatalogVariant) {
	effortOrder = efforts;
	collapseVariantId = collapse;
}

function modelVariant(id: string) {
	const { logicalId, effort } = collapseVariantId("antigravity-cli", id);
	if (logicalId && effort) return { baseId: logicalId, effort };
	// ACP also spells the catalog's -none variant -off. Keep non-effort SKUs intact.
	if (id.length > 4 && /-off$/i.test(id)) return { baseId: id.slice(0, -4), effort: "off" as const };
	return { baseId: id };
}

function closestEffort(requested: string | null, choices: ReadonlyMap<string, string>): string | undefined {
	const level = requested?.trim().toLowerCase() ?? "off";
	const disabled = choices.get("off") ?? choices.get("none");
	if (choices.has(level)) return choices.get(level);
	if (level === "none" || level === "off") {
		const lowest = effortOrder.find(candidate => choices.has(candidate));
		return disabled ?? (lowest && choices.get(lowest));
	}
	const index = effortOrder.findIndex(candidate => candidate === level);
	if (index < 0) return choices.get("medium") ?? choices.values().next().value;
	const nearest = effortOrder.slice(0, index).reverse().find(candidate => choices.has(candidate))
		?? effortOrder.slice(index + 1).find(candidate => choices.has(candidate));
	return nearest ? choices.get(nearest) : disabled;
}

interface ModelSelection {
	id: string;
	thinking?: unknown;
}

export function resolveMinimizedEffort(model: ModelSelection): string {
	if (isPlainObject(model.thinking) && typeof model.thinking.minLevel === "string" && model.thinking.minLevel.length > 0) {
		return model.thinking.minLevel;
	}
	return "minimal";
}

export function resolveAgyModelValue(model: ModelSelection, requestedEffort: string | null | undefined, available: readonly string[] = []): string {
	const { id: modelId, thinking } = model;
	if (available.includes(modelId)) return modelId;
	const variants = new Map<string, string>();
	for (const id of available) {
		const { baseId, effort } = modelVariant(id);
		if (baseId === modelId && effort) variants.set(effort, id);
	}
	const defaultLevel = isPlainObject(thinking) && typeof thinking.defaultLevel === "string" ? thinking.defaultLevel : "medium";
	const target = closestEffort(requestedEffort === undefined ? defaultLevel : requestedEffort, variants);
	if (target) return target;
	throw new Error(`Antigravity did not advertise model ${modelId} for this session`);
}

/** ACP returns a replacement option list after model changes, not a patch to the old model. */
export class AgySessionConfig {
	#options: AcpConfigOption[] | undefined;
	#model?: string;
	#effort?: string;
	#defaultEffort?: string;

	constructor(options?: AcpConfigOption[]) {
		this.update(options);
	}

	update(options: AcpConfigOption[] | undefined) {
		const model = extractConfigOptionCurrentValue(options, "model");
		this.#effort = extractConfigOptionCurrentValue(options, "thought_level");
		if (!this.#options || (model && model !== this.#model)) this.#defaultEffort = this.#effort;
		this.#model = model;
		this.#options = options;
	}

	async select(
		model: ModelSelection | undefined,
		effort: string | null | undefined,
		set: (id: string, value: string) => Promise<{ configOptions?: AcpConfigOption[] }>,
	): Promise<string | undefined> {
		const models = extractConfigOptionValues(this.#options, "model") ?? (this.#model ? [this.#model] : []);
		const target = model ? resolveAgyModelValue(model, effort, models) : this.#model;
		if (target && target !== this.#model) {
			const before = this.#options;
			const result = await set("model", target);
			if (result.configOptions) this.update(result.configOptions);
			if (before === this.#options) {
				// No replacement options or update event: the old effort list no longer applies.
				this.#options = before?.filter(o => o.id !== "thought_level");
				this.#effort = this.#defaultEffort = undefined;
				this.#model = target;
			} else if (!this.#model && extractConfigOptionValues(this.#options, "model")?.includes(target)) {
				this.#model = target;
				this.#defaultEffort = this.#effort;
			}
			if (this.#model !== target) throw new Error(`Antigravity selected model ${this.#model} instead of ${target}`);
		}
		if (model && target !== model.id) return target;
		const available = extractConfigOptionValues(this.#options, "thought_level");
		if (!available) return target;
		// undefined restores the session default; null explicitly disables reasoning.
		const desired = effort === undefined ? this.#defaultEffort : effort;
		if (desired === undefined) return target;
		const level = closestEffort(desired, new Map(available.map(raw => [raw.toLowerCase(), raw])));
		if (level && level !== this.#effort) {
			const before = this.#options;
			const result = await set("thought_level", level);
			if (result.configOptions) this.update(result.configOptions);
			if (before === this.#options || !this.#effort) this.#effort = level;
			if (this.#model !== target) throw new Error(`Antigravity selected model ${this.#model} instead of ${target}`);
			if (this.#effort !== level) throw new Error(`Antigravity kept thought_level=${this.#effort} instead of ${level}`);
		}
		return target;
	}
}

export interface ParsedAgyModelEntry {
	id: string;
	name: string;
	baseId: string;
	effort?: CollapsedVariant["effort"];
}

export interface ModelMetadataReference {
	contextWindow?: number;
	maxContextWindow?: number;
	maxTokens?: number;
	cost?: { input: number; output: number; cacheRead: number; cacheWrite: number };
	input?: ("text" | "image" | "audio")[];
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
		if (!line || /^(?:Fetching available models\.{0,3}|Available models:?)$/i.test(line)) continue;
		// A single space also matches ordinary diagnostics. Require a table column boundary.
		const match = line.match(/^([a-zA-Z0-9._-]+)(?:\t|[ \t]{2,})(\S.*)$/);
		if (!match) throw new Error("agy models returned an invalid roster row");
		const [, id, name] = match;

		const { baseId, effort } = modelVariant(id);
		const label = effort ? name.replace(/\s*\(([^()]+)\)$/, (suffix, text: string) => {
			const level = text.toLowerCase();
			return level === effort || `-${level}` === id.slice(baseId.length).toLowerCase() ? "" : suffix;
		}) : name;
		entries.push({ id, name: label || baseId, baseId, effort });
	}

	const grouped = new Map<string, { name: string; efforts: Set<string>; bare: boolean }>();
	for (const entry of entries) {
		const group = grouped.get(entry.baseId) ?? { name: entry.name, efforts: new Set<string>(), bare: false };
		if (entry.effort) group.efforts.add(entry.effort);
		else group.bare = true;
		grouped.set(entry.baseId, group);
	}

	const models: ProviderModelConfig[] = [];
	for (const [baseId, info] of grouped) {
		const sortedEfforts = effortOrder.filter(level => info.efforts.has(level));
		const hasEffort = sortedEfforts.length > 0;
		const { thinking: bundledThinking, reasoning, ...ref } = lookupMetadata?.(baseId) ?? {};
		const isClaude = baseId.toLowerCase().includes("claude");
		const contextWindow = ref.contextWindow ?? (isClaude ? 200_000 : 1_000_000);
		const maxTokens = ref.maxTokens ?? 65_536;
		const thinking = hasEffort
			? ({
					mode: "effort",
					minLevel: sortedEfforts[0],
					maxLevel: sortedEfforts[sortedEfforts.length - 1],
					efforts: sortedEfforts,
				} as ProviderModelConfig["thinking"])
			: info.bare ? bundledThinking : undefined;

		const compactionModel = process.env.PI_AGY_COMPACTION_MODEL?.trim();
		models.push({
			...ref,
			id: baseId,
			name: info.name,
			api: API_ID as ProviderModelConfig["api"],
			reasoning: hasEffort || (info.bare && (reasoning ?? baseId.includes("orchestrator"))),
			...(thinking ? { thinking } : {}),
			...(compactionModel ? { compactionModel } : {}),
			input: ref.input ?? ["text", "image"],
			cost: ref.cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow,
			maxTokens,
		});
	}

	return models;
}

export async function discoverAgyModels(
	binary = resolveAgyBinary(),
	lookupMetadata?: ModelMetadataLookup,
	timeoutMs = 15_000,
): Promise<ProviderModelConfig[]> {
	const spawnOpts = detachedSpawnOption();
	const proc = Bun.spawn([binary, "models"], {
		stdout: "pipe",
		stderr: "ignore",
		...spawnOpts,
		env: { ...process.env, AGY_CLI_DISABLE_AUTO_UPDATE: "1" },
	});
	const [stdout, exitCode] = await withTimeout(
		Promise.all([new Response(proc.stdout).text(), proc.exited]),
		timeoutMs,
		"agy models timed out",
	).catch(error => {
		killProcessTree(proc, Boolean(spawnOpts.detached));
		throw error;
	});
	if (exitCode !== 0) throw new Error(`agy models exited with code ${exitCode}`);
	// A failed refresh must not replace OMP's cached chat roster.
	const models = parseAgyModelsOutput(stdout, lookupMetadata).filter(model => model.id !== IMAGE_MODEL_ID);
	if (!models.length) throw new Error("agy models returned no chat models");
	return models;
}
