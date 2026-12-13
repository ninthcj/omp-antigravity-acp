import type { AgyAccountMonitor } from "./account-switch.ts";
import type { ExtensionAPI, SearchResponse } from "@oh-my-pi/pi-coding-agent";
import {
	type IsolatedAgentSpec,
	IsolatedAgyAgentPool,
	type IsolatedTurnRunner,
} from "./isolated-agent.ts";
import { API_ERROR_RE, type AccountAvailability, toAgyProviderError } from "./utils.ts";

type Provider = Parameters<ExtensionAPI["registerProvider"]>[1];
export type SearchParams = Parameters<NonNullable<Provider["webSearch"]>>[0];
type SearchSource = SearchResponse["sources"][number];

export const SEARCH_AGENT_NAME = "omp-antigravity-acp-search";

export const SEARCH_AGENT_SPEC: IsolatedAgentSpec = {
	name: SEARCH_AGENT_NAME,
	description: "Isolated Google Vertex Grounding web search agent for OMP Antigravity ACP.",
	tools: ["search_web"],
};

const DEFAULT_SEARCH_MODEL = "gemini-4-hydrogen";
const REDIRECT_RESOLVE_TIMEOUT_MS = 5_000;

const SEARCH_SYSTEM_PROMPT = `You are a web search bridge for a coding assistant.
Rules:
1. You MUST call the \`search_web\` tool to look up live web information for the user's query. Never answer purely from memory.
2. Preserve any search operators in the user's query (such as site:, after:, before:, inurl:, intitle:, filetype:, quotes, OR, -exclusions) when calling \`search_web\`.
3. After calling \`search_web\`, reply with ONLY a single fenced JSON block (\`\`\`json ... \`\`\`) with this exact schema:
{
  "answer": "Concise, factual synthesis of the search results with key details.",
  "sources": [
    {
      "title": "Page or site title",
      "url": "Exact URL returned by search_web",
      "snippet": "Brief relevant excerpt or summary from this source"
    }
  ]
}
4. Include ONLY URLs actually returned by \`search_web\`. Never fabricate URLs.`;

export interface ParsedSearchOutput {
	answer?: string;
	sources: SearchSource[];
}

function isValidHttpUrl(value: string): boolean {
	try {
		const parsed = new URL(value);
		return parsed.protocol === "http:" || parsed.protocol === "https:";
	} catch {
		return false;
	}
}

function cleanUrl(raw: string): string {
	return raw.trim().replace(/[),.;]+$/, "");
}

function normalizeSource(raw: unknown): SearchSource | undefined {
	if (!raw || typeof raw !== "object") return undefined;
	const rec = raw as Record<string, unknown>;
	const rawUrl = typeof rec.url === "string" ? cleanUrl(rec.url) : "";
	if (!rawUrl || !isValidHttpUrl(rawUrl)) return undefined;
	const title =
		typeof rec.title === "string" && rec.title.trim() ? rec.title.trim() : rawUrl;
	const snippet =
		typeof rec.snippet === "string" && rec.snippet.trim() ? rec.snippet.trim() : undefined;
	const publishedDate =
		typeof rec.publishedDate === "string" && rec.publishedDate.trim()
			? rec.publishedDate.trim()
			: undefined;
	return {
		title,
		url: rawUrl,
		...(snippet ? { snippet } : {}),
		...(publishedDate ? { publishedDate } : {}),
	};
}

function tryParseJsonBlock(text: string): ParsedSearchOutput | undefined {
	const candidates: string[] = [];
	const fenceRe = /```(?:json)?\s*([\s\S]*?)```/gi;
	let match: RegExpExecArray | null;
	while ((match = fenceRe.exec(text)) !== null) {
		if (match[1]?.trim()) candidates.push(match[1].trim());
	}
	const trimmed = text.trim();
	if (trimmed.startsWith("{") && trimmed.endsWith("}")) {
		candidates.push(trimmed);
	} else {
		const start = trimmed.indexOf("{");
		const end = trimmed.lastIndexOf("}");
		if (start >= 0 && end > start) {
			candidates.push(trimmed.slice(start, end + 1));
		}
	}

	for (const candidate of candidates) {
		try {
			const parsed = JSON.parse(candidate) as Record<string, unknown>;
			if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) continue;
			const rawSources = Array.isArray(parsed.sources) ? parsed.sources : [];
			const sources: SearchSource[] = [];
			for (const entry of rawSources) {
				const normalized = normalizeSource(entry);
				if (normalized) sources.push(normalized);
			}
			const answer =
				typeof parsed.answer === "string" && parsed.answer.trim()
					? parsed.answer.trim()
					: undefined;
			if (answer || sources.length > 0) {
				return { answer, sources };
			}
		} catch {
			// try next candidate
		}
	}
	return undefined;
}

function parseMarkdownFallback(text: string): ParsedSearchOutput {
	const sources: SearchSource[] = [];
	const seen = new Set<string>();

	const mdLinkRe = /\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g;
	let match: RegExpExecArray | null;
	while ((match = mdLinkRe.exec(text)) !== null) {
		const title = match[1]?.trim() ?? "";
		const url = cleanUrl(match[2] ?? "");
		if (!url || !isValidHttpUrl(url) || seen.has(url)) continue;
		seen.add(url);
		sources.push({ title: title || url, url });
	}

	const bareUrlRe = /https?:\/\/[^\s<>)\]"'`]+/g;
	while ((match = bareUrlRe.exec(text)) !== null) {
		const url = cleanUrl(match[0] ?? "");
		if (!url || !isValidHttpUrl(url) || seen.has(url)) continue;
		seen.add(url);
		sources.push({ title: url, url });
	}

	const sourcesHeadingIdx = text.search(/\n(?:#{1,4}\s*Sources|\*\*Sources:?\*\*)\s*\n/i);
	const answer = (sourcesHeadingIdx >= 0 ? text.slice(0, sourcesHeadingIdx) : text).trim();
	return {
		...(answer ? { answer } : {}),
		sources,
	};
}

export function parseSearchOutput(rawText: string): ParsedSearchOutput {
	const trimmed = rawText.trim();
	if (!trimmed) return { sources: [] };
	const fromJson = tryParseJsonBlock(trimmed);
	if (fromJson && fromJson.sources.length > 0) {
		return fromJson;
	}
	const fromMd = parseMarkdownFallback(trimmed);
	if (fromJson) {
		return {
			answer: fromJson.answer ?? fromMd.answer,
			sources: fromMd.sources,
		};
	}
	return fromMd;
}

export function isVertexGroundingRedirectUrl(url: string): boolean {
	try {
		const parsed = new URL(url);
		return (
			parsed.hostname === "vertexaisearch.cloud.google.com" &&
			parsed.pathname.includes("/grounding-api-redirect")
		);
	} catch {
		return false;
	}
}

export async function resolveGroundingRedirectUrl(
	proxyUrl: string,
	fetchImpl: typeof fetch = fetch,
	signal?: AbortSignal,
): Promise<string> {
	if (!isVertexGroundingRedirectUrl(proxyUrl)) return proxyUrl;
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), REDIRECT_RESOLVE_TIMEOUT_MS);
	const onOuterAbort = () => controller.abort();
	signal?.addEventListener("abort", onOuterAbort, { once: true });
	try {
		const res = await fetchImpl(proxyUrl, {
			method: "HEAD",
			redirect: "manual",
			signal: controller.signal,
		});
		const location = res.headers.get("location");
		if (!location) return proxyUrl;
		const resolved = new URL(location, proxyUrl);
		if (resolved.protocol !== "http:" && resolved.protocol !== "https:") {
			return proxyUrl;
		}
		return resolved.href;
	} catch {
		return proxyUrl;
	} finally {
		clearTimeout(timer);
		signal?.removeEventListener("abort", onOuterAbort);
	}
}

export async function unwrapAndDedupeSources(
	sources: readonly SearchSource[],
	answer: string | undefined,
	fetchImpl: typeof fetch = fetch,
	signal?: AbortSignal,
): Promise<{ sources: SearchSource[]; answer: string | undefined }> {
	const urlMap = new Map<string, string>();
	const redirectUrls = [...new Set(sources.map(s => s.url).filter(isVertexGroundingRedirectUrl))];
	if (redirectUrls.length > 0) {
		const resolved = await Promise.all(
			redirectUrls.map(async u => [u, await resolveGroundingRedirectUrl(u, fetchImpl, signal)] as const),
		);
		for (const [proxy, target] of resolved) {
			urlMap.set(proxy, target);
		}
	}

	const deduped: SearchSource[] = [];
	const byUrl = new Map<string, SearchSource>();
	for (const src of sources) {
		const finalUrl = urlMap.get(src.url) ?? src.url;
		const existing = byUrl.get(finalUrl);
		if (existing) {
			if (!existing.snippet && src.snippet) existing.snippet = src.snippet;
			if (existing.title === finalUrl && src.title && src.title !== src.url) {
				existing.title = src.title;
			}
			continue;
		}
		const title = src.title === src.url ? finalUrl : src.title;
		const entry: SearchSource = {
			...src,
			title,
			url: finalUrl,
		};
		byUrl.set(finalUrl, entry);
		deduped.push(entry);
	}

	let rewrittenAnswer = answer;
	if (rewrittenAnswer && urlMap.size > 0) {
		for (const [proxy, target] of urlMap) {
			if (proxy !== target) {
				rewrittenAnswer = rewrittenAnswer.replaceAll(proxy, target);
			}
		}
	}

	return { sources: deduped, answer: rewrittenAnswer };
}


export interface AgyWebSearchOptions {
	accountAvailability?: AccountAvailability;
	accountMonitor?: AgyAccountMonitor;
	trackExit?: (exit: Promise<number>) => void;
	binary?: string;
	geminiDir?: string;
	idleStopMs?: number;
	/** Injectable turn runner for deterministic tests. */
	runTurn?: IsolatedTurnRunner;
	/** Injectable fetch for redirect unwrapping tests. */
	fetch?: typeof fetch;
}

export interface AgyWebSearchHandle {
	search: (params: SearchParams) => Promise<SearchResponse>;
	restartWarm: () => ((signal: AbortSignal) => Promise<void>) | undefined;
	drain: () => void;
	dispose: () => void;
}

export function createAgyWebSearch(options: AgyWebSearchOptions = {}): AgyWebSearchHandle {
	const pool = options.runTurn
		? undefined
		: new IsolatedAgyAgentPool(SEARCH_AGENT_SPEC, options);

	const runTurn: IsolatedTurnRunner = options.runTurn ?? (req => pool!.runTurn(req));

	const search = async (params: SearchParams): Promise<SearchResponse> => {
		const targetCount = params.numSearchResults ?? params.limit;
		const lines = [
			`Search the web using \`search_web\` for the following query:`,
			params.query,
		];
		if (typeof targetCount === "number" && Number.isFinite(targetCount) && targetCount > 0) {
			lines.push(`Return up to ${Math.min(Math.max(1, Math.floor(targetCount)), 20)} relevant sources.`);
		}

		const preferredModel =
			params.model?.id && params.model.id !== "agy-image"
				? params.model.id
				: DEFAULT_SEARCH_MODEL;

		const turn = await runTurn({
			promptText: lines.join("\n\n"),
			systemPrompt: SEARCH_SYSTEM_PROMPT,
			preferredModel,
			preferredEffort: "low",
			signal: params.signal,
			timeoutMs: params.timeoutMs ?? 60_000,
		});

		const apiErr = API_ERROR_RE.exec(turn.text);
		if (apiErr?.[1]) {
			throw toAgyProviderError(apiErr[1]);
		}
		if (!turn.text.trim()) {
			throw new Error("Antigravity web search returned an empty response (stream stall)");
		}

		const parsed = parseSearchOutput(turn.text);
		const fetchImpl = options.fetch ?? (params.fetch as typeof fetch | undefined) ?? fetch;
		const unwrapped = await unwrapAndDedupeSources(parsed.sources, parsed.answer, fetchImpl, params.signal);

		let sources = unwrapped.sources;
		if (typeof targetCount === "number" && Number.isFinite(targetCount) && targetCount > 0 && sources.length > targetCount) {
			sources = sources.slice(0, Math.floor(targetCount));
		}

		const searchQueries: string[] = [];
		const seenQueries = new Set<string>();
		for (const call of turn.toolCalls) {
			const q = typeof call.args?.query === "string" ? call.args.query.trim() : "";
			if (q && !seenQueries.has(q)) {
				seenQueries.add(q);
				searchQueries.push(q);
			}
		}

		const usage =
			turn.usage && (turn.usage.inputTokens !== undefined || turn.usage.outputTokens !== undefined)
				? {
						inputTokens: turn.usage.inputTokens,
						outputTokens: turn.usage.outputTokens,
						totalTokens: turn.usage.totalTokens,
					}
				: undefined;

		return {
			provider: "gemini",
			...(unwrapped.answer ? { answer: unwrapped.answer } : {}),
			sources,
			...(searchQueries.length > 0 ? { searchQueries } : {}),
			...(usage ? { usage } : {}),
			model: turn.selectedModel ?? preferredModel,
		};
	};

	return {
		search,
		restartWarm: () => pool?.restartWarm(),
		drain: () => pool?.drain(),
		dispose: () => pool?.dispose(),
	};
}
