import type { AgyAccountMonitor } from "./account-switch.ts";
import { randomUUID } from "node:crypto";
import { mkdtemp, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type {
	GeneratedImage,
	ImageGenerationOptions,
	ImageGenerationRequest,
	ImageGenerationResult,
	Model,
	Api,
	Usage,
} from "@oh-my-pi/pi-ai";
import type { ProviderModelConfig } from "@oh-my-pi/pi-coding-agent";
import {
	defaultGeminiDir,
	type IsolatedAgentSpec,
	IsolatedAgyAgentPool,
	type IsolatedTurnRunner,
} from "./isolated-agent.ts";
import { IMAGE_MODEL_ID } from "./models.ts";
import { API_ERROR_RE, type AccountAvailability, isAbortError, isQuotaOrAuthError, RateLimitError, toAgyProviderError } from "./utils.ts";

type ProviderHttpErrorCtor = new (
	message: string,
	status: number,
	options?: { code?: string; cause?: unknown },
) => Error;

let cachedProviderHttpErrorCtor: Promise<ProviderHttpErrorCtor | undefined> | undefined;

function loadProviderHttpErrorCtor(): Promise<ProviderHttpErrorCtor | undefined> {
	if (!cachedProviderHttpErrorCtor) {
		cachedProviderHttpErrorCtor = (async () => {
			try {
				const mod = (await import("@oh-my-pi/pi-ai/error")) as Record<string, unknown>;
				if (typeof mod.ProviderHttpError === "function") {
					return mod.ProviderHttpError as ProviderHttpErrorCtor;
				}
			} catch {
				// Standalone environment without @oh-my-pi/pi-ai/error
			}
			return undefined;
		})();
	}
	return cachedProviderHttpErrorCtor;
}

async function wrapAsImageProviderError(error: unknown, signal?: AbortSignal): Promise<Error> {
	if (signal?.aborted || isAbortError(error)) {
		return error instanceof Error ? error : new Error(String(error));
	}
	const Ctor = await loadProviderHttpErrorCtor();
	if (Ctor && error instanceof Ctor) return error;
	const baseErr = error instanceof Error ? error : new Error(String(error));
	if (!Ctor) return baseErr;
	const status =
		baseErr instanceof RateLimitError || /\b429\b|RESOURCE_EXHAUSTED|quota/i.test(baseErr.message)
			? 429
			: isQuotaOrAuthError(baseErr)
				? 401
				: /timed out|timeout|connection reset|terminated/i.test(baseErr.message)
					? 503
					: 502;
	return new Ctor(baseErr.message, status, {
		code: status === 429 ? "RESOURCE_EXHAUSTED" : undefined,
		cause: baseErr,
	});
}

export { IMAGE_MODEL_ID };
export const IMAGE_AGENT_NAME = "omp-antigravity-acp-image";

export const IMAGE_AGENT_SPEC: IsolatedAgentSpec = {
	name: IMAGE_AGENT_NAME,
	description: "Isolated image generation agent for OMP Antigravity ACP.",
	tools: ["generate_image"],
};

/**
 * Dedicated image-kind catalog model for `antigravity-acp`.
 *
 * Uses `kind: "image"` so OMP exposes it exclusively in the `image` model role
 * (never in chat model pickers) and `api: "google-generative-ai"` so OMP's
 * `generate_image` tool accepts it through `isImageGenerationApi()` before
 * routing to this provider's `generateImage` hook.
 */
export const IMAGE_GENERATION_MODEL: ProviderModelConfig = {
	id: IMAGE_MODEL_ID,
	name: "Antigravity Image (generate_image)",
	api: "google-generative-ai" as ProviderModelConfig["api"],
	kind: "image",
	reasoning: false,
	input: ["text", "image"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 128_000,
	maxTokens: 8_192,
};

const DEFAULT_IMAGE_CARRIER_MODEL = "gemini-4-hydrogen";
const IMAGE_EXTENSIONS: Record<string, true> = {
	".png": true,
	".jpg": true,
	".jpeg": true,
	".webp": true,
	".gif": true,
};

const IMAGE_SYSTEM_PROMPT = `You are an image generation bridge for a coding assistant.
Rules:
1. You MUST call the \`generate_image\` tool to create the requested image(s).
2. Pass the requested \`ImageName\`, \`Prompt\`, and (when specified) \`AspectRatio\` and \`ImagePaths\` verbatim to \`generate_image\`.
3. After \`generate_image\` finishes, respond concisely with the saved image path(s) and no unnecessary commentary.`;

export function detectImageMimeType(bytes: Uint8Array, filePath?: string): string {
	if (bytes.length >= 4 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
		return "image/png";
	}
	if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
		return "image/jpeg";
	}
	if (
		bytes.length >= 12 &&
		bytes[0] === 0x52 &&
		bytes[1] === 0x49 &&
		bytes[2] === 0x46 &&
		bytes[3] === 0x46 &&
		bytes[8] === 0x57 &&
		bytes[9] === 0x45 &&
		bytes[10] === 0x42 &&
		bytes[11] === 0x50
	) {
		return "image/webp";
	}
	if (
		bytes.length >= 6 &&
		bytes[0] === 0x47 &&
		bytes[1] === 0x49 &&
		bytes[2] === 0x46 &&
		bytes[3] === 0x38
	) {
		return "image/gif";
	}
	const ext = filePath ? path.extname(filePath).toLowerCase() : "";
	if (ext === ".jpg" || ext === ".jpeg") return "image/jpeg";
	if (ext === ".webp") return "image/webp";
	if (ext === ".gif") return "image/gif";
	return "image/png";
}

function extensionForMimeType(mimeType: string): string {
	const normalized = mimeType.toLowerCase().split(";")[0]?.trim();
	switch (normalized) {
		case "image/jpeg":
		case "image/jpg":
			return ".jpg";
		case "image/webp":
			return ".webp";
		case "image/gif":
			return ".gif";
		default:
			return ".png";
	}
}

export function extractImagePathsFromText(text: string): string[] {
	const paths: string[] = [];
	const seen = new Set<string>();
	const pathRe = /(?:`([^`\n]+\.(?:png|jpe?g|webp|gif))`|(\/[^\s"'`<>()[\]]+\.(?:png|jpe?g|webp|gif)))/gi;
	let match: RegExpExecArray | null;
	while ((match = pathRe.exec(text)) !== null) {
		const candidate = (match[1] ?? match[2] ?? "").trim();
		if (candidate && path.isAbsolute(candidate) && !seen.has(candidate)) {
			seen.add(candidate);
			paths.push(candidate);
		}
	}
	return paths;
}

export async function discoverBrainImages(
	sessionBrainDir: string,
	imageNamePrefix: string,
): Promise<string[]> {
	let entries: string[];
	try {
		entries = await readdir(sessionBrainDir);
	} catch {
		return [];
	}

	const matched: Array<{ fullPath: string; mtimeMs: number; matchesPrefix: boolean }> = [];
	for (const entry of entries) {
		if (entry.startsWith(".")) continue;
		const ext = path.extname(entry).toLowerCase();
		if (!IMAGE_EXTENSIONS[ext]) continue;
		const fullPath = path.join(sessionBrainDir, entry);
		try {
			const info = await stat(fullPath);
			if (!info.isFile() || info.size === 0) continue;
			matched.push({
				fullPath,
				mtimeMs: info.mtimeMs,
				matchesPrefix: entry.startsWith(imageNamePrefix),
			});
		} catch {
			// skip unreadable entry
		}
	}

	matched.sort((a, b) => {
		if (a.matchesPrefix !== b.matchesPrefix) return a.matchesPrefix ? -1 : 1;
		return b.mtimeMs - a.mtimeMs;
	});
	return matched.map(m => m.fullPath);
}

function zeroUsage(acpUsage?: {
	inputTokens?: number;
	outputTokens?: number;
	cachedReadTokens?: number;
	cachedWriteTokens?: number;
	totalTokens?: number;
}): Usage {
	const input = acpUsage?.inputTokens ?? 0;
	const output = acpUsage?.outputTokens ?? 0;
	const cacheRead = acpUsage?.cachedReadTokens ?? 0;
	const cacheWrite = acpUsage?.cachedWriteTokens ?? 0;
	const totalTokens = acpUsage?.totalTokens ?? input + output + cacheRead + cacheWrite;
	return {
		input,
		output,
		cacheRead,
		cacheWrite,
		totalTokens,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}


export interface AgyImageGeneratorOptions {
	accountAvailability?: AccountAvailability;
	accountMonitor?: AgyAccountMonitor;
	trackExit?: (exit: Promise<number>) => void;
	binary?: string;
	geminiDir?: string;
	idleStopMs?: number;
	/** Injectable turn runner for deterministic tests. */
	runTurn?: IsolatedTurnRunner;
	/** Whether to clean up temporary artifact files inside `antigravity-cli/brain/<sessionId>/`. Defaults to true. */
	cleanupBrainArtifacts?: boolean;
}

export interface AgyImageGeneratorHandle {
	generate: (
		model: Model<Api>,
		request: ImageGenerationRequest,
		options: ImageGenerationOptions,
	) => Promise<ImageGenerationResult>;
	drain: () => void;
	restartWarm: () => ((signal: AbortSignal) => Promise<void>) | undefined;
	dispose: () => void;
}

export function createAgyImageGenerator(opts: AgyImageGeneratorOptions = {}): AgyImageGeneratorHandle {
	const pool = opts.runTurn
		? undefined
		: new IsolatedAgyAgentPool(IMAGE_AGENT_SPEC, opts);

	const runTurn: IsolatedTurnRunner = opts.runTurn ?? (req => pool!.runTurn(req));
	const cleanupBrainArtifacts = opts.cleanupBrainArtifacts ?? true;

	const generate = async (
		model: Model<Api>,
		request: ImageGenerationRequest,
		options: ImageGenerationOptions,
	): Promise<ImageGenerationResult> => {
		const geminiDir = opts.geminiDir ?? pool?.geminiDir ?? defaultGeminiDir();
		const count = Math.min(Math.max(1, Math.floor(request.count ?? 1)), 4);
		const imageNamePrefix = `omp_img_${randomUUID().slice(0, 8)}`;

		let inputTempDir: string | undefined;
		const stagedInputPaths: string[] = [];
		try {
			if (request.inputImages?.length) {
				inputTempDir = await mkdtemp(path.join(tmpdir(), "omp-agy-img-in-"));
				for (let i = 0; i < request.inputImages.length; i++) {
					const input = request.inputImages[i]!;
					const ext = extensionForMimeType(input.mimeType);
					const filePath = path.join(inputTempDir, `input_${i}${ext}`);
					await writeFile(filePath, Buffer.from(input.data, "base64"));
					stagedInputPaths.push(filePath);
				}
			}

			const promptLines = [
				`Call \`generate_image\` ${count === 1 ? "once" : `${count} times`} to generate the requested image${count === 1 ? "" : "s"}.`,
				`ImageName: ${imageNamePrefix}`,
			];
			if (request.aspectRatio) {
				promptLines.push(`AspectRatio: ${request.aspectRatio}`);
			}
			if (request.imageSize) {
				promptLines.push(`TargetSizeHint: ${request.imageSize}`);
			}
			if (stagedInputPaths.length > 0) {
				promptLines.push(`ImagePaths (reference/input images): ${JSON.stringify(stagedInputPaths)}`);
			}
			promptLines.push(`Prompt: ${request.prompt}`);

			const turn = await runTurn({
				promptText: promptLines.join("\n"),
				systemPrompt: IMAGE_SYSTEM_PROMPT,
				additionalDirectories: inputTempDir ? [inputTempDir] : undefined,
				preferredModel: DEFAULT_IMAGE_CARRIER_MODEL,
				preferredEffort: "low",
				signal: options.signal,
				timeoutMs: 150_000,
			});

			const apiErr = API_ERROR_RE.exec(turn.text);
			if (apiErr?.[1]) {
				throw toAgyProviderError(apiErr[1]);
			}

			const sessionBrainDir = path.join(geminiDir, "antigravity-cli", "brain", turn.sessionId);
			const brainFiles = await discoverBrainImages(sessionBrainDir, imageNamePrefix);
			const textFiles = extractImagePathsFromText(turn.text);

			const candidatePaths: string[] = [];
			const seen = new Set<string>();
			for (const p of [...brainFiles, ...textFiles]) {
				if (!seen.has(p)) {
					seen.add(p);
					candidatePaths.push(p);
				}
			}

			const images: GeneratedImage[] = [];
			const toCleanup: string[] = [];
			for (const filePath of candidatePaths) {
				if (images.length >= count) break;
				try {
					const bytes = new Uint8Array(await readFile(filePath));
					if (bytes.length === 0) continue;
					const mimeType = detectImageMimeType(bytes, filePath);
					images.push({
						data: Buffer.from(bytes).toString("base64"),
						mimeType,
					});
					const rel = path.relative(sessionBrainDir, filePath);
					if (rel && !rel.startsWith("..") && !path.isAbsolute(rel)) {
						toCleanup.push(filePath);
					}
				} catch {
					// ignore unreadable/missing candidate path
				}
			}

			if (cleanupBrainArtifacts && toCleanup.length > 0) {
				await Promise.all(toCleanup.map(p => rm(p, { force: true }).catch(() => undefined)));
			}

			if (images.length === 0) {
				const detail = turn.text.trim();
				throw new Error(
					detail
						? `Antigravity generate_image produced no image file. Model output: ${detail}`
						: "Antigravity generate_image produced no image file.",
				);
			}

			return {
				images,
				text: turn.text.trim() || undefined,
				usage: zeroUsage(turn.usage),
				model: model.id,
			};
		} catch (error) {
			throw await wrapAsImageProviderError(error, options.signal);
		} finally {
			if (inputTempDir) {
				await rm(inputTempDir, { recursive: true, force: true }).catch(() => undefined);
			}
		}
	};

	return {
		generate,
		restartWarm: () => pool?.restartWarm(),
		drain: () => pool?.drain(),
		dispose: () => pool?.dispose(),
	};
}
