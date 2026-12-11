import { randomUUID } from "node:crypto";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import {
	AcpClient,
	type AcpConfigOption,
	type AcpPromptResponse,
	type AcpSessionInfo,
	type AcpSessionUpdate,
	extractConfigOptionValues,
} from "./acp-client.ts";
import { type AgyAccountMonitor, getSharedAccountMonitor } from "./account-switch.ts";
import { resolveAgyBinary } from "./models.ts";
import {
	API_ERROR_RE,
	type AccountAvailability,
	createAbortError,
	defaultGeminiDir,
	detachedSpawnOption,
	extractAgyWarningBanner,
	isQuotaOrAuthError,
	killProcessTree,
	toAgyProviderError,
	withTimeout,
} from "./utils.ts";

export { defaultGeminiDir };

const DEFAULT_STARTUP_TIMEOUT_MS = 45_000;
const DEFAULT_IDLE_STOP_MS = 120_000;

export interface IsolatedAgentSpec {
	name: string;
	description: string;
	tools: readonly string[];
}

export function formatIsolatedAgentMarkdown(spec: IsolatedAgentSpec): string {
	const toolLines = spec.tools.map(t => `  - ${t}`).join("\n");
	return `---
name: ${spec.name}
description: ${spec.description}
mainAgent: true
subagent: false
tools:
${toolLines}
inheritCustomizations: false
excludeDefaultComponents: true
---
`;
}

const ensureAgentInFlight = new Map<string, Promise<string>>();

export async function ensureIsolatedAgent(spec: IsolatedAgentSpec, geminiDir = defaultGeminiDir()): Promise<string> {
	const resolvedDir = path.resolve(geminiDir);
	const key = `${resolvedDir}::${spec.name}`;
	const inFlight = ensureAgentInFlight.get(key);
	if (inFlight) return inFlight;

	const definition = formatIsolatedAgentMarkdown(spec);
	const task = (async () => {
		const dir = path.join(resolvedDir, "config", "agents");
		const targetPath = path.join(dir, `${spec.name}.md`);
		await mkdir(dir, { recursive: true });
		let existing: string | undefined;
		try {
			existing = await readFile(targetPath, "utf8");
		} catch {
			existing = undefined;
		}
		if (existing !== definition) {
			const tmpPath = `${targetPath}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`;
			await writeFile(tmpPath, definition, "utf8");
			try {
				await rename(tmpPath, targetPath);
			} catch (err) {
				await rm(tmpPath, { force: true }).catch(() => undefined);
				throw err;
			}
		}
		return targetPath;
	})().finally(() => {
		if (ensureAgentInFlight.get(key) === task) {
			ensureAgentInFlight.delete(key);
		}
	});
	ensureAgentInFlight.set(key, task);
	return task;
}

export interface IsolatedPromptToolCall {
	toolCallId?: string;
	name?: string;
	title?: string;
	kind?: string;
	status?: string;
	args?: Record<string, unknown>;
}

export interface IsolatedTurnResult {
	sessionId: string;
	text: string;
	thoughtText: string;
	toolCalls: IsolatedPromptToolCall[];
	stopReason?: string;
	usage?: AcpPromptResponse["usage"];
	selectedModel?: string;
}

export interface IsolatedTurnRequest {
	promptText: string;
	systemPrompt?: string;
	cwd?: string;
	additionalDirectories?: string[];
	preferredModel?: string;
	preferredEffort?: string;
	signal?: AbortSignal;
	timeoutMs?: number;
}

export type IsolatedTurnRunner = (req: IsolatedTurnRequest) => Promise<IsolatedTurnResult>;

export interface IsolatedLiveTransport {
	client: Pick<
		AcpClient,
		"closed" | "initialize" | "newSession" | "setConfigOption" | "prompt" | "cancel" | "closeSession" | "close"
	>;
	kill: () => void;
	setUpdateHandler: (handler: ((event: AcpSessionUpdate) => void) | undefined) => void;
	onClosePromise: Promise<Error>;
	readonly exited?: Promise<number>;
}

export type IsolatedTransportSpawner = (cwd: string, signal?: AbortSignal) => Promise<IsolatedLiveTransport>;

function selectPreferredModel(
	preferred: string | undefined,
	available: readonly string[] | undefined,
): string | undefined {
	if (!available || available.length === 0) return preferred;
	if (preferred && available.includes(preferred)) return preferred;
	const fallbacks = ["gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"];
	for (const candidate of fallbacks) {
		if (available.includes(candidate)) return candidate;
	}
	return available[0];
}

function selectPreferredEffort(
	preferred: string | undefined,
	available: readonly string[] | undefined,
): string | undefined {
	if (!available || available.length === 0) return undefined;
	if (preferred && available.includes(preferred)) return preferred;
	if (available.includes("low")) return "low";
	if (available.includes("minimal")) return "minimal";
	return undefined;
}

/**
 * Isolated `agy acp` capability runner with single-transport warm reuse and idle
 * reclamation. Every request runs in its own fresh ACP session (`session/new` ->
 * `session/prompt` -> `session/close`), so no cross-request context leaks while
 * avoiding repeated ~3s cold spawns on consecutive tool calls.
 *
 * If a concurrent request arrives while the warm transport is busy, it transparently
 * spawns an ephemeral transport for that request and closes it on completion.
 */
export class IsolatedAgyAgentPool {
	readonly #spec: IsolatedAgentSpec;
	readonly #binary?: string;
	readonly #geminiDir?: string;
	readonly #idleStopMs: number;
	readonly #startupTimeoutMs: number;
	readonly #accountMonitor: AgyAccountMonitor | undefined;
	readonly #trackExit?: (exit: Promise<number>) => void;
	readonly #accountAvailability?: AccountAvailability;
	readonly #spawnTransportOverride: IsolatedTransportSpawner | undefined;
	#unsubscribeAccount: (() => void) | undefined;

	#warm: IsolatedLiveTransport | undefined;
	#warmCwd = tmpdir();
	#warmBusy = false;
	#warmStale = false;
	#warmCredentialVersion = 0;
	#credentialVersion = 0;
	#boundAccountId: string | undefined;
	#idleTimer: ReturnType<typeof setTimeout> | undefined;
	#disposed = false;
	readonly #activeTransports = new Set<IsolatedLiveTransport>();

	constructor(
		spec: IsolatedAgentSpec,
		options?: {
			binary?: string;
			geminiDir?: string;
			idleStopMs?: number;
			trackExit?: (exit: Promise<number>) => void;
			startupTimeoutMs?: number;
			accountMonitor?: AgyAccountMonitor;
			accountAvailability?: AccountAvailability;
			disableAccountWatch?: boolean;
			spawnTransport?: IsolatedTransportSpawner;
		},
	) {
		this.#spec = spec;
		this.#binary = options?.binary;
		this.#geminiDir = options?.geminiDir;
		this.#idleStopMs = options?.idleStopMs ?? DEFAULT_IDLE_STOP_MS;
		this.#trackExit = options?.trackExit;
		this.#startupTimeoutMs = options?.startupTimeoutMs ?? DEFAULT_STARTUP_TIMEOUT_MS;
		this.#spawnTransportOverride = options?.spawnTransport;
		this.#accountAvailability = options?.accountAvailability;
		this.#accountMonitor = options?.disableAccountWatch
			? undefined
			: (options?.accountMonitor ?? getSharedAccountMonitor());

		if (this.#accountMonitor && !options?.disableAccountWatch) {
			this.#unsubscribeAccount = this.#accountMonitor.subscribe(fp => {
				// AgyAccountMonitor broadcasts exclusively when prevId !== nextId, so any
				// notification is a real account switch — always force-kill warm/active
				// transports even if `#boundAccountId` was not yet populated on first turn.
				this.#boundAccountId = fp.id;
				this.#handleAccountSwitch();
			});
		}
	}

	get geminiDir(): string {
		return this.#geminiDir ?? defaultGeminiDir();
	}

	#handleAccountSwitch(): void {
		// Force-kill every old-account isolated agy process immediately (warm or busy/ephemeral)
		// so no surviving old-account process can block account switching.
		this.#credentialVersion++;
		this.#clearIdleTimer();
		const warm = this.#warm;
		this.#warm = undefined;
		this.#warmBusy = false;
		this.#warmStale = false;
		if (warm) this.#destroyTransport(warm);
		for (const transport of [...this.#activeTransports]) {
			this.#destroyTransport(transport);
		}
	}

	async #checkAccountBeforeAcquire(): Promise<string | undefined> {
		if (!this.#accountMonitor) return;
		const fp = await this.#accountMonitor.probe().catch(() => undefined);
		if (!fp) return;
		if (!this.#boundAccountId) {
			this.#boundAccountId = fp.id;
			return fp.id;
		}
		if (fp.id !== this.#boundAccountId) {
			this.#boundAccountId = fp.id;
			this.#handleAccountSwitch();
		}
		return fp.id;
	}

	async runTurn(req: IsolatedTurnRequest): Promise<IsolatedTurnResult> {
		if (req.signal?.aborted) {
			throw createAbortError("Antigravity isolated agent request aborted");
		}
		if (this.#disposed) {
			throw new Error(`Isolated Antigravity agent pool (${this.#spec.name}) is disposed`);
		}

		const accountId = await this.#checkAccountBeforeAcquire();
		this.#accountAvailability?.check(accountId);

		const { transport, ephemeral } = await this.#acquireTransport(req.cwd ?? tmpdir(), req.signal);
		try {
			return await this.#executeTurnOnTransport(transport, req);
		} catch (error) {
			if (!req.signal?.aborted) this.#accountAvailability?.observe(accountId, error);
			if (isQuotaOrAuthError(error)) {
				void this.#accountMonitor?.probe().catch(() => undefined);
			}
			if (!ephemeral && this.#warm === transport) {
				this.#destroyTransport(transport);
				this.#warm = undefined;
				this.#warmStale = false;
			}
			throw error;
		} finally {
			transport.setUpdateHandler(undefined);
			if (ephemeral) {
				this.#destroyTransport(transport);
			} else if (this.#warm === transport) {
				this.#warmBusy = false;
				const stale =
					this.#warmStale ||
					this.#warmCredentialVersion !== this.#credentialVersion ||
					transport.client.closed ||
					this.#disposed;
				if (stale) {
					this.#destroyTransport(transport);
					this.#warm = undefined;
					this.#warmStale = false;
				} else {
					this.#scheduleIdleStop();
				}
			}
		}
	}

	restartWarm(): ((signal: AbortSignal) => Promise<void>) | undefined {
		if (!this.#warm) return undefined;
		const cwd = this.#warmCwd;
		return async signal => {
			const { transport, ephemeral } = await this.#acquireTransport(cwd, signal);
			if (ephemeral) {
				this.#destroyTransport(transport);
				await transport.exited;
				throw Error("Warm transport ownership changed during initialization");
			}
			this.#warmBusy = false;
			this.#scheduleIdleStop();
		};
	}

	drain(): void {
		this.#clearIdleTimer();
		if (this.#warm) {
			if (this.#warmBusy) {
				this.#warmStale = true;
			} else {
				const warm = this.#warm;
				this.#warm = undefined;
				this.#warmStale = false;
				this.#destroyTransport(warm);
			}
		}
	}

	dispose(): void {
		this.#disposed = true;
		this.#unsubscribeAccount?.();
		this.#unsubscribeAccount = undefined;
		this.#clearIdleTimer();
		const warm = this.#warm;
		this.#warm = undefined;
		this.#warmBusy = false;
		this.#warmStale = false;
		if (warm) this.#destroyTransport(warm);
		for (const transport of [...this.#activeTransports]) {
			this.#destroyTransport(transport);
		}
		this.#activeTransports.clear();
	}

	#clearIdleTimer(): void {
		if (this.#idleTimer !== undefined) {
			clearTimeout(this.#idleTimer);
			this.#idleTimer = undefined;
		}
	}

	#scheduleIdleStop(): void {
		this.#clearIdleTimer();
		if (this.#idleStopMs <= 0 || !this.#warm || this.#warmBusy) return;
		this.#idleTimer = setTimeout(() => {
			this.#idleTimer = undefined;
			if (!this.#warmBusy && this.#warm) {
				const target = this.#warm;
				this.#warm = undefined;
				this.#destroyTransport(target);
			}
		}, this.#idleStopMs);
		this.#idleTimer.unref?.();
	}

	#destroyTransport(transport: IsolatedLiveTransport): void {
		this.#activeTransports.delete(transport);
		transport.setUpdateHandler(undefined);
		try {
			transport.client.close();
		} catch {
			// ignore
		}
		try {
			transport.kill();
		} catch {
			// ignore
		}
	}

	async #acquireTransport(
		cwd: string,
		signal?: AbortSignal,
	): Promise<{ transport: IsolatedLiveTransport; ephemeral: boolean }> {
		if (
			!this.#warmBusy &&
			this.#warm &&
			!this.#warmStale &&
			this.#warmCredentialVersion === this.#credentialVersion &&
			!this.#warm.client.closed
		) {
			this.#clearIdleTimer();
			this.#warmBusy = true;
			return { transport: this.#warm, ephemeral: false };
		}
		if (!this.#warmBusy && this.#warm) {
			const staleWarm = this.#warm;
			this.#warm = undefined;
			this.#warmStale = false;
			this.#destroyTransport(staleWarm);
		}
		const useAsWarm = !this.#warmBusy && !this.#warm;
		const spawnVersion = this.#credentialVersion;
		if (useAsWarm) {
			this.#clearIdleTimer();
			this.#warmBusy = true;
		}
		try {
			const transport = await this.#spawnTransport(cwd, signal);
			if (useAsWarm && !this.#disposed && spawnVersion === this.#credentialVersion) {
				this.#warm = transport;
				this.#warmCwd = cwd;
				this.#warmCredentialVersion = spawnVersion;
				this.#warmStale = false;
				return { transport, ephemeral: false };
			}
			if (useAsWarm) this.#warmBusy = false;
			return { transport, ephemeral: true };
		} catch (error) {
			if (useAsWarm) this.#warmBusy = false;
			throw error;
		}
	}

	async #spawnTransport(cwd: string, signal?: AbortSignal): Promise<IsolatedLiveTransport> {
		if (this.#spawnTransportOverride) {
			const transport = await this.#spawnTransportOverride(cwd, signal);
			this.#activeTransports.add(transport);
			return transport;
		}

		const geminiDir = this.geminiDir;
		await ensureIsolatedAgent(this.#spec, geminiDir);
		const binary = this.#binary ?? resolveAgyBinary();

		const spawnOpts = detachedSpawnOption();
		const proc = Bun.spawn(
			[
				binary,
				"acp",
				"--agent",
				this.#spec.name,
				"--gemini-dir",
				geminiDir,
				"--dangerously-skip-permissions",
			],
			{
				cwd,
				stdin: "pipe",
				stdout: "pipe",
				stderr: "pipe",
				...spawnOpts,
				env: {
					...process.env,
					AGY_CLI_DISABLE_AUTO_UPDATE: "1",
					AGY_CLI_MODEL_API_MAX_RETRIES: process.env.AGY_CLI_MODEL_API_MAX_RETRIES ?? "0",
				},
			},
		);
		this.#trackExit?.(proc.exited);

		let stderrTail = "";
		void (async () => {
			const reader = proc.stderr.getReader();
			const decoder = new TextDecoder();
			try {
				while (true) {
					const { value, done } = await reader.read();
					if (done) break;
					stderrTail += decoder.decode(value, { stream: true });
					if (stderrTail.length > 2048) stderrTail = stderrTail.slice(-2048);
				}
			} catch {
				// ignore
			} finally {
				reader.releaseLock();
			}
		})();

		let updateHandler: ((event: AcpSessionUpdate) => void) | undefined;
		const closed = Promise.withResolvers<Error>();
		const detached = Boolean(spawnOpts.detached);
		const client = new AcpClient(
			proc,
			event => {
				updateHandler?.(event);
			},
			err => {
				const detail = stderrTail.trim() ? `${err.message} (${stderrTail.trim()})` : err.message;
				closed.resolve(new Error(detail));
			},
			{ detached },
		);

		const transport: IsolatedLiveTransport = {
			client,
			exited: proc.exited,
			kill: () => {
				killProcessTree(proc, detached);
			},
			setUpdateHandler: handler => {
				updateHandler = handler;
			},
			onClosePromise: closed.promise,
		};
		this.#activeTransports.add(transport);

		try {
			await withTimeout(client.initialize(), this.#startupTimeoutMs, `agy acp (${this.#spec.name}) initialize`, signal);
			return transport;
		} catch (error) {
			this.#destroyTransport(transport);
			await proc.exited;
			throw error;
		}
	}

	async #executeTurnOnTransport(
		transport: IsolatedLiveTransport,
		req: IsolatedTurnRequest,
	): Promise<IsolatedTurnResult> {
		const { client } = transport;
		const cwd = req.cwd ?? tmpdir();
		const timeoutMs = req.timeoutMs ?? 90_000;

		const session: AcpSessionInfo = await withTimeout(
			client.newSession({
				cwd,
				systemPrompt: req.systemPrompt,
				mcpServers: [],
				...(req.additionalDirectories?.length ? { additionalDirectories: req.additionalDirectories } : {}),
			}),
			this.#startupTimeoutMs,
			`agy acp (${this.#spec.name}) session/new`,
			req.signal,
		);

		const sessionId = session.sessionId;
		let configOptions: AcpConfigOption[] | undefined = session.configOptions;
		let text = "";
		let thoughtText = "";
		const toolCallById = new Map<string, IsolatedPromptToolCall>();
		const unkeyedToolCalls: IsolatedPromptToolCall[] = [];
		let streamApiError: Error | undefined;

		transport.setUpdateHandler(event => {
			if (event.sessionId !== sessionId) return;
			const update = event.update;
			const kind = typeof update.sessionUpdate === "string" ? update.sessionUpdate : "";
			if (kind === "config_option_update" && Array.isArray(update.configOptions)) {
				configOptions = update.configOptions as AcpConfigOption[];
				return;
			}
			if (kind === "agent_message_chunk") {
				const content = update.content as { type?: unknown; text?: unknown } | undefined;
				if (content?.type === "text" && typeof content.text === "string") {
					text += content.text;
					const apiErrMatch = API_ERROR_RE.exec(text);
					if (apiErrMatch?.[1] && !streamApiError) {
						streamApiError = toAgyProviderError(apiErrMatch[1]);
						void client.cancel({ sessionId }).catch(() => undefined);
					}
				}
				return;
			}
			if (kind === "agent_thought_chunk") {
				const content = update.content as { type?: unknown; text?: unknown } | undefined;
				if (content?.type === "text" && typeof content.text === "string") {
					thoughtText += content.text;
					const apiErrMatch = API_ERROR_RE.exec(thoughtText);
					if (apiErrMatch?.[1] && !streamApiError) {
						streamApiError = toAgyProviderError(apiErrMatch[1]);
						void client.cancel({ sessionId }).catch(() => undefined);
					}
				}
				return;
			}
			if (kind === "tool_call" || kind === "tool_call_update") {
				const toolCallId = typeof update.toolCallId === "string" ? update.toolCallId : undefined;
				const rawArgs =
					(update.args && typeof update.args === "object" && !Array.isArray(update.args)
						? (update.args as Record<string, unknown>)
						: undefined) ??
					(update.rawInput && typeof update.rawInput === "object" && !Array.isArray(update.rawInput)
						? (update.rawInput as Record<string, unknown>)
						: undefined);
				const entry: IsolatedPromptToolCall = {
					toolCallId,
					name: typeof update.name === "string" ? update.name : undefined,
					title: typeof update.title === "string" ? update.title : undefined,
					kind: typeof update.kind === "string" ? update.kind : undefined,
					status: typeof update.status === "string" ? update.status : undefined,
					args: rawArgs,
				};
				if (toolCallId) {
					const prev = toolCallById.get(toolCallId);
					toolCallById.set(toolCallId, {
						toolCallId,
						name: entry.name ?? prev?.name,
						title: entry.title ?? prev?.title,
						kind: entry.kind ?? prev?.kind,
						status: entry.status ?? prev?.status,
						args: entry.args ?? prev?.args,
					});
				} else {
					unkeyedToolCalls.push(entry);
				}
			}
		});

		const abortHandler = () => {
			void client.cancel({ sessionId }).catch(() => undefined);
		};
		req.signal?.addEventListener("abort", abortHandler, { once: true });

		try {
			const availableModels = extractConfigOptionValues(configOptions, "model");
			const chosenModel = selectPreferredModel(req.preferredModel, availableModels);
			if (chosenModel) {
				try {
					const modelRes = await withTimeout(
						client.setConfigOption({ sessionId, configId: "model", value: chosenModel }),
						15_000,
						"set model",
						req.signal,
					);
					if (modelRes.configOptions) configOptions = modelRes.configOptions;
				} catch {
					// Keep server default model if selection fails.
				}
			}

			const availableEfforts = extractConfigOptionValues(configOptions, "thought_level");
			const chosenEffort = selectPreferredEffort(req.preferredEffort, availableEfforts);
			if (chosenEffort) {
				try {
					await withTimeout(
						client.setConfigOption({ sessionId, configId: "thought_level", value: chosenEffort }),
						15_000,
						"set thought_level",
						req.signal,
					);
				} catch {
					// Keep server default effort if selection fails.
				}
			}

			const promptRes = await withTimeout(
				client.prompt({
					sessionId,
					prompt: [{ type: "text", text: req.promptText }],
				}),
				timeoutMs,
				`agy acp (${this.#spec.name}) session/prompt`,
				req.signal,
			);

			if (streamApiError) {
				throw streamApiError;
			}
			const trailingWarning = extractAgyWarningBanner(text);
			if (trailingWarning) {
				throw toAgyProviderError(trailingWarning);
			}

			return {
				sessionId,
				text,
				thoughtText,
				toolCalls: [...toolCallById.values(), ...unkeyedToolCalls],
				stopReason: promptRes.stopReason,
				usage: promptRes.usage,
				selectedModel: chosenModel,
			};
		} finally {
			req.signal?.removeEventListener("abort", abortHandler);
			// Always close the per-request ACP session so no state accumulates on the warm transport.
			if (!client.closed) {
				await client.closeSession({ sessionId }).catch(() => undefined);
			}
		}
	}
}
