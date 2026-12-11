import {
	AcpClient,
	type AcpConfigOption,
	type AcpMcpHttpServer,
	type AcpPromptBlock,
	type AcpPromptResponse,
	type AcpSessionInfo,
	type AcpSessionUpdate,
} from "./acp-client.ts";
import { type AgyAccountMonitor, getSharedAccountMonitor } from "./account-switch.ts";
import {
	AGENT_NAME,
	ensureBridgeAgent,
	type AcpClientLike,
	type AgyTransport,
	type StartTransportFn,
	type StartTransportParams,
} from "./host.ts";
import {
	McpBridge,
	type McpCallHandler,
	type McpToolDefinition,
	type McpToolOutput,
} from "./mcp-bridge.ts";
import {
	ACCOUNT_SWITCH_RESET_MESSAGE,
	canonicalJson,
	createAbortError,
	defaultScheduler,
	detachedSpawnOption,
	raceWithSignal,
	type ScheduledTimer,
	sha256Hex,
	type TimerScheduler,
} from "./utils.ts";

const DEFAULT_POOL_IDLE_STOP_MS = 10 * 60_000;

export interface BackingProcess {
	readonly client: AcpClientLike;
	readonly mcpServers?: AcpMcpHttpServer[];
	readonly additionalDirectories?: string[];
	readonly closed: Promise<void>;
	close(): void;
}

export interface SpawnBackingProcessParams {
	binary: string;
	geminiDir: string;
	cwd: string;
	tools: readonly McpToolDefinition[];
	signal: AbortSignal;
	onCall: McpCallHandler;
	onUpdate: (update: AcpSessionUpdate) => void;
	onDisconnect: (error: Error) => void;
}

export type SpawnBackingProcessFn = (params: SpawnBackingProcessParams) => Promise<BackingProcess>;

export interface AgyProcessPoolOptions {
	idleStopMs?: number;
	schedule?: TimerScheduler;
	accountMonitor?: AgyAccountMonitor;
	disableAccountWatch?: boolean;
	spawnProcess?: SpawnBackingProcessFn;
}

interface SessionLease {
	readonly id: symbol;
	readonly onUpdate: (update: AcpSessionUpdate) => void;
	readonly onCall: McpCallHandler;
	readonly onDisconnect: (error: Error) => void;
	readonly onRetiring: (() => void) | undefined;
	readonly sessionIds: Set<string>;
	closed: boolean;
	readonly closePromise: PromiseWithResolvers<void>;
}

interface SharedProcess {
	readonly key: string;
	readonly shape: Pick<StartTransportParams, "binary" | "geminiDir" | "cwd" | "tools">;
	readonly credentialVersion: number;
	readonly accountId: string | undefined;
	readonly backing: BackingProcess;
	readonly leases: Set<SessionLease>;
	readonly sessionRoutes: Map<string, SessionLease>;
	retiring: boolean;
	destroyed: boolean;
	idleTimer: ScheduledTimer | undefined;
}

interface InflightSpawn {
	readonly key: string;
	readonly credentialVersion: number;
	readonly controller: AbortController;
	readonly promise: Promise<SharedProcess>;
	waiters: number;
}

async function defaultSpawnBackingProcess(params: SpawnBackingProcessParams): Promise<BackingProcess> {
	await ensureBridgeAgent(params.geminiDir);
	params.signal.throwIfAborted();
	let exited: Promise<void> | undefined;

	const bridge = new McpBridge(params.tools, params.onCall);
	let client: AcpClient | undefined;
	try {
		const spawnOpts = detachedSpawnOption();
		const proc = Bun.spawn(
			[
				params.binary,
				"acp",
				"--agent",
				AGENT_NAME,
				"--gemini-dir",
				params.geminiDir,
				"--dangerously-skip-permissions",
			],
			{
				cwd: params.cwd,
				stdin: "pipe",
				stdout: "pipe",
				stderr: "pipe",
				...spawnOpts,
				env: {
					...process.env,
					AGY_CLI_DISABLE_AUTO_UPDATE: "1",
					AGY_CLI_AUTO_COMPACT_OVERRIDE: process.env.AGY_CLI_AUTO_COMPACT_OVERRIDE ?? "95%",
					AGY_CLI_MODEL_API_MAX_RETRIES: process.env.AGY_CLI_MODEL_API_MAX_RETRIES ?? "0",
				},
			},
		);

		let stderrTail = "";
		void (async () => {
			const reader = proc.stderr.getReader();
			const decoder = new TextDecoder();
			try {
				while (true) {
					const { value, done } = await reader.read();
					if (done) break;
					stderrTail += decoder.decode(value, { stream: true });
					if (stderrTail.length > 2048) {
						stderrTail = stderrTail.slice(-2048);
					}
				}
			} catch {
				// Ignore stderr read errors on shutdown.
			} finally {
				reader.releaseLock();
			}
		})();

		exited = proc.exited.then(() => {});

		client = new AcpClient(
			proc,
			params.onUpdate,
			err => {
				const detail = stderrTail.trim();
				params.onDisconnect(
					detail && !err.message.includes(detail)
						? new Error(`${err.message}: ${detail.slice(-400)}`)
						: err,
				);
			},
			{ detached: Boolean(spawnOpts.detached) },
		);

		const onAbort = () => {
			client?.close();
			bridge.close();
		};
		params.signal.addEventListener("abort", onAbort, { once: true });
		try {
			params.signal.throwIfAborted();
			await client.initialize();
		} finally {
			params.signal.removeEventListener("abort", onAbort);
		}

		return {
			client,
			mcpServers: params.tools.length > 0 ? [bridge.mcpServerConfig] : [],
			additionalDirectories: bridge.additionalDirectories,
			closed: exited,
			close: () => {
				client?.close();
				bridge.close();
			},
		};
	} catch (error) {
		client?.close();
		bridge.close();
		await exited;
		throw error;
	}
}

/**
 * Shared multiplexed `agy acp` process pool keyed by `(binary, geminiDir, toolsKey)`.
 *
 * Key properties (empirically verified against `agy acp`):
 * - `agy acp`'s MCP server registry is process-global, so pooling strictly by `toolsKey`
 *   prevents cross-session tool leakage (e.g. read-only subagent seeing write tools) and
 *   keeps prompt-cache tool declarations immutable, while `cwd` is passed per-session on
 *   `session/new`, `session/resume`, `session/load`, and `session/fork` — avoiding redundant
 *   cold `agy acp` spawns across worktrees and subdirectories.
 * - Within a given `toolsKey` (e.g. main + general subagents, parallel `scout`s, or all
 *   tool-less `compaction`/`memory`/`title` turns), multiple sessions multiplex concurrently
 *   over ONE `agy acp` process via `session/new`, `session/resume`, `session/cancel`, and
 *   `session/close`, routing MCP tool calls by `antigravity.google/conversation_id`.
 * - Account switches or fatal/429/auth retirements evict the backing process from the pool
 *   immediately: idle processes are killed at once; busy processes finish their in-flight
 *   sibling turns and self-terminate the moment the last lease releases, while retrying hosts
 *   immediately spawn a fresh process with updated credentials.
 */
export class AgyProcessPool {
	readonly #idleStopMs: number;
	readonly #schedule: TimerScheduler;
	readonly #spawnProcess: SpawnBackingProcessFn;
	readonly #accountMonitor: AgyAccountMonitor | undefined;
	#unsubscribeAccount: (() => void) | undefined;

	readonly #active = new Map<string, SharedProcess>();
	readonly #retiring = new Set<SharedProcess>();
	readonly #inflight = new Map<string, InflightSpawn>();
	readonly #exits = new Set<Promise<void>>();
	#credentialVersion = 0;
	#disposed = false;

	constructor(options: AgyProcessPoolOptions = {}) {
		this.#idleStopMs = options.idleStopMs ?? DEFAULT_POOL_IDLE_STOP_MS;
		this.#schedule = options.schedule ?? defaultScheduler;
		this.#spawnProcess = options.spawnProcess ?? defaultSpawnBackingProcess;
		this.#accountMonitor = options.disableAccountWatch
			? undefined
			: (options.accountMonitor ?? getSharedAccountMonitor());

		if (this.#accountMonitor && !options.disableAccountWatch) {
			this.#unsubscribeAccount = this.#accountMonitor.subscribe(() => {
				this.onAccountSwitch();
			});
		}
	}

	get activeProcessCount(): number {
		return this.#active.size;
	}

	get retiringProcessCount(): number {
		return this.#retiring.size;
	}

	get credentialVersion(): number {
		return this.#credentialVersion;
	}

	/**
	 * Build a `StartTransportFn` that plugs directly into `AgyAcpHostOptions.startTransport`.
	 */
	createTransportStarter(): StartTransportFn {
		return params => this.acquire(params);
	}

	/**
	 * Force-kill EVERY old-credential `agy acp` process immediately on external account switch.
	 *
	 * Leaving even one old-account `agy` process alive (busy or parked on a tool) can prevent
	 * account switching from taking effect or cause stale token refreshes to overwrite the new
	 * credentials. Mid-turn leases receive a retriable connection-closed error so OMP replays
	 * cleanly on a fresh process bound to the new account.
	 */
	onAccountSwitch(): void {
		this.#credentialVersion++;
		const switchErr = new Error(ACCOUNT_SWITCH_RESET_MESSAGE);
		for (const inflight of [...this.#inflight.values()]) {
			this.#inflight.delete(inflight.key);
			inflight.controller.abort(switchErr);
		}
		for (const shared of [...this.#active.values(), ...this.#retiring]) {
			this.#handleProcessDisconnect(shared, switchErr);
		}
		this.#active.clear();
		this.#retiring.clear();
	}

	get warmShapes() { return [...this.#active.values()].map(process => process.shape); }

	async closeForRotation(): Promise<void> {
		const starting = [...this.#inflight.values()].map(entry => entry.promise);
		this.onAccountSwitch();
		await Promise.allSettled(starting);
		await Promise.all(this.#exits);
	}

	/**
	 * Evict and gracefully retire all currently active pooled processes so subsequent turns
	 * spawn fresh `agy acp` instances while in-flight turns can complete.
	 */
	retireAll(): void {
		for (const shared of [...this.#active.values()]) {
			this.#retireProcess(shared);
		}
		this.#active.clear();
		for (const inflight of [...this.#inflight.values()]) {
			this.#inflight.delete(inflight.key);
			inflight.controller.abort(new Error("Antigravity CLI process pool retired during startup"));
		}
	}

	drain(): void {
		for (const shared of [...this.#active.values()]) {
			this.#retireProcess(shared);
		}
		this.#active.clear();
	}

	dispose(): void {
		if (this.#disposed) return;
		this.#disposed = true;
		this.#unsubscribeAccount?.();
		this.#unsubscribeAccount = undefined;
		for (const inflight of [...this.#inflight.values()]) {
			this.#inflight.delete(inflight.key);
			inflight.controller.abort(new Error("Antigravity CLI process pool disposed"));
		}
		for (const shared of [...this.#active.values(), ...this.#retiring]) {
			this.#destroyProcess(shared);
		}
		this.#active.clear();
		this.#retiring.clear();
	}

	async acquire(params: StartTransportParams): Promise<AgyTransport> {
		if (this.#disposed) {
			throw new Error("Antigravity CLI process pool has been disposed");
		}
		if (params.signal.aborted) {
			throw createAbortError(params.signal, "Request was aborted");
		}

		const toolsKey = canonicalJson(params.tools);
		const poolKey = sha256Hex(canonicalJson([params.binary, params.geminiDir, toolsKey]));

		while (true) {
			if (this.#disposed) {
				throw new Error("Antigravity CLI process pool has been disposed");
			}
			let shared = this.#active.get(poolKey);
			if (shared && !shared.destroyed && !shared.retiring && this.#accountMonitor) {
				const fp = await this.#accountMonitor.probeIfStale().catch(() => undefined);
				if (this.#disposed) {
					throw new Error("Antigravity CLI process pool has been disposed");
				}
				if (params.signal.aborted) {
					throw createAbortError(params.signal, "Request was aborted");
				}
				// Re-read after probe: if probe() detected a switch it already called onAccountSwitch().
				// Also guard against the initial-spawn race where `shared.accountId` differed from `fp.id`.
				if (fp && shared.accountId && shared.accountId !== fp.id) {
					this.onAccountSwitch();
				}
				shared = this.#active.get(poolKey);
			}
			const expectedVersion = this.#credentialVersion;
			if (shared && (shared.destroyed || shared.retiring || shared.credentialVersion !== expectedVersion)) {
				this.#retireProcess(shared);
				shared = undefined;
			}
			if (!shared) {
				shared = await this.#spawnOrJoin(poolKey, expectedVersion, params);
				if (shared.destroyed || shared.retiring || shared.credentialVersion !== this.#credentialVersion) {
					if (shared.leases.size === 0) this.#destroyProcess(shared);
					continue;
				}
			}

			if (params.signal.aborted) {
				if (shared.leases.size === 0) this.#scheduleIdleStop(shared);
				throw createAbortError(params.signal, "Request was aborted");
			}

			return this.#createLease(shared, params);
		}
	}

	async #spawnOrJoin(
		poolKey: string,
		credentialVersion: number,
		params: StartTransportParams,
	): Promise<SharedProcess> {
		let inflight = this.#inflight.get(poolKey);
		if (inflight && inflight.credentialVersion !== credentialVersion) {
			this.#inflight.delete(poolKey);
			inflight = undefined;
		}
		if (!inflight) {
			const controller = new AbortController();
			const entry: InflightSpawn = {
				key: poolKey,
				credentialVersion,
				controller,
				waiters: 0,
				promise: (async () => {
					let sharedRef: SharedProcess | undefined;
					const spawnAccountId = this.#accountMonitor?.lastFingerprint?.id;
					const backing = await this.#spawnProcess({
						binary: params.binary,
						geminiDir: params.geminiDir,
						cwd: params.cwd,
						tools: params.tools,
						signal: controller.signal,
						onCall: (name, args, conversationId) => {
							if (!sharedRef) {
								return Promise.resolve({
									content: [{ type: "text", text: "Antigravity CLI process is still initializing." }],
									isError: true,
								});
							}
							return this.#routeMcpCall(sharedRef, name, args, conversationId);
						},
						onUpdate: update => {
							if (!sharedRef) return;
							const target = sharedRef.sessionRoutes.get(update.sessionId);
							target?.onUpdate(update);
						},
						onDisconnect: error => {
							if (!sharedRef) return;
							this.#handleProcessDisconnect(sharedRef, error);
						},
					});
					this.#exits.add(backing.closed);
					void backing.closed.finally(() => this.#exits.delete(backing.closed));

					const shared: SharedProcess = {
						key: poolKey,
						shape: { binary: params.binary, geminiDir: params.geminiDir, cwd: params.cwd, tools: params.tools },
						credentialVersion,
						accountId: spawnAccountId ?? this.#accountMonitor?.lastFingerprint?.id,
						backing,
						leases: new Set(),
						sessionRoutes: new Map(),
						retiring: false,
						destroyed: false,
						idleTimer: undefined,
					};
					sharedRef = shared;

					if (controller.signal.aborted || this.#disposed || credentialVersion !== this.#credentialVersion) {
						shared.retiring = true;
						this.#destroyProcess(shared);
						await backing.closed;
						controller.signal.throwIfAborted();
						return shared;
					}

					this.#active.set(poolKey, shared);
					return shared;
				})().finally(() => {
					if (this.#inflight.get(poolKey) === entry) {
						this.#inflight.delete(poolKey);
					}
				}),
			};
			// Prevent unhandled rejections if every waiter aborts early.
			entry.promise.catch(() => undefined);
			this.#inflight.set(poolKey, entry);
			inflight = entry;
		}

		inflight.waiters++;
		try {
			return await raceWithSignal(inflight.promise, params.signal);
		} finally {
			if (--inflight.waiters === 0 && params.signal.aborted) {
				inflight.controller.abort(params.signal.reason);
				const unused = await inflight.promise.catch(() => undefined);
				if (unused && !unused.leases.size) {
					this.#destroyProcess(unused);
					await unused.backing.closed;
				}
			}
		}
	}

	#createLease(shared: SharedProcess, params: StartTransportParams): AgyTransport {
		this.#cancelIdleTimer(shared);
		const lease: SessionLease = {
			id: Symbol("lease"),
			onUpdate: params.onUpdate,
			onCall: params.onCall,
			onDisconnect: params.onDisconnect,
			onRetiring: params.onRetiring,
			sessionIds: new Set(),
			closed: false,
			closePromise: Promise.withResolvers<void>(),
		};
		shared.leases.add(lease);

		const bindSession = (sessionId: string) => {
			if (lease.closed || !sessionId) return;
			lease.sessionIds.add(sessionId);
			shared.sessionRoutes.set(sessionId, lease);
		};
		const unbindSession = (sessionId: string) => {
			lease.sessionIds.delete(sessionId);
			if (shared.sessionRoutes.get(sessionId) === lease) {
				shared.sessionRoutes.delete(sessionId);
			}
		};

		const backingClient = shared.backing.client;
		const wrappedClient: AcpClientLike = {
			initialize: async () => ({}),
			newSession: async sessionParams => {
				const info: AcpSessionInfo = await backingClient.newSession(sessionParams);
				bindSession(info.sessionId);
				return info;
			},
			resumeSession: backingClient.resumeSession
				? async sessionParams => {
						// Bind proactively so any replay updates emitted during resume route here.
						bindSession(sessionParams.sessionId);
						try {
							const info = await backingClient.resumeSession!(sessionParams);
							if (info.sessionId !== sessionParams.sessionId) {
								unbindSession(sessionParams.sessionId);
								bindSession(info.sessionId);
							}
							return info;
						} catch (error) {
							unbindSession(sessionParams.sessionId);
							throw error;
						}
					}
				: undefined,
			loadSession: async sessionParams => {
				bindSession(sessionParams.sessionId);
				try {
					const info = await backingClient.loadSession(sessionParams);
					if (info.sessionId !== sessionParams.sessionId) {
						unbindSession(sessionParams.sessionId);
						bindSession(info.sessionId);
					}
					return info;
				} catch (error) {
					unbindSession(sessionParams.sessionId);
					throw error;
				}
			},
			forkSession: backingClient.forkSession
				? async sessionParams => {
						// Never touch the parent session's route in sessionRoutes; bind only the new forked id.
						const info = await backingClient.forkSession!(sessionParams);
						if (!info.sessionId || info.sessionId === sessionParams.sessionId) {
							throw new Error("ACP session/fork did not return a distinct sessionId");
						}
						if (lease.closed) {
							if (!shared.destroyed) {
								void backingClient.closeSession({ sessionId: info.sessionId }).catch(() => undefined);
							}
							throw new Error("Antigravity CLI lease closed during session/fork");
						}
						bindSession(info.sessionId);
						return info;
					}
				: undefined,
			closeSession: async sessionParams => {
				unbindSession(sessionParams.sessionId);
				if (!shared.destroyed) {
					await backingClient.closeSession(sessionParams);
				}
			},
			setConfigOption: (optParams: {
				sessionId: string;
				configId: string;
				value: string;
			}): Promise<{ configOptions?: AcpConfigOption[] }> => backingClient.setConfigOption(optParams),
			prompt: (promptParams: {
				sessionId: string;
				prompt: AcpPromptBlock[];
			}): Promise<AcpPromptResponse> => backingClient.prompt(promptParams),
			cancel: (cancelParams: { sessionId: string }) => backingClient.cancel(cancelParams),
			close: () => {
				releaseLease();
			},
		};

		const releaseLease = () => {
			if (lease.closed) return;
			lease.closed = true;
			const ownedSessions = [...lease.sessionIds];
			for (const sid of ownedSessions) {
				unbindSession(sid);
			}
			shared.leases.delete(lease);

			if (!shared.destroyed && ownedSessions.length > 0) {
				for (const sid of ownedSessions) {
					void backingClient.cancel({ sessionId: sid }).catch(() => undefined);
					void backingClient.closeSession({ sessionId: sid }).catch(() => undefined);
				}
			}

			lease.closePromise.resolve();

			if (shared.leases.size === 0 && !shared.destroyed) {
				if (shared.retiring || this.#disposed) {
					this.#destroyProcess(shared);
				} else {
					this.#scheduleIdleStop(shared);
				}
			}
		};

		return {
			client: wrappedClient,
			mcpServers: shared.backing.mcpServers,
			additionalDirectories: shared.backing.additionalDirectories,
			closed: lease.closePromise.promise,
			close: releaseLease,
			retireBackingProcess: () => {
				this.#retireProcess(shared);
			},
			isRetiring: () => shared.retiring || shared.destroyed,
		};
	}

	#routeMcpCall(
		shared: SharedProcess,
		name: string,
		args: Record<string, unknown>,
		conversationId: string | undefined,
	): Promise<McpToolOutput> {
		if (conversationId) {
			const target = shared.sessionRoutes.get(conversationId);
			if (target && !target.closed) {
				return target.onCall(name, args, conversationId);
			}
			return Promise.resolve({
				content: [{ type: "text", text: "Tool call belongs to a closed or unknown session." }],
				isError: true,
			});
		}
		// Fallback for older agy builds that omit `_meta["antigravity.google/conversation_id"]`:
		// route only when unambiguous (exactly one active lease on this backing process).
		if (shared.leases.size === 1) {
			const sole = shared.leases.values().next().value;
			if (sole && !sole.closed) {
				return sole.onCall(name, args, conversationId);
			}
		}
		return Promise.resolve({
			content: [
				{
					type: "text",
					text: "Tool call omitted conversation_id on a shared Antigravity CLI process.",
				},
			],
			isError: true,
		});
	}

	#handleProcessDisconnect(shared: SharedProcess, error: Error): void {
		const leases = [...shared.leases];
		this.#destroyProcess(shared);
		for (const lease of leases) {
			if (!lease.closed) {
				lease.closed = true;
				lease.sessionIds.clear();
				lease.closePromise.resolve();
				try {
					lease.onDisconnect(error);
				} catch {
					// Isolate per-lease disconnect errors
				}
			}
		}
	}

	#retireProcess(shared: SharedProcess): void {
		if (shared.destroyed) return;
		const firstRetirement = !shared.retiring;
		shared.retiring = true;
		if (this.#active.get(shared.key) === shared) {
			this.#active.delete(shared.key);
		}
		this.#retiring.add(shared);
		if (firstRetirement) {
			for (const lease of [...shared.leases]) {
				if (!lease.closed) {
					try {
						lease.onRetiring?.();
					} catch {
						// Isolate per-lease retirement errors
					}
				}
			}
		}
		if (!shared.destroyed && shared.leases.size === 0) {
			this.#destroyProcess(shared);
		}
	}

	#destroyProcess(shared: SharedProcess): void {
		if (shared.destroyed) return;
		shared.destroyed = true;
		shared.retiring = true;
		this.#cancelIdleTimer(shared);
		if (this.#active.get(shared.key) === shared) {
			this.#active.delete(shared.key);
		}
		this.#retiring.delete(shared);
		shared.sessionRoutes.clear();
		shared.leases.clear();
		try {
			shared.backing.close();
		} catch {
			// ignore close errors
		}
	}

	#cancelIdleTimer(shared: SharedProcess): void {
		shared.idleTimer?.cancel();
		shared.idleTimer = undefined;
	}

	#scheduleIdleStop(shared: SharedProcess): void {
		this.#cancelIdleTimer(shared);
		if (shared.destroyed || shared.leases.size > 0 || this.#idleStopMs <= 0) return;
		shared.idleTimer = this.#schedule(this.#idleStopMs, () => {
			shared.idleTimer = undefined;
			if (!shared.destroyed && shared.leases.size === 0) {
				this.#destroyProcess(shared);
			}
		});
	}
}
