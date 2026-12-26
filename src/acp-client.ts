import type { Subprocess } from "bun";
import { isPlainObject, killProcessTree } from "./utils.ts";

export interface AcpConfigOptionValue {
	value: string;
	name?: string;
}

export interface AcpConfigOption {
	id: string;
	type?: string;
	currentValue?: string;
	options?: Array<AcpConfigOptionValue | { group?: string; options?: AcpConfigOptionValue[] }>;
}

export interface AcpSessionUpdate {
	sessionId: string;
	update: Record<string, unknown>;
}

export interface AcpSessionInfo {
	sessionId: string;
	configOptions?: AcpConfigOption[];
}

export interface AcpMcpHttpServer {
	type: "http";
	name: string;
	url: string;
	headers: Array<{ name: string; value: string }>;
}

export interface AcpPromptResponse {
	// ACP refusal discards the prompt and subsequent events from the agent's history.
	stopReason?: "end_turn" | "max_tokens" | "max_turn_requests" | "refusal" | "cancelled";
	usage?: {
		inputTokens?: number;
		outputTokens?: number;
		cachedReadTokens?: number;
		cachedWriteTokens?: number;
		thoughtTokens?: number;
		totalTokens?: number;
	};
}

type AcpRuntime = Pick<typeof import("@oh-my-pi/pi-utils/acp"), "RpcConnection" | "ndJsonStream" | "RequestError">;
let runtime: AcpRuntime | undefined;

/** Use the running OMP build; standalone Bun tests supply the same package locally. */
export function setAcpRuntime(acp: AcpRuntime): void {
	runtime = acp;
}

/** Tool permissions stay with OMP. Native requests are cancelled by the ACP handler. */
export function acpCommand(binary: string, agent: string, geminiDir: string): string[] {
	return [binary, "acp", "--agent", agent, "--gemini-dir", geminiDir, "--include-default-customizations=false", "--disable-telemetry"];
}

export function extractConfigOptionValues(
	options: AcpConfigOption[] | undefined,
	configId: string,
): string[] | undefined {
	const target = options?.find(opt => opt.id === configId);
	if (!target?.options) return undefined;
	const values: string[] = [];
	for (const item of target.options) {
		if ("value" in item && typeof item.value === "string") {
			values.push(item.value);
		} else if ("options" in item && Array.isArray(item.options)) {
			for (const nested of item.options) {
				if (typeof nested.value === "string") values.push(nested.value);
			}
		}
	}
	return values.length > 0 ? values : undefined;
}

export function extractConfigOptionCurrentValue(
	options: AcpConfigOption[] | undefined,
	configId: string,
): string | undefined {
	const target = options?.find(opt => opt.id === configId);
	return typeof target?.currentValue === "string" && target.currentValue.length > 0
		? target.currentValue
		: undefined;
}

export interface AcpSessionParams {
	cwd: string;
	systemPrompt?: string;
	mcpServers?: AcpMcpHttpServer[];
	additionalDirectories?: string[];
}

export type ExistingSessionParams = AcpSessionParams & { sessionId: string };
export type ForkSessionParams = ExistingSessionParams & { forkMessageId?: string };

// Only unavailable sessions/methods justify replacing a conversation with a replay.
export class SessionUnavailableError extends Error {}

type SessionMethod = "resume" | "load" | "fork" | "close";

/**
 * agy capability negotiation and process ownership. OMP owns JSON-RPC and framing.
 */
export class AcpClient {
	readonly #proc: Subprocess<"pipe", "pipe", "ignore" | "pipe">;
	readonly #rpc: InstanceType<AcpRuntime["RpcConnection"]>;
	readonly #onClose: (reason: Error) => void;
	readonly #detached: boolean;
	#initialization?: Promise<Record<string, unknown>>;
	readonly #methods = new Set<SessionMethod>();
	readonly #sessionUpdates?: { compaction?: boolean; notices?: boolean };
	#appendSystemPrompt?: "standard" | "antigravity";
	#additionalDirectories = false;
	readonly promptCapabilities = { image: false, audio: false };
	#httpMcp = false;
	#closed = false;

	constructor(
		proc: Subprocess<"pipe", "pipe", "ignore" | "pipe">,
		onUpdate: (event: AcpSessionUpdate) => void,
		onClose: (reason: Error) => void,
		options?: { detached?: boolean; sessionUpdates?: { compaction?: boolean; notices?: boolean } },
	) {
		this.#proc = proc;
		this.#onClose = onClose;
		this.#detached = options?.detached ?? false;
		this.#sessionUpdates = options?.sessionUpdates;
		if (!runtime) throw new Error("OMP ACP runtime was not registered");
		const { RpcConnection, ndJsonStream, RequestError } = runtime;
		const stdin = new WritableStream<Uint8Array>({
			async write(chunk) {
				proc.stdin.write(chunk);
				await proc.stdin.flush();
			},
		});
		this.#rpc = new RpcConnection(ndJsonStream(stdin, proc.stdout), async (method, params, notification) => {
			if (notification) {
				if (!this.#closed && method === "session/update" && isPlainObject(params) &&
					typeof params.sessionId === "string" && params.sessionId && isPlainObject(params.update)) {
					onUpdate({ sessionId: params.sessionId, update: params.update });
				}
				return;
			}
			if (method === "session/request_permission") return { outcome: { outcome: "cancelled" } };
			throw RequestError.methodNotFound(method);
		});
		this.#rpc.signal.addEventListener("abort", () => this.#handleClose(
			new Error("Antigravity ACP connection reset: stdout closed unexpectedly (stream stall)"),
		), { once: true });
		void this.#watchExit();
	}

	get closed(): boolean {
		return this.#closed;
	}

	get exited(): Promise<number> {
		return this.#proc.exited;
	}

	initialize(): Promise<Record<string, unknown>> {
		return this.#initialization ??= this.#negotiate();
	}

	async #negotiate(): Promise<Record<string, unknown>> {
		const session = {
			...(this.#sessionUpdates?.compaction ? { compaction: {} } : {}),
			...(this.#sessionUpdates?.notices ? { notices: {} } : {}),
		};
		const res = await this.request("initialize", {
			protocolVersion: 1,
			clientCapabilities: {
				fs: { readTextFile: false, writeTextFile: false },
				terminal: false,
				...(Object.keys(session).length ? { session } : {}),
			},
			clientInfo: { name: "omp-antigravity-acp", version: "0.2.0" },
		});
		if (!isPlainObject(res) || res.protocolVersion !== 1) throw new Error("Antigravity CLI did not negotiate ACP protocol version 1");
		const caps = isPlainObject(res.agentCapabilities) ? res.agentCapabilities : {};
		const sessions = isPlainObject(caps.sessionCapabilities) ? caps.sessionCapabilities : {};
		if (caps.loadSession === true) this.#methods.add("load");
		for (const method of ["resume", "fork", "close"] as const) {
			if (isPlainObject(sessions[method])) this.#methods.add(method);
		}
		const agy = isPlainObject(caps._meta) ? caps._meta.antigravity : undefined;
		if (isPlainObject(sessions.systemPrompt)) this.#appendSystemPrompt = "standard";
		else if (isPlainObject(agy) && isPlainObject(agy.systemPrompt) && agy.systemPrompt.append === true) {
			this.#appendSystemPrompt = "antigravity";
		}
		this.#additionalDirectories = isPlainObject(sessions.additionalDirectories);
		if (isPlainObject(caps.promptCapabilities)) {
			this.promptCapabilities.image = caps.promptCapabilities.image === true;
			this.promptCapabilities.audio = caps.promptCapabilities.audio === true;
		}
		// agy ships a workspace MCP bridge but omits mcpCapabilities. Never override an explicit denial.
		this.#httpMcp = isPlainObject(caps.mcpCapabilities)
			? caps.mcpCapabilities.http === true
			: isPlainObject(res.agentInfo) && res.agentInfo.name === "Antigravity ACP Server" && this.#additionalDirectories;
		return res;
	}

	async #openSession(
		method: "new" | "resume" | "load" | "fork",
		params: AcpSessionParams & { sessionId?: string; forkMessageId?: string },
	): Promise<AcpSessionInfo> {
		if (method !== "new" && !this.#methods.has(method)) {
			throw new SessionUnavailableError(`ACP session/${method} is not supported by this agent`);
		}
		const { sessionId, cwd, systemPrompt, mcpServers = [], additionalDirectories, forkMessageId } = params;
		if (systemPrompt && !this.#appendSystemPrompt) {
			if (method === "fork") throw new SessionUnavailableError("ACP session/fork cannot apply OMP instructions");
			throw new Error("ACP agent does not support systemPrompt.append; cannot apply OMP instructions");
		}
		if (additionalDirectories?.length && !this.#additionalDirectories) throw new Error("ACP agent does not support additionalDirectories");
		if (mcpServers.length && !this.#httpMcp) throw new Error("ACP agent does not support OMP's HTTP MCP tools");
		let res: unknown;
		try {
			const antigravityMeta: Record<string, unknown> = {};
			if (systemPrompt && this.#appendSystemPrompt === "antigravity") {
				antigravityMeta.systemPrompt = { append: systemPrompt };
			}
			if (mcpServers.length) {
				antigravityMeta.eagerMcpServers = mcpServers.map(s => s.name);
			}
			const meta: Record<string, unknown> = {};
			if (Object.keys(antigravityMeta).length) meta.antigravity = antigravityMeta;
			if (method === "fork" && typeof forkMessageId === "string" && forkMessageId.length > 0) {
				meta.jetbrains = { air: { fork: { messageId: forkMessageId } } };
			}
			res = await this.request(`session/${method}`, {
				cwd, mcpServers,
				...(sessionId !== undefined ? { sessionId } : {}),
				...(additionalDirectories?.length ? { additionalDirectories } : {}),
				...(!systemPrompt || this.#appendSystemPrompt !== "standard"
					? {}
					: { systemPrompt: { mode: "append", content: [{ type: "text", text: systemPrompt }] } }),
				...(Object.keys(meta).length ? { _meta: meta } : {}),
			});
		} catch (error) {
			if (method !== "new" && isPlainObject(error) && error.code === -32601) {
				this.#methods.delete(method);
				if (method === "resume" && this.#methods.has("load")) return this.#openSession("load", params);
			}
			if (method === "fork" && forkMessageId && isPlainObject(error) && error.code === -32602) {
				throw new SessionUnavailableError("ACP session/fork rejected historical fork target");
			}
			throw error;
		}
		if (!isPlainObject(res)) throw new Error(`ACP session/${method} returned an invalid response`);
		const id = res.sessionId ?? (method === "resume" || method === "load" ? sessionId : undefined);
		if (typeof id !== "string" || !id) throw new Error(`ACP session/${method} did not return a sessionId`);
		if (method === "fork" && id === sessionId) throw new SessionUnavailableError("ACP session/fork did not return a distinct sessionId");
		return { sessionId: id, configOptions: Array.isArray(res.configOptions) ? res.configOptions : undefined };
	}

	newSession(params: AcpSessionParams): Promise<AcpSessionInfo> {
		return this.#openSession("new", params);
	}

	resumeSession(params: ExistingSessionParams): Promise<AcpSessionInfo> {
		return this.#openSession(this.#methods.has("resume") ? "resume" : "load", params);
	}

	loadSession(params: ExistingSessionParams): Promise<AcpSessionInfo> {
		return this.#openSession("load", params);
	}

	forkSession(params: ForkSessionParams): Promise<AcpSessionInfo> {
		return this.#openSession("fork", params);
	}

	async closeSession(params: { sessionId: string }): Promise<void> {
		if (!this.#methods.has("close")) return;
		try {
			await this.request("session/close", { sessionId: params.sessionId });
		} catch (error) {
			if (!isPlainObject(error) || error.code !== -32601) throw error;
			this.#methods.delete("close");
		}
	}

	async setConfigOption(params: {
		sessionId: string;
		configId: string;
		value: string;
	}): Promise<{ configOptions?: AcpConfigOption[] }> {
		const res = await this.request("session/set_config_option", params);
		return {
			configOptions:
				isPlainObject(res) && Array.isArray(res.configOptions)
					? (res.configOptions as AcpConfigOption[])
					: undefined,
		};
	}

	async prompt(params: {
		sessionId: string;
		prompt: Array<Record<string, unknown>>;
	}): Promise<AcpPromptResponse> {
		for (const { type } of params.prompt) {
			if ((type === "image" || type === "audio") && !this.promptCapabilities[type]) {
				throw new Error(`ACP agent does not support ${type} input`);
			}
		}
		const res = await this.request("session/prompt", params);
		return isPlainObject(res) ? (res as AcpPromptResponse) : {};
	}

	async cancel(params: { sessionId: string }): Promise<void> {
		await this.#rpc.notify("session/cancel", { sessionId: params.sessionId });
	}

	request(method: string, params: Record<string, unknown>): Promise<unknown> {
		if (this.#closed) return Promise.reject(new Error("ACP process is closed"));
		return this.#rpc.request(method, params);
	}

	close(): void {
		if (this.#closed) return;
		this.#closed = true;
		this.#rpc.close(new Error("ACP client closed"));
		killProcessTree(this.#proc, this.#detached);
	}

	async #watchExit(): Promise<void> {
		try {
			const code = await this.#proc.exited;
			this.#handleClose(new Error(`Antigravity CLI process terminated unexpectedly (exit code ${code}, stream stall)`));
		} catch (error) {
			this.#handleClose(error instanceof Error ? error : new Error(String(error)));
		}
	}

	#handleClose(reason: Error): void {
		if (this.#closed) return;
		this.#closed = true;
		this.#rpc.close(reason);
		// Losing the stdio channel need not mean the child has exited.
		if (this.#proc.exitCode === null && !this.#proc.signalCode) killProcessTree(this.#proc, this.#detached);
		this.#onClose(reason);
	}
}
