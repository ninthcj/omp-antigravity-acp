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

interface PendingRequest {
	resolve: (result: unknown) => void;
	reject: (error: Error) => void;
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

// Only unavailable sessions/methods justify replacing a conversation with a replay.
export class SessionUnavailableError extends Error {}

type SessionMethod = "resume" | "load" | "fork" | "close";

/**
 * Zero-dependency stdio NDJSON JSON-RPC 2.0 client for `agy acp`.
 *
 * Hard invariants:
 * - Serialized async write queue with explicit `stdin.flush()` to prevent dropped/interleaved frames.
 * - Both stdout EOF and process exit trigger `#handleClose`, ensuring no pending RPC hangs forever.
 * - Unknown server-to-client requests with an `id` receive JSON-RPC `-32601` instead of being silently dropped.
 * - `session/request_permission` replies `cancelled` so native `agy` tools never run outside OMP's MCP bridge.
 */
export class AcpClient {
	readonly #proc: Subprocess<"pipe", "pipe", "ignore" | "pipe">;
	readonly #pending = new Map<number, PendingRequest>();
	readonly #onUpdate: (event: AcpSessionUpdate) => void;
	readonly #onClose: (reason: Error) => void;
	readonly #detached: boolean;
	#initialization?: Promise<Record<string, unknown>>;
	readonly #methods = new Set<SessionMethod>();
	readonly #sessionUpdates?: { compaction?: boolean; notices?: boolean };
	#appendSystemPrompt?: "standard" | "antigravity";
	#additionalDirectories = false;
	#imageInput = false;
	#httpMcp = false;
	#nextId = 1;
	#closed = false;
	#writeChain: Promise<void> = Promise.resolve();

	constructor(
		proc: Subprocess<"pipe", "pipe", "ignore" | "pipe">,
		onUpdate: (event: AcpSessionUpdate) => void,
		onClose: (reason: Error) => void,
		options?: { detached?: boolean; sessionUpdates?: { compaction?: boolean; notices?: boolean } },
	) {
		this.#proc = proc;
		this.#onUpdate = onUpdate;
		this.#onClose = onClose;
		this.#detached = options?.detached ?? false;
		this.#sessionUpdates = options?.sessionUpdates;
		void this.#readLoop();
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
		this.#imageInput = isPlainObject(caps.promptCapabilities) && caps.promptCapabilities.image === true;
		// agy ships a workspace MCP bridge but omits mcpCapabilities. Never override an explicit denial.
		this.#httpMcp = isPlainObject(caps.mcpCapabilities)
			? caps.mcpCapabilities.http === true
			: isPlainObject(res.agentInfo) && res.agentInfo.name === "Antigravity ACP Server" && this.#additionalDirectories;
		return res;
	}

	async #openSession(method: "new" | "resume" | "load" | "fork", params: AcpSessionParams & { sessionId?: string }): Promise<AcpSessionInfo> {
		if (method !== "new" && !this.#methods.has(method)) {
			throw new SessionUnavailableError(`ACP session/${method} is not supported by this agent`);
		}
		const { sessionId, cwd, systemPrompt, mcpServers = [], additionalDirectories } = params;
		if (systemPrompt && !this.#appendSystemPrompt) {
			if (method === "fork") throw new SessionUnavailableError("ACP session/fork cannot apply OMP instructions");
			throw new Error("ACP agent does not support systemPrompt.append; cannot apply OMP instructions");
		}
		if (additionalDirectories?.length && !this.#additionalDirectories) throw new Error("ACP agent does not support additionalDirectories");
		if (mcpServers.length && !this.#httpMcp) throw new Error("ACP agent does not support OMP's HTTP MCP tools");
		let res: unknown;
		try {
			res = await this.request(`session/${method}`, {
				cwd, mcpServers,
				...(sessionId !== undefined ? { sessionId } : {}),
				...(additionalDirectories?.length ? { additionalDirectories } : {}),
				...(!systemPrompt ? {} : this.#appendSystemPrompt === "standard"
					? { systemPrompt: { mode: "append", content: [{ type: "text", text: systemPrompt }] } }
					: { _meta: { antigravity: { systemPrompt: { append: systemPrompt } } } }),
			});
		} catch (error) {
			if (method !== "new" && isPlainObject(error) && error.code === -32601) {
				this.#methods.delete(method);
				if (method === "resume" && this.#methods.has("load")) return this.#openSession("load", params);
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

	forkSession(params: ExistingSessionParams): Promise<AcpSessionInfo> {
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
		if (!this.#imageInput && params.prompt.some(block => block.type === "image")) {
			throw new Error("ACP agent does not support image input");
		}
		const res = await this.request("session/prompt", params);
		return isPlainObject(res) ? (res as AcpPromptResponse) : {};
	}

	async cancel(params: { sessionId: string }): Promise<void> {
		await this.notify("session/cancel", { sessionId: params.sessionId });
	}

	request(method: string, params: Record<string, unknown>): Promise<unknown> {
		if (this.#closed) return Promise.reject(new Error("ACP process is closed"));
		const id = this.#nextId++;
		return new Promise((resolve, reject) => {
			this.#pending.set(id, { resolve, reject });
			void this.#writeJson({ jsonrpc: "2.0", id, method, params }).catch(error => {
				const pending = this.#pending.get(id);
				if (pending) {
					this.#pending.delete(id);
					pending.reject(error instanceof Error ? error : new Error(String(error)));
				}
			});
		});
	}

	notify(method: string, params: Record<string, unknown>): Promise<void> {
		if (this.#closed) return Promise.resolve();
		return this.#writeJson({ jsonrpc: "2.0", method, params });
	}

	close(): void {
		if (this.#closed) return;
		this.#closed = true;
		const err = new Error("ACP client closed");
		for (const pending of this.#pending.values()) pending.reject(err);
		this.#pending.clear();
		killProcessTree(this.#proc, this.#detached);
	}

	#writeJson(payload: Record<string, unknown>): Promise<void> {
		const line = `${JSON.stringify(payload)}\n`;
		const task = this.#writeChain.then(async () => {
			if (this.#closed) throw new Error("ACP process is closed");
			try {
				this.#proc.stdin.write(line);
				await this.#proc.stdin.flush();
			} catch (error) {
				const err = error instanceof Error ? error : new Error(String(error));
				this.#handleClose(err);
				throw err;
			}
		});
		// Keep writeChain alive for subsequent callers even if one write fails
		this.#writeChain = task.catch(() => undefined);
		return task;
	}

	async #readLoop(): Promise<void> {
		const reader = this.#proc.stdout.getReader();
		const decoder = new TextDecoder();
		let buffer = "";
		try {
			while (!this.#closed) {
				const { value, done } = await reader.read();
				if (done) {
					this.#handleClose(new Error("Antigravity ACP connection reset: stdout closed unexpectedly (stream stall)"));
					break;
				}
				buffer += decoder.decode(value, { stream: true });
				for (let nl = buffer.indexOf("\n"); nl >= 0; nl = buffer.indexOf("\n")) {
					const line = buffer.slice(0, nl).trim();
					buffer = buffer.slice(nl + 1);
					if (line) this.#handleLine(line);
				}
			}
		} catch (error) {
			this.#handleClose(error instanceof Error ? error : new Error(String(error)));
		} finally {
			reader.releaseLock();
		}
	}

	async #watchExit(): Promise<void> {
		try {
			const code = await this.#proc.exited;
			this.#handleClose(new Error(`Antigravity CLI process terminated unexpectedly (exit code ${code}, stream stall)`));
		} catch (error) {
			this.#handleClose(error instanceof Error ? error : new Error(String(error)));
		}
	}

	#handleLine(line: string): void {
		let parsed: unknown;
		try {
			parsed = JSON.parse(line);
		} catch {
			return;
		}
		if (!isPlainObject(parsed)) return;

		// JSON-RPC response to one of our pending requests
		if (typeof parsed.id === "number" && !("method" in parsed)) {
			const pending = this.#pending.get(parsed.id);
			if (!pending) return;
			this.#pending.delete(parsed.id);
			if (isPlainObject(parsed.error)) {
				const msg =
					typeof parsed.error.message === "string"
						? parsed.error.message
						: JSON.stringify(parsed.error);
				const err = new Error(msg) as Error & { code?: unknown; data?: unknown };
				if ("code" in parsed.error) err.code = parsed.error.code;
				if ("data" in parsed.error) err.data = parsed.error.data;
				pending.reject(err);
			} else {
				pending.resolve(parsed.result);
			}
			return;
		}

		const method = typeof parsed.method === "string" ? parsed.method : undefined;
		if (!method) return;

		if (method === "session/update" && isPlainObject(parsed.params)) {
			const sessionId = typeof parsed.params.sessionId === "string" ? parsed.params.sessionId : "";
			const update = isPlainObject(parsed.params.update) ? parsed.params.update : undefined;
			if (sessionId && update) {
				this.#onUpdate({ sessionId, update });
			}
			return;
		}

		const hasId = typeof parsed.id === "number" || typeof parsed.id === "string";
		if (!hasId) return;

		if (method === "session/request_permission") {
			void this.#writeJson({
				jsonrpc: "2.0",
				id: parsed.id,
				result: { outcome: { outcome: "cancelled" } },
			}).catch(() => undefined);
			return;
		}

		// Explicitly reject unknown server-to-client requests so agy never hangs waiting for a reply.
		void this.#writeJson({
			jsonrpc: "2.0",
			id: parsed.id,
			error: { code: -32601, message: `Method not found: ${method}` },
		}).catch(() => undefined);
	}

	#handleClose(reason: Error): void {
		if (this.#closed) return;
		this.#closed = true;
		for (const pending of this.#pending.values()) pending.reject(reason);
		this.#pending.clear();
		// Losing the stdio channel need not mean the child has exited.
		if (this.#proc.exitCode === null && !this.#proc.signalCode) killProcessTree(this.#proc, this.#detached);
		this.#onClose(reason);
	}
}
