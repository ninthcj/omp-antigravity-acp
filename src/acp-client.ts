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
	stopReason?: string;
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

function buildSystemPromptMeta(systemPrompt?: string): Record<string, unknown> | undefined {
	if (!systemPrompt) return undefined;
	return { antigravity: { systemPrompt: { append: systemPrompt } } };
}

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
	#nextId = 1;
	#closed = false;
	#writeChain: Promise<void> = Promise.resolve();

	constructor(
		proc: Subprocess<"pipe", "pipe", "ignore" | "pipe">,
		onUpdate: (event: AcpSessionUpdate) => void,
		onClose: (reason: Error) => void,
		options?: { detached?: boolean },
	) {
		this.#proc = proc;
		this.#onUpdate = onUpdate;
		this.#onClose = onClose;
		this.#detached = options?.detached ?? false;
		void this.#readLoop();
		void this.#watchExit();
	}

	get closed(): boolean {
		return this.#closed;
	}

	get exited(): Promise<number> {
		return this.#proc.exited;
	}

	async initialize(): Promise<Record<string, unknown>> {
		const res = await this.request("initialize", {
			protocolVersion: 1,
			clientCapabilities: {
				fs: { readTextFile: false, writeTextFile: false },
				terminal: false,
			},
			clientInfo: { name: "omp-antigravity-acp", version: "0.2.0" },
		});
		if (!isPlainObject(res) || res.protocolVersion !== 1) throw new Error("Antigravity CLI did not negotiate ACP protocol version 1");
		return res;
	}

	async newSession(params: {
		cwd: string;
		systemPrompt?: string;
		mcpServers?: AcpMcpHttpServer[];
		additionalDirectories?: string[];
	}): Promise<AcpSessionInfo> {
		const meta = buildSystemPromptMeta(params.systemPrompt);
		const res = await this.request("session/new", {
			cwd: params.cwd,
			mcpServers: params.mcpServers ?? [],
			...(params.additionalDirectories?.length
				? { additionalDirectories: params.additionalDirectories }
				: {}),
			...(meta ? { _meta: meta } : {}),
		});
		if (!isPlainObject(res) || typeof res.sessionId !== "string") {
			throw new Error("ACP session/new did not return a sessionId");
		}
		return {
			sessionId: res.sessionId,
			configOptions: Array.isArray(res.configOptions) ? (res.configOptions as AcpConfigOption[]) : undefined,
		};
	}

	async resumeSession(params: {
		sessionId: string;
		cwd: string;
		systemPrompt?: string;
		mcpServers?: AcpMcpHttpServer[];
		additionalDirectories?: string[];
	}): Promise<AcpSessionInfo> {
		const meta = buildSystemPromptMeta(params.systemPrompt);
		try {
			const res = await this.request("session/resume", {
				sessionId: params.sessionId,
				cwd: params.cwd,
				mcpServers: params.mcpServers ?? [],
				...(params.additionalDirectories?.length
					? { additionalDirectories: params.additionalDirectories }
					: {}),
				...(meta ? { _meta: meta } : {}),
			});
			if (!isPlainObject(res)) {
				throw new Error("ACP session/resume returned an invalid response");
			}
			const resolvedId =
				typeof res.sessionId === "string" && res.sessionId.length > 0 ? res.sessionId : params.sessionId;
			return {
				sessionId: resolvedId,
				configOptions: Array.isArray(res.configOptions) ? (res.configOptions as AcpConfigOption[]) : undefined,
			};
		} catch (error) {
			if (error && typeof error === "object" && "code" in error && error.code === -32601) {
				return this.loadSession(params);
			}
			throw error;
		}
	}

	async loadSession(params: {
		sessionId: string;
		cwd: string;
		systemPrompt?: string;
		mcpServers?: AcpMcpHttpServer[];
		additionalDirectories?: string[];
	}): Promise<AcpSessionInfo> {
		const meta = buildSystemPromptMeta(params.systemPrompt);
		const res = await this.request("session/load", {
			sessionId: params.sessionId,
			cwd: params.cwd,
			mcpServers: params.mcpServers ?? [],
			...(params.additionalDirectories?.length
				? { additionalDirectories: params.additionalDirectories }
				: {}),
			...(meta ? { _meta: meta } : {}),
		});
		if (!isPlainObject(res)) {
			throw new Error("ACP session/load returned an invalid response");
		}
		const resolvedId = typeof res.sessionId === "string" && res.sessionId.length > 0 ? res.sessionId : params.sessionId;
		return {
			sessionId: resolvedId,
			configOptions: Array.isArray(res.configOptions) ? (res.configOptions as AcpConfigOption[]) : undefined,
		};
	}

	async forkSession(params: {
		sessionId: string;
		cwd: string;
		systemPrompt?: string;
		mcpServers?: AcpMcpHttpServer[];
		additionalDirectories?: string[];
	}): Promise<AcpSessionInfo> {
		const meta = buildSystemPromptMeta(params.systemPrompt);
		const res = await this.request("session/fork", {
			sessionId: params.sessionId,
			cwd: params.cwd,
			mcpServers: params.mcpServers ?? [],
			...(params.additionalDirectories?.length
				? { additionalDirectories: params.additionalDirectories }
				: {}),
			...(meta ? { _meta: meta } : {}),
		});
		if (!isPlainObject(res) || typeof res.sessionId !== "string") {
			throw new Error("ACP session/fork did not return a sessionId");
		}
		return {
			sessionId: res.sessionId,
			configOptions: Array.isArray(res.configOptions) ? (res.configOptions as AcpConfigOption[]) : undefined,
		};
	}

	async closeSession(params: { sessionId: string }): Promise<void> {
		try {
			await this.request("session/close", { sessionId: params.sessionId });
		} catch (error) {
			if (error && typeof error === "object" && "code" in error && error.code === -32601) {
				return;
			}
			throw error;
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
