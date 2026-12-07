import type { Subprocess } from "bun";

export interface AcpConfigOptionValue {
	value: string;
	name?: string;
}

export interface AcpConfigOption {
	id: string;
	currentValue?: string;
	options?: Array<AcpConfigOptionValue | { group?: string; options?: AcpConfigOptionValue[] }>;
}

export interface AcpSessionUpdate {
	sessionId: string;
	update: Record<string, unknown>;
}

export interface AcpPromptResponse {
	stopReason?: string;
	usage?: {
		inputTokens?: number;
		outputTokens?: number;
		cachedReadTokens?: number;
		cachedWriteTokens?: number;
		totalTokens?: number;
	};
}

interface PendingRequest {
	resolve: (result: unknown) => void;
	reject: (error: Error) => void;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === "object" && !Array.isArray(value);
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

/**
 * Minimal stdio NDJSON JSON-RPC 2.0 client for `agy acp`.
 */
export class AcpClient {
	readonly #proc: Subprocess<"pipe", "pipe", "ignore" | "pipe">;
	readonly #pending = new Map<number, PendingRequest>();
	readonly #onUpdate: (event: AcpSessionUpdate) => void;
	readonly #onClose: (reason: Error) => void;
	#nextId = 1;
	#closed = false;

	constructor(
		proc: Subprocess<"pipe", "pipe", "ignore" | "pipe">,
		onUpdate: (event: AcpSessionUpdate) => void,
		onClose: (reason: Error) => void,
	) {
		this.#proc = proc;
		this.#onUpdate = onUpdate;
		this.#onClose = onClose;
		void this.#readLoop();
		void this.#watchExit();
	}

	get closed(): boolean {
		return this.#closed;
	}

	async initialize(): Promise<Record<string, unknown>> {
		const res = await this.request("initialize", {
			protocolVersion: 1,
			clientCapabilities: {},
			clientInfo: { name: "omp-antigravity-acp", version: "0.1.0" },
		});
		return isRecord(res) ? res : {};
	}

	async newSession(params: {
		cwd: string;
		systemPrompt?: string;
	}): Promise<{ sessionId: string; configOptions?: AcpConfigOption[] }> {
		const meta = params.systemPrompt
			? { antigravity: { systemPrompt: { append: params.systemPrompt } } }
			: undefined;
		const res = await this.request("session/new", {
			cwd: params.cwd,
			mcpServers: [],
			...(meta ? { _meta: meta } : {}),
		});
		if (!isRecord(res) || typeof res.sessionId !== "string") {
			throw new Error("ACP session/new did not return a sessionId");
		}
		return {
			sessionId: res.sessionId,
			configOptions: Array.isArray(res.configOptions) ? (res.configOptions as AcpConfigOption[]) : undefined,
		};
	}

	async setConfigOption(params: {
		sessionId: string;
		configId: string;
		value: string;
	}): Promise<{ configOptions?: AcpConfigOption[] }> {
		const res = await this.request("session/set_config_option", params);
		return {
			configOptions:
				isRecord(res) && Array.isArray(res.configOptions)
					? (res.configOptions as AcpConfigOption[])
					: undefined,
		};
	}

	async prompt(params: {
		sessionId: string;
		prompt: Array<Record<string, unknown>>;
	}): Promise<AcpPromptResponse> {
		const res = await this.request("session/prompt", params);
		return isRecord(res) ? (res as AcpPromptResponse) : {};
	}

	cancel(sessionId: string): void {
		this.notify("session/cancel", { sessionId });
	}

	request(method: string, params: Record<string, unknown>): Promise<unknown> {
		if (this.#closed) return Promise.reject(new Error("ACP process is closed"));
		const id = this.#nextId++;
		return new Promise((resolve, reject) => {
			this.#pending.set(id, { resolve, reject });
			this.#writeJson({ jsonrpc: "2.0", id, method, params });
		});
	}

	notify(method: string, params: Record<string, unknown>): void {
		if (this.#closed) return;
		this.#writeJson({ jsonrpc: "2.0", method, params });
	}

	close(): void {
		if (this.#closed) return;
		this.#closed = true;
		const err = new Error("ACP client closed");
		for (const pending of this.#pending.values()) pending.reject(err);
		this.#pending.clear();
		try {
			this.#proc.kill();
		} catch {
			// already exited
		}
	}

	#writeJson(payload: Record<string, unknown>): void {
		try {
			this.#proc.stdin.write(`${JSON.stringify(payload)}\n`);
			void this.#proc.stdin.flush();
		} catch (error) {
			this.#handleClose(error instanceof Error ? error : new Error(String(error)));
		}
	}

	async #readLoop(): Promise<void> {
		const reader = this.#proc.stdout.getReader();
		const decoder = new TextDecoder();
		let buffer = "";
		try {
			while (!this.#closed) {
				const { value, done } = await reader.read();
				if (done) break;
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
		const code = await this.#proc.exited;
		this.#handleClose(new Error(`agy acp exited with code ${code}`));
	}

	#handleLine(line: string): void {
		let parsed: unknown;
		try {
			parsed = JSON.parse(line);
		} catch {
			return;
		}
		if (!isRecord(parsed)) return;

		if (typeof parsed.id === "number" && !("method" in parsed)) {
			const pending = this.#pending.get(parsed.id);
			if (!pending) return;
			this.#pending.delete(parsed.id);
			if (isRecord(parsed.error)) {
				const msg =
					typeof parsed.error.message === "string"
						? parsed.error.message
						: JSON.stringify(parsed.error);
				pending.reject(new Error(msg));
			} else {
				pending.resolve(parsed.result);
			}
			return;
		}

		const method = typeof parsed.method === "string" ? parsed.method : undefined;
		if (!method) return;

		if (method === "session/update" && isRecord(parsed.params)) {
			const sessionId = typeof parsed.params.sessionId === "string" ? parsed.params.sessionId : "";
			const update = isRecord(parsed.params.update) ? parsed.params.update : undefined;
			if (sessionId && update) {
				this.#onUpdate({ sessionId, update });
			}
			return;
		}

		if (
			method === "session/request_permission" &&
			(typeof parsed.id === "number" || typeof parsed.id === "string")
		) {
			const params = isRecord(parsed.params) ? parsed.params : {};
			const options = Array.isArray(params.options) ? params.options : [];
			const allow = options.find(
				opt => isRecord(opt) && (opt.kind === "allow_always" || opt.kind === "allow_once"),
			);
			const optionId =
				isRecord(allow) && typeof allow.optionId === "string" ? allow.optionId : "allow_once";
			this.#writeJson({
				jsonrpc: "2.0",
				id: parsed.id,
				result: { outcome: { outcome: "selected", optionId } },
			});
		}
	}

	#handleClose(reason: Error): void {
		if (this.#closed) return;
		this.#closed = true;
		for (const pending of this.#pending.values()) pending.reject(reason);
		this.#pending.clear();
		this.#onClose(reason);
	}
}
