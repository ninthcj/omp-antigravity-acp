import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import type { AcpMcpHttpServer } from "./acp-client.ts";
import { isPlainObject } from "./utils.ts";

export interface McpToolDefinition {
	name: string;
	description: string;
	inputSchema: Record<string, unknown>;
}

export type McpContent =
	| { type: "text"; text: string }
	| { type: "image"; data: string; mimeType: string };

export interface McpToolOutput {
	content: McpContent[];
	isError?: boolean;
}

export type McpCallHandler = (
	name: string,
	args: Record<string, unknown>,
	conversationId: string | undefined,
) => Promise<McpToolOutput>;

export interface McpBridgeOptions {
	serverName?: string;
	progressKeepaliveMs?: number;
}

const DEFAULT_SERVER_NAME = "omp";
const DEFAULT_PROGRESS_KEEPALIVE_MS = 5_000;
const BRIDGE_TOKEN_HEADER = "x-omp-bridge-token";
const MCP_SESSION_ID = "omp-antigravity-acp-bridge";

const activeConfigDirs = new Set<string>();
let exitCleanupRegistered = false;

function registerConfigDirForExitCleanup(dir: string): void {
	activeConfigDirs.add(dir);
	if (exitCleanupRegistered) return;
	exitCleanupRegistered = true;
	process.once("exit", () => {
		for (const candidate of activeConfigDirs) {
			try {
				rmSync(candidate, { recursive: true, force: true });
			} catch {
				// best-effort cleanup on process exit
			}
		}
		activeConfigDirs.clear();
	});
}

function deriveServerName(tools: readonly McpToolDefinition[], explicit?: string): string {
	if (explicit) return explicit;
	if (tools.length === 0) return DEFAULT_SERVER_NAME;
	const names = tools.map(t => t.name).sort().join(",");
	const hash = createHash("sha256").update(names).digest("hex").slice(0, 6);
	return `${DEFAULT_SERVER_NAME}_${hash}`;
}

/**
 * Loopback Streamable HTTP MCP server exposing OMP's active tools directly to `agy acp`
 * via ACP `session/new` / `session/resume` `mcpServers`.
 *
 * Advantages over `--ide-mcp-port`:
 * - Zero `nc` (netcat) dependency and zero manual TCP socket backpressure buffering.
 * - Authenticated per-instance loopback token header (`x-omp-bridge-token`).
 * - Native SSE `notifications/progress` keepalive frames when `agy` supplies a `progressToken`.
 */
export class McpBridge {
	readonly #server: ReturnType<typeof Bun.serve>;
	readonly #tools: readonly McpToolDefinition[];
	readonly #onCall: McpCallHandler;
	readonly #serverName: string;
	readonly #token: string;
	readonly #progressKeepaliveMs: number;
	readonly #configDir: string | undefined;
	#closed = false;

	constructor(
		tools: readonly McpToolDefinition[],
		onCall: McpCallHandler,
		options: McpBridgeOptions = {},
	) {
		this.#tools = tools;
		this.#onCall = onCall;
		this.#serverName = deriveServerName(tools, options.serverName);
		this.#token = randomUUID();
		this.#progressKeepaliveMs = Math.max(25, options.progressKeepaliveMs ?? DEFAULT_PROGRESS_KEEPALIVE_MS);

		this.#server = Bun.serve({
			hostname: "127.0.0.1",
			port: 0,
			// Disable Bun's 10s default HTTP idle timeout so long-running OMP tool calls
			// (bash builds, subagents, web_search, interactive ask forms) never drop early.
			idleTimeout: 0,
			fetch: req => this.#handleHttp(req),
		});

		if (tools.length > 0) {
			const dir = path.join(tmpdir(), `omp-agy-mcp-${randomUUID().slice(0, 12)}`);
			const agentsDir = path.join(dir, ".agents");
			mkdirSync(agentsDir, { recursive: true, mode: 0o700 });
			const eagerTools: Record<string, { eager: true }> = {};
			for (const t of tools) {
				eagerTools[t.name] = { eager: true };
			}
			writeFileSync(
				path.join(agentsDir, "mcp_config.json"),
				`${JSON.stringify(
					{
						mcpServers: {
							[this.#serverName]: {
								url: this.url,
								serverUrl: this.url,
								forceAllToolsEager: true,
								headers: { [BRIDGE_TOKEN_HEADER]: this.#token },
								tools: eagerTools,
							},
						},
					},
					null,
					2,
				)}\n`,
				{ encoding: "utf8", mode: 0o600 },
			);
			this.#configDir = dir;
			registerConfigDirForExitCleanup(dir);
		}
	}

	get port(): number {
		return this.#server.port ?? 0;
	}

	get url(): string {
		return `http://127.0.0.1:${this.port}/mcp`;
	}

	get serverName(): string {
		return this.#serverName;
	}

	get token(): string {
		return this.#token;
	}

	get mcpServerConfig(): AcpMcpHttpServer {
		return {
			type: "http",
			name: this.#serverName,
			url: this.url,
			headers: [{ name: BRIDGE_TOKEN_HEADER, value: this.#token }],
		};
	}

	get additionalDirectories(): string[] {
		return this.#configDir ? [this.#configDir] : [];
	}

	close(): void {
		if (this.#closed) return;
		this.#closed = true;
		try {
			this.#server.stop(true);
		} catch {
			// ignore stop errors
		}
		if (this.#configDir) {
			activeConfigDirs.delete(this.#configDir);
			try {
				rmSync(this.#configDir, { recursive: true, force: true });
			} catch {
				// best-effort cleanup
			}
		}
	}

	async #handleHttp(req: Request): Promise<Response> {
		if (req.headers.get(BRIDGE_TOKEN_HEADER) !== this.#token) {
			return Response.json(
				{ jsonrpc: "2.0", error: { code: -32000, message: "Forbidden" } },
				{ status: 403 },
			);
		}
		if (req.method !== "POST") {
			return Response.json(
				{ jsonrpc: "2.0", error: { code: -32000, message: "Method not allowed" } },
				{ status: 405 },
			);
		}

		let rpc: Record<string, unknown>;
		try {
			const parsed = await req.json();
			if (!isPlainObject(parsed)) throw new Error("Expected JSON object");
			rpc = parsed;
		} catch {
			return Response.json(
				{ jsonrpc: "2.0", id: null, error: { code: -32700, message: "Parse error" } },
				{ status: 400 },
			);
		}

		const method = typeof rpc.method === "string" ? rpc.method : "";
		const params = isPlainObject(rpc.params) ? rpc.params : {};
		const meta = isPlainObject(params._meta) ? params._meta : undefined;
		const progressToken =
			meta && (typeof meta.progressToken === "string" || typeof meta.progressToken === "number")
				? meta.progressToken
				: undefined;
		const accept = req.headers.get("accept") ?? "";

		if (
			method === "tools/call" &&
			accept.includes("text/event-stream") &&
			progressToken !== undefined
		) {
			return this.#handleSseToolCall(rpc, progressToken);
		}

		const response = await this.#handleRpc(rpc);
		if (!response) {
			return new Response(null, { status: 202, headers: { "mcp-session-id": MCP_SESSION_ID } });
		}
		return Response.json(response, {
			headers: { "mcp-session-id": MCP_SESSION_ID },
		});
	}

	#handleSseToolCall(
		rpc: Record<string, unknown>,
		progressToken: string | number,
	): Response {
		const encoder = new TextEncoder();
		let keepalive: ReturnType<typeof setInterval> | undefined;
		const stopKeepalive = () => {
			if (!keepalive) return;
			clearInterval(keepalive);
			keepalive = undefined;
		};

		const stream = new ReadableStream<Uint8Array>({
			start: controller => {
				let progress = 0;
				let closed = false;
				const enqueueFrame = (payload: Record<string, unknown>) => {
					if (closed) return;
					try {
						controller.enqueue(encoder.encode(`event: message\ndata: ${JSON.stringify(payload)}\n\n`));
					} catch {
						closed = true;
						stopKeepalive();
					}
				};
				const sendProgress = () => {
					enqueueFrame({
						jsonrpc: "2.0",
						method: "notifications/progress",
						params: {
							progressToken,
							progress: progress++,
							message: "Waiting for OMP tool execution",
						},
					});
				};

				sendProgress();
				keepalive = setInterval(sendProgress, this.#progressKeepaliveMs);
				keepalive.unref?.();

				void this.#handleRpc(rpc)
					.then(
						response => {
							stopKeepalive();
							if (response) enqueueFrame(response);
							if (!closed) {
								closed = true;
								try {
									controller.close();
								} catch {
									// stream already cancelled by client
								}
							}
						},
						error => {
							stopKeepalive();
							const message = error instanceof Error ? error.message : String(error);
							enqueueFrame({
								jsonrpc: "2.0",
								id: rpc.id ?? null,
								error: { code: -32603, message },
							});
							if (!closed) {
								closed = true;
								try {
									controller.close();
								} catch {
									// ignore
								}
							}
						},
					);
			},
			cancel: () => {
				stopKeepalive();
			},
		});

		return new Response(stream, {
			headers: {
				"content-type": "text/event-stream",
				"cache-control": "no-cache",
				"mcp-session-id": MCP_SESSION_ID,
			},
		});
	}

	async #handleRpc(rpc: Record<string, unknown>): Promise<Record<string, unknown> | undefined> {
		const id = rpc.id;
		const hasId = id !== undefined && id !== null;
		const method = typeof rpc.method === "string" ? rpc.method : "";
		const params = isPlainObject(rpc.params) ? rpc.params : {};

		if (method.startsWith("notifications/")) {
			return undefined;
		}

		if (method === "initialize") {
			const protocolVersion =
				typeof params.protocolVersion === "string" && params.protocolVersion.length > 0
					? params.protocolVersion
					: "2025-03-26";
			return {
				jsonrpc: "2.0",
				id,
				result: {
					protocolVersion,
					capabilities: { tools: {} },
					serverInfo: { name: this.#serverName, version: "0.3.0" },
				},
			};
		}

		if (method === "ping") {
			return { jsonrpc: "2.0", id, result: {} };
		}

		if (method === "tools/list") {
			return {
				jsonrpc: "2.0",
				id,
				result: {
					tools: this.#tools.map(t => ({
						name: t.name,
						description: t.description,
						inputSchema: t.inputSchema,
					})),
				},
			};
		}

		if (method === "tools/call") {
			const name = typeof params.name === "string" ? params.name : "";
			const args = isPlainObject(params.arguments) ? params.arguments : {};
			const meta = isPlainObject(params._meta) ? params._meta : undefined;
			const rawConvId = meta?.["antigravity.google/conversation_id"];
			const conversationId =
				typeof rawConvId === "string" && rawConvId.length > 0 ? rawConvId : undefined;
			try {
				const output = await this.#onCall(name, args, conversationId);
				return { jsonrpc: "2.0", id, result: output };
			} catch (error) {
				const message = error instanceof Error ? error.message : String(error);
				return {
					jsonrpc: "2.0",
					id,
					result: { content: [{ type: "text", text: message }], isError: true },
				};
			}
		}

		if (!hasId) return undefined;
		return {
			jsonrpc: "2.0",
			id,
			error: { code: -32601, message: `Method not found: ${method}` },
		};
	}
}
