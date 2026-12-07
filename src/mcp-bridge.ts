import type { Socket, TCPSocketListener } from "bun";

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

export type McpCallHandler = (name: string, args: unknown) => Promise<McpToolOutput>;

interface ConnectionState {
	buffer: string;
	decoder: TextDecoder;
	closed: boolean;
}

const PROTOCOL_VERSION = "2025-06-18";
const MAX_FRAME_BYTES = 32 * 1024 * 1024;

function isRecord(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === "object" && !Array.isArray(value);
}

function sendJson(socket: Socket<ConnectionState>, payload: Record<string, unknown>): void {
	if (socket.data.closed) return;
	try {
		socket.write(`${JSON.stringify(payload)}\n`);
	} catch {
		socket.data.closed = true;
	}
}

/**
 * Loopback NDJSON MCP server for `agy acp --ide-mcp-port`.
 * Exposes OMP's active tool declarations and parks `tools/call` until the host resolves them.
 */
export class McpBridge {
	readonly port: number;
	readonly #server: TCPSocketListener<ConnectionState>;
	readonly #sockets = new Set<Socket<ConnectionState>>();
	#closed = false;

	constructor(tools: readonly McpToolDefinition[], onCall: McpCallHandler, onDisconnect?: () => void) {
		const byName = new Map(tools.map(t => [t.name, t]));
		this.#server = Bun.listen<ConnectionState>({
			hostname: "127.0.0.1",
			port: 0,
			socket: {
				open: socket => {
					socket.data = { buffer: "", decoder: new TextDecoder(), closed: false };
					this.#sockets.add(socket);
				},
				data: (socket, chunk) => {
					if (socket.data.closed) return;
					socket.data.buffer += socket.data.decoder.decode(chunk, { stream: true });
					if (socket.data.buffer.length > MAX_FRAME_BYTES) {
						socket.data.closed = true;
						socket.terminate();
						return;
					}
					for (
						let nl = socket.data.buffer.indexOf("\n");
						nl >= 0;
						nl = socket.data.buffer.indexOf("\n")
					) {
						const line = socket.data.buffer.slice(0, nl).trim();
						socket.data.buffer = socket.data.buffer.slice(nl + 1);
						if (line) void handleLine(socket, line, tools, byName, onCall);
					}
				},
				close: socket => {
					socket.data.closed = true;
					const owned = this.#sockets.delete(socket);
					if (owned && !this.#closed) onDisconnect?.();
				},
				error: socket => {
					socket.data.closed = true;
					socket.terminate();
				},
			},
		});
		this.port = this.#server.port;
	}

	close(): void {
		if (this.#closed) return;
		this.#closed = true;
		for (const socket of this.#sockets) {
			socket.data.closed = true;
			socket.terminate();
		}
		this.#sockets.clear();
		this.#server.stop(true);
	}
}

async function handleLine(
	socket: Socket<ConnectionState>,
	line: string,
	tools: readonly McpToolDefinition[],
	byName: Map<string, McpToolDefinition>,
	onCall: McpCallHandler,
): Promise<void> {
	let parsed: unknown;
	try {
		parsed = JSON.parse(line);
	} catch {
		return;
	}
	if (!isRecord(parsed)) return;
	const method = typeof parsed.method === "string" ? parsed.method : undefined;
	const id = typeof parsed.id === "string" || typeof parsed.id === "number" ? parsed.id : undefined;
	if (!method || id === undefined) return;

	switch (method) {
		case "initialize":
			sendJson(socket, {
				jsonrpc: "2.0",
				id,
				result: {
					protocolVersion: PROTOCOL_VERSION,
					capabilities: { tools: {} },
					serverInfo: { name: "omp-antigravity-acp", version: "0.1.0" },
				},
			});
			return;
		case "ping":
			sendJson(socket, { jsonrpc: "2.0", id, result: {} });
			return;
		case "tools/list":
			sendJson(socket, { jsonrpc: "2.0", id, result: { tools } });
			return;
		case "tools/call": {
			const params = isRecord(parsed.params) ? parsed.params : {};
			const name = typeof params.name === "string" ? params.name : "";
			if (!name || !byName.has(name)) {
				sendJson(socket, {
					jsonrpc: "2.0",
					id,
					result: {
						content: [{ type: "text", text: `Unknown tool: ${name}` }],
						isError: true,
					},
				});
				return;
			}
			try {
				const output = await onCall(name, params.arguments ?? {});
				sendJson(socket, {
					jsonrpc: "2.0",
					id,
					result: {
						content: output.content,
						...(output.isError ? { isError: true } : {}),
					},
				});
			} catch (error) {
				const msg = error instanceof Error ? error.message : String(error);
				sendJson(socket, {
					jsonrpc: "2.0",
					id,
					result: {
						content: [{ type: "text", text: msg }],
						isError: true,
					},
				});
			}
			return;
		}
		default:
			sendJson(socket, {
				jsonrpc: "2.0",
				id,
				error: { code: -32601, message: `Method not found: ${method}` },
			});
	}
}
