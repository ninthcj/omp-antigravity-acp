import type { Socket, TCPSocketListener } from "bun";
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
	args: unknown,
	conversationId?: string,
) => Promise<McpToolOutput>;

interface ConnectionState {
	buffer: string;
	decoder: TextDecoder;
	closed: boolean;
	ended: PromiseWithResolvers<void>;
	requests: Set<string | number>;
	writeQueue: Uint8Array[];
}

const PROTOCOL_VERSION = "2025-06-18";
const MAX_FRAME_BYTES = 32 * 1024 * 1024;
const MAX_QUEUED_WRITE_BYTES = 64 * 1024 * 1024;
const textEncoder = new TextEncoder();

function flushWriteQueue(socket: Socket<ConnectionState>): void {
	const state = socket.data;
	while (!state.closed && state.writeQueue.length > 0) {
		const head = state.writeQueue[0]!;
		let written: number;
		try {
			written = socket.write(head);
		} catch {
			state.closed = true;
			state.writeQueue.length = 0;
			socket.terminate();
			return;
		}
		if (written >= head.byteLength) {
			state.writeQueue.shift();
		} else {
			if (written > 0) {
				state.writeQueue[0] = head.subarray(written);
			}
			// Wait for Bun's `drain` callback before writing remaining bytes.
			return;
		}
	}
}

function sendJson(socket: Socket<ConnectionState>, payload: Record<string, unknown>): void {
	const state = socket.data;
	if (state.closed) return;
	const encoded = textEncoder.encode(`${JSON.stringify(payload)}\n`);
	let queuedBytes = encoded.byteLength;
	for (const chunk of state.writeQueue) queuedBytes += chunk.byteLength;
	if (queuedBytes > MAX_QUEUED_WRITE_BYTES) {
		state.closed = true;
		state.writeQueue.length = 0;
		socket.terminate();
		return;
	}
	state.writeQueue.push(encoded);
	if (state.writeQueue.length === 1) {
		flushWriteQueue(socket);
	}
}

/**
 * Loopback NDJSON MCP server for `agy acp --ide-mcp-port`.
 *
 * Hard invariants:
 * - Single active loopback client (rejects stray connections once bound).
 * - Full socket backpressure queue (`write` partial-return + `drain` continuation) so large
 *   tool schemas or tool outputs are never silently truncated on TCP backpressure.
 * - Rejects duplicate in-flight request IDs (`-32600`) and unknown methods (`-32601`).
 * - Extracts `params._meta["antigravity.google/conversation_id"]` for host correlation.
 * - Propagates unexpected socket disconnect via `onDisconnect`.
 */
export class McpBridge {
	readonly port: number;
	readonly #server: TCPSocketListener<ConnectionState>;
	readonly #sockets = new Set<Socket<ConnectionState>>();
	#closed = false;

	constructor(
		tools: readonly McpToolDefinition[],
		onCall: McpCallHandler,
		onDisconnect?: () => void,
	) {
		const byName = new Map(tools.map(t => [t.name, t]));
		if (byName.size !== tools.length) {
			throw new Error("Duplicate Antigravity CLI tool name");
		}
		this.#server = Bun.listen<ConnectionState>({
			hostname: "127.0.0.1",
			port: 0,
			socket: {
				open: socket => {
					socket.data = {
						buffer: "",
						decoder: new TextDecoder(),
						closed: false,
						ended: Promise.withResolvers<void>(),
						requests: new Set(),
						writeQueue: [],
					};
					if (this.#closed || this.#sockets.size > 0) {
						socket.data.closed = true;
						socket.data.ended.resolve();
						socket.terminate();
						return;
					}
					this.#sockets.add(socket);
				},
				data: (socket, chunk) => {
					if (socket.data.closed) return;
					socket.data.buffer += socket.data.decoder.decode(chunk, { stream: true });
					if (socket.data.buffer.length > MAX_FRAME_BYTES) {
						socket.data.closed = true;
						socket.data.writeQueue.length = 0;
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
						if (line) handleLine(socket, line, tools, byName, onCall);
					}
				},
				drain: socket => {
					flushWriteQueue(socket);
				},
				close: socket => {
					socket.data.closed = true;
					socket.data.writeQueue.length = 0;
					socket.data.ended.resolve();
					const owned = this.#sockets.delete(socket);
					if (owned && !this.#closed) onDisconnect?.();
				},
				error: socket => {
					socket.data.closed = true;
					socket.data.writeQueue.length = 0;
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
			socket.data.writeQueue.length = 0;
			socket.data.ended.resolve();
			socket.terminate();
		}
		this.#sockets.clear();
		this.#server.stop(true);
	}
}

function handleLine(
	socket: Socket<ConnectionState>,
	line: string,
	tools: readonly McpToolDefinition[],
	byName: Map<string, McpToolDefinition>,
	onCall: McpCallHandler,
): void {
	let parsed: unknown;
	try {
		parsed = JSON.parse(line);
	} catch {
		return;
	}
	if (!isPlainObject(parsed) || parsed.jsonrpc !== "2.0") return;

	const id = parsed.id;
	if (typeof id !== "string" && !(typeof id === "number" && Number.isSafeInteger(id))) {
		// JSON-RPC notification (e.g. notifications/initialized) — no response required.
		return;
	}

	const reply = (body: Record<string, unknown>) => {
		sendJson(socket, { jsonrpc: "2.0", id, ...body });
	};

	const params = isPlainObject(parsed.params) ? parsed.params : {};
	switch (parsed.method) {
		case "initialize":
			reply({
				result: {
					protocolVersion:
						typeof params.protocolVersion === "string"
							? params.protocolVersion
							: PROTOCOL_VERSION,
					capabilities: { tools: {} },
					serverInfo: { name: "omp-antigravity-acp", version: "0.2.0" },
				},
			});
			return;
		case "ping":
			reply({ result: {} });
			return;
		case "tools/list":
			reply({ result: { tools } });
			return;
		case "tools/call": {
			const name = typeof params.name === "string" ? params.name : undefined;
			const tool = name ? byName.get(name) : undefined;
			if (!tool) {
				reply({
					error: {
						code: -32602,
						message: name ? `Unknown tool: ${name.slice(0, 128)}` : "Unknown tool",
					},
				});
				return;
			}
			if (socket.data.requests.has(id)) {
				reply({ error: { code: -32600, message: "Duplicate request id" } });
				return;
			}
			const meta = isPlainObject(params._meta) ? params._meta : {};
			const conversationId = meta["antigravity.google/conversation_id"];
			if (conversationId !== undefined && typeof conversationId !== "string") {
				reply({ error: { code: -32602, message: "Invalid conversation id" } });
				return;
			}
			const args = params.arguments === undefined ? {} : params.arguments;
			socket.data.requests.add(id);
			Promise.race([
				Promise.resolve().then(() => onCall(tool.name, args, conversationId)),
				socket.data.ended.promise.then(() => undefined),
			])
				.then(
					output => {
						if (!output) return;
						reply({
							result: {
								content: output.content,
								...(output.isError ? { isError: true } : {}),
							},
						});
					},
					error => {
						const msg = error instanceof Error ? error.message : String(error);
						reply({
							result: {
								content: [{ type: "text", text: msg || "Tool transport failed" }],
								isError: true,
							},
						});
					},
				)
				.finally(() => {
					socket.data.requests.delete(id);
				});
			return;
		}
		default:
			reply({ error: { code: -32601, message: `Method not found: ${String(parsed.method ?? "")}` } });
	}
}
