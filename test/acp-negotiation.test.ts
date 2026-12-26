import { expect, test } from "bun:test";
import { AcpClient, type AcpSessionUpdate, SessionUnavailableError } from "../src/acp-client.ts";

const session = { sessionId: "existing", cwd: "/project" };
const image = { sessionId: session.sessionId, prompt: [{ type: "image" as const, mimeType: "image/png", data: "AA==" }] };
const resumable = { loadSession: true, sessionCapabilities: { resume: {} } };

function peer(
	agentCapabilities: Record<string, unknown>,
	resumeError?: { code: number; message: string; data?: unknown },
	options?: ConstructorParameters<typeof AcpClient>[3],
	forkError?: { code: number; message: string; data?: unknown },
) {
	const handshake = { protocolVersion: 1, agentInfo: { name: "Antigravity ACP Server" }, agentCapabilities };
	const calls: Array<{ method: string; params: Record<string, unknown> }> = [];
	const exited = Promise.withResolvers<number>();
	let output!: ReadableStreamDefaultController<Uint8Array>;
	const proc = {
		stdout: new ReadableStream<Uint8Array>({ start(controller) { output = controller; } }),
		exited: exited.promise,
		stdin: {
			write(frame: Uint8Array) {
				const line = new TextDecoder().decode(frame);
				const { id, method, params } = JSON.parse(line);
				calls.push({ method, params });
				const result = method === "initialize" ? handshake
					: method === "session/new" || method === "session/fork" ? { sessionId: "created" } : {};
				const hasJetbrainsFork =
					method === "session/fork" &&
					Boolean((params as { _meta?: { jetbrains?: unknown } })?._meta?.jetbrains);
				const reply =
					method === "session/resume" && resumeError
						? { error: resumeError }
						: hasJetbrainsFork && forkError
							? { error: forkError }
							: { result };
				output.enqueue(new TextEncoder().encode(`${JSON.stringify({ jsonrpc: "2.0", id, ...reply })}\n`));
				return line.length;
			},
			flush() {},
		},
	};
	const updates: AcpSessionUpdate[] = [];
	const client = new AcpClient(proc as unknown as ConstructorParameters<typeof AcpClient>[0], event => updates.push(event), () => {}, options);
	return {
		client, handshake, calls, updates,
		update(update: AcpSessionUpdate["update"]) {
			const params = { sessionId: session.sessionId, update };
			output.enqueue(new TextEncoder().encode(`${JSON.stringify({ jsonrpc: "2.0", method: "session/update", params })}\n`));
		},
		methods: () => calls.map(call => call.method),
		[Symbol.dispose]() {
			output.close();
			exited.resolve(0);
		},
	};
}

test("audio requires explicit ACP support and is preserved on the wire", async () => {
	const request = { sessionId: "s", prompt: [{ type: "audio", data: "AA==", mimeType: "audio/wav" }] };
	using denied = peer({ promptCapabilities: { image: true } });
	await denied.client.initialize();
	await expect(denied.client.prompt(request)).rejects.toThrow("audio");
	expect(denied.methods()).toEqual(["initialize"]);
	using allowed = peer({ promptCapabilities: { audio: true } });
	await allowed.client.initialize();
	await allowed.client.prompt(request);
	expect(allowed.calls[1]?.params).toEqual(request);
});

test("concurrent and subsequent initialize calls share one raw handshake", async () => {
	using p = peer({ ...resumable, extension: { version: 2 } });
	const results = await Promise.all([p.client.initialize(), p.client.initialize()]);
	expect([...results, await p.client.initialize()]).toEqual([p.handshake, p.handshake, p.handshake]);
	expect(p.methods()).toEqual(["initialize"]);
});

test("only opted-in consumers advertise session capabilities; live updates retain their type, ID and patch fields", async () => {
	using isolated = peer({});
	await isolated.client.initialize();
	expect(isolated.calls[0].params.clientCapabilities).not.toHaveProperty("session");
	using p = peer({}, undefined, { sessionUpdates: { compaction: true, notices: true } });
	await p.client.initialize();
	expect(p.calls[0].params.clientCapabilities).toEqual({
		fs: { readTextFile: false, writeTextFile: false }, terminal: false,
		session: { compaction: {}, notices: {} },
	});
	const updates = [
		{ sessionUpdate: "compaction_update", compactionId: "c1", status: "in_progress" },
		{ sessionUpdate: "compaction_summary_chunk", compactionId: "c1", content: { type: "text", text: "private summary" } },
		{ sessionUpdate: "notice", severity: "warning", title: "warning", description: "not assistant text" },
		{ sessionUpdate: "compaction_update", compactionId: "c1", status: "completed", summary: null },
	];
	for (const update of updates) p.update(update);
	await p.client.prompt({ sessionId: session.sessionId, prompt: [{ type: "text", text: "next" }] });
	expect(p.updates).toEqual(updates.map(update => ({ sessionId: session.sessionId, update })));
	expect(p.methods()).toEqual(["initialize", "session/prompt"]);
});

test("unsupported operations fail locally, close is a no-op, and sessionCapabilities.load alone is insufficient", async () => {
	using p = peer({ sessionCapabilities: { load: {} } });
	await p.client.initialize();
	await expect(p.client.resumeSession(session)).rejects.toThrow(/resume|load/i);
	await expect(p.client.loadSession(session)).rejects.toThrow(/load/i);
	await expect(p.client.forkSession(session)).rejects.toThrow(/fork/i);
	await p.client.closeSession(session);
	expect(p.methods()).toEqual(["initialize"]);
});

test("load-only agents receive load directly, without a resume probe", async () => {
	using p = peer({ loadSession: true });
	await p.client.initialize();
	expect((await p.client.resumeSession(session)).sessionId).toBe(session.sessionId);
	expect(p.methods()).toEqual(["initialize", "session/load"]);
	expect(p.calls[1].params).toEqual({ ...session, mcpServers: [] });
});

test("method not found demotes resume for this connection only", async () => {
	using p = peer(resumable, { code: -32601, message: "Method not found" });
	await p.client.initialize();
	await p.client.resumeSession(session);
	await p.client.resumeSession({ ...session, sessionId: "other" });
	expect(p.methods()).toEqual(["initialize", "session/resume", "session/load", "session/load"]);
	using next = peer(resumable);
	await next.client.initialize();
	await next.client.resumeSession(session);
	expect(next.methods()).toEqual(["initialize", "session/resume"]);
});

test("a missing resume method never authorizes an unadvertised load", async () => {
	using p = peer({ sessionCapabilities: { resume: {} } }, { code: -32601, message: "Method not found" });
	await p.client.initialize();
	await expect(p.client.resumeSession(session)).rejects.toThrow();
	expect(p.methods()).toEqual(["initialize", "session/resume"]);
});

for (const code of [429, -32000]) {
	test(`resume error ${code} propagates without a speculative load or demotion`, async () => {
		const error = { code, message: "Request failed", data: { reason: "busy" } };
		using p = peer(resumable, error);
		await p.client.initialize();
		for (let i = 0; i < 2; i++) await expect(p.client.resumeSession(session)).rejects.toMatchObject(error);
		expect(p.methods()).toEqual(["initialize", "session/resume", "session/resume"]);
	});
}

test("required prompt and workspace features cannot be silently dropped or sent unadvertised", async () => {
	using p = peer({ _meta: { antigravity: { systemPrompt: { append: false } } }, promptCapabilities: { image: false } });
	await p.client.initialize();
	await expect(p.client.newSession({ cwd: session.cwd, systemPrompt: "required" })).rejects.toThrow(/system.?prompt|append/i);
	await expect(p.client.newSession({ cwd: session.cwd, additionalDirectories: ["/lib"] })).rejects.toThrow(/director/i);
	await expect(p.client.prompt(image)).rejects.toThrow(/image/i);
	await p.client.newSession({ cwd: session.cwd, systemPrompt: "", additionalDirectories: [] });
	expect(p.methods()).toEqual(["initialize", "session/new"]);
	expect(p.calls[1].params).toEqual({ cwd: session.cwd, mcpServers: [] });
});

for (const legacy of [false, true]) {
	test(`standard append is sent once on each advertised lifecycle method (legacy: ${legacy})`, async () => {
		using p = peer({
			loadSession: true,
			sessionCapabilities: { resume: {}, fork: {}, systemPrompt: legacy ? { mode: { override: {} } } : {} },
			...(legacy ? { _meta: { antigravity: { systemPrompt: { append: true } } } } : {}),
		});
		await p.client.initialize();
		const systemPrompt = "Keep this\nverbatim.\n";
		const existing = { ...session, systemPrompt };
		await p.client.newSession({ cwd: session.cwd, systemPrompt });
		await p.client.resumeSession(existing);
		await p.client.loadSession(existing);
		await p.client.forkSession(existing);
		const params = {
			cwd: session.cwd, mcpServers: [],
			systemPrompt: { mode: "append", content: [{ type: "text", text: systemPrompt }] },
		};
		expect(p.calls.slice(1)).toEqual([
			{ method: "session/new", params },
			...["session/resume", "session/load", "session/fork"].map(method => ({ method, params: { ...params, sessionId: session.sessionId } })),
		]);
	});
}

test("fork without a negotiated append channel is unavailable rather than silently losing instructions", async () => {
	using p = peer({ sessionCapabilities: { fork: {}, systemPrompt: null } });
	await p.client.initialize();
	await expect(p.client.forkSession({ ...session, systemPrompt: "required" })).rejects.toBeInstanceOf(SessionUnavailableError);
	expect(p.methods()).toEqual(["initialize"]);
	await p.client.forkSession(session);
	expect(p.calls[1]).toEqual({ method: "session/fork", params: { ...session, mcpServers: [] } });
});

test("the agy workspace bridge does not override an explicit HTTP MCP denial", async () => {
	using p = peer({ mcpCapabilities: { http: false }, sessionCapabilities: { additionalDirectories: {} } });
	await p.client.initialize();
	await expect(p.client.newSession({
		cwd: session.cwd,
		mcpServers: [{ type: "http", name: "omp", url: "http://localhost/mcp", headers: [] }],
	})).rejects.toThrow("HTTP MCP");
	expect(p.methods()).toEqual(["initialize"]);
});

test("advertised session methods preserve append metadata, HTTP MCP, workspace roots and images", async () => {
	using p = peer({
		loadSession: true,
		sessionCapabilities: { resume: {}, fork: {}, close: {}, additionalDirectories: {} },
		promptCapabilities: { image: true },
		mcpCapabilities: { http: true },
		_meta: { antigravity: { systemPrompt: { append: true } } },
	});
	await p.client.initialize();
	const workspace = {
		cwd: session.cwd,
		additionalDirectories: ["/lib"],
		mcpServers: [{ type: "http" as const, name: "omp", url: "http://localhost/mcp", headers: [] }],
	};
	const systemPrompt = "Keep this\nverbatim.\n";
	const params = {
		...workspace,
		_meta: {
			antigravity: {
				systemPrompt: { append: systemPrompt },
				eagerMcpServers: ["omp"],
			},
		},
	};
	await p.client.newSession({ ...workspace, systemPrompt });
	const existing = { ...workspace, sessionId: session.sessionId, systemPrompt };
	await p.client.resumeSession(existing);
	await p.client.loadSession(existing);
	await p.client.forkSession(existing);
	await p.client.prompt(image);
	await p.client.closeSession({ sessionId: session.sessionId });
	expect(p.calls.slice(1)).toEqual([
		{ method: "session/new", params },
		...["session/resume", "session/load", "session/fork"].map(method => ({ method, params: { ...params, sessionId: session.sessionId } })),
		{ method: "session/prompt", params: image },
		{ method: "session/close", params: { sessionId: session.sessionId } },
	]);
});

test("forkSession forwards _meta.jetbrains.air.fork alongside antigravity _meta and converts -32602 without disabling tail fork", async () => {
	using p = peer(
		{
			sessionCapabilities: { fork: {}, additionalDirectories: {} },
			mcpCapabilities: { http: true },
			_meta: { antigravity: { systemPrompt: { append: true } } },
		},
		undefined,
		undefined,
		{ code: -32602, message: "invalid_argument: conversation has no step 999 to fork at" },
	);
	await p.client.initialize();
	const mcpServers = [{ type: "http" as const, name: "omp", url: "http://localhost/mcp", headers: [] }];
	await expect(
		p.client.forkSession({
			...session,
			mcpServers,
			systemPrompt: "Sys",
			forkMessageId: "step-999",
		}),
	).rejects.toBeInstanceOf(SessionUnavailableError);
	expect(p.calls[1]).toEqual({
		method: "session/fork",
		params: {
			...session,
			mcpServers,
			_meta: {
				antigravity: {
					systemPrompt: { append: "Sys" },
					eagerMcpServers: ["omp"],
				},
				jetbrains: {
					air: {
						fork: { messageId: "step-999" },
					},
				},
			},
		},
	});
	// Tail fork remains usable after a rejected historical forkMessageId.
	const tailFork = await p.client.forkSession({ ...session, mcpServers });
	expect(tailFork.sessionId).toBe("created");
});
