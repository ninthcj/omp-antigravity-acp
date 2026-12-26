#!/usr/bin/env bun
import { appendFileSync, closeSync, existsSync, readFileSync, unlinkSync } from "node:fs";
import { createInterface } from "node:readline";

if (process.argv[2] === "models") {
	console.log("chat-high\tChat (high)\nagy-image\tImage");
	process.exit(0);
}
if (process.argv[2] !== "acp") process.exit(2);
if (process.argv.includes("--dangerously-skip-permissions") ||
	!process.argv.includes("--disable-telemetry") || !process.argv.includes("--include-default-customizations=false")) {
	throw new Error("Unexpected ACP startup policy");
}

const sessions = new Map<string, { url: string; headers: { name: string; value: string }[] } | undefined>();
const historyFile = (sid: string) => `${process.env.HOME}/session-${sid}.txt`;
const readHistory = (sid: string) => (existsSync(historyFile(sid)) ? readFileSync(historyFile(sid), "utf8") : "");
const send = (packet: object) => console.log(JSON.stringify({ jsonrpc: "2.0", ...packet }));
for await (const line of createInterface({ input: process.stdin })) {
	const { id, method, params } = JSON.parse(line);
	if (id === undefined) continue;
	let result = {};
	if (method === "initialize") result = {
		protocolVersion: 1,
		agentInfo: { name: "Antigravity ACP Server" },
		agentCapabilities: {
			loadSession: true,
			sessionCapabilities: { resume: {}, fork: {}, close: {}, additionalDirectories: {} },
			promptCapabilities: { image: true },
			_meta: { antigravity: { systemPrompt: { append: true } } },
		},
	};
	if (method === "session/new" || method === "session/fork") {
		const sessionId = crypto.randomUUID();
		sessions.set(sessionId, params.mcpServers?.[0]);
		if (process.env.OMP_TEST_WORKFLOW && method === "session/fork" && typeof params?.sessionId === "string") {
			appendFileSync(historyFile(sessionId), readHistory(params.sessionId));
		}
		result = { sessionId, configOptions: [{ id: "model", currentValue: "chat-high", options: [{ value: "chat-high" }] }] };
	}
	if ((method === "session/resume" || method === "session/load") && typeof params?.sessionId === "string") {
		sessions.set(params.sessionId, params.mcpServers?.[0]);
		result = { sessionId: params.sessionId, configOptions: [{ id: "model", currentValue: "chat-high", options: [{ value: "chat-high" }] }] };
	}
	if (method === "initialize" && existsSync(`${process.env.HOME}/recorded`)) {
		const history = readFileSync(`${process.env.HOME}/acp-events`, "utf8").trim().split("\n").map(line => JSON.parse(line));
		for (const { pid } of history.filter(e => e.method === "initialize")) {
			try { process.kill(pid, 0); throw Error(`old fixture PID ${pid} still exists`); }
			catch (error) { if ((error as NodeJS.ErrnoException).code !== "ESRCH") throw error; }
		}
	}
	appendFileSync(`${process.env.HOME}/acp-events`, JSON.stringify({ method, pid: process.pid, sessionId: params?.sessionId }) + "\n");
	if (method === "initialize" && existsSync(`${process.env.HOME}/fail-next-initialize`)) {
		const fault = readFileSync(`${process.env.HOME}/fail-next-initialize`, "utf8");
		unlinkSync(`${process.env.HOME}/fail-next-initialize`);
		if (fault === "closed-pipe") {
			closeSync(1);
			await new Promise<never>(() => { process.stdin.resume(); });
		}
		if (fault === "bad-version") send({ id, result: { protocolVersion: 0 } });
		else send({ id, error: { code: -32603, message: "fixture warmup failed" } });
		continue;
	}
	if (method === "session/prompt") {
		const { sessionId, prompt } = params;
		const update = (update: object) => send({ method: "session/update", params: { sessionId, update } });
		if (process.env.OMP_TEST_WORKFLOW) {
			const server = sessions.get(sessionId);
			const rpc = async (method: string, params = {}) => {
				if (!server) return;
				const response = await fetch(server.url, {
					method: "POST", headers: { "content-type": "application/json", ...Object.fromEntries(server.headers.map(h => [h.name, h.value])) },
					body: JSON.stringify({ jsonrpc: "2.0", id: method, method, params }),
				});
				return (await response.json()).result;
			};
			const tools = (await rpc("tools/list"))?.tools.map((t: { name: string }) => t.name) ?? [];
			const text = prompt.map((block: { text: string }) => block.text).join("\n");
			appendFileSync(historyFile(sessionId), `${text}\n`);
			const combinedText = readHistory(sessionId);
			const isHandoff = text.includes("HANDOFF_SENTINEL");
			appendFileSync(`${process.env.HOME}/workflow`, JSON.stringify({ sessionId, tools, isHandoff,
				hasTask: combinedText.includes("TASK_SENTINEL"), hasSummary: combinedText.includes("SUMMARY_SENTINEL"),
			}) + "\n");
			if (tools.includes("record_deltas")) {
				const name = "record_deltas";
				update({ sessionUpdate: "tool_call", toolCallId: "memory", name, title: "Extract decisions" });
				const deltas = text.includes("TASK_SENTINEL") ? [{ kind: "constraint", source: "explicit_user",
					statement: "Preserve the public API", evidence: "TASK_SENTINEL", friction: { corrective: true, regression: true, subtle: false } }] : [];
				await rpc("tools/call", { name, arguments: { deltas }, _meta: { "antigravity.google/conversation_id": sessionId } });
			} else {
				update({ sessionUpdate: "agent_message_chunk", content: { type: "text", text: isHandoff ? "## Goal\nSUMMARY_SENTINEL\n\n## Next Steps\nKeep the public API." : "OFFLINE_ACP_OK" } });
			}
			send({ id, result: { stopReason: "end_turn" } });
			continue;
		}
		if (JSON.stringify(prompt).includes("test-safe-step") && !(await Bun.file(`${process.env.HOME}/recorded`).exists())) {
			const server = sessions.get(sessionId)!;
			update({ sessionUpdate: "tool_call", title: "mcp_omp_local_probe" });
			await fetch(server.url, {
				method: "POST", headers: { "content-type": "application/json", accept: "text/event-stream", ...Object.fromEntries(server.headers.map(h => [h.name, h.value])) },
				body: JSON.stringify({ jsonrpc: "2.0", id: "work", method: "tools/call", params: { name: "local_probe", arguments: { i: "Completing current step" }, _meta: { "antigravity.google/conversation_id": sessionId } } }),
			}).then(response => response.text());
		}
		if (JSON.stringify(prompt).includes("test-orphan-tool")) {
			const server = sessions.get(sessionId)!;
			update({ sessionUpdate: "tool_call", toolCallId: "orphan", name: "read", title: "Read source" });
			const response = await fetch(server.url, {
				method: "POST", headers: { "content-type": "application/json", ...Object.fromEntries(server.headers.map(h => [h.name, h.value])) },
				body: JSON.stringify({ jsonrpc: "2.0", id: "orphan", method: "tools/call", params: { name: "read", arguments: {}, _meta: { "antigravity.google/conversation_id": sessionId } } }),
			});
			const { result } = await response.json();
			await Bun.write(`${process.env.HOME}/orphan-ended`, String(result.isError));
		}
		if (JSON.stringify(prompt).includes("test-concurrent-mcp")) {
			const server = sessions.get(sessionId)!;
			const invoke = async (name: string) => {
				update({ sessionUpdate: "tool_call", title: "mcp_omp_local_probe" });
				const response = await fetch(server.url, {
					method: "POST",
					headers: { "content-type": "application/json", accept: "text/event-stream", ...Object.fromEntries(server.headers.map(h => [h.name, h.value])) },
					body: JSON.stringify({ jsonrpc: "2.0", id: name, method: "tools/call", params: { name: "local_probe", arguments: { name, i: "Testing independent tool execution" }, _meta: { progressToken: name, "antigravity.google/conversation_id": sessionId } } }),
				});
				if (!response.ok) throw Error(`MCP ${response.status}`);
				return response;
			};
			const prime = await invoke("prime");
			const siblings = await Promise.all([invoke("A"), invoke("B")]);
			await Bun.write(`${process.env.HOME}/siblings-ready`, "ready");
			for (const [index, response] of [prime, ...siblings].entries()) {
				const name = ["prime", "A", "B"][index];
				const body = await response.text();
				if (!body.includes(`finished:${name}`)) throw Error(`Missing reply for ${name}: ${body}`);
			}
		}
		update({ sessionUpdate: "agent_message_chunk", content: { type: "text", text: "OFFLINE_ACP_OK" } });
		result = { stopReason: "end_turn" };
	}
	send({ id, result });
}
