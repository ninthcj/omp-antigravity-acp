#!/usr/bin/env bun
import { appendFileSync, closeSync, existsSync, readFileSync, unlinkSync } from "node:fs";
import { createInterface } from "node:readline";

if (process.argv[2] === "models") {
	console.log("chat-high\tChat (high)\nagy-image\tImage");
	process.exit(0);
}
if (process.argv[2] !== "acp") process.exit(2);
const sessions = new Map<string, { url: string; headers: { name: string; value: string }[] }>();
const send = (packet: object) => console.log(JSON.stringify({ jsonrpc: "2.0", ...packet }));
for await (const line of createInterface({ input: process.stdin })) {
	const { id, method, params } = JSON.parse(line);
	if (id === undefined) continue;
	let result = {};
	if (method === "initialize") result = { protocolVersion: 1, agentCapabilities: {} };
	if (method === "session/new") {
		const sessionId = crypto.randomUUID();
		sessions.set(sessionId, params.mcpServers[0]);
		result = { sessionId, configOptions: [] };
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
		if (JSON.stringify(prompt).includes("test-safe-step") && !(await Bun.file(`${process.env.HOME}/recorded`).exists())) {
			const server = sessions.get(sessionId)!;
			update({ sessionUpdate: "tool_call", title: "mcp_omp_local_probe" });
			await fetch(server.url, {
				method: "POST", headers: { "content-type": "application/json", accept: "text/event-stream", ...Object.fromEntries(server.headers.map(h => [h.name, h.value])) },
				body: JSON.stringify({ jsonrpc: "2.0", id: "work", method: "tools/call", params: { name: "local_probe", arguments: { i: "Completing current step" }, _meta: { "antigravity.google/conversation_id": sessionId } } }),
			}).then(response => response.text());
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
