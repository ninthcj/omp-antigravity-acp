import { expect, test } from "bun:test";
import { chmod, copyFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

test("registers only chat capabilities unless full mode is explicitly enabled", async () => {
	const home = await mkdtemp(path.join(tmpdir(), "agy-provider-mode-"));
	try {
		const binary = path.join(home, "agy");
		await copyFile(path.join(import.meta.dir, "fixtures/agy.ts"), binary);
		await chmod(binary, 0o700);
		const run = Bun.spawnSync([process.execPath, "--no-install", "-e", `
			import assert from "node:assert/strict";
			import { mock } from "bun:test";
			mock.module("@oh-my-pi/pi-ai", () => ({ createAssistantMessageEventStream: () => new class {
				deferred = Promise.withResolvers(); push() {} end(msg) { this.deferred.resolve(msg); } result() { return this.deferred.promise; }
			} }));
			// OMP provides the SDK at runtime; install its test double before loading the extension.
			mock.module("@oh-my-pi/pi-ai/providers/vision-guard", () => ({ flattenFallbackMediaBlocks: v => v, NON_VISION_IMAGE_PLACEHOLDER: "[image omitted]" }));
			mock.module("@oh-my-pi/pi-ai/providers/assistant-stream", () => ({ createInitialAssistantMessage: () => undefined,
				finishStream: (s,m) => s.end(m), failStream: (s,m) => s.end(m) }));
			mock.module("@oh-my-pi/pi-ai/error", () => ({ finalize: async error => ({ id: 1, message: error.message, status: error.status, stopReason: "error" }) }));
			mock.module("@oh-my-pi/pi-utils/shake-text", () => ({ matchesShakenText: (a,b) => a === b }));
			const { default: register } = await import("./index.ts");
			for (const mode of [undefined, "full", "unknown"]) {
				if (mode === undefined) delete process.env.PI_AGY_MODE;
				else process.env.PI_AGY_MODE = mode;
				let provider;
				const hooks = new Map();
				register({ registerCommand: (name) => assert.equal(name, "agy-recheck"), registerProvider: (_, config) => provider = config, on: (event, fn) => hooks.set(event, fn) });
				const shutdown = hooks.get("session_shutdown");
				const full = mode === "full";
				assert.equal(typeof provider.streamSimple, "function");
				for (const hook of ["usage", "webSearch", "generateImage"]) assert.equal(hook in provider, full);
				for (const rule of ["web-search", "web-search-model", "image-model"]) assert.equal(rule in provider.rules, full);
				assert.equal(provider.rules["preserves-max-output-tokens"], false);
				assert.deepEqual(provider.optionalRules, {
					"omit-max-output-tokens": true,
					"stops-output-at-context-window": true,
					"image-count-budget": 32,
				});
				assert.equal("side-turn-cache" in provider.optionalRules, false);
				assert.deepEqual(provider.models.map(m => m.id), full ? ["agy-image"] : []);
				assert.deepEqual((await provider.fetchDynamicModels()).map(m => m.id), ["chat"]);
				const binary = process.env.PI_AGY_PATH;
				process.env.PI_AGY_PATH = "/bin/false";
				await assert.rejects(provider.fetchDynamicModels(), /agy models exited/);
				process.env.PI_AGY_PATH = binary;
				if (mode === undefined) {
					const messages = [{role:"user", content:"hello"}];
					const tools = [{name:"read", description:"Read", parameters:{type:"object",properties:{}}}];
					const model = {id:"chat", provider:"antigravity-acp", api:"omp-antigravity-acp", cost:{input:0,output:0,cacheRead:0,cacheWrite:0}};
					const step = (sessionId, history) => provider.streamSimple(model, {messages:history,tools}, {sessionId}).result();
					const parent = await step("parent", messages);
					const child = await step("child", messages);
					assert.equal(parent.stopReason, "stop", parent.errorMessage);
					assert.equal(child.stopReason, "stop", child.errorMessage);
					shutdown({ type:"session_shutdown" }, {sessionManager:{getSessionId:()=>"child"}});
					const again = await step("parent", [...messages,parent,{role:"user",content:"continue"}]);
					assert.equal(again.stopReason, "stop", again.errorMessage);
					assert.equal(parent.providerPayload.conversationId, again.providerPayload.conversationId);
					const events=(await Bun.file(process.env.HOME+"/acp-events").text()).trim().split("\\n").map(s=>JSON.parse(s));
					assert.equal(new Set(events.map(e=>e.pid)).size, 1);
					assert.equal(events.filter(e=>e.method==="initialize").length, 1);
					assert.equal(events.filter(e=>e.method==="session/new").length, 2);
					assert.ok(events.some(e=>e.method==="session/close" && e.sessionId===child.providerPayload.conversationId));
					assert.ok(!events.some(e=>["session/resume","session/load"].includes(e.method)));
					const state = new Map();
					const named = (sessionId, messages) => provider.streamSimple(model, {messages, tools}, {sessionId, providerSessionState: state}).result();
					const main = await named("main", messages);
					const sessionHosts = state.get("omp-antigravity-acp");
					assert.equal(typeof sessionHosts?.managesServerContext, "function");
					assert.equal(sessionHosts.managesServerContext({ model, sessionId: "main" }), true);
					assert.equal(sessionHosts.managesServerContext({ model, sessionId: "unknown-session" }), false);
					assert.equal(sessionHosts.managesServerContext({ model: { ...model, api: "openai-responses" }, sessionId: "main" }), false);
					const sideId = "main:side:conversation:alpha";
					const side = await named(sideId, messages);
					for (const entry of state.values()) entry.releaseSession(sideId);
					const next = await named("main", [...messages,main,{role:"user",content:"continue"}]);
					assert.equal(next.providerPayload.conversationId, main.providerPayload.conversationId);
					const receipts = (await Bun.file(process.env.HOME+"/acp-events").text()).trim().split("\\n").map(s=>JSON.parse(s));
					assert.ok(receipts.some(e=>e.method==="session/close" && e.sessionId===side.providerPayload.conversationId));
					assert.ok(!receipts.some(e=>e.method==="session/close" && e.sessionId===main.providerPayload.conversationId));
					const ctx = { sessionManager: { getSessionId: () => "orphan" } };
					await hooks.get("session_start")({}, ctx);
					const parked = await named(undefined, [{role:"user",content:"test-orphan-tool"}]);
					assert.equal(parked.stopReason, "toolUse", parked.errorMessage);
					assert.equal(parked.providerPayload.ownerSessionId, "orphan");
					hooks.get("agent_end")({}, ctx);
					const end = await named("main", [...messages,main,{role:"user",content:"continue"},next,{role:"user",content:"done"}]);
					assert.equal(end.providerPayload.conversationId, main.providerPayload.conversationId);
					assert.equal(await Bun.file(process.env.HOME+"/orphan-ended").text(), "true");
					// Simulate OMP re-binding the extension for a child session in the same runtime:
					// a second register() creates a replacement streamSimple, which must still share
					// the module-level ConversationTailTracker so ephemeral handoff forks main after shake.
					let provider2;
					register({ registerCommand: () => {}, registerProvider: (_, config) => provider2 = config, on: () => {} });
					const trRaw = { role: "toolResult", toolCallId: "tc_rebind", toolName: "read", content: [{ type: "text", text: "raw-body" }], isError: false };
					const asstCall = { role: "assistant", content: [{ type: "toolCall", id: "tc_rebind", name: "read", arguments: {} }] };
					const mainWithTool = await named("main", [...messages, main, { role: "user", content: "continue" }, next, { role: "user", content: "done" }, end, asstCall, trRaw]);
					assert.equal(mainWithTool.stopReason, "stop", mainWithTool.errorMessage);
					const trShaken = { ...trRaw, content: [{ type: "text", text: "[shaken ~100 tokens]" }] };
					const handoff2 = await provider2.streamSimple(
						model,
						{ messages: [...messages, main, { role: "user", content: "continue" }, next, { role: "user", content: "done" }, end, asstCall, trShaken, mainWithTool, { role: "user", content: "handoff" }], tools: [] },
						{ sessionId: "main:side:handoff2", toolChoice: "none" },
					).result();
					assert.equal(handoff2.stopReason, "stop", handoff2.errorMessage);
					const afterRebindEvents = (await Bun.file(process.env.HOME+"/acp-events").text()).trim().split("\\n").map(s=>JSON.parse(s));
					assert.ok(afterRebindEvents.some(e => e.method === "session/fork" && e.sessionId === mainWithTool.providerPayload.conversationId));

					// 1) Main soft-compaction summarizer (cursorRole="fork", main sessionId + main Map, no tools) MUST NOT clobber main host OR parked toolOwners!
					const parkedMain = await named("parked-main", [{ role: "user", content: "test-orphan-tool" }]);
					assert.equal(parkedMain.stopReason, "toolUse", parkedMain.errorMessage);
					const savedMainConvId = mainWithTool.providerPayload.conversationId;
					const softSummary = await provider.streamSimple(
						model,
						{ messages: [{ role: "user", content: "<conversation>summarize</conversation>" }] },
						{ sessionId: "parked-main", providerSessionState: state, cursorRole: "fork" },
					).result();
					assert.equal(softSummary.stopReason, "stop", softSummary.errorMessage);
					assert.equal(softSummary.providerPayload, undefined);
					assert.equal(state.get("omp-antigravity-acp").get("main").conversationId, savedMainConvId);
					// Verify toolOwners.get("parked-main") survived softSummary so agent_end still abandons the parked tool!
					await Bun.write(process.env.HOME + "/orphan-ended", "reset");
					hooks.get("agent_end")({}, { sessionManager: { getSessionId: () => "parked-main" } });
					await new Promise(r => setTimeout(r, 20));
					assert.equal(await Bun.file(process.env.HOME + "/orphan-ended").text(), "true");

					// 3) Tool-less Worker subagent (no providerSessionState, parentSessionId set, tools=[]) keeps persistent conversationId across Turn 1 -> Turn 2!
					const w1 = await provider.streamSimple(
						model,
						{ messages: [{ role: "user", content: "worker turn 1" }], tools: [] },
						{ sessionId: "worker-toolless", parentSessionId: "main" },
					).result();
					assert.equal(w1.stopReason, "stop", w1.errorMessage);
					assert.ok(w1.providerPayload?.conversationId);
					const w2 = await provider.streamSimple(
						model,
						{ messages: [{ role: "user", content: "worker turn 1" }, w1, { role: "user", content: "worker turn 2" }], tools: [] },
						{ sessionId: "worker-toolless", parentSessionId: "main" },
					).result();
					assert.equal(w2.stopReason, "stop", w2.errorMessage);
					assert.equal(w2.providerPayload?.conversationId, w1.providerPayload.conversationId);

					// 2) Multi-round :side:<n> (runEphemeralTurn with readTools) retains parked host across Round 0 -> Round 1 instead of self-destructing!
					const sideToolId = "main:side:99";
					const sideR0 = await provider.streamSimple(
						model,
						{ messages: [{ role: "user", content: "test-orphan-tool" }], tools },
						{ sessionId: sideToolId, providerSessionState: state, parentSessionId: "main", cursorRole: "fork" },
					).result();
					assert.equal(sideR0.stopReason, "toolUse", sideR0.errorMessage);
					assert.equal(sideR0.providerPayload, undefined);
					assert.equal(Boolean(state.get("omp-antigravity-acp").get(sideToolId)), true);
					const sideCall = sideR0.content.find(b => b.type === "toolCall");
					const sideR1 = await provider.streamSimple(
						model,
						{
							messages: [
								{ role: "user", content: "test-orphan-tool" },
								sideR0,
								{ role: "toolResult", toolCallId: sideCall.id, toolName: "read", content: [{ type: "text", text: "ok-read" }], isError: false },
							],
							tools,
						},
						{ sessionId: sideToolId, providerSessionState: state, parentSessionId: "main", cursorRole: "fork" },
					).result();
					assert.equal(sideR1.stopReason, "stop", sideR1.errorMessage);
					assert.notEqual(await Bun.file(process.env.HOME + "/orphan-ended").text(), "true");
					await new Promise(r => setTimeout(r, 0));
					assert.equal(state.get("omp-antigravity-acp").get(sideToolId), undefined);

					for (const entry of state.values()) entry.close();

					// Worker-thread load (!isMainThread) must be a clean no-op without writing duplicate .omp-acp-peers files
					const peersDir = process.env.HOME + "/.gemini/.omp-acp-peers";
					const { readdirSync, existsSync, writeFileSync } = await import("node:fs");
					const peersBefore = existsSync(peersDir) ? readdirSync(peersDir).filter(f => f.endsWith(".json")) : [];
					const workerScript = process.env.HOME + "/worker-probe.ts";
					writeFileSync(workerScript, [
						'import { mock } from "bun:test";',
						'mock.module("@oh-my-pi/pi-ai", () => ({ createAssistantMessageEventStream: () => ({}) }));',
						'mock.module("@oh-my-pi/pi-ai/providers/vision-guard", () => ({ flattenFallbackMediaBlocks: v => v, NON_VISION_IMAGE_PLACEHOLDER: "[image omitted]" }));',
						'mock.module("@oh-my-pi/pi-ai/providers/assistant-stream", () => ({}));',
						'mock.module("@oh-my-pi/pi-ai/error", () => ({ finalize: async e => e }));',
						'mock.module("@oh-my-pi/pi-utils/shake-text", () => ({ matchesShakenText: (a, b) => a === b }));',
						'const { default: register } = await import(' + JSON.stringify(process.cwd() + "/index.ts") + ');',
						'let registered = false;',
						'register({ registerProvider() { registered = true; }, registerCommand() { registered = true; }, on() { registered = true; }, sendMessage() {} });',
						'postMessage({ registered });',
					].join("\\n"));
					const workerDone = Promise.withResolvers();
					const worker = new Worker(workerScript);
					worker.onmessage = ev => {
						try {
							assert.equal(ev.data.registered, false);
							workerDone.resolve();
						} catch (err) {
							workerDone.reject(err);
						}
					};
					worker.onerror = err => workerDone.reject(err);
					await workerDone.promise;
					worker.terminate();
					const peersAfter = existsSync(peersDir) ? readdirSync(peersDir).filter(f => f.endsWith(".json")) : [];
					assert.deepEqual(peersAfter, peersBefore);
				}
				shutdown({});
			}
			process.exit(0);
		`], { cwd: path.resolve(import.meta.dir, ".."), env: { PATH: process.env.PATH, HOME: home, PI_AGY_PATH: binary, DBUS_SESSION_BUS_ADDRESS: "unix:path=/nonexistent" }, timeout: 10000 });
		expect(run.stderr.toString()).toBe("");
		expect(run.exitCode).toBe(0);
	} finally {
		await rm(home, { recursive: true, force: true });
	}
});
