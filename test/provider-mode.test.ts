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
			mock.module("@oh-my-pi/pi-ai", () => ({ AssistantMessageEventStream: class {
				deferred = Promise.withResolvers(); push() {} end(msg) { this.deferred.resolve(msg); } result() { return this.deferred.promise; }
			} }));
			// OMP provides the SDK at runtime; install its test double before loading the extension.
			mock.module("@oh-my-pi/pi-catalog", () => ({}));
			const { default: register } = await import("./index.ts");
			for (const mode of [undefined, "full", "unknown"]) {
				if (mode === undefined) delete process.env.PI_AGY_MODE;
				else process.env.PI_AGY_MODE = mode;
				let provider, shutdown;
				register({ registerCommand: (name) => assert.equal(name, "agy-recheck"), registerProvider: (_, config) => provider = config, on: (_, fn) => shutdown = fn });
				const full = mode === "full";
				assert.equal(typeof provider.streamSimple, "function");
				for (const hook of ["usage", "webSearch", "generateImage"]) assert.equal(hook in provider, full);
				for (const rule of ["web-search", "web-search-model", "image-model"]) assert.equal(rule in provider.rules, full);
				assert.equal(provider.rules["preserves-max-output-tokens"], false);
				assert.deepEqual(provider.models.map(m => m.id), full ? ["agy-image"] : []);
				assert.deepEqual((await provider.fetchDynamicModels()).map(m => m.id), ["chat"]);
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
					assert.equal(events.filter(e=>e.method==="session/new").length, 2);
					assert.ok(events.some(e=>e.method==="session/close" && e.sessionId===child.providerPayload.conversationId));
					assert.ok(!events.some(e=>["session/resume","session/load"].includes(e.method)));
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
