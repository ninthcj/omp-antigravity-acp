import assert from "node:assert/strict";
import { mock } from "bun:test";
import { readdirSync, readFileSync, watch } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { getSharedAccountMonitor } from "../../src/account-switch.ts";

mock.module("@oh-my-pi/pi-ai", () => ({ createAssistantMessageEventStream: () => new class {
	deferred = Promise.withResolvers(); push() {} end(msg: unknown) { this.deferred.resolve(msg); } result() { return this.deferred.promise; }
} }));
mock.module("@oh-my-pi/pi-ai/providers/vision-guard", () => ({ flattenFallbackMediaBlocks: (v: unknown) => v, NON_VISION_IMAGE_PLACEHOLDER: "[image omitted]" }));
mock.module("@oh-my-pi/pi-ai/providers/assistant-stream", () => ({ createInitialAssistantMessage: () => undefined,
	finishStream: (s: { end(msg: unknown): void }, m: unknown) => s.end(m), failStream: (s: { end(msg: unknown): void }, m: unknown) => s.end(m) }));
mock.module("@oh-my-pi/pi-ai/error", () => ({ finalize: async (error: Error) => ({ id: 1, message: error.message, stopReason: "error" }) }));
mock.module("@oh-my-pi/pi-utils/shake-text", () => ({ matchesShakenText: (a: string, b: string) => a === b }));
// OMP supplies the SDK; load the entry only after installing its doubles.
const { default: register } = await import("../../index.ts");
const home = process.env.HOME!;
const dir = path.join(home, ".gemini/antigravity-cli");
await mkdir(dir, { recursive: true });
const token = path.join(dir, "antigravity-oauth-token");
const change = (id: string) => writeFile(token, JSON.stringify({token:{refresh_token:id}}));
await change("fixture-one");
const hooks = new Map<string, Function>(), notices: string[] = [];
const ready = Promise.withResolvers<void>();
let provider;
register({
	registerProvider(_id, config) { provider = config; }, registerCommand() {}, on(event, fn) { hooks.set(event, fn); },
	sendMessage({content}) { notices.push(content); },
});
const agent = {kind:"sub", id:"child", parentId:"Main"};
const model = {id:"chat", provider:"antigravity-acp", api:"omp-antigravity-acp"};
const ctx = { agent, model, isIdle: () => true, sessionManager:{getSessionId:()=>"child"} };
await hooks.get("session_start")!({}, ctx);
const messages = [{role:"user", content:"read"}], tools = [{name:"read",description:"read",parameters:{type:"object",properties:{}}}];
const step = () => provider.streamSimple(model, {messages,tools}, {sessionId:"child"}).result();
await change("fixture-two"); await getSharedAccountMonitor().probe();
const peers = path.join(home, ".gemini/.omp-acp-peers");
const check = () => {
	if (readdirSync(peers).filter(f => f.endsWith(".json")).every(f => JSON.parse(readFileSync(path.join(peers, f), "utf8")).stage === "running")) ready.resolve();
};
const watcher = watch(peers, check);
try { check(); await ready.promise; } finally { watcher.close(); }
assert.deepEqual(notices, []);
assert.equal(await Bun.file(path.join(home, "acp-events")).exists(), false);
const calls = async () => (await readFile(path.join(home,"acp-events"),"utf8")).trim().split("\n").map(s=>JSON.parse(s));
assert.equal((await step()).content[0].text,"OFFLINE_ACP_OK");
const events = await calls();
assert.equal(events.filter(e=>e.method==="initialize").length,1);
assert.equal(events.filter(e=>e.method==="session/prompt").length,1);
hooks.get("session_shutdown")!({},ctx);
