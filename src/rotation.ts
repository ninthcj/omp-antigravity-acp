import { randomUUID } from "node:crypto";
import type { FSWatcher } from "node:fs";
import { mkdirSync, readFileSync, readdirSync, renameSync, rmSync, watch, writeFileSync } from "node:fs";
import path from "node:path";
import type { AgyAccountFingerprint, AgyAccountMonitor } from "./account-switch.ts";
import { sha256Hex } from "./utils.ts";

export const PAUSE_NOTICE = "当前步骤收尾后暂停";
export const REVIEW_NOTICE = "请检查当前任务进度，按需要继续、复用或新建子代理。";
type Stage = "running" | "draining" | "drained" | "closed" | "checked" | "attempted" | "failed";
interface Peer { pid: number; account: string; stage: Stage; attempt: string }

/** Atomic per-runtime acknowledgements. Files contain no tokens, email, prompts or session history. */
class RotationPeers {
	readonly name = `${process.pid}-${randomUUID()}.json`;
	constructor(readonly dir: string) {}
	attempt = "";
	publish(account: string, stage: Stage) {
		mkdirSync(this.dir, { recursive: true, mode: 0o700 });
		const file = path.join(this.dir, this.name);
		writeFileSync(file + ".tmp", JSON.stringify({ pid: process.pid, account: sha256Hex(account), stage, attempt: this.attempt }), { mode: 0o600 });
		renameSync(file + ".tmp", file);
	}
	remove() { rmSync(path.join(this.dir, this.name), { force: true }); }
	needsBarrier(account: string): boolean {
		const target = sha256Hex(account);
		return this.members().some(peer => peer.account !== target || peer.stage !== "running");
	}
	private members(): Peer[] {
		const peers: Peer[] = [];
		for (const name of readdirSync(this.dir)) {
			if (!name.endsWith(".json") || name === this.name) continue;
			try {
				const peer = JSON.parse(readFileSync(path.join(this.dir, name), "utf8")) as Peer;
				process.kill(peer.pid, 0);
				peers.push(peer);
			} catch (error) {
				if (!["ENOENT", "ESRCH"].includes((error as NodeJS.ErrnoException).code ?? "")) throw error;
			}
		}
		return peers;
	}
	async wait(account: string, allowed: Stage[], signal: AbortSignal) {
		const target = sha256Hex(account);
		const gate = Promise.withResolvers<void>();
		const inspect = () => {
			try {
				const peers = this.members();
				if (peers.some(peer => peer.stage === "failed" && peer.account === target && peer.attempt === this.attempt)) {
					throw Error("Another provider runtime could not confirm readiness");
				}
				if (peers.some(peer => peer.account !== target || !allowed.includes(peer.stage))) return;
				gate.resolve();
			} catch (e) { gate.reject(e); }
		};
		const watcher = watch(this.dir, inspect);
		watcher.on("error", gate.reject);
		const abort = () => gate.reject(signal.reason);
		signal.addEventListener("abort", abort, { once: true });
		try { signal.throwIfAborted(); inspect(); await gate.promise; }
		finally { watcher.close(); signal.removeEventListener("abort", abort); }
	}
}

export class StepRotation {
	readonly #peers: RotationPeers;
	readonly #pendingTools = new Map<string, Set<string>>();
	#active = 0;
	#idle = Promise.withResolvers<void>();
	#target?: AgyAccountFingerprint;
	#controller?: AbortController;
	#unsubscribe?: () => void;
	#registered = false;
	#retryWatch?: FSWatcher;
	#disposed = false;
	#work: Promise<void> = Promise.resolve();
	stage: Stage = "running";
	fingerprint?: AgyAccountFingerprint;
	constructor(dir: string, readonly monitor: AgyAccountMonitor, readonly hooks: {
		pause: () => void; close: () => Promise<void>; checkClosed?: () => Promise<void>; initialize: (signal: AbortSignal) => Promise<void>;
		review: () => void; failed: (error: unknown) => void;
	}) { this.#peers = new RotationPeers(dir); }
	async connect() {
		if (this.#disposed) throw Error("Provider runtime closed");
		if (this.#registered && this.fingerprint) return;
		this.#unsubscribe ??= this.monitor.subscribe(fp => this.#switch(fp));
		const fp = await this.monitor.probeIfStale();
		if (this.#disposed) throw Error("Provider runtime closed");
		const firstIdentity = fp && !this.fingerprint && !this.#target;
		if (firstIdentity) this.fingerprint = fp;
		if (!this.#registered || firstIdentity) {
			const account = this.fingerprint?.id ?? "";
			this.#peers.publish(account, "running");
			this.#registered = true;
			if (fp && this.#peers.needsBarrier(account)) this.#switch(fp);
		}
	}
	enter(): boolean {
		if (this.stage !== "running" || this.#disposed) return false;
		this.#active++;
		return true;
	}
	leave(session?: string, tools?: readonly string[]) {
		if (tools?.length && session) this.#pendingTools.set(session, new Set(tools));
		this.#active--;
		this.#signalIdle();
	}
	recorded(session: string, results: readonly { toolCallId: string }[]) {
		const pending = this.#pendingTools.get(session);
		if (!pending) return;
		for (const result of results) pending.delete(result.toolCallId);
		if (!pending.size) this.settled(session);
	}
	settled(session: string) { this.#pendingTools.delete(session); this.#signalIdle(); }
	#signalIdle() { if (!this.#active && !this.#pendingTools.size) this.#idle.resolve(); }
	#switch(fp: AgyAccountFingerprint) {
		if (this.#disposed || !this.#registered || (this.#target?.id === fp.id && this.stage !== "failed")) return;
		this.#controller?.abort();
		this.#retryWatch?.close();
		this.#idle.resolve();
		const controller = new AbortController();
		this.#controller = controller;
		this.#target = fp;
		const publish = (stage: Stage) => {
			controller.signal.throwIfAborted(); this.stage = stage; this.#peers.publish(fp.id, stage);
		};
		publish("draining");
		const idle = this.#idle = Promise.withResolvers<void>();
		try { this.hooks.pause(); } catch { /* Delivery can race with session shutdown. */ }
		this.#signalIdle();
		this.#work = this.#work.then(async () => {
			try {
				await idle.promise;
				publish("drained");
				await this.#peers.wait(fp.id, ["drained", "closed", "checked", "attempted", "running"], controller.signal);
				await this.hooks.close();
				publish("closed");
				await this.#peers.wait(fp.id, ["closed", "checked", "attempted", "running"], controller.signal);
				await this.hooks.checkClosed?.();
				publish("checked");
				await this.#peers.wait(fp.id, ["checked", "attempted", "running"], controller.signal);
				this.fingerprint = fp;
				await this.hooks.initialize(controller.signal);
				if ((await this.monitor.probe())?.id !== fp.id) throw Error("Cannot confirm current credentials after ACP restart");
				publish("attempted");
				await this.#peers.wait(fp.id, ["attempted", "running"], controller.signal);
				publish("running");
				await this.#peers.wait(fp.id, ["running"], controller.signal);
				this.#target = undefined;
				this.hooks.review();
			} catch (e) {
				if (controller.signal.aborted) return;
				this.#retryWatch = watch(this.#peers.dir, { persistent: false }, (_event, name) => {
					if (name === "retry" && this.stage === "failed") {
						this.#peers.attempt = readFileSync(path.join(this.#peers.dir, "retry"), "utf8");
						this.#switch(fp);
					}
				});
				publish("failed"); this.hooks.failed(e);
			}
		});
	}
	retry() {
		if (this.stage !== "failed") return;
		writeFileSync(path.join(this.#peers.dir, "retry"), randomUUID(), { mode: 0o600 });
	}
	dispose() {
		this.#disposed = true;
		this.#retryWatch?.close();
		this.#unsubscribe?.(); this.#controller?.abort(); this.#idle.resolve();
		if (this.#registered) this.#peers.remove();
	}
}
