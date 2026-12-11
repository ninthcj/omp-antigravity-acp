import { expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { AgyAccountMonitor } from "../src/account-switch.ts";
import { StepRotation } from "../src/rotation.ts";

function observer(identity: () => string) {
	return new AgyAccountMonitor({ disableFsWatch: true, keyringPollMs: 0, readFingerprint: async () => ({ id: identity() }) });
}

test("all workers drain and acknowledge actual exits before any handshake or review", async () => {
	const dir = await mkdtemp(path.join(tmpdir(), "agy-quiesce-"));
	let account = "old";
	const monitors = [observer(() => account), observer(() => account)];
	const exits = monitors.map(() => Promise.withResolvers<void>());
	const handshakes = monitors.map(() => Promise.withResolvers<void>());
	const closed = monitors.map(() => Promise.withResolvers<void>());
	const init = monitors.map(() => Promise.withResolvers<void>());
	const reviews = monitors.map(() => Promise.withResolvers<void>());
	const events: string[] = [];
	const peers = monitors.map((monitor, n) => new StepRotation(dir, monitor, {
		pause() { events.push(`pause${n}`); },
		async close() { events.push(`close${n}`); closed[n]!.resolve(); await exits[n]!.promise; },
		async initialize() { events.push(`init${n}`); init[n]!.resolve(); await handshakes[n]!.promise; },
		review() { events.push(`review${n}`); reviews[n]!.resolve(); }, failed: e => reviews[n]!.reject(e),
	}));
	try {
		await Promise.all(peers.map(p => p.connect()));
		expect(peers[0]!.enter()).toBe(true);
		expect(peers[1]!.enter()).toBe(true);
		peers[0]!.leave("worker", ["tool-1", "tool-2"]);
		account = "new";
		await Promise.all(monitors.map(m => m.probe()));
		peers[1]!.leave();
		expect(peers.every(p => !p.enter())).toBe(true);
		expect(events.toSorted()).toEqual(["pause0", "pause1"]);
		peers[0]!.recorded("worker", [{ toolCallId: "tool-2" }, { toolCallId: "foreign" }]);
		expect(peers[0]!.stage).toBe("draining");
		peers[0]!.recorded("worker", [{ toolCallId: "tool-1" }]);
		await Promise.all(closed.map(g => g.promise));
		exits[0]!.resolve();
		expect(events.some(e => e.startsWith("init"))).toBe(false);
		exits[1]!.resolve();
		await Promise.all(init.map(g => g.promise));
		handshakes[1]!.resolve();
		expect(events.some(e => e.startsWith("review"))).toBe(false);
		handshakes[0]!.resolve();
		await Promise.all(reviews.map(g => g.promise));
		expect(peers.every(p => p.stage === "running")).toBe(true);
	} finally { peers.forEach(p => p.dispose()); monitors.forEach(m => m.dispose()); await rm(dir, { recursive: true, force: true }); }
});

test("an unconfirmed restart does not notify the main agent or admit another request", async () => {
	const dir = await mkdtemp(path.join(tmpdir(), "agy-retry-"));
	let account = "old", reviews = 0;
	const monitor = observer(() => account);
	const failed = Promise.withResolvers<void>();
	const peer = new StepRotation(dir, monitor, {
		pause() {}, async close() {}, async initialize() { throw Error("fixture initialization failed"); },
		review() { reviews++; }, failed: () => failed.resolve(),
	});
	try {
		await peer.connect(); account = "new"; await monitor.probe(); await failed.promise;
		expect(reviews).toBe(0); expect(peer.enter()).toBe(false);
	} finally { peer.dispose(); monitor.dispose(); await rm(dir, { recursive: true, force: true }); }
});

test("a newer switch supersedes a pending drain without starting or reviewing the intermediate account", async () => {
	const dir = await mkdtemp(path.join(tmpdir(), "agy-supersede-"));
	let account = "one";
	const monitor = observer(() => account);
	const ready = Promise.withResolvers<void>();
	const started: string[] = [];
	const peer = new StepRotation(dir, monitor, {
		pause() {}, async close() {}, async initialize() { started.push(account); },
		review: ready.resolve, failed: ready.reject,
	});
	try {
		await peer.connect(); expect(peer.enter()).toBe(true);
		account = "two"; await monitor.probe();
		account = "three"; await monitor.probe();
		peer.leave(); await ready.promise;
		expect(started).toEqual(["three"]);
	} finally { peer.dispose(); monitor.dispose(); await rm(dir, { recursive: true, force: true }); }
});

test("an unconfirmed old process exit still prevents restarting before tools finish", async () => {
	const dir = await mkdtemp(path.join(tmpdir(), "agy-multi-retry-"));
	let account = "old", rejecting = true;
	const monitors = Array.from({ length: 3 }, () => observer(() => account));
	const failures = monitors.map(() => Promise.withResolvers<void>()), reviews = monitors.map(() => Promise.withResolvers<void>());
	const peers = monitors.map((m, n) => new StepRotation(dir, m, {
		pause() {}, async close() {}, async checkClosed() { if (n === 2 && rejecting) throw Error("old process still alive"); }, async initialize() {},
		failed: () => failures[n]!.resolve(), review: reviews[n]!.resolve,
	}));
	try {
		await Promise.all(peers.map(p => p.connect())); account = "new";
		await Promise.all(monitors.map(m => m.probe())); await Promise.all(failures.map(g => g.promise));
		expect(peers.map(p => p.stage)).toEqual(["failed", "failed", "failed"]);
		rejecting = false; peers[0]!.retry(); await Promise.all(reviews.map(g => g.promise));
		expect(peers.every(p => p.stage === "running")).toBe(true);
	} finally { peers.forEach(p => p.dispose()); monitors.forEach(m => m.dispose()); await rm(dir, { recursive: true, force: true }); }
});
