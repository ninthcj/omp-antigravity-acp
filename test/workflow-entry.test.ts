import { expect, test } from "bun:test";
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import { Readable } from "node:stream";

// Exercise the installed OMP's real compaction and memory code with only a local ACP peer.
test.skipIf(!process.env.OMP_TEST_BINARY)("OMP owns the handoff, next-turn context and Sharpshooter decision queue", async () => {
	const home = await mkdtemp(path.join(tmpdir(), "omp-acp-workflow-"));
	const root = path.resolve(import.meta.dir, "..");
	const agent = path.join(home, ".omp/agent");
	await mkdir(agent, { recursive: true });
	await writeFile(path.join(agent, "config.yml"), [
		"memory:", "  backend: sharpshooter", "sharpshooter:", "  model: antigravity-acp/chat", "  minPromptLength: 8",
		"compaction:", "  keepRecentTokens: 1", "  autoContinue: false",
		"modelRoles:", "  default: antigravity-acp/chat", "  smol: antigravity-acp/chat",
	].join("\n"));
	const proc = Bun.spawn(["unshare", "-Urnpf", "--kill-child", "--mount-proc", "sh", "-ec", 'ip link set lo up; exec "$@"', "--",
		await realpath(process.env.OMP_TEST_BINARY!), "--mode", "rpc", "--no-ui", "--no-prewalk", "--no-title", "--no-lsp", "--no-skills",
		"--no-rules", "--no-context-files", "--no-extensions", "-e", path.join(root, "index.ts"), "--tools", "read", "--model", "antigravity-acp/chat"], {
		cwd: home, stdin: "pipe", stdout: "pipe", stderr: "pipe",
		env: { HOME: home, PATH: process.env.PATH, DBUS_SESSION_BUS_ADDRESS: "unix:path=/nonexistent", PI_AGY_PATH: path.join(root, "test/fixtures/agy.ts"), OMP_TEST_WORKFLOW: "1" },
	});
	const timeout = setTimeout(() => proc.kill("SIGKILL"), 20_000);
	const stderr = new Response(proc.stderr).text();
	const send = (command: object) => { proc.stdin.write(JSON.stringify(command) + "\n"); proc.stdin.flush(); };
	try {
		send({ type: "prompt", message: "TASK_SENTINEL: Preserve the public API. This is a durable constraint for the whole project." });
		let turns = 0;
		for await (const line of createInterface({ input: Readable.from(proc.stdout) })) {
			if (!line.startsWith("{")) continue;
			const event = JSON.parse(line);
			if (event.type === "response" && !event.success) throw new Error(event.error);
			if (event.type === "agent_end") {
				if (++turns === 3) break;
				if (turns === 1) send({ type: "prompt", message: "inspect the second item" });
				else send({ type: "handoff", customInstructions: "HANDOFF_SENTINEL" });
			}
			if (event.type === "response" && event.command === "handoff") send({ type: "prompt", message: "next" });
		}
		const prompts = (await readFile(path.join(home, "workflow"), "utf8")).trim().split("\n").map(line => JSON.parse(line));
		expect(turns).toBe(3);
		const handoff = prompts.find(p => p.isHandoff);
		expect(handoff).toMatchObject({ tools: [], hasTask: true });
		const main = prompts.filter(p => p.tools.includes("read"));
		expect(main).toHaveLength(3);
		expect(main[0].sessionId).toBe(main[1].sessionId);
		expect(main[2].hasSummary).toBe(true);
		expect(new Set([main[0].sessionId, main[2].sessionId, handoff.sessionId]).size).toBe(3);
		expect(prompts.some(p => p.tools.includes("record_deltas") && p.hasTask)).toBe(true);
		const records = new Bun.Glob("**/queue/*/*.json");
		const deltas = await Array.fromAsync(records.scan({ cwd: path.join(agent, "memories/sharpshooter"), absolute: true }));
		expect(deltas.length).toBeGreaterThan(0);
		expect(await Bun.file(deltas[0]!).json()).toMatchObject({ statement: "Preserve the public API", evidence: "TASK_SENTINEL" });
	} finally {
		clearTimeout(timeout);
		proc.kill("SIGKILL");
		await proc.exited;
		if (process.env.DEBUG_ROTATION) console.log(await stderr);
		await rm(home, { recursive: true, force: true });
	}
}, 25_000);
