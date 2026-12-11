import { expect, test } from "bun:test";
import { mkdtemp, mkdir, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { PAUSE_NOTICE, REVIEW_NOTICE } from "../src/rotation.ts";

for (const fault of ["", "reject", "bad-version", "closed-pipe"]) test.skipIf(!process.env.OMP_TEST_BINARY)(`real OMP reviews only after replacement is negotiated or exited (${fault || "success"})`, async () => {
	const home = await mkdtemp(path.join(tmpdir(), "omp-rotation-rpc-"));
	const root = path.resolve(import.meta.dir, "..");
	const directory = path.join(home, ".gemini/antigravity-cli");
	await mkdir(directory, { recursive: true });
	const token = path.join(directory, "antigravity-oauth-token");
	const identity = (sub: string) => JSON.stringify({ id_token: `x.${Buffer.from(JSON.stringify({ sub })).toString("base64url")}.x` });
	await writeFile(token, identity("old@example.invalid"));
	const binary = await realpath(process.env.OMP_TEST_BINARY!);
	const extension = path.join(home, "probe.ts");
	await writeFile(extension, `
		import { watch, readdirSync, readFileSync, appendFileSync } from "node:fs";
		const snapshot = () => {
			const all = readFileSync(process.env.HOME+"/acp-events", "utf8").trim().split("\\n").map(s => JSON.parse(s));
			return all.filter(e => e.method === "initialize").map(({pid}) => {
				try { process.kill(pid, 0); return true; } catch (e) { if (e.code === "ESRCH") return false; throw e; }
			});
		};
		export default function(pi) {
			pi.on("context", e => { if (e.messages.some(m => m.customType === "omp-work-review")) appendFileSync(process.env.HOME+"/review-pids", JSON.stringify(snapshot())+"\\n"); });
			pi.registerTool({name:"local_probe", label:"probe", description:"test boundary", parameters:{type:"object", properties:{i:{type:"string"}},required:["i"]}, async execute(){
			const dir = process.env.HOME+"/.gemini/.omp-acp-peers";
			const seen = Promise.withResolvers();
			const check = () => { if(readdirSync(dir).some(f=>f.endsWith(".json") && JSON.parse(readFileSync(dir+"/"+f)).stage==="draining")) seen.resolve(); };
			const watcher=watch(dir,check);
			try {check();await seen.promise;} finally {watcher.close();}
			appendFileSync(process.env.HOME+"/recorded", "completed\\n");
			return {content:[{type:"text",text:"TOOL_RESULT_RECORDED"}],details:{}};
		}}); }
	`);
	const proc = Bun.spawn(["unshare", "-Urnpf", "--kill-child", "--mount-proc", "sh", "-ec", 'ip link set lo up; exec "$@"', "--", binary, "--mode", "rpc", "--no-ui", "--no-prewalk", "--no-title", "--no-lsp", "--no-skills", "--no-rules", "--no-context-files", "--no-extensions", "-e", path.join(root, "index.ts"), "-e", extension, "--tools", "local_probe", "--model", "antigravity-acp/chat"], {
		cwd: home, env: { PATH: process.env.PATH, HOME: home, PI_AGY_PATH: path.join(root, "test/fixtures/agy.ts"), DBUS_SESSION_BUS_ADDRESS: "unix:path=/nonexistent" }, stdin: "pipe", stdout: "pipe", stderr: "pipe",
	});
	const timeout = setTimeout(() => proc.kill("SIGKILL"), 12000);
	const stderr = new Response(proc.stderr).text();
	try {
		proc.stdin.write(JSON.stringify({ type: "prompt", message: "test-safe-step" }) + "\n"); proc.stdin.flush();
		let text = "", firstTurn = false, pause = false, review = false, finished = false;
		for await (const chunk of proc.stdout) {
			text += new TextDecoder().decode(chunk);
			let cut;
			while ((cut = text.indexOf("\n")) >= 0) {
				const line = text.slice(0, cut); text = text.slice(cut + 1);
				if (!line.startsWith("{")) continue;
				if (process.env.DEBUG_ROTATION) console.log(line.slice(0, 240));
				const e = JSON.parse(line);
				if (line.includes(PAUSE_NOTICE)) pause = true;
				if (line.includes(REVIEW_NOTICE)) review = true;
				if (e.type === "tool_execution_start" && !firstTurn) {
					firstTurn = true;
					if (fault) await writeFile(path.join(home, "fail-next-initialize"), fault);
					await writeFile(token, identity("new@example.invalid"));
				}
				if (e.type === "agent_end" && review && line.includes("OFFLINE_ACP_OK")) finished = true;
			}
			if (finished) break;
		}
		expect({ firstTurn, pause, review, finished }).toEqual({ firstTurn: true, pause: true, review: true, finished: true });
		expect(await readFile(path.join(home,"recorded"), "utf8")).toBe("completed\n");
		const events = (await readFile(path.join(home, "acp-events"), "utf8")).trim().split("\n").map(s => JSON.parse(s));
		const ids = events.filter(e => e.method === "initialize").map(e => e.pid);
		expect(ids.length).toBe(fault ? 3 : 2);
		const beforeReview = (await readFile(path.join(home, "review-pids"), "utf8")).trim().split("\n")[0]!;
		expect(JSON.parse(beforeReview)).toEqual([false, !fault]);
		expect(new Set(ids).size).toBe(ids.length);
		expect(events.filter(e => e.method === "session/prompt").map(e => e.pid)).toEqual([ids[0], ids.at(-1)]);
	} finally {
		clearTimeout(timeout); proc.kill("SIGKILL"); await proc.exited; if (process.env.DEBUG_ROTATION) console.log(await stderr);
		await rm(home, { recursive: true, force: true });
	}
}, 17000);

test.skipIf(!process.env.OMP_TEST_BINARY)("an idle child starts nothing on rotation and accepts its next ordinary OMP task", async () => {
	const home = await mkdtemp(path.join(tmpdir(), "omp-rotation-sub-"));
	try {
		const run = Bun.spawnSync(["unshare", "-Urnpf", "--kill-child", "--mount-proc", "sh", "-ec", 'ip link set lo up; exec "$@"', "--", process.execPath, path.join(import.meta.dir, "fixtures/paused-child.ts")], {
			env: { HOME: home, PATH: process.env.PATH, PI_AGY_PATH: path.join(import.meta.dir, "fixtures/agy.ts"), DBUS_SESSION_BUS_ADDRESS: "unix:path=/nonexistent" },
			timeout: 10000,
		});
		expect(run.stderr.toString()).toBe(""); expect(run.exitCode).toBe(0);
	} finally { await rm(home, { recursive: true, force: true }); }
}, 15000);
