import { expect, test } from "bun:test";
import { mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

// Opt-in: requires the OMP binary and Linux network namespaces; never uses a real agy login.
test.skipIf(!process.env.OMP_TEST_BINARY)("OMP starts both queued tools before either completes", async () => {
	const home = await mkdtemp(path.join(tmpdir(), "omp-tool-batch-"));
	try {
		const extension = path.join(home, "probe.ts");
		await writeFile(extension, `
			import { appendFileSync, existsSync, watch } from "node:fs";
			import { isTextElisionMatch, setShakeMatcher } from ${JSON.stringify(path.resolve(import.meta.dir, "../src/reconcile.ts"))};
			import { matchesShakenText } from "@oh-my-pi/pi-utils/shake-text";
			const both = Promise.withResolvers();
			const started = new Set();
			export default function (pi) {
				setShakeMatcher(matchesShakenText);
				const marker = "before\\n[shaken ~10 tokens]\\nafter";
				if (isTextElisionMatch("before\\nordinary\\nafter", marker) ||
					!isTextElisionMatch("before\\n~~~ts\\ncode\\n~~~\\nafter", marker)) throw Error("OMP shake matcher not active");
				pi.registerTool({name:"local_probe", label:"Local probe", description:"Synthetic independent tool", parameters:{type:"object",properties:{name:{type:"string"},i:{type:"string"}},required:["name"]},
					async execute(_id, { name }) {
						const home = process.env.HOME;
						appendFileSync(home+"/tools", name+" start\\n");
						if (name === "prime") {
							const gate = Promise.withResolvers();
							const ready = () => { if (existsSync(home+"/siblings-ready")) gate.resolve(); };
							const watcher = watch(home, ready);
							try { ready(); await gate.promise; } finally { watcher.close(); }
						} else {
							started.add(name);
							if (started.size === 2) both.resolve();
							await both.promise;
						}
						appendFileSync(home+"/tools", name+" done\\n");
						return { content:[{ type:"text", text:"finished:"+name }], details:{} };
					}
				});
			}
		`);
		const binary = await realpath(process.env.OMP_TEST_BINARY!);
		const run = Bun.spawnSync(["unshare", "-Urn", "sh", "-ec", 'ip link set lo up; exec "$@"', "--", binary, "-p", "--no-prewalk", "--no-title", "--no-lsp", "--no-skills", "--no-rules", "--no-context-files", "--no-extensions", "-e", path.resolve(import.meta.dir, "../index.ts"), "-e", extension, "--tools", "local_probe", "--model", "antigravity-acp/chat", "--max-time", "20s", "test-concurrent-mcp"], {
			cwd: home,
			env: { PATH: process.env.PATH, HOME: home, PI_AGY_PATH: path.join(import.meta.dir, "fixtures/agy.ts"), DBUS_SESSION_BUS_ADDRESS: "unix:path=/nonexistent" },
			timeout: 25000,
		});
		expect(run.stdout.toString() + run.stderr.toString()).toContain("OFFLINE_ACP_OK");
		expect(run.exitCode).toBe(0);
		const wire = (await readFile(path.join(home, "acp-events"), "utf8")).trim().split("\n").map(line => JSON.parse(line));
		expect(wire.filter(e => e.method === "initialize")).toHaveLength(1);
		expect(wire.filter(e => e.method === "session/prompt")).toHaveLength(1);
		expect(wire.some(e => e.method === "session/set_config_option")).toBe(false);
		const events = (await readFile(path.join(home, "tools"), "utf8")).trim().split("\n");
		expect(events.slice(0, 2)).toEqual(["prime start", "prime done"]);
		expect(events.slice(2, 4).sort()).toEqual(["A start", "B start"]);
		expect(events.slice(4).sort()).toEqual(["A done", "B done"]);
	} finally {
		await rm(home, { recursive: true, force: true });
	}
}, 30000);
