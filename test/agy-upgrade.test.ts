import { expect, test } from "bun:test";
import { realpath } from "node:fs/promises";
import { AcpClient, acpCommand } from "../src/acp-client.ts";
import { withTimeout } from "../src/utils.ts";

// Only point AGY_TEST_BINARY at a trusted original executable. No unsandboxed fallback.
const binary = process.env.AGY_TEST_BINARY;
test.skipIf(!binary)("original agy still advertises the provider's ACP capabilities (AGY_TEST_BINARY)", async () => {
	const proc = Bun.spawn([
		"/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session",
		"--ro-bind", await realpath(binary!), "/agy",
		...["/lib", "/lib64", "/usr/lib"].flatMap(dir => ["--ro-bind-try", dir, dir]),
		"--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--dir", "/home/agy",
		"--chdir", "/home/agy", "--clearenv", "--setenv", "HOME", "/home/agy",
		...acpCommand("/agy", "omp-antigravity-acp", "/home/agy/.gemini"),
	], { env: { HOME: "/home/agy" }, stdin: "pipe", stdout: "pipe", stderr: "ignore" });
	const client = new AcpClient(proc, () => {}, () => {});
	try {
		const result = await withTimeout(client.initialize(), 10_000, "Timed out waiting for isolated ACP initialize");
		expect(result.agentCapabilities).toMatchObject({
			loadSession: true,
			sessionCapabilities: { resume: {}, additionalDirectories: {} },
			promptCapabilities: { image: true },
		});
		const caps = result.agentCapabilities as Record<string, unknown>;
		const session = caps.sessionCapabilities as Record<string, unknown>;
		if (!session.systemPrompt) expect(caps._meta).toMatchObject({ antigravity: { systemPrompt: { append: true } } });
		// Without explicit HTTP support our workspace bridge requires the original server identity.
		if (caps.mcpCapabilities === undefined) expect(result.agentInfo).toMatchObject({ name: "Antigravity ACP Server" });
		else expect(caps.mcpCapabilities).toMatchObject({ http: true });
	} finally {
		proc.kill("SIGKILL");
		await proc.exited;
	}
}, 15_000);
