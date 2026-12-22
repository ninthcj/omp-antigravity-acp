import { expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { AgySessionConfig, discoverAgyModels, parseAgyModelsOutput } from "../src/models.ts";

test("discovery rejects failed, empty, malformed and partial rosters instead of replacing OMP's cache", async () => {
	const dir = await mkdtemp(path.join(tmpdir(), "agy-models-"));
	try {
		const binary = path.join(dir, "agy");
		for (const [script, message] of [
			["printf 'chat\\tChat\\n'; exit 7", "exited with code 7"],
			["exit 0", "no chat models"],
			["printf 'Available models:\\nagy-image\\tImage\\n'", "no chat models"],
			["echo 'Authentication is required'", "invalid roster"],
			["printf 'chat\\tChat\\ninvalid/id\\tOther\\n'", "invalid roster"],
		] as const) {
			await writeFile(binary, `#!/bin/sh\n${script}\n`, { mode: 0o700 });
			await expect(discoverAgyModels(binary)).rejects.toThrow(message);
		}
		await writeFile(binary, "#!/bin/sh\nexec sleep 60\n", { mode: 0o700 });
		await expect(discoverAgyModels(binary, undefined, 10)).rejects.toThrow("timed out");
	} finally {
		await rm(dir, { recursive: true, force: true });
	}
});

test("bundled metadata cannot widen the live effort roster", () => {
	const modelMetadata = parseAgyModelsOutput("chat-minimal  Chat\nchat-medium  Chat\nchat-xhigh  Chat")[0]!.thinking;
	const [model] = parseAgyModelsOutput("chat-high  Chat (High)\nchat-low\tChat (Low)\nchat-off\tChat (Off)", () => ({
		contextWindow: 12345,
		thinking: modelMetadata,
	}));
	expect(model?.contextWindow).toBe(12345);
	expect(model?.thinking).toMatchObject({ minLevel: "low", maxLevel: "high", efforts: ["low", "high"] });
});

const model = { id: "chat", thinking: { defaultLevel: "high" } };

test("catalog max stays distinct from xhigh and thinking-only SKUs keep their wire identity", () => {
	const models = parseAgyModelsOutput([
		"chat-MAX\tChat (Max)", "chat-xhigh\tChat (XHigh)", "chat-none\tChat (None)",
		"chat-thinking\tChat (Thinking)",
	].join("\n"));
	expect(models.map(m => m.id)).toEqual(["chat", "chat-thinking"]);
	expect(models[0]?.name).toBe("Chat");
	expect(models[0]?.thinking).toMatchObject({ minLevel: "xhigh", maxLevel: "max", efforts: ["xhigh", "max"] });
});

test("a disabled-only variant does not inherit bundled efforts", () => {
	const thinking = parseAgyModelsOutput("chat-high\tChat")[0]!.thinking;
	const [disabled, bare] = parseAgyModelsOutput("chat-none\tChat (None)\nother\tOther", () => ({ reasoning: true, thinking }));
	expect(disabled).toMatchObject({ id: "chat", name: "Chat", reasoning: false });
	expect(disabled?.thinking).toBeUndefined();
	expect(bare?.thinking).toEqual(thinking);
});

for (const suffixed of [false, true]) {
	test(`exact max and disabled aliases preserve raw ${suffixed ? "model IDs" : "thought_level values"}`, async () => {
		const wire = (level: string) => suffixed ? `chat-${level}` : level;
		const id = suffixed ? "model" : "thought_level";
		const options = ["xhigh", "MAX", "None"].map(level => ({ value: wire(level) }));
		const config = new AgySessionConfig([
			...(suffixed ? [] : [{ id: "model", currentValue: "chat", options: [{ value: "chat" }] }]),
			{ id, currentValue: wire("xhigh"), options },
		]);
		const calls: string[] = [];
		for (const level of ["max", null, "off", "xhigh", "none"]) {
			await config.select(model, level, async (key, value) => {
				calls.push(`${key}:${value}`);
				return {};
			});
		}
		expect(calls).toEqual(["MAX", "None", "xhigh", "None"].map(level => `${id}:${wire(level)}`));
	});
}

for (const [choices, lowest] of [
	[["high", "minimal", "off", "low"], "off"],
	[["high", "low", "minimal"], "minimal"],
	[["high", "medium", "low"], "low"],
] as const) {
	test(`disable selects ${lowest} and undefined restores the default on both ACP surfaces`, async () => {
		for (const suffixed of [false, true]) {
			const config = new AgySessionConfig(suffixed ? [
				{ id: "model", currentValue: "chat-high", options: choices.map(level => ({ value: `chat-${level}` })) },
			] : [
				{ id: "model", currentValue: "chat", options: [{ value: "chat" }] },
				{ id: "thought_level", currentValue: "high", options: choices.map(value => ({ value })) },
			]);
			const calls: string[] = [];
			const set = async (id: string, value: string) => {
				calls.push(`${id}:${value}`);
				return {};
			};
			await config.select(model, null, set);
			await config.select(model, null, set);
			await config.select(model, undefined, set);
			const prefix = suffixed ? "model:chat-" : "thought_level:";
			expect(calls).toEqual([prefix + lowest, prefix + "high"]);
		}
	});
}

test("disable does not guess an effort from an unknown choice or an obsolete option list", async () => {
	const config = new AgySessionConfig([
		{ id: "model", currentValue: "other", options: [{ value: "chat" }, { value: "other" }] },
		{ id: "thought_level", currentValue: "high", options: [{ value: "off" }] },
	]);
	const calls: string[] = [];
	await config.select(model, null, async (id, value) => {
		calls.push(`${id}:${value}`);
		return { configOptions: [
			{ id: "model", currentValue: "chat" },
			{ id: "thought_level", currentValue: "auto", options: [{ value: "custom" }, { value: "auto" }] },
		] };
	});
	expect(calls).toEqual(["model:chat"]);
});
