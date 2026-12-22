import { expect, test } from "bun:test";
import { realpath } from "node:fs/promises";
import path from "node:path";

// Each source root is an OMP monorepo checkout. Use a separate trusted TypeScript
// compiler (OMP_TEST_TYPESCRIPT=/.../typescript/lib/typescript.js), never checkout tooling.
const contract = `
import { createAssistantMessageEventStream, type Api, type Context, type Model, type SimpleStreamOptions } from "@oh-my-pi/pi-ai";
import type { ExtensionAPI, ProviderModelConfig } from "@oh-my-pi/pi-coding-agent";
declare const pi: ExtensionAPI;
declare const models: ProviderModelConfig[];
declare const api: Api;
pi.registerProvider("antigravity-acp", {
	api, apiKey: "external", baseUrl: "http://127.0.0.1", models,
	fetchDynamicModels: async () => models,
	streamSimple(model: Model<Api>, context: Context, options) {
		const forwarded: SimpleStreamOptions | undefined = options;
		const stream = createAssistantMessageEventStream();
		const noThinking = options?.disableReasoning || options?.forceReasoningOff;
		const hideThoughts = options?.hideThinkingSummary;
		options?.providerSessionState?.get("probe")?.releaseSession?.("side");
		const signal: AbortSignal | undefined = options?.signal;
		const session: string | undefined = options?.sessionId;
		const parent: string | undefined = options?.parentSessionId;
		const state: Map<string, unknown> | undefined = options?.providerSessionState;
		const disabled = options?.toolChoice === "none";
		const reasoning = options?.reasoning;
		const messages = context.messages;
		const tools = context.tools;
		return stream;
	},
});
type Options = NonNullable<Parameters<NonNullable<Parameters<ExtensionAPI["registerProvider"]>[1]["streamSimple"]>>[2]>;
type Checked<T> = 0 extends (1 & T) ? never : T;
declare const options: Options;
const forwarded: Checked<Options> = options;
const session: Checked<Options["sessionId"]> = "session";
const parent: Checked<Options["parentSessionId"]> = "parent";
const state: Checked<Options["providerSessionState"]> = new Map<string, never>();
const abort: Checked<Options["signal"]> = new AbortController().signal;
const noTools: Checked<Options["toolChoice"]> = "none";
`;

for (const key of ["OMP_TEST_STABLE_ROOT", "OMP_TEST_MAIN_ROOT"]) {
	const source = process.env[key];
	test.skipIf(!source)(`OMP provider public type contract (${key})`, async () => {
		const compiler = process.env.OMP_TEST_TYPESCRIPT;
		if (!compiler) throw new Error("Set OMP_TEST_TYPESCRIPT to a trusted TypeScript lib/typescript.js");
		// The optional compiler path is selected at runtime; Bun alone runs the default suite.
		const ts = (await import(await realpath(compiler))).default;
		const root = await realpath(source!);
		const file = path.join(root, "omp-provider-contract.ts");
		const project = path.resolve(import.meta.dir, "..");
		const options = {
			strict: true, noEmit: true, allowImportingTsExtensions: true, skipLibCheck: true, target: ts.ScriptTarget.ESNext,
			types: ["node", "bun"], typeRoots: [path.resolve(compiler, "../../../@types")],
			module: ts.ModuleKind.ESNext, moduleResolution: ts.ModuleResolutionKind.Bundler,
			paths: {
				"@oh-my-pi/pi-catalog/*": [path.join(root, "packages/catalog/src/*")],
				"@oh-my-pi/pi-ai/error": [path.join(root, "packages/ai/src/error/index.ts")],
				"@oh-my-pi/pi-ai/*": [path.join(root, "packages/ai/src/*")],
				"@oh-my-pi/pi-utils/*": [path.join(root, "packages/utils/src/*")],
				"@oh-my-pi/pi-*": [path.join(root, "packages/*/src/index.ts"), path.join(root, "packages/*")],
				"@oh-my-pi/*": [path.join(root, "packages/*")],
			},
		};
		// Check only our consumer, without running upstream code or loading its tsconfig/plugins.
		const host = ts.createCompilerHost(options);
		const getSourceFile = host.getSourceFile.bind(host);
		host.getSourceFile = (name: string, ...args: unknown[]) => name === file
			? ts.createSourceFile(file, contract, options.target, true)
			: getSourceFile(name, ...args);
		const tests = Array.from(new Bun.Glob("test/*.test.ts").scanSync({ cwd: project, absolute: true }));
		const program = ts.createProgram([file, path.join(project, "index.ts"), ...tests], options, host);
		const consumers = program.getSourceFiles().filter((unit: { fileName: string }) =>
			unit.fileName === file || unit.fileName === path.join(project, "index.ts") || tests.includes(unit.fileName) ||
			unit.fileName.startsWith(path.join(project, "src") + path.sep));
		expect(consumers.length).toBeGreaterThan(2);
		const errors = consumers.flatMap((unit: unknown) => [
			...program.getSyntacticDiagnostics(unit), ...program.getSemanticDiagnostics(unit),
		]);
		expect(ts.formatDiagnostics(errors, host)).toBe("");
	}, 60_000);
}
