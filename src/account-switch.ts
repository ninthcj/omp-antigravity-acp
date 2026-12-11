import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { watch as fsWatch, type FSWatcher } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { defaultGeminiDir, isPlainObject } from "./utils.ts";

const LINUX_USER_HZ = 100;
const STALE_PRUNE_SAFETY_MARGIN_MS = 1_000;

export interface AgyAccountFingerprint {
	/** Immutable Google account `sub` (or hashed refresh token / app storage fallback). */
	id: string;
	/** Optional display email from ID token payload or app storage. */
	email?: string;
}

export interface AgyAccountSwitchEvent {
	previousId: string;
	nextId: string;
	nextEmail?: string;
}

export interface AgyAccountSwitchContext extends AgyAccountSwitchEvent {
	/** Timestamp (epoch ms) when the monitor observed the switch. */
	switchedAt: number;
	/** Last timestamp (epoch ms) when the previous account was confirmed active. */
	previousObservedAt: number;
}

export interface ExternalAgyAcpProcess {
	pid: number;
	ppid?: number;
	startedAtMs: number;
	command: string;
}

export type AccountFingerprintReader = () => Promise<AgyAccountFingerprint | undefined>;

export function defaultAgyOauthTokenPaths(): string[] {
	const geminiDir = defaultGeminiDir();
	return [
		path.join(geminiDir, "antigravity-cli", "antigravity-oauth-token"),
		path.join(geminiDir, "jetski-standalone-oauth-token"),
	];
}

export function defaultAgyAppStoragePath(): string {
	return path.join(homedir(), ".config", "Antigravity", "app_storage.json");
}

function decodeJwtPayload(jwt: string): Record<string, unknown> | undefined {
	const parts = jwt.split(".");
	if (parts.length < 2 || !parts[1]) return undefined;
	try {
		const json = Buffer.from(parts[1], "base64url").toString("utf8");
		const parsed: unknown = JSON.parse(json);
		return isPlainObject(parsed) ? parsed : undefined;
	} catch {
		return undefined;
	}
}

export function parseKeyringOauthPayload(raw: string): AgyAccountFingerprint | undefined {
	let parsed: unknown;
	try {
		parsed = JSON.parse(raw);
	} catch {
		return undefined;
	}
	if (!isPlainObject(parsed)) return undefined;
	let email: string | undefined;
	if (typeof parsed.id_token_email === "string" && parsed.id_token_email.trim().length > 0) {
		email = parsed.id_token_email.trim();
	}
	if (typeof parsed.id_token === "string" && parsed.id_token.length > 0) {
		const claims = decodeJwtPayload(parsed.id_token);
		if (!email && typeof claims?.email === "string" && claims.email.trim().length > 0) {
			email = claims.email.trim();
		}
		const sub = typeof claims?.sub === "string" && claims.sub.length > 0 ? claims.sub : undefined;
		if (sub) return { id: `kr:sub:${sub}`, ...(email ? { email } : {}) };
	}
	if (isPlainObject(parsed.token)) {
		const refresh = parsed.token.refresh_token;
		if (typeof refresh === "string" && refresh.length > 0) {
			const digest = createHash("sha256").update(refresh).digest("hex").slice(0, 16);
			return { id: `kr:rt:${digest}`, ...(email ? { email } : {}) };
		}
	}
	if (email) return { id: `kr:email:${email}`, email };
	return undefined;
}

export async function readLinuxKeyringAccountFingerprint(): Promise<
	AgyAccountFingerprint | undefined
> {
	if (process.platform !== "linux") return undefined;
	return new Promise(resolve => {
		execFile(
			"secret-tool",
			["lookup", "service", "gemini", "username", "antigravity"],
			{ timeout: 1500, maxBuffer: 256 * 1024 },
			(err, stdout) => {
				if (err || !stdout) {
					resolve(undefined);
					return;
				}
				resolve(parseKeyringOauthPayload(stdout));
			},
		);
	});
}

/**
 * Read the active Antigravity account identity without relying on file mtime.
 * Prefers the OS keyring (used by modern `agy` via ChainedAuth) when using default paths,
 * falling back to token files and app_storage.json. Fail-safe on missing/partial files.
 */
export async function readAgyAccountFingerprint(
	tokenPaths?: string | string[],
	appStoragePath: string | null = defaultAgyAppStoragePath(),
	options?: { includeKeyring?: boolean },
): Promise<AgyAccountFingerprint | undefined> {
	const useKeyring = options?.includeKeyring ?? tokenPaths === undefined;
	if (useKeyring) {
		const kr = await readLinuxKeyringAccountFingerprint();
		if (kr) return kr;
	}
	const resolvedPaths = tokenPaths ?? defaultAgyOauthTokenPaths();
	const paths = Array.isArray(resolvedPaths) ? resolvedPaths : [resolvedPaths];
	const ids: string[] = [];
	let email: string | undefined;

	for (const tokenPath of paths) {
		let raw: string;
		try {
			raw = await readFile(tokenPath, "utf8");
		} catch {
			continue;
		}
		let parsed: unknown;
		try {
			parsed = JSON.parse(raw);
		} catch {
			continue;
		}
		if (!isPlainObject(parsed)) continue;
		if (typeof parsed.id_token === "string" && parsed.id_token.length > 0) {
			const claims = decodeJwtPayload(parsed.id_token);
			const sub = typeof claims?.sub === "string" && claims.sub.length > 0 ? claims.sub : undefined;
			if (!email && typeof claims?.email === "string" && claims.email.length > 0) {
				email = claims.email;
			}
			if (sub) {
				ids.push(`sub:${sub}`);
				continue;
			}
		}
		if (isPlainObject(parsed.token)) {
			const refresh = parsed.token.refresh_token;
			if (typeof refresh === "string" && refresh.length > 0) {
				const digest = createHash("sha256").update(refresh).digest("hex").slice(0, 16);
				ids.push(`rt:${digest}`);
			}
		}
	}

	if (appStoragePath) {
		try {
			const raw = await readFile(appStoragePath, "utf8");
			const parsed: unknown = JSON.parse(raw);
			if (isPlainObject(parsed)) {
				const user = parsed["agy.onboarding.lastLoginUsername"];
				if (typeof user === "string" && user.trim().length > 0) {
					const clean = user.trim();
					ids.push(`app:${clean}`);
					if (!email) email = clean;
				}
			}
		} catch {
			// Missing or partial write — ignore cleanly.
		}
	}

	if (ids.length === 0) return undefined;
	return { id: ids.join("|"), ...(email ? { email } : {}) };
}

/**
 * Tracks the account bound to a single `AgyAcpHost`.
 * Ignores routine same-account access_token refreshes.
 * Accepts an optional `readFingerprint` seam for deterministic testing.
 */
export class AgyAccountTracker {
	#boundId: string | undefined;
	readonly readFingerprint: AccountFingerprintReader;

	constructor(
		tokenPaths?: string | string[],
		appStoragePath: string | null = defaultAgyAppStoragePath(),
		options?: { readFingerprint?: AccountFingerprintReader },
	) {
		if (options?.readFingerprint) {
			this.readFingerprint = options.readFingerprint;
		} else {
			const resolved =
				tokenPaths === undefined
					? undefined
					: Array.isArray(tokenPaths)
						? tokenPaths
						: [tokenPaths];
			this.readFingerprint = () => readAgyAccountFingerprint(resolved, appStoragePath);
		}
	}

	get boundId(): string | undefined {
		return this.#boundId;
	}

	async syncBaseline(): Promise<string | undefined> {
		const fp = await this.readFingerprint();
		if (fp) this.#boundId = fp.id;
		return this.#boundId;
	}

	async detectSwitch(): Promise<AgyAccountSwitchEvent | undefined> {
		const fp = await this.readFingerprint();
		if (!fp) return undefined;
		return this.observeFingerprint(fp);
	}

	observeFingerprint(fp: AgyAccountFingerprint): AgyAccountSwitchEvent | undefined {
		if (!this.#boundId) {
			this.#boundId = fp.id;
			return undefined;
		}
		if (fp.id === this.#boundId) return undefined;
		return {
			previousId: this.#boundId,
			nextId: fp.id,
			...(fp.email ? { nextEmail: fp.email } : {}),
		};
	}

	acknowledge(nextId: string): void {
		this.#boundId = nextId;
	}
}

const AGY_GLOBAL_VALUE_FLAGS = new Set([
	"--gemini-dir",
	"--config",
	"--agent",
	"--add-dir",
	"--model",
	"-m",
]);

export function isAgyAcpArgv(argv: readonly string[]): boolean {
	if (argv.length < 2) return false;
	const rawBin = argv[0]?.trim();
	if (!rawBin) return false;
	const bin = path.basename(rawBin.replace(/\\/g, "/")).toLowerCase();
	if (bin !== "agy" && bin !== "agy.exe") return false;
	for (let i = 1; i < argv.length; i++) {
		const arg = argv[i]?.trim();
		if (!arg) continue;
		if (arg === "--") return false;
		if (arg.startsWith("-")) {
			if (!arg.includes("=") && AGY_GLOBAL_VALUE_FLAGS.has(arg)) {
				i++;
			}
			continue;
		}
		return arg === "acp";
	}
	return false;
}

export function formatStaleExternalAgyAcpHint(
	stale: readonly ExternalAgyAcpProcess[],
): string | undefined {
	if (stale.length === 0) return undefined;
	const preview = stale
		.slice(0, 3)
		.map(p => `PID ${p.pid} (started ${new Date(p.startedAtMs).toISOString()})`)
		.join(", ");
	const more = stale.length > 3 ? ` (+${stale.length - 3} more)` : "";
	return `[Note: detected external stale agy acp process(es): ${preview}${more}; stale external agy processes can overwrite shared OAuth credentials on hourly token refresh.]`;
}

export function parseLinuxProcStat(
	statContent: string,
	bootTimeSec: number,
	clkTck = LINUX_USER_HZ,
): { ppid: number; startedAtMs: number } | undefined {
	const closeParen = statContent.lastIndexOf(")");
	if (closeParen < 0) return undefined;
	const fields = statContent
		.slice(closeParen + 1)
		.trim()
		.split(/\s+/);
	// Field 3 (state) is index 0 -> field 4 (ppid) is index 1, field 22 (starttime) is index 19.
	if (fields.length <= 19) return undefined;
	const ppid = Number.parseInt(fields[1]!, 10);
	const startTicks = Number.parseInt(fields[19]!, 10);
	if (!Number.isFinite(ppid) || !Number.isFinite(startTicks) || startTicks < 0) {
		return undefined;
	}
	return {
		ppid,
		startedAtMs: bootTimeSec * 1000 + Math.round((startTicks / clkTck) * 1000),
	};
}

export function parseLinuxStatusRealUid(statusContent: string): number | undefined {
	const match = statusContent.match(/^Uid:\s+(\d+)/m);
	if (!match?.[1]) return undefined;
	const uid = Number.parseInt(match[1], 10);
	return Number.isFinite(uid) ? uid : undefined;
}

export function parseLinuxBootTimeSec(procStatContent: string): number | undefined {
	const match = procStatContent.match(/^btime\s+(\d+)/m);
	if (!match?.[1]) return undefined;
	const sec = Number.parseInt(match[1], 10);
	return Number.isFinite(sec) ? sec : undefined;
}

export function shouldPruneStaleAcpOnSwitch(env: NodeJS.ProcessEnv = process.env): boolean {
	const raw = env.PI_AGY_PRUNE_STALE_ACP?.trim().toLowerCase();
	if (!raw) return true;
	return raw !== "0" && raw !== "false" && raw !== "off" && raw !== "no";
}

async function listLinuxExternalAgyAcpProcesses(
	selfPid: number,
	currentUid: number | undefined,
): Promise<ExternalAgyAcpProcess[]> {
	let procStatRaw: string;
	try {
		procStatRaw = await readFile("/proc/stat", "utf8");
	} catch {
		return [];
	}
	const bootTimeSec = parseLinuxBootTimeSec(procStatRaw);
	if (bootTimeSec === undefined) return [];

	let entries: string[];
	try {
		entries = await readdir("/proc");
	} catch {
		return [];
	}

	const results: ExternalAgyAcpProcess[] = [];
	for (const entry of entries) {
		if (!/^\d+$/.test(entry)) continue;
		const pid = Number.parseInt(entry, 10);
		if (!Number.isFinite(pid) || pid <= 1 || pid === selfPid) continue;

		let cmdlineRaw: Buffer;
		try {
			cmdlineRaw = await readFile(`/proc/${pid}/cmdline`);
		} catch {
			continue;
		}
		if (cmdlineRaw.length === 0) continue;
		const argv = cmdlineRaw
			.toString("utf8")
			.split("\0")
			.filter(part => part.length > 0);
		if (!isAgyAcpArgv(argv)) continue;

		if (currentUid !== undefined) {
			let statusRaw: string;
			try {
				statusRaw = await readFile(`/proc/${pid}/status`, "utf8");
			} catch {
				continue;
			}
			const realUid = parseLinuxStatusRealUid(statusRaw);
			if (realUid === undefined || realUid !== currentUid) continue;
		}

		let statRaw: string;
		try {
			statRaw = await readFile(`/proc/${pid}/stat`, "utf8");
		} catch {
			continue;
		}
		const parsed = parseLinuxProcStat(statRaw, bootTimeSec);
		if (!parsed) continue;
		// Never touch processes owned directly by this OMP process (managed by our own pools/hosts).
		if (parsed.ppid === selfPid) continue;

		results.push({
			pid,
			ppid: parsed.ppid,
			startedAtMs: parsed.startedAtMs,
			command: argv.join(" "),
		});
	}
	return results;
}

export function parseDarwinPsOutput(
	stdout: string,
	selfPid: number,
): ExternalAgyAcpProcess[] {
	const results: ExternalAgyAcpProcess[] = [];
	for (const rawLine of stdout.split(/\r?\n/)) {
		const line = rawLine.trim();
		if (!line) continue;
		// Format: "<pid> <ppid> <Dow Mon DD HH:MM:SS YYYY> <args...>"
		const match = line.match(
			/^(\d+)\s+(\d+)\s+([A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+\d{4})\s+(.+)$/,
		);
		if (!match) continue;
		const pid = Number.parseInt(match[1]!, 10);
		const ppid = Number.parseInt(match[2]!, 10);
		const startedAtMs = Date.parse(match[3]!);
		const command = match[4]!.trim();
		if (!Number.isFinite(pid) || pid <= 1 || pid === selfPid || ppid === selfPid) continue;
		if (!Number.isFinite(startedAtMs)) continue;
		const argv = command.split(/\s+/);
		if (!isAgyAcpArgv(argv)) continue;
		results.push({ pid, ppid, startedAtMs, command });
	}
	return results;
}

async function listDarwinExternalAgyAcpProcesses(
	selfPid: number,
	currentUid: number | undefined,
): Promise<ExternalAgyAcpProcess[]> {
	return new Promise(resolve => {
		const args =
			currentUid !== undefined
				? ["-u", String(currentUid), "-o", "pid=,ppid=,lstart=,args="]
				: ["-ax", "-o", "pid=,ppid=,lstart=,args="];
		execFile(
			"ps",
			args,
			{ timeout: 1500, maxBuffer: 512 * 1024, env: { ...process.env, LC_ALL: "C" } },
			(err, stdout) => {
				if (err || !stdout) {
					resolve([]);
					return;
				}
				resolve(parseDarwinPsOutput(stdout, selfPid));
			},
		);
	});
}

/**
 * List running `agy acp` processes belonging to the current OS user outside this process tree.
 * Best-effort and fail-safe on unsupported platforms or permission errors.
 */
export async function listExternalAgyAcpProcesses(): Promise<ExternalAgyAcpProcess[]> {
	const selfPid = process.pid;
	const currentUid = typeof process.getuid === "function" ? process.getuid() : undefined;
	if (process.platform === "linux") {
		return listLinuxExternalAgyAcpProcesses(selfPid, currentUid);
	}
	if (process.platform === "darwin") {
		return listDarwinExternalAgyAcpProcesses(selfPid, currentUid);
	}
	return [];
}

export interface PruneStaleExternalAcpOptions {
	listProcesses?: () => Promise<ExternalAgyAcpProcess[]>;
	signalProcess?: (pid: number, signal: NodeJS.Signals) => void;
	excludePids?: ReadonlySet<number>;
}

/**
 * Find external `agy acp` processes started strictly before `cutoffMs`.
 */
export async function findStaleExternalAgyAcp(
	cutoffMs: number,
	options?: Pick<PruneStaleExternalAcpOptions, "listProcesses" | "excludePids">,
): Promise<ExternalAgyAcpProcess[]> {
	const list = options?.listProcesses ?? listExternalAgyAcpProcesses;
	let procs: ExternalAgyAcpProcess[];
	try {
		procs = await list();
	} catch {
		return [];
	}
	const exclude = options?.excludePids;
	return procs.filter(p => p.startedAtMs < cutoffMs && (!exclude || !exclude.has(p.pid)));
}

/**
 * Terminate external `agy acp` processes that started strictly before an account switch cutoff,
 * preventing stale out-of-process `agy` daemons (e.g. an idle legacy `pi` window) from
 * overwriting the shared OS keyring / OAuth token file with old-account credentials on their
 * hourly token refresh.
 *
 * Returns the PIDs that were signaled with SIGTERM.
 */
export async function pruneStaleExternalAgyAcp(
	cutoffMs: number,
	options?: PruneStaleExternalAcpOptions,
): Promise<number[]> {
	const stale = await findStaleExternalAgyAcp(cutoffMs, options);
	const signalProcess =
		options?.signalProcess ?? ((pid: number, sig: NodeJS.Signals) => process.kill(pid, sig));
	const pruned: number[] = [];
	for (const proc of stale) {
		try {
			signalProcess(proc.pid, "SIGTERM");
			pruned.push(proc.pid);
		} catch {
			// Process already exited or lacks permission — ignore cleanly.
		}
	}
	return pruned;
}

export interface AccountMonitorOptions {
	tokenPaths?: string[];
	appStoragePath?: string | null;
	debounceMs?: number;
	keyringPollMs?: number;
	/** L2 test seam: inject a custom fingerprint reader instead of OS keyring/files. */
	readFingerprint?: AccountFingerprintReader;
	/** Disable filesystem watchers (useful in pure unit tests with custom reader). */
	disableFsWatch?: boolean;
	/** Disable automatic pruning of stale external `agy acp` processes on account switch. */
	disableExternalPrune?: boolean;
	/** L2 test seam: override external stale `agy acp` pruner. */
	pruneExternalStaleAcp?: (cutoffMs: number) => Promise<number[]>;
	/** Clock seam for deterministic testing. */
	now?: () => number;
}

export type AccountMonitorListener = (
	fp: AgyAccountFingerprint,
	switchContext?: AgyAccountSwitchContext,
) => void;

/**
 * Deduplicated, reference-counted watcher for Antigravity account changes.
 *
 * Guarantees:
 * - Single set of unref'd `fs.watch` handles and single keyring poll timer shared across all
 *   concurrent hosts/subagents.
 * - Single-flight deduplicated `probe()` so N simultaneous hosts never spawn N `secret-tool` processes.
 * - Automatically tears down all watchers/timers when the last subscriber unsubscribes.
 */
export class AgyAccountMonitor {
	readonly #options: AccountMonitorOptions;
	readonly #reader: AccountFingerprintReader;
	readonly #listeners = new Set<AccountMonitorListener>();
	readonly #watchers: FSWatcher[] = [];
	#debounceTimer: NodeJS.Timeout | undefined;
	#pollTimer: NodeJS.Timeout | undefined;
	#inFlightProbe: Promise<AgyAccountFingerprint | undefined> | undefined;
	#lastFingerprint: AgyAccountFingerprint | undefined;
	#lastProbeAt = 0;
	#lastConfirmedAt = 0;
	#lastSwitchAt: number | undefined;
	#lastPreviousAccountObservedAt: number | undefined;
	readonly #now: () => number;
	readonly #externalPruner: ((cutoffMs: number) => Promise<number[]>) | undefined;
	#running = false;

	constructor(options: AccountMonitorOptions = {}) {
		this.#options = options;
		this.#now = options.now ?? Date.now;
		this.#reader =
			options.readFingerprint ??
			(() =>
				readAgyAccountFingerprint(
					options.tokenPaths,
					options.appStoragePath === undefined
						? defaultAgyAppStoragePath()
						: options.appStoragePath,
				));
		if (options.pruneExternalStaleAcp) {
			this.#externalPruner = options.pruneExternalStaleAcp;
		} else if (
			!options.disableExternalPrune &&
			!options.readFingerprint &&
			options.tokenPaths === undefined
		) {
			this.#externalPruner = cutoffMs =>
				shouldPruneStaleAcpOnSwitch() ? pruneStaleExternalAgyAcp(cutoffMs) : Promise.resolve([]);
		}
	}

	get subscriberCount(): number {
		return this.#listeners.size;
	}

	get lastFingerprint(): AgyAccountFingerprint | undefined {
		return this.#lastFingerprint;
	}

	get lastSwitchAt(): number | undefined {
		return this.#lastSwitchAt;
	}

	get lastPreviousAccountObservedAt(): number | undefined {
		return this.#lastPreviousAccountObservedAt;
	}

	/**
	 * Probe only when the cached fingerprint is older than `maxAgeMs` (or absent).
	 * Keeps hot reuse paths near-zero latency while closing the polling gap after switches.
	 */
	probeIfStale(maxAgeMs = 1_500): Promise<AgyAccountFingerprint | undefined> {
		if (
			this.#lastFingerprint &&
			this.#lastProbeAt > 0 &&
			this.#now() - this.#lastProbeAt < maxAgeMs
		) {
			return Promise.resolve(this.#lastFingerprint);
		}
		return this.probe();
	}

	subscribe(listener: AccountMonitorListener): () => void {
		this.#listeners.add(listener);
		if (!this.#running) this.#start();
		return () => {
			this.#listeners.delete(listener);
			if (this.#listeners.size === 0) this.#stop();
		};
	}

	/**
	 * Single-flight deduplicated probe. Broadcasts to subscribers only when the observed
	 * account ID changes (or on first observation after a known prior ID).
	 */
	probe(): Promise<AgyAccountFingerprint | undefined> {
		if (this.#inFlightProbe) return this.#inFlightProbe;
		const run = (async () => {
			let fp: AgyAccountFingerprint | undefined;
			try {
				fp = await this.#reader();
			} catch {
				return undefined;
			}
			if (!fp) return undefined;
			const now = this.#now();
			const prevId = this.#lastFingerprint?.id;
			const prevConfirmedAt = this.#lastConfirmedAt;
			this.#lastFingerprint = fp;
			this.#lastProbeAt = now;
			this.#lastConfirmedAt = now;
			if (prevId !== undefined && prevId !== fp.id) {
				const previousObservedAt = prevConfirmedAt > 0 ? prevConfirmedAt : now;
				this.#lastSwitchAt = now;
				this.#lastPreviousAccountObservedAt = previousObservedAt;
				const switchCtx: AgyAccountSwitchContext = {
					previousId: prevId,
					nextId: fp.id,
					...(fp.email ? { nextEmail: fp.email } : {}),
					switchedAt: now,
					previousObservedAt,
				};
				if (this.#externalPruner) {
					const cutoffMs = Math.min(previousObservedAt, now - STALE_PRUNE_SAFETY_MARGIN_MS);
					void this.#externalPruner(cutoffMs).catch(() => undefined);
				}
				for (const listener of [...this.#listeners]) {
					try {
						listener(fp, switchCtx);
					} catch {
						// Isolate subscriber errors
					}
				}
			}
			return fp;
		})();
		this.#inFlightProbe = run;
		void run.finally(() => {
			if (this.#inFlightProbe === run) this.#inFlightProbe = undefined;
		});
		return run;
	}

	dispose(): void {
		this.#listeners.clear();
		this.#stop();
	}

	#start(): void {
		this.#running = true;
		const debounceMs = this.#options.debounceMs ?? 300;
		const schedule = () => {
			// Immediately invalidate probe freshness cache so any concurrent acquire() probes live.
			this.#lastProbeAt = 0;
			clearTimeout(this.#debounceTimer);
			this.#debounceTimer = setTimeout(() => {
				this.#debounceTimer = undefined;
				void this.probe();
			}, debounceMs);
			this.#debounceTimer.unref?.();
		};

		if (!this.#options.disableFsWatch) {
			const tokenPaths = this.#options.tokenPaths ?? defaultAgyOauthTokenPaths();
			const appStoragePath =
				this.#options.appStoragePath === undefined
					? defaultAgyAppStoragePath()
					: this.#options.appStoragePath;
			const watchedFiles = new Set<string>(
				[...tokenPaths, ...(appStoragePath ? [appStoragePath] : [])].map(p => path.resolve(p)),
			);
			const dirs = new Set<string>(Array.from(watchedFiles, p => path.dirname(p)));
			for (const dir of dirs) {
				try {
					const watcher = fsWatch(dir, { persistent: false }, (_eventType, filename) => {
						if (!filename) {
							schedule();
							return;
						}
						const full = path.resolve(dir, filename.toString());
						if (watchedFiles.has(full)) schedule();
					});
					watcher.on("error", () => {
						// Best-effort watcher — never crash the host session.
					});
					this.#watchers.push(watcher);
				} catch {
					// Directory may not exist yet — ignore cleanly.
				}
			}
		}

		const keyringPollMs =
			this.#options.keyringPollMs ??
			(this.#options.tokenPaths === undefined &&
			this.#options.readFingerprint === undefined &&
			process.platform === "linux"
				? 5_000
				: 0);
		if (keyringPollMs > 0) {
			this.#pollTimer = setInterval(() => {
				void this.probe();
			}, keyringPollMs);
			this.#pollTimer.unref?.();
		}

		// Prime baseline once in background so the first subsequent switch triggers listeners.
		void this.probe();
	}

	#stop(): void {
		this.#running = false;
		if (this.#debounceTimer) {
			clearTimeout(this.#debounceTimer);
			this.#debounceTimer = undefined;
		}
		if (this.#pollTimer) {
			clearInterval(this.#pollTimer);
			this.#pollTimer = undefined;
		}
		for (const watcher of this.#watchers.splice(0)) {
			try {
				watcher.close();
			} catch {
				// Ignore close errors
			}
		}
	}
}

let sharedAccountMonitor: AgyAccountMonitor | undefined;

export function getSharedAccountMonitor(): AgyAccountMonitor {
	if (!sharedAccountMonitor) {
		sharedAccountMonitor = new AgyAccountMonitor({ disableExternalPrune: true });
	}
	return sharedAccountMonitor;
}

/**
 * Convenience wrapper around the shared monitor (or an isolated monitor when custom
 * options are provided).
 */
export function watchAgyAccountChanges(
	onChange: (fp: AgyAccountFingerprint) => void,
	options?: AccountMonitorOptions,
): () => void {
	if (!options) {
		return getSharedAccountMonitor().subscribe(onChange);
	}
	const monitor = new AgyAccountMonitor(options);
	const unsub = monitor.subscribe(onChange);
	return () => {
		unsub();
		monitor.dispose();
	};
}
