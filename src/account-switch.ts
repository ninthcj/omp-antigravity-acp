import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { watch as fsWatch, type FSWatcher } from "node:fs";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { defaultGeminiDir, isPlainObject } from "./utils.ts";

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
	readonly #reader: AccountFingerprintReader;

	constructor(
		tokenPaths?: string | string[],
		appStoragePath: string | null = defaultAgyAppStoragePath(),
		options?: { readFingerprint?: AccountFingerprintReader },
	) {
		if (options?.readFingerprint) {
			this.#reader = options.readFingerprint;
		} else {
			const resolved =
				tokenPaths === undefined
					? undefined
					: Array.isArray(tokenPaths)
						? tokenPaths
						: [tokenPaths];
			this.#reader = () => readAgyAccountFingerprint(resolved, appStoragePath);
		}
	}

	get boundId(): string | undefined {
		return this.#boundId;
	}

	async syncBaseline(): Promise<string | undefined> {
		const fp = await this.#reader();
		if (fp) this.#boundId = fp.id;
		return this.#boundId;
	}

	async detectSwitch(): Promise<AgyAccountSwitchEvent | undefined> {
		const fp = await this.#reader();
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

export interface AccountMonitorOptions {
	tokenPaths?: string[];
	appStoragePath?: string | null;
	debounceMs?: number;
	keyringPollMs?: number;
	/** L2 test seam: inject a custom fingerprint reader instead of OS keyring/files. */
	readFingerprint?: AccountFingerprintReader;
	/** Disable filesystem watchers (useful in pure unit tests with custom reader). */
	disableFsWatch?: boolean;
}

export type AccountMonitorListener = (fp: AgyAccountFingerprint) => void;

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
	#running = false;

	constructor(options: AccountMonitorOptions = {}) {
		this.#options = options;
		this.#reader =
			options.readFingerprint ??
			(() =>
				readAgyAccountFingerprint(
					options.tokenPaths,
					options.appStoragePath === undefined
						? defaultAgyAppStoragePath()
						: options.appStoragePath,
				));
	}

	get subscriberCount(): number {
		return this.#listeners.size;
	}

	get lastFingerprint(): AgyAccountFingerprint | undefined {
		return this.#lastFingerprint;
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
			const prevId = this.#lastFingerprint?.id;
			this.#lastFingerprint = fp;
			if (prevId !== undefined && prevId !== fp.id) {
				for (const listener of [...this.#listeners]) {
					try {
						listener(fp);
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
		sharedAccountMonitor = new AgyAccountMonitor();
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
