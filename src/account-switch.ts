import { createHash } from "node:crypto";
import { watch as fsWatch, type FSWatcher } from "node:fs";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";

export interface AgyAccountFingerprint {
	/** Immutable Google account `sub` (or hashed refresh token fallback). */
	id: string;
	/** Optional display email from ID token payload. */
	email?: string;
}

export interface AgyAccountSwitchEvent {
	previousId: string;
	nextId: string;
	nextEmail?: string;
}

export function defaultAgyOauthTokenPaths(): string[] {
	return [
		path.join(homedir(), ".gemini", "antigravity-cli", "antigravity-oauth-token"),
		path.join(homedir(), ".gemini", "jetski-standalone-oauth-token"),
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
		return parsed && typeof parsed === "object" && !Array.isArray(parsed)
			? (parsed as Record<string, unknown>)
			: undefined;
	} catch {
		return undefined;
	}
}

/**
 * Read the active Antigravity account identity without relying on file mtime.
 * Returns `undefined` on missing/partial/unreadable files (fail-safe).
 */
export async function readAgyAccountFingerprint(
	tokenPaths: string | string[] = defaultAgyOauthTokenPaths(),
	appStoragePath: string | null = defaultAgyAppStoragePath(),
): Promise<AgyAccountFingerprint | undefined> {
	const paths = Array.isArray(tokenPaths) ? tokenPaths : [tokenPaths];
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
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) continue;
		const obj = parsed as Record<string, unknown>;
		if (typeof obj.id_token === "string" && obj.id_token.length > 0) {
			const claims = decodeJwtPayload(obj.id_token);
			const sub = typeof claims?.sub === "string" && claims.sub.length > 0 ? claims.sub : undefined;
			if (!email && typeof claims?.email === "string" && claims.email.length > 0) {
				email = claims.email;
			}
			if (sub) {
				ids.push(`sub:${sub}`);
				continue;
			}
		}
		const token = obj.token;
		if (token && typeof token === "object" && !Array.isArray(token)) {
			const refresh = (token as Record<string, unknown>).refresh_token;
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
			if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
				const user = (parsed as Record<string, unknown>)["agy.onboarding.lastLoginUsername"];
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
 * Tracks the account bound to the current warm `agy` process.
 * Ignores routine same-account access_token refreshes.
 */
export class AgyAccountTracker {
	#boundId: string | undefined;
	readonly #tokenPaths: string[];
	readonly #appStoragePath: string | null;

	constructor(
		tokenPaths: string | string[] = defaultAgyOauthTokenPaths(),
		appStoragePath: string | null = defaultAgyAppStoragePath(),
	) {
		this.#tokenPaths = Array.isArray(tokenPaths) ? tokenPaths : [tokenPaths];
		this.#appStoragePath = appStoragePath;
	}

	get boundId(): string | undefined {
		return this.#boundId;
	}

	async syncBaseline(): Promise<string | undefined> {
		const fp = await readAgyAccountFingerprint(this.#tokenPaths, this.#appStoragePath);
		if (fp) this.#boundId = fp.id;
		return this.#boundId;
	}

	async detectSwitch(): Promise<AgyAccountSwitchEvent | undefined> {
		const fp = await readAgyAccountFingerprint(this.#tokenPaths, this.#appStoragePath);
		if (!fp) return undefined;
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

/**
 * Pure event-driven directory watcher for external account switches.
 * Unref'd so it never blocks process exit.
 */
export function watchAgyAccountChanges(
	onChange: () => void,
	options?: {
		tokenPaths?: string[];
		appStoragePath?: string | null;
		debounceMs?: number;
	},
): () => void {
	const tokenPaths = options?.tokenPaths ?? defaultAgyOauthTokenPaths();
	const appStoragePath =
		options?.appStoragePath === undefined ? defaultAgyAppStoragePath() : options.appStoragePath;
	const debounceMs = options?.debounceMs ?? 300;
	const watchedFiles = new Set<string>(
		[...tokenPaths, ...(appStoragePath ? [appStoragePath] : [])].map(p => path.resolve(p)),
	);
	const dirs = new Set<string>(Array.from(watchedFiles, p => path.dirname(p)));
	const watchers: FSWatcher[] = [];
	let timer: ReturnType<typeof setTimeout> | undefined;

	const schedule = () => {
		if (timer) clearTimeout(timer);
		timer = setTimeout(() => {
			timer = undefined;
			onChange();
		}, debounceMs);
		timer.unref?.();
	};

	for (const dir of dirs) {
		try {
			const w = fsWatch(dir, { persistent: false }, (_eventType, filename) => {
				if (!filename) {
					schedule();
					return;
				}
				const full = path.resolve(dir, filename.toString());
				if (watchedFiles.has(full)) schedule();
			});
			w.on("error", () => {
				// Best-effort watcher — never crash the host session.
			});
			watchers.push(w);
		} catch {
			// Directory may not exist yet — ignore cleanly.
		}
	}

	return () => {
		if (timer) clearTimeout(timer);
		timer = undefined;
		for (const w of watchers) {
			try {
				w.close();
			} catch {
				// ignore close error
			}
		}
	};
}
