import { createHash } from "node:crypto";
import { homedir } from "node:os";
import path from "node:path";

export function defaultGeminiDir(): string {
	return process.env.PI_AGY_GEMINI_DIR?.trim() || path.join(homedir(), ".gemini");
}

/**
 * Canonical plain-object type guard shared across this standalone package.
 */
export function isPlainObject(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function createAbortError(signal?: AbortSignal, fallback = "Aborted"): Error {
	const reason = signal?.reason;
	if (reason instanceof Error) {
		if (reason.name !== "AbortError") {
			const wrapped = new Error(reason.message);
			wrapped.name = "AbortError";
			return wrapped;
		}
		return reason;
	}
	const err = new Error(typeof reason === "string" && reason.length > 0 ? reason : fallback);
	err.name = "AbortError";
	return err;
}

export function isAbortError(error: unknown): boolean {
	return error instanceof Error && error.name === "AbortError";
}

export interface ScheduledTimer {
	cancel: () => void;
}

export type TimerScheduler = (ms: number, fn: () => void) => ScheduledTimer;

export const defaultScheduler: TimerScheduler = (ms, fn) => {
	const timer = setTimeout(fn, ms);
	return { cancel: () => clearTimeout(timer) };
};

export async function raceWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	if (signal.aborted) throw createAbortError(signal);
	const { promise: abortPromise, reject } = Promise.withResolvers<never>();
	const onAbort = () => reject(createAbortError(signal));
	signal.addEventListener("abort", onAbort, { once: true });
	try {
		return await Promise.race([promise, abortPromise]);
	} finally {
		signal.removeEventListener("abort", onAbort);
	}
}

export async function withTimeout<T>(
	promise: Promise<T>,
	ms: number,
	message: string,
	options?: { signal?: AbortSignal; schedule?: TimerScheduler },
): Promise<T> {
	const schedule = options?.schedule ?? defaultScheduler;
	const { promise: timeoutPromise, reject } = Promise.withResolvers<never>();
	const timer = schedule(ms, () => reject(new Error(message)));
	try {
		return await raceWithSignal(Promise.race([promise, timeoutPromise]), options?.signal);
	} finally {
		timer.cancel();
	}
}

export function canonicalJson(value: unknown): string {
	if (value === null || typeof value !== "object") {
		return JSON.stringify(value);
	}
	if (Array.isArray(value)) {
		return `[${value.map(item => canonicalJson(item)).join(",")}]`;
	}
	const entries = Object.entries(value as Record<string, unknown>)
		.filter(([, v]) => v !== undefined)
		.sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
	return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalJson(v)}`).join(",")}}`;
}

export function sha256Hex(input: string): string {
	return createHash("sha256").update(input).digest("hex");
}

export class RateLimitError extends Error {
	readonly status = 429;
	readonly statusCode = 429;
	readonly code = "RESOURCE_EXHAUSTED";

	constructor(message: string) {
		super(message);
		this.name = "RateLimitError";
	}
}

export const API_ERROR_RE =
	/(?:^|\n)[^\S\n]*(?:\u26A0\uFE0F?[^\S\n]*)?API error \(attempt \d+\):[^\S\n]*([^\n]+)/;
export const TRAILING_WARNING_RE = /^\s*\u26A0\uFE0F?[^\S\n]*([^\n]+?)\s*$/;
export const RATE_LIMIT_RE =
	/\bRESOURCE_EXHAUSTED\b|\bcode 429\b|\bquota reached\b|\binsufficient quota\b|\bcredits balance is too low\b|\b429\b/i;
export const AUTH_ERROR_RE =
	/\b(401|403|unauthorized|unauthenticated|invalid_grant|token\s+expired|not\s+logged\s+in(?:to\s+antigravity)?)\b/i;

/**
 * Error message emitted when an in-flight turn's old-account `agy acp` process is
 * force-killed on an external account switch.
 *
 * Includes both "connection reset" and "(stream stall)" so OMP 19.4+ routes every
 * mid-turn state cleanly without stopping:
 * - Before committed text: `AIError.retriable` triggers transparent replay on the new account.
 * - After committed partial text: `handleCommittedTextStreamStall` preserves rendered text
 *   and seamlessly continues right where output stopped on the new account.
 * - After resolved tool calls: `classifyResolvedInterruptedToolTurn` preserves tool results
 *   and continues on the new account.
 * (`isUsageLimit: false`, `isAuth: false`, `isAccountPolicy: false`).
 */
export const ACCOUNT_SWITCH_RESET_MESSAGE =
	"Antigravity account switched; connection reset to reload credentials (stream stall)";

export function toAgyProviderError(detail: string): Error {
	const clean = detail.trim();
	if (RATE_LIMIT_RE.test(clean)) {
		return new RateLimitError(`Antigravity CLI rate limited (429): ${clean}`);
	}
	return new Error(`Antigravity CLI error: ${clean}`);
}

export function isQuotaOrAuthError(error: unknown): boolean {
	if (error instanceof RateLimitError) return true;
	const msg = error instanceof Error ? error.message : typeof error === "string" ? error : "";
	if (!msg) return false;
	return RATE_LIMIT_RE.test(msg) || AUTH_ERROR_RE.test(msg);
}

/**
 * Spawn option that places the child in its own POSIX process group so `killProcessTree`
 * reaps both `agy` and any child MCP plugin servers (`agy-fast/dist/mcp-server.mjs`).
 */
export function detachedSpawnOption(): { detached?: boolean } {
	return process.platform !== "win32" ? { detached: true } : {};
}

export function killProcessTree(
	proc: { pid?: number; kill: (signal?: number | NodeJS.Signals) => void },
	detached = false,
): void {
	if (detached && process.platform !== "win32" && typeof proc.pid === "number" && proc.pid > 0) {
		try {
			process.kill(-proc.pid, "SIGKILL");
			return;
		} catch {
			// Fall back to direct child kill if the process group already exited or is unsupported.
		}
	}
	try {
		proc.kill("SIGKILL");
	} catch {
		// already exited
	}
}
