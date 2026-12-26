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

type HostTimeout = typeof import("@oh-my-pi/pi-utils/async").withTimeout;
let hostTimeout: HostTimeout | undefined;
export function setHostTimeout(timeout: HostTimeout): void {
	hostTimeout = timeout;
}

export async function withTimeout<T>(
	promise: Promise<T>,
	ms: number,
	message: string,
	options?: { signal?: AbortSignal; schedule?: TimerScheduler },
): Promise<T> {
	const schedule = options?.schedule ?? defaultScheduler;
	if (hostTimeout && schedule === defaultScheduler) return hostTimeout(promise, ms, message, options?.signal);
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

export class ContextOverflowError extends Error {
	readonly requiresCompaction = true;

	constructor(message: string) {
		super(message);
		this.name = "ContextOverflowError";
	}
}

export class ProviderRefusalError extends Error {
	readonly isRefusal = true;

	constructor(message: string) {
		super(message);
		this.name = "ProviderRefusalError";
	}
}

// OMP classifies HTTP 403 as non-retryable AuthFailed.
export class AccountBlockedError extends Error {
	readonly status = 403;
	readonly statusCode = 403;
	readonly code = "ACCOUNT_BLOCKED";
	readonly retryable = false;

	constructor(message: string) {
		super(message);
		this.name = "AccountBlockedError";
	}
}

export class AccountAvailability {
	readonly #suspensions = new Map<string, AccountBlockedError>();

	check(accountId: string | undefined): void {
		const suspension = accountId && this.#suspensions.get(accountId);
		if (suspension) throw suspension;
	}

	forget(accountId: string): boolean {
		return this.#suspensions.delete(accountId);
	}

	observe(accountId: string | undefined, error: unknown): void {
		if (!accountId || this.#suspensions.has(accountId) || !(error instanceof Error)) return;
		if (
			/\bthis service has been disabled in this account\b|violation of terms of service|antigravity\.google\.com\/appeal|\b(?:account_disabled|workspace_tos_violation|tos_violation(?:_contact_support)?|restricted_dasher_user)\b|account (?:has been |is )?(?:suspended|disabled)/i.test(
				error.message,
			)
		) {
			this.#suspensions.set(accountId, new AccountBlockedError(`Request not sent. Previous account suspension: ${error.message}\nAfter reinstatement, run /agy-recheck.`));
		}
	}
}

export const API_ERROR_RE =
	/(?:^|\n)[^\S\n]*(?:\u26A0\uFE0F?[^\S\n]*)?API error \(attempt \d+\):[^\S\n]*([^\n]+)/;
export const TRAILING_WARNING_RE = /^\s*\u26A0\uFE0F?[^\S\n]*([\s\S]+?)\s*$/;
export const ACCOUNT_BLOCKED_RE =
	/this service has been disabled in this account|violation of terms of service|antigravity\.google\.com\/appeal|\btos_violation(?:_contact_support)?\b|\bworkspace_tos_violation\b|\bvalidation_required\b|verify your account to continue|verify your identity|account (?:has been |is )?(?:suspended|disabled)|\baccount_disabled\b|\brestricted_dasher_user\b|stored oauth credentials definitively rejected|not available in your (?:country|region|location)|verify your age/i;
export const RATE_LIMIT_RE =
	/\bRESOURCE_EXHAUSTED\b|\bcode 429\b|\bquota reached\b|\binsufficient quota\b|\bcredits balance is too low\b|\b429\b/i;
export const AUTH_ERROR_RE =
	/\b(401|403|unauthorized|unauthenticated|invalid_grant|token\s+expired|not\s+logged\s+in(?:to\s+antigravity)?)\b/i;

export function extractAgyWarningBanner(text: string): string | undefined {
	const match = TRAILING_WARNING_RE.exec(text);
	const body = match?.[1]?.trim();
	if (!body) return undefined;
	if (
		ACCOUNT_BLOCKED_RE.test(body) ||
		RATE_LIMIT_RE.test(body) ||
		AUTH_ERROR_RE.test(body) ||
		API_ERROR_RE.test(body)
	) {
		return body;
	}
	return undefined;
}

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
export const ACCOUNT_SWITCH_RESET_MESSAGE = "ACP connection reset; current turn interrupted (stream stall)";

export function isAccountBlockedError(error: unknown): boolean {
	if (error instanceof AccountBlockedError) return true;
	const msg = error instanceof Error ? error.message : typeof error === "string" ? error : "";
	return msg.length > 0 && ACCOUNT_BLOCKED_RE.test(msg);
}

export function extractErrorHttpStatus(error: unknown): number | undefined {
	if (isAccountBlockedError(error)) return 403;
	if (isPlainObject(error)) {
		if (error.code === -32000) return 401; // ACP authentication required
		for (const source of [error, error.data]) {
			if (!isPlainObject(source)) continue;
			for (const status of [source.status, source.statusCode, source.errorStatus, source.code]) {
				if (typeof status === "number" && status >= 400 && status <= 599) return status;
			}
		}
	}
	const msg = error instanceof Error ? error.message : typeof error === "string" ? error : "";
	if (msg.startsWith("ACP context too large:")) return undefined;
	if (AUTH_ERROR_RE.test(msg)) return /\b403\b/.test(msg) ? 403 : 401;
	if (RATE_LIMIT_RE.test(msg)) return 429;
	return undefined;
}

export function toAgyProviderError(detail: string): Error {
	const clean = detail.trim();
	if (ACCOUNT_BLOCKED_RE.test(clean)) {
		const msg = /\bHTTP\s+403\b/i.test(clean)
			? clean
			: `Antigravity account blocked (HTTP 403): ${clean}`;
		return new AccountBlockedError(msg);
	}
	if (RATE_LIMIT_RE.test(clean)) {
		// Avoid the literal phrase "rate limit" in the wrapper prefix: OMP's rate-limit
		// classifier checks `includes("rate limit")` (30s RPM cooldown) before `includes("quota")`
		// / `includes("exhausted")` (30m QUOTA_EXHAUSTED + usage-limit fallback chain).
		return new RateLimitError(`Antigravity CLI HTTP 429: ${clean}`);
	}
	return new Error(`Antigravity CLI error: ${clean}`);
}

export function isQuotaOrAuthError(error: unknown): boolean {
	const status = extractErrorHttpStatus(error);
	return status === 429 || status === 401 || status === 403;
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
