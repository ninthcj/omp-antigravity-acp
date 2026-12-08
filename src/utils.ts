import { createHash } from "node:crypto";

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
