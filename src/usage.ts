import { randomBytes } from "node:crypto";
import { mkdir, readFile, rename, stat, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type { UsageLimit, UsageProvider, UsageReport, UsageStatus, UsageWindow } from "@oh-my-pi/pi-ai";
import {
	type AgyAccountFingerprint,
	getSharedAccountMonitor,
	readAgyAccountFingerprint,
} from "./account-switch.ts";
import { PROVIDER_ID, resolveAgyBinary } from "./models.ts";
import { detachedSpawnOption, isPlainObject, killProcessTree } from "./utils.ts";

const HOUR_MS = 60 * 60 * 1000;
const DAY_MS = 24 * HOUR_MS;
const WEEK_MS = 7 * DAY_MS;
const DEFAULT_USAGE_TIMEOUT_MS = 20_000;
const DEFAULT_USAGE_CACHE_TTL_MS = 5 * 60_000;
const CROSS_PROCESS_LOCK_MAX_AGE_MS = 15_000;
const CROSS_PROCESS_LOCK_WAIT_MS = 3_000;
const CROSS_PROCESS_LOCK_POLL_MS = 250;

export interface AgyUsageBucketRaw {
	id?: unknown;
	name?: unknown;
	description?: unknown;
	window?: unknown;
	remaining_fraction?: unknown;
	reset_time?: unknown;
}

export interface AgyUsageGroupRaw {
	name?: unknown;
	description?: unknown;
	buckets?: unknown;
}

export interface AgyUsageCommandPayload {
	conversation_id?: unknown;
	status?: unknown;
	command?: {
		name?: unknown;
		data?: {
			description?: unknown;
			groups?: unknown;
		};
	};
}

export interface AgyUsageProviderOptions {
	binary?: string;
	timeoutMs?: number;
	/** Cross-process cache TTL in ms (default 5 minutes; 0 disables caching). */
	cacheTtlMs?: number;
	/** Explicit shared disk cache file path (`null` disables disk cache). */
	cacheFilePath?: string | null;
	/** Clock seam for deterministic testing. */
	now?: () => number;
	/** Injectable runner for deterministic tests. */
	runCommand?: (binary: string, signal?: AbortSignal) => Promise<{ stdout: string; stderr: string; exitCode: number }>;
	/** Injectable account email lookup for deterministic tests. */
	readAccountEmail?: () => Promise<string | undefined>;
	/** Injectable account fingerprint lookup for deterministic tests. */
	readAccountFingerprint?: () => Promise<AgyAccountFingerprint | undefined>;
}

interface DiskUsageCacheRecord {
	version: 1;
	binary: string;
	accountId: string;
	fetchedAt: number;
	report: UsageReport;
}

function defaultUsageCacheFilePath(): string {
	const uid = typeof process.getuid === "function" ? String(process.getuid()) : "user";
	return path.join(tmpdir(), `omp-antigravity-acp-usage-cache-${uid}.json`);
}

function resolveUsageCacheTtlMs(explicit: number | undefined): number {
	if (explicit !== undefined) return Math.max(0, explicit);
	const raw = process.env.PI_AGY_USAGE_CACHE_TTL_MS?.trim();
	if (raw !== undefined && raw.length > 0) {
		const parsed = Number.parseInt(raw, 10);
		if (Number.isFinite(parsed) && parsed >= 0) return parsed;
	}
	return DEFAULT_USAGE_CACHE_TTL_MS;
}

async function readDiskUsageCache(
	cacheFilePath: string,
	binary: string,
	accountId: string,
	ttlMs: number,
	nowMs: number,
): Promise<UsageReport | null> {
	if (ttlMs <= 0) return null;
	try {
		const raw = await readFile(cacheFilePath, "utf8");
		const parsed = JSON.parse(raw) as unknown;
		if (!isPlainObject(parsed)) return null;
		if (
			parsed.version !== 1 ||
			parsed.binary !== binary ||
			parsed.accountId !== accountId ||
			typeof parsed.fetchedAt !== "number" ||
			!isPlainObject(parsed.report)
		) {
			return null;
		}
		if (nowMs - parsed.fetchedAt >= ttlMs || parsed.fetchedAt > nowMs + 60_000) {
			return null;
		}
		return parsed.report as unknown as UsageReport;
	} catch {
		return null;
	}
}

async function writeDiskUsageCache(
	cacheFilePath: string,
	record: DiskUsageCacheRecord,
): Promise<void> {
	const dir = path.dirname(cacheFilePath);
	const tmpPath = `${cacheFilePath}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
	try {
		await mkdir(dir, { recursive: true, mode: 0o700 });
		await writeFile(tmpPath, JSON.stringify(record), { encoding: "utf8", mode: 0o600 });
		await rename(tmpPath, cacheFilePath);
	} catch {
		await unlink(tmpPath).catch(() => undefined);
	}
}

async function isFreshLockPresent(lockPath: string, nowMs: number): Promise<boolean> {
	try {
		const st = await stat(lockPath);
		return nowMs - st.mtimeMs < CROSS_PROCESS_LOCK_MAX_AGE_MS;
	} catch {
		return false;
	}
}

async function sleepWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
	if (signal?.aborted) return;
	await new Promise<void>(resolve => {
		const timer = setTimeout(() => {
			signal?.removeEventListener("abort", onAbort);
			resolve();
		}, ms);
		timer.unref?.();
		const onAbort = () => {
			clearTimeout(timer);
			resolve();
		};
		signal?.addEventListener("abort", onAbort, { once: true });
	});
}

function parseWindowSpec(rawWindow: string | undefined, fallbackName: string | undefined): Omit<UsageWindow, "resetsAt"> | undefined {
	const w = rawWindow?.trim().toLowerCase();
	if (!w) return undefined;
	if (w === "weekly" || w === "7d") {
		return { id: "7d", label: "Weekly", durationMs: WEEK_MS };
	}
	if (w === "5h") {
		return { id: "5h", label: "5 Hour", durationMs: 5 * HOUR_MS };
	}
	if (w === "daily" || w === "1d" || w === "24h") {
		return { id: "1d", label: "Daily", durationMs: DAY_MS };
	}
	const hoursMatch = w.match(/^(\d+)h$/);
	if (hoursMatch) {
		const hours = Number.parseInt(hoursMatch[1]!, 10);
		return { id: `${hours}h`, label: `${hours} Hour`, durationMs: hours * HOUR_MS };
	}
	const daysMatch = w.match(/^(\d+)d$/);
	if (daysMatch) {
		const days = Number.parseInt(daysMatch[1]!, 10);
		return { id: `${days}d`, label: `${days} Day`, durationMs: days * DAY_MS };
	}
	return { id: w, label: fallbackName?.trim() || w };
}

function parseResetTimestamp(raw: unknown): number | undefined {
	if (typeof raw !== "string" || !raw.trim()) return undefined;
	const ms = Date.parse(raw);
	// `agy usage --json` reports epoch 0 ("1970-01-01T00:00:00Z") for untouched quota buckets.
	if (!Number.isFinite(ms) || ms <= 0) return undefined;
	return ms;
}

function classifyUsageStatus(usedFraction: number): UsageStatus {
	if (usedFraction >= 1) return "exhausted";
	if (usedFraction >= 0.9) return "warning";
	return "ok";
}

function extractJsonObject(stdout: string): unknown {
	const trimmed = stdout.trim();
	if (!trimmed) return undefined;
	try {
		return JSON.parse(trimmed);
	} catch {
		const start = trimmed.indexOf("{");
		const end = trimmed.lastIndexOf("}");
		if (start >= 0 && end > start) {
			try {
				return JSON.parse(trimmed.slice(start, end + 1));
			} catch {
				return undefined;
			}
		}
		return undefined;
	}
}

export function parseAgyUsageJson(
	stdout: string,
	options?: { now?: number; email?: string },
): UsageReport | null {
	const parsed = extractJsonObject(stdout) as AgyUsageCommandPayload | undefined;
	if (!parsed || typeof parsed !== "object") return null;
	if (typeof parsed.status === "string" && parsed.status.toUpperCase() !== "SUCCESS") {
		return null;
	}
	const groups = parsed.command?.data?.groups;
	if (!Array.isArray(groups)) return null;

	const limits: UsageLimit[] = [];
	const fetchedAt = options?.now ?? Date.now();

	for (const rawGroup of groups as AgyUsageGroupRaw[]) {
		if (!rawGroup || typeof rawGroup !== "object") continue;
		const groupName = typeof rawGroup.name === "string" && rawGroup.name.trim() ? rawGroup.name.trim() : "Antigravity";
		const groupDescription =
			typeof rawGroup.description === "string" && rawGroup.description.trim()
				? rawGroup.description.trim()
				: undefined;
		const buckets = Array.isArray(rawGroup.buckets) ? (rawGroup.buckets as AgyUsageBucketRaw[]) : [];

		for (const bucket of buckets) {
			if (!bucket || typeof bucket !== "object") continue;
			if (typeof bucket.remaining_fraction !== "number" || !Number.isFinite(bucket.remaining_fraction)) continue;

			const remainingFraction = Math.max(0, Math.min(1, bucket.remaining_fraction));
			const usedFraction = Math.max(0, Math.min(1, 1 - remainingFraction));
			const usedPercent = Math.round(usedFraction * 1000) / 10;
			const remainingPercent = Math.round(remainingFraction * 1000) / 10;

			const bucketId =
				typeof bucket.id === "string" && bucket.id.trim()
					? bucket.id.trim()
					: `${groupName.toLowerCase().replace(/[^a-z0-9]+/g, "-")}-${String(bucket.window ?? limits.length)}`;
			const bucketName = typeof bucket.name === "string" && bucket.name.trim() ? bucket.name.trim() : undefined;
			const rawWindow = typeof bucket.window === "string" ? bucket.window : undefined;
			const windowSpec = parseWindowSpec(rawWindow, bucketName);
			const resetsAt = parseResetTimestamp(bucket.reset_time);
			const window: UsageWindow | undefined = windowSpec
				? {
						...windowSpec,
						...(resetsAt !== undefined ? { resetsAt } : {}),
					}
				: resetsAt !== undefined
					? { id: bucketId, label: bucketName ?? bucketId, resetsAt }
					: undefined;

			const label = window?.label ? `${groupName} (${window.label})` : bucketName ? `${groupName} (${bucketName})` : groupName;

			limits.push({
				id: bucketId,
				label,
				scope: {
					provider: PROVIDER_ID,
					tier: groupName,
					...(window ? { windowId: window.id } : {}),
					shared: true,
				},
				...(window ? { window } : {}),
				amount: {
					used: usedPercent,
					limit: 100,
					remaining: remainingPercent,
					usedFraction,
					remainingFraction,
					unit: "percent",
				},
				status: classifyUsageStatus(usedFraction),
				...(groupDescription ? { notes: [groupDescription] } : {}),
			});
		}
	}

	if (limits.length === 0) return null;

	const metadata: Record<string, unknown> = {};
	if (options?.email) metadata.email = options.email;

	return {
		provider: PROVIDER_ID,
		fetchedAt,
		limits,
		...(Object.keys(metadata).length > 0 ? { metadata } : {}),
		raw: parsed,
	};
}

async function defaultRunUsageCommand(
	binary: string,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<{ stdout: string; stderr: string; exitCode: number }> {
	if (signal?.aborted) {
		throw new Error("Usage fetch aborted");
	}
	const spawnOpts = detachedSpawnOption();
	const proc = Bun.spawn([binary, "usage", "--json"], {
		stdout: "pipe",
		stderr: "pipe",
		...spawnOpts,
		env: { ...process.env, AGY_CLI_DISABLE_AUTO_UPDATE: "1" },
	});
	const killProc = () => {
		killProcessTree(proc, Boolean(spawnOpts.detached));
	};
	const timer = setTimeout(killProc, timeoutMs);
	timer.unref?.();
	signal?.addEventListener("abort", killProc, { once: true });
	try {
		const [stdout, stderr, exitCode] = await Promise.all([
			new Response(proc.stdout).text(),
			new Response(proc.stderr).text(),
			proc.exited,
		]);
		return { stdout, stderr, exitCode };
	} finally {
		clearTimeout(timer);
		signal?.removeEventListener("abort", killProc);
	}
}

export function createAgyUsageProvider(options: AgyUsageProviderOptions = {}): UsageProvider {
	const timeoutMs = options.timeoutMs ?? DEFAULT_USAGE_TIMEOUT_MS;
	const now = options.now ?? Date.now;
	const cacheFilePath =
		options.cacheFilePath !== undefined
			? options.cacheFilePath
			: options.runCommand
				? null
				: defaultUsageCacheFilePath();
	const readFingerprint = async (): Promise<AgyAccountFingerprint | undefined> => {
		if (options.readAccountFingerprint) {
			return options.readAccountFingerprint().catch(() => undefined);
		}
		if (options.readAccountEmail) {
			const email = await options.readAccountEmail().catch(() => undefined);
			return email ? { id: `email:${email}`, email } : undefined;
		}
		try {
			return (
				(await getSharedAccountMonitor().probeIfStale(1_500)) ??
				(await readAgyAccountFingerprint())
			);
		} catch {
			return undefined;
		}
	};

	let inFlight: Promise<UsageReport | null> | undefined;
	let memCache: { binary: string; accountId: string; fetchedAt: number; report: UsageReport } | undefined;

	return {
		id: PROVIDER_ID,
		cacheVersion: 1,
		validatesCredentials: false,
		retainLastGoodOnFailure: true,
		failureBackoffMs: 60_000,
		usesRequestKey: true,
		supports(params) {
			return params.provider === PROVIDER_ID;
		},
		async fetchUsage(params, ctx) {
			if (params.signal?.aborted) return null;
			const binary = options.binary ?? resolveAgyBinary();
			const ttlMs = resolveUsageCacheTtlMs(options.cacheTtlMs);
			const fp = await readFingerprint();
			if (params.signal?.aborted) return null;
			const accountId = fp?.id ?? "unknown";
			const email = fp?.email;
			const nowMs = now();

			// 1. Fast in-memory cache hit (scoped by binary + accountId so account switches invalidate instantly).
			if (
				ttlMs > 0 &&
				memCache &&
				memCache.binary === binary &&
				memCache.accountId === accountId &&
				nowMs - memCache.fetchedAt < ttlMs
			) {
				return memCache.report;
			}

			// 2. Cross-process disk cache hit (prevents multi-window OMP instances from spawning
			//    duplicate `agy usage --json` language-server processes every 5 minutes).
			if (cacheFilePath && ttlMs > 0) {
				const cached = await readDiskUsageCache(cacheFilePath, binary, accountId, ttlMs, nowMs);
				if (cached) {
					memCache = { binary, accountId, fetchedAt: cached.fetchedAt, report: cached };
					return cached;
				}
			}

			// 3. In-process singleflight coalescing.
			if (inFlight) {
				return inFlight;
			}

			const run = (async (): Promise<UsageReport | null> => {
				const lockPath = cacheFilePath ? `${cacheFilePath}.lock` : undefined;
				let ownsLock = false;
				try {
					// Brief cross-process anti-herd wait if a sibling OMP window is actively fetching.
					if (cacheFilePath && lockPath && ttlMs > 0 && (await isFreshLockPresent(lockPath, now()))) {
						const deadline = now() + CROSS_PROCESS_LOCK_WAIT_MS;
						while (now() < deadline && !params.signal?.aborted) {
							await sleepWithSignal(CROSS_PROCESS_LOCK_POLL_MS, params.signal);
							const hit = await readDiskUsageCache(cacheFilePath, binary, accountId, ttlMs, now());
							if (hit) {
								memCache = { binary, accountId, fetchedAt: hit.fetchedAt, report: hit };
								return hit;
							}
							if (!(await isFreshLockPresent(lockPath, now()))) break;
						}
						if (params.signal?.aborted) return null;
					}

					if (lockPath && ttlMs > 0) {
						try {
							await writeFile(lockPath, `${process.pid}\n`, { encoding: "utf8", mode: 0o600 });
							ownsLock = true;
						} catch {
							// Best-effort lock only
						}
					}

					const cmdResult = options.runCommand
						? await options.runCommand(binary, params.signal)
						: await defaultRunUsageCommand(binary, timeoutMs, params.signal);
					if (params.signal?.aborted) return null;
					if (cmdResult.exitCode !== 0) {
						ctx.logger?.debug("agy usage command failed", {
							exitCode: cmdResult.exitCode,
							stderr: cmdResult.stderr.slice(0, 500),
						});
						return null;
					}
					const fetchedAt = now();
					const report = parseAgyUsageJson(cmdResult.stdout, { email, now: fetchedAt });
					if (!report) {
						ctx.logger?.debug("agy usage output did not contain quota limits", {
							stdoutPreview: cmdResult.stdout.slice(0, 300),
						});
						return null;
					}
					if (ttlMs > 0) {
						memCache = { binary, accountId, fetchedAt, report };
						if (cacheFilePath) {
							await writeDiskUsageCache(cacheFilePath, {
								version: 1,
								binary,
								accountId,
								fetchedAt,
								report,
							});
						}
					}
					return report;
				} catch (error) {
					ctx.logger?.debug("agy usage fetch threw", {
						error: error instanceof Error ? error.message : String(error),
					});
					return null;
				} finally {
					if (ownsLock && lockPath) {
						await unlink(lockPath).catch(() => undefined);
					}
				}
			})();

			inFlight = run;
			try {
				return await run;
			} finally {
				if (inFlight === run) inFlight = undefined;
			}
		},
	};
}
