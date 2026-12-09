import type { UsageLimit, UsageProvider, UsageReport, UsageStatus, UsageWindow } from "@oh-my-pi/pi-ai";
import { readAgyAccountFingerprint } from "./account-switch.ts";
import { PROVIDER_ID, resolveAgyBinary } from "./models.ts";
import { detachedSpawnOption, killProcessTree } from "./utils.ts";

const HOUR_MS = 60 * 60 * 1000;
const DAY_MS = 24 * HOUR_MS;
const WEEK_MS = 7 * DAY_MS;
const DEFAULT_USAGE_TIMEOUT_MS = 20_000;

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
	/** Injectable runner for deterministic tests. */
	runCommand?: (binary: string, signal?: AbortSignal) => Promise<{ stdout: string; stderr: string; exitCode: number }>;
	/** Injectable account email lookup for deterministic tests. */
	readAccountEmail?: () => Promise<string | undefined>;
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
	const readEmail =
		options.readAccountEmail ??
		(async () => {
			try {
				const fp = await readAgyAccountFingerprint();
				return fp?.email;
			} catch {
				return undefined;
			}
		});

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
			try {
				const [cmdResult, email] = await Promise.all([
					options.runCommand
						? options.runCommand(binary, params.signal)
						: defaultRunUsageCommand(binary, timeoutMs, params.signal),
					readEmail(),
				]);
				if (params.signal?.aborted) return null;
				if (cmdResult.exitCode !== 0) {
					ctx.logger?.debug("agy usage command failed", {
						exitCode: cmdResult.exitCode,
						stderr: cmdResult.stderr.slice(0, 500),
					});
					return null;
				}
				const report = parseAgyUsageJson(cmdResult.stdout, { email });
				if (!report) {
					ctx.logger?.debug("agy usage output did not contain quota limits", {
						stdoutPreview: cmdResult.stdout.slice(0, 300),
					});
				}
				return report;
			} catch (error) {
				ctx.logger?.debug("agy usage fetch threw", {
					error: error instanceof Error ? error.message : String(error),
				});
				return null;
			}
		},
	};
}
