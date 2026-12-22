import { expect, test } from "bun:test";
import type { Message, ToolResultMessage } from "@oh-my-pi/pi-ai";
import {
	buildReplayPromptBlocks, buildToolContinuation, buildToolResultDelivery, computeStructuralTranscriptDigest,
	computeTranscriptDigest, contentToPromptBlocks, PROVIDER_PAYLOAD_TYPE, reconcileConversation,
	setMediaFlattener, snapshotSyncedHistory, type AcpPromptBlock,
} from "../src/reconcile.ts";

const text = (text: string) => ({ type: "text" as const, text });
const image = { type: "image", data: "AA==", mimeType: "image/png" } as const;
const audio = { type: "audio", data: "AQ==", mimeType: "audio/wav" } as const;
const video = { type: "video", data: "Ag==", mimeType: "video/mp4", preview: image } as const;
const user = (...content: unknown[]) => ({ role: "user", timestamp: 1, content }) as Message;
const result = (...content: unknown[]) => ({ role: "toolResult", timestamp: 2, toolCallId: "t", toolName: "read", isError: false, content }) as ToolResultMessage;
const native = { image: true, audio: true };
const textOnly = { image: false, audio: false };
const binary = (blocks: AcpPromptBlock[]) => blocks.filter(block => block.type !== "text");
const joined = (blocks: AcpPromptBlock[]) => blocks.flatMap(block => block.type === "text" ? [block.text] : []).join("\n");

// Distinctive host markers make a locally hard-coded placeholder fail this test.
setMediaFlattener(blocks => blocks.map(block => {
	if (block.type === "video") return block.preview ?? text("host-video");
	if (block.type === "audio") return text("host-audio");
	return block;
}), "host-image");

test("negotiated audio bypasses fallback; video respects preview and image capability", () => {
	const { content } = user(text("before"), audio, video, image, { ...video, preview: undefined }, text("after"));
	expect(contentToPromptBlocks(content, native)).toEqual([text("before"), audio, image, image, text("host-video"), text("after")]);
	expect(contentToPromptBlocks(content)).toEqual([text("before"), text("host-audio"), image, image, text("host-video"), text("after")]);
	expect(contentToPromptBlocks(content, textOnly)).toEqual([
		text("before"), text("host-audio"), text("host-video"), text("host-image"), text("host-video"), text("after"),
	]);
	expect(video.preview).toBe(image);
});

test("cold history, tool results and live steering use the same media policy before byte accounting", () => {
	const history = [user(audio, video), result(video, audio), user(audio, video)];
	const replay = buildReplayPromptBlocks(history, undefined, { media: native });
	expect(binary(replay.blocks)).toEqual([audio, image, image, audio, audio, image]);
	const fallback = buildReplayPromptBlocks(history, undefined, { media: textOnly });
	expect(binary(fallback.blocks)).toEqual([]);
	expect(joined(fallback.blocks).match(/host-audio/g)).toHaveLength(3);
	expect(joined(fallback.blocks).match(/host-video/g)).toHaveLength(3);
	expect(() => buildReplayPromptBlocks([user(audio)], 5, { media: textOnly })).toThrow(/input too large/);
	expect(buildReplayPromptBlocks([user(audio)], 5, { media: native }).blocks).toEqual([audio]);
});

test("tool media is steered through ACP, while host omission markers can stay inline", () => {
	const tool = result(text("caption"), audio, video);
	const inline = buildToolResultDelivery(tool, textOnly);
	expect(inline.prompt).toEqual([]);
	expect(inline.mcp.content).toEqual([text("caption"), text("host-audio"), text("host-video")]);
	for (const detached of [false, true]) {
		const { replies, prompt } = buildToolContinuation([tool], [user(video, audio)], detached, native);
		expect(binary(prompt)).toEqual([audio, image, image, audio]);
		expect(replies.get("t")?.content.every(block => block.type === "text")).toBe(true);
		if (detached) expect(joined(prompt)).toContain("caption");
	}
	const large = buildToolResultDelivery(result(audio, text("x".repeat(200_000)), video), native);
	expect(binary(large.prompt)).toEqual([audio, image]);
});

test("source media changes invalidate live and persisted history even with identical previews", () => {
	const next = user(text("continue"));
	for (const original of [audio, video]) {
		const edited = { ...original, data: "Aw==" };
		expect(computeStructuralTranscriptDigest([user(original)])).not.toBe(computeStructuralTranscriptDigest([user(edited)]));
		for (const make of [user, result]) {
			const first = make(original);
			const changed = make(edited);
			const answer = { role: "assistant", timestamp: 3, content: [text("done")] } as Message;
			const history = [first, answer];
			const synced = snapshotSyncedHistory(history);
			expect(synced.digest).toBe(computeTranscriptDigest(history));
			expect(synced.digest).not.toBe(computeTranscriptDigest([changed, answer]));
			Object.assign(answer, { providerPayload: {
				type: PROVIDER_PAYLOAD_TYPE, conversationId: "c", digest: synced.digest, structureDigest: synced.structureDigest,
			} });
			expect(reconcileConversation([...history, next], synced).kind).toBe("resume");
			expect(reconcileConversation([...history, next], undefined).kind).toBe("resume_session");
			for (const ledger of [synced, undefined]) {
				expect(reconcileConversation([changed, answer, next], ledger).kind).toBe("fresh");
			}
		}
	}
});
