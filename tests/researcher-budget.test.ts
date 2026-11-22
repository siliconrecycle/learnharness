/** The researcher turn budget must not end on a tool-only turn.
 * A full budget of tool calls forces one written conclusion from the
 * gathered transcript. A brief produced before that cap is returned as-is.
 */

import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { createFauxCore, fauxAssistantMessage, fauxText, fauxToolCall, type FauxResponseStep, type TranscriptContext } from "@earendil-works/pi-ai";
import { RESEARCHER_TURN_BUDGET, runResearcherAgent } from "../src/agent/subagents/researcher.ts";
import type { SearchProvider } from "../src/core/search.ts";

const QUESTION = "multi-hop literature question";
const GATHERED = "gathered-fact-alpha";
const CONCLUSION = `## Summary
Alpha holds in the gathered literature. [Alpha](https://example.com/alpha)

## Findings
1. **Alpha** — ${GATHERED}. [Alpha](https://example.com/alpha)

## Gaps
The turn budget ended before another hop.`;

function systemText(context: TranscriptContext): string {
	const system = context.messages.find((message) => message.role === "system");
	assert.ok(system && system.role === "system");
	assert.equal(typeof system.content, "string");
	return system.content as string;
}

function hasSearchTool(context: TranscriptContext): boolean {
	return context.messages.some((message) => message.role === "system" && message.toolsAdded?.some((tool) => tool.name === "web_search"));
}

function searchProvider(queries: string[]): () => SearchProvider {
	return () => ({
		id: "tavily",
		async search(query: string) {
			queries.push(query);
			return [{ title: "Alpha", url: "https://example.com/alpha", snippet: GATHERED }];
		},
	});
}

function toolTurn(index: number): FauxResponseStep {
	return (context, options) => {
		assert.equal(options?.toolChoice, undefined, "research turns can still call tools");
		assert.doesNotMatch(systemText(context), /turn budget is exhausted/);
		assert.equal(hasSearchTool(context), true);
		return fauxAssistantMessage(
			[fauxToolCall("web_search", { query: `facet ${index}` }, { id: `search-${index}` })],
			{ stopReason: "toolUse" },
		);
	};
}

describe("researcher turn budget", () => {
	it("returns a written brief when every budgeted turn is a tool call", async () => {
		const queries: string[] = [];
		const usage: number[] = [];
		const steps: FauxResponseStep[] = Array.from({ length: RESEARCHER_TURN_BUDGET }, (_, index) => toolTurn(index));
		steps.push((context, options) => {
			assert.equal(options?.toolChoice, "none", "the conclusion turn is forbidden from calling tools");
			const prompt = systemText(context);
			assert.match(prompt, /The research turn budget is exhausted/);
			assert.match(prompt, /material already gathered in this conversation/);
			assert.match(prompt, /## Summary/);
			assert.equal(hasSearchTool(context), true, "tool schemas stay available so tool history remains valid");
			const transcript = JSON.stringify(context.messages);
			assert.match(transcript, new RegExp(GATHERED));
			assert.match(transcript, new RegExp(QUESTION));
			return fauxAssistantMessage([fauxText(CONCLUSION)]);
		});
		const faux = createFauxCore({});
		faux.setResponses(steps);
		const brief = await runResearcherAgent(QUESTION, {
			engine: { model: faux.getModel(), streamFn: faux.streamSimple },
			search: searchProvider(queries),
			onUsage: () => usage.push(usage.length + 1),
		});
		assert.equal(brief, CONCLUSION);
		assert.doesNotMatch(brief, /produced no text/);
		assert.equal(queries.length, RESEARCHER_TURN_BUDGET, "the conclusion turn does not search again");
		assert.deepEqual(usage, Array.from({ length: RESEARCHER_TURN_BUDGET + 1 }, (_, index) => index + 1));
		assert.equal(faux.getPendingResponseCount(), 0);
		assert.equal(faux.state.callCount, RESEARCHER_TURN_BUDGET + 1);
	});

	it("returns a brief produced before the cap and does not force a conclusion", async () => {
		const brief = "## Summary\nAnswered before the cap. [Source](https://example.com/early)";
		const queries: string[] = [];
		const faux = createFauxCore({});
		faux.setResponses([
			(context, options) => {
				assert.equal(options?.toolChoice, undefined);
				assert.doesNotMatch(systemText(context), /turn budget is exhausted/);
				return fauxAssistantMessage(
					[fauxToolCall("web_search", { query: "early" }, { id: "early-search" })],
					{ stopReason: "toolUse" },
				);
			},
			(context, options) => {
				assert.equal(options?.toolChoice, undefined);
				assert.doesNotMatch(systemText(context), /turn budget is exhausted/);
				return fauxAssistantMessage([fauxText(brief)]);
			},
		]);
		assert.equal(await runResearcherAgent("Answer the easy question", {
			engine: { model: faux.getModel(), streamFn: faux.streamSimple },
			search: searchProvider(queries),
		}), brief);
		assert.deepEqual(queries, ["early"]);
		assert.equal(faux.state.callCount, 2);
		assert.equal(faux.getPendingResponseCount(), 0);
	});

	it("does not treat progress text on the last tool turn as the brief", async () => {
		const queries: string[] = [];
		const steps: FauxResponseStep[] = Array.from({ length: RESEARCHER_TURN_BUDGET }, (_, index) => (context, options) => {
			assert.equal(options?.toolChoice, undefined);
			assert.doesNotMatch(systemText(context), /turn budget is exhausted/);
			return fauxAssistantMessage([
				fauxText(`Searching ${index}; this is progress only.`),
				fauxToolCall("web_search", { query: `facet ${index}` }, { id: `progress-${index}` }),
			], { stopReason: "toolUse" });
		});
		steps.push((context, options) => {
			assert.equal(options?.toolChoice, "none");
			assert.match(systemText(context), /turn budget is exhausted/);
			assert.match(JSON.stringify(context.messages), /gathered-fact-alpha/);
			return fauxAssistantMessage([fauxText(CONCLUSION)]);
		});
		const faux = createFauxCore({});
		faux.setResponses(steps);
		const brief = await runResearcherAgent(QUESTION, {
			engine: { model: faux.getModel(), streamFn: faux.streamSimple },
			search: searchProvider(queries),
		});
		assert.equal(brief, CONCLUSION);
		assert.doesNotMatch(brief, /progress only/);
		assert.equal(queries.length, RESEARCHER_TURN_BUDGET);
		assert.equal(faux.state.callCount, RESEARCHER_TURN_BUDGET + 1);
	});

	it("returns a brief written on the last budgeted turn without an extra call", async () => {
		const brief = "## Summary\nWritten on the last research turn. [Source](https://example.com/last)";
		const queries: string[] = [];
		const steps: FauxResponseStep[] = Array.from({ length: RESEARCHER_TURN_BUDGET - 1 }, (_, index) => toolTurn(index));
		steps.push((context, options) => {
			assert.equal(options?.toolChoice, undefined);
			assert.doesNotMatch(systemText(context), /turn budget is exhausted/);
			return fauxAssistantMessage([fauxText(brief)]);
		});
		const faux = createFauxCore({});
		faux.setResponses(steps);
		assert.equal(await runResearcherAgent(QUESTION, {
			engine: { model: faux.getModel(), streamFn: faux.streamSimple },
			search: searchProvider(queries),
		}), brief);
		assert.equal(queries.length, RESEARCHER_TURN_BUDGET - 1);
		assert.equal(faux.state.callCount, RESEARCHER_TURN_BUDGET);
		assert.equal(faux.getPendingResponseCount(), 0);
	});

	it("does not force a conclusion when the model stops with no text before the cap", async () => {
		const faux = createFauxCore({});
		faux.setResponses([fauxAssistantMessage([fauxText("   ")])]);
		const text = await runResearcherAgent("Stop immediately", {
			engine: { model: faux.getModel(), streamFn: faux.streamSimple },
		});
		assert.equal(text.trim(), "");
		assert.equal(faux.state.callCount, 1);
	});
});
