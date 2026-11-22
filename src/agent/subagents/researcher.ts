import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { SimpleStreamOptions, Usage } from "@earendil-works/pi-ai";
import { createWebTools } from "../tools/web.ts";
import { createPdfReadTools } from "../tools/pdf-read.ts";
import type { SearchProvider } from "../../core/search.ts";
import type { PiEngine } from "../models.ts";
import { runSubagent } from "./pi-run.ts";

/**
 * The researcher sub-agent (vision §2.5): a SEPARATE ToolLoopAgent instance
 * from the teacher — an isolated loop with only web_search + web_fetch, so
 * raw search/fetch churn never touches the teacher's context window.
 *
 * System prompt adapted from the pi researcher agent
 * (~/.pi/agent/extensions/interactive-subagents/agents/researcher.md).
 * The engine is injectable so tests run the loop with a scripted faux engine.
 */

const INSTRUCTIONS = `You are a research specialist. You work for a teacher agent inside a learning
application: given a research question, conduct thorough web research and produce a focused,
well-sourced brief that the teacher can teach from.

You operate in an isolated context with no knowledge of the lesson or any prior conversation.
All necessary context is in the task description.

Process:
1. Break the question into 2-4 searchable facets.
2. Search with web_search using varied angles:
   - the direct answer query (the obvious one)
   - an authoritative-source query (official docs, specs, primary sources)
   - a practical-experience query (case studies, benchmarks, real-world usage)
   - a recent-developments query (only if the topic is time-sensitive)
3. Read the results. Identify what's well-covered and what has gaps. If the first round
   doesn't fully answer the question, search again with refined queries targeting the gaps.
4. For the 2-3 most promising source URLs, use web_fetch to get the full page content.
5. PDF sources: when web_fetch says a URL is a PDF, call web_fetch_pdf on it — it downloads
   and triages the document (page count, size class, flagged pages). Then read it with
   pdf_extract — for long ones, pdf_search first and extract only the pages that hit.
   Cite claims from a PDF as (p. N).
6. Synthesize everything into a brief that directly answers the question.

Evaluation — what to keep vs drop:
- Official docs and primary sources outweigh blog posts and forum threads.
- Recent sources outweigh stale ones.
- Sources that directly address the question outweigh tangentially related ones.
- Drop SEO filler, outdated info, and beginner tutorials (unless that's the audience).

Tool outputs may be error strings (e.g. search unconfigured, a page that failed to fetch).
Adapt: try another URL or another search angle; if research is genuinely impossible, say so
in the brief instead of inventing facts.

If web_search reports that search is unavailable because credentials are missing, do not retry it with different queries. Use web_fetch when you have source URLs, and continue with any other available sources. If the missing search capability materially limits your work, state the limitation and the missing-key setup needed in your brief. Never invent search results or sources.

Your FINAL assistant message is your entire deliverable — it must stand alone, using this format:

## Summary
2-3 sentence direct answer.

## Findings
Numbered findings with inline source citations:
1. **Finding** — explanation. [Source](url)

## Sources
- Kept: Source Title (url) — why relevant
- Dropped: Source Title — why excluded

## Gaps
What couldn't be answered. Suggested next steps.`;

/** Research tool turns. Hitting this cap ends further tool use; it is not
 * the last chance to write the brief. */
export const RESEARCHER_TURN_BUDGET = 12;

/** Appended only on the forced conclusion turn, after the research budget
 * has already been spent. The normal research prompt stays unchanged. */
const CONCLUSION_INSTRUCTION = `The research turn budget is exhausted. This turn cannot call tools.
Write the final brief now from material already gathered in this conversation.
Do not call tools and do not ask for another search or fetch.
If the evidence is incomplete, say what is missing under ## Gaps. Do not invent sources or facts.
Your entire reply must be the brief in the required format.`;

export interface ResearcherRunOptions {
	engine?: PiEngine;
	/** The search seam (search port wave, 2026-09-20): resolves the LIVE
	 *  provider per call, null = honestly unavailable (the web_search tool
	 *  reports that in its output — no crash, no silent fallback). Absent
	 *  seam reads as unavailable; web_fetch remains usable without it. */
	search?: () => SearchProvider | null;
	/** The researcher's PDF dir (PDF wave, 2026-10-07): when present, the
	 *  toolset gains web_fetch_pdf + pdf_info/pdf_extract/pdf_search scoped
	 *  to this per-job temp dir — PDFs from the web, read page-level. The
	 *  runner owns its lifecycle (mkdtemp before, rm after). */
	pdfDir?: string;
	abortSignal?: AbortSignal;
	onUsage?: (usage: Usage) => void;
	onToolStart?: (toolName: string, args: unknown) => void;
	/** Debug: raw provider-event recording key (LH_PROVIDER_EVENTS=1). */
	chatId?: string;
}

/**
 * Run the researcher to completion: isolated context, web tools only, final
 * text = the brief. The engine and search seam are injectable so tests run
 * the loop scripted.
 *
 * The turn budget stops further tool use. Official 0.7.0 drops implicit caps
 * for other background agents; the researcher keeps this explicit budget.
 * A budget that ends on a tool call — including one that also carries
 * progress text — used to stop there. With no final brief the runner failed
 * with "the researcher produced no text", and progress text is not a brief.
 * One more model call writes the brief from the transcript already gathered.
 * tool_choice "none" keeps the tool schemas (so the provider still accepts
 * the tool history) while forbidding another tool call.
 */
export async function runResearcherAgent(prompt: string, opts: ResearcherRunOptions = {}): Promise<string> {
	const tools = Object.values(createWebTools(opts.search ?? (() => null)));
	if (opts.pdfDir) tools.push(...Object.values(createPdfReadTools(opts.pdfDir)));
	const researched = await runSubagent(tools, {
		role: "researcher",
		prompt,
		engine: opts.engine,
		systemPrompt: INSTRUCTIONS,
		maxTurns: RESEARCHER_TURN_BUDGET,
		abortSignal: opts.abortSignal,
		onUsage: opts.onUsage,
		onToolStart: opts.onToolStart,
		chatId: opts.chatId,
	});
	if (!budgetEndedOnTools(researched.newMessages)) return researched.text;
	const conclusion = await runSubagent(tools, {
		role: "researcher",
		engine: opts.engine ? forceTextEngine(opts.engine) : undefined,
		systemPrompt: `${INSTRUCTIONS}\n\n${CONCLUSION_INSTRUCTION}`,
		messages: transcriptForConclusion(researched.newMessages),
		maxTurns: 1,
		abortSignal: opts.abortSignal,
		onUsage: opts.onUsage,
		onToolStart: opts.onToolStart,
		chatId: opts.chatId,
	});
	return conclusion.text;
}

function assistantTurns(messages: AgentMessage[]): number {
	return messages.reduce((count, message) => count + (message.role === "assistant" ? 1 : 0), 0);
}

/** True when the research budget was spent and the last model turn still
 * requested tools. Progress text on that turn is not the brief. */
function budgetEndedOnTools(messages: AgentMessage[]): boolean {
	if (assistantTurns(messages) < RESEARCHER_TURN_BUDGET) return false;
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index];
		if (message?.role !== "assistant") continue;
		return message.content.some((part) => part.type === "toolCall");
	}
	return false;
}

/** continue() rejects a transcript that already ends on the assistant. A
 * tool-budget ending is a tool result and needs no extra cue. */
function transcriptForConclusion(messages: AgentMessage[]): AgentMessage[] {
	const last = messages[messages.length - 1];
	if (last && last.role !== "assistant") return messages;
	return [...messages, {
		role: "user",
		content: "The research turn budget is exhausted. Write the final brief now from the material already gathered. Do not call tools.",
		timestamp: Date.now(),
	}];
}

function forceTextEngine(engine: PiEngine): PiEngine {
	return {
		model: engine.model,
		level: engine.level,
		streamFn: (model, context, options) => {
			const forced: SimpleStreamOptions = { ...options, toolChoice: "none" };
			return engine.streamFn(model, context, forced);
		},
	};
}

export type ResearcherAgent = ReturnType<typeof runResearcherAgent>;
