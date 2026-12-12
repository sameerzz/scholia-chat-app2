import crypto from 'node:crypto';
import OpenAI from 'openai';
import {
  isValidToolName,
  OPENAI_TOOL_DEFINITIONS,
  TOOL_REPO,
  type ToolName,
} from './tools.ts';

export const SYSTEM_PROMPT =
  "Use tools only when needed. Once the results sufficiently answer the question, respond. Do not repeatedly search for the same information. If a tool fails, use information already retrieved when sufficient. Make at most 3 tool calls per user question. If evidence remains incomplete, explain the limitation. Don't answer any question on your own use external tools if information is asked";

export const MAX_TOOL_CALLS_PER_QUERY = 3;
const MAX_LOOP_ITERATIONS = 5;
const MAX_CHAT_HISTORY_MESSAGES = 60;

export interface SimpleHistoryMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface ToolTraceEntry {
  step: number;
  toolCallId: string;
  tool: string;
  arguments: Record<string, unknown>;
  output: string;
  status: 'success' | 'fallback' | 'skipped_limit';
  durationMs: number;
}

export interface ConversationTurn {
  id: string;
  timestamp: string;
  query: string;
  answer: string;
  model: string;
  toolCallsUsed: number;
  durationMs: number;
  trace: ToolTraceEntry[];
}

export interface AgentQueryResult {
  model: string;
  query: string;
  answer: string;
  toolCallsUsed: number;
  maxToolCalls: number;
  durationMs: number;
  trace: ToolTraceEntry[];
  historyLength: number;
  chat_history: SimpleHistoryMessage[];
  timestamp: string;
}

// In-memory chat history mirroring the Python `chat_history = []` loop
let chatHistory: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [];
let simpleHistory: SimpleHistoryMessage[] = [];
let recordedTurns: ConversationTurn[] = [];

export function getHistorySnapshot(): {
  historyLength: number;
  chat_history: SimpleHistoryMessage[];
  turns: ConversationTurn[];
} {
  return {
    historyLength: chatHistory.length,
    chat_history: simpleHistory,
    turns: recordedTurns,
  };
}

export function clearHistory(): void {
  chatHistory = [];
  simpleHistory = [];
  recordedTurns = [];
}

export function getOpenAIConfig(): {
  apiKeyConfigured: boolean;
  model: string;
  envVarName: string;
} {
  const rawKey = process.env.OPENAI_API_KEY?.trim() ?? '';
  const apiKeyConfigured =
    rawKey.length > 0 &&
    rawKey !== 'YOUR_OPENAI_API_KEY' &&
    rawKey !== 'MY_OPENAI_API_KEY';

  const model = process.env.OPENAI_MODEL?.trim() || 'gpt-5-mini';

  return {
    apiKeyConfigured,
    model,
    envVarName: 'OPENAI_API_KEY',
  };
}

export class MissingApiKeyError extends Error {
  constructor() {
    super(
      'OPENAI_API_KEY is not set in the server environment. Add OPENAI_API_KEY in Vercel Environment Variables (or your .env file).'
    );
    this.name = 'MissingApiKeyError';
  }
}

function parseToolArgs(rawArgs: string): { query: string; parsed: Record<string, unknown> } {
  try {
    const parsed = JSON.parse(rawArgs || '{}');
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      const record = parsed as Record<string, unknown>;
      const queryVal =
        typeof record.query === 'string'
          ? record.query
          : typeof record.__arg1 === 'string'
            ? record.__arg1
            : JSON.stringify(record);
      return { query: queryVal, parsed: record };
    }
  } catch {
    // Fall through to raw string query
  }
  return { query: rawArgs, parsed: { query: rawArgs } };
}

export async function runAgentQuery(params: {
  query: string;
  resetHistory?: boolean;
  model?: string;
  clientHistory?: SimpleHistoryMessage[];
}): Promise<AgentQueryResult> {
  const config = getOpenAIConfig();
  if (!config.apiKeyConfigured) {
    throw new MissingApiKeyError();
  }

  const activeModel = params.model?.trim() || config.model;
  const startedAt = Date.now();

  if (params.resetHistory) {
    clearHistory();
  }

  const usingClientHistory = Array.isArray(params.clientHistory);
  const baseMessages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = usingClientHistory
    ? params.clientHistory!.slice(-MAX_CHAT_HISTORY_MESSAGES).map((m) => ({
        role: m.role,
        content: m.content,
      }))
    : chatHistory;

  const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
  const internalHistory: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [];
  const trace: ToolTraceEntry[] = [];
  let toolCallsUsed = 0;
  let finalAnswer = '';

  for (let iteration = 0; iteration < MAX_LOOP_ITERATIONS; iteration++) {
    const remainingBudget = MAX_TOOL_CALLS_PER_QUERY - toolCallsUsed;

    const messages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [
      { role: 'system', content: SYSTEM_PROMPT },
      ...baseMessages,
      { role: 'user', content: params.query },
      ...internalHistory,
    ];

    const allowTools = remainingBudget > 0 && iteration < MAX_LOOP_ITERATIONS - 1;

    const completion = await client.chat.completions.create({
      model: activeModel,
      messages,
      ...(allowTools ? { tools: OPENAI_TOOL_DEFINITIONS, tool_choice: 'auto' as const } : {}),
    });

    const assistantMessage = completion.choices[0]?.message;
    if (!assistantMessage) {
      throw new Error('Model returned an empty response.');
    }

    const toolCalls = assistantMessage.tool_calls ?? [];

    internalHistory.push({
      role: 'assistant',
      content: assistantMessage.content ?? '',
      ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
    });

    // If the LLM produced a direct answer without tool calls, stop the loop
    if (toolCalls.length === 0) {
      finalAnswer = (assistantMessage.content ?? '').trim();
      break;
    }

    for (const tc of toolCalls) {
      if (tc.type !== 'function') {
        internalHistory.push({
          role: 'tool',
          tool_call_id: tc.id,
          content: 'No output found',
        });
        continue;
      }

      const toolName = tc.function.name;
      const { query: toolQuery, parsed: parsedArgs } = parseToolArgs(tc.function.arguments);
      const stepIndex = trace.length + 1;

      if (toolCallsUsed >= MAX_TOOL_CALLS_PER_QUERY) {
        const limitMsg =
          'Tool call limit (3 per user question) reached. Synthesize the best answer using the information already retrieved, and explain any remaining limitation.';
        trace.push({
          step: stepIndex,
          toolCallId: tc.id,
          tool: toolName,
          arguments: parsedArgs,
          output: limitMsg,
          status: 'skipped_limit',
          durationMs: 0,
        });
        internalHistory.push({
          role: 'tool',
          tool_call_id: tc.id,
          content: limitMsg,
        });
        continue;
      }

      toolCallsUsed += 1;
      const toolStart = Date.now();
      let toolOutput = 'No output found';
      let status: 'success' | 'fallback' = 'success';

      try {
        if (!isValidToolName(toolName)) {
          throw new Error(`Unknown tool: ${toolName}`);
        }
        const executor = TOOL_REPO[toolName as ToolName];
        const rawResult = await executor(toolQuery);
        toolOutput = rawResult && rawResult.trim().length > 0 ? rawResult : 'No output found';
        if (toolOutput === 'No output found') {
          status = 'fallback';
        }
      } catch {
        toolOutput = 'No output found';
        status = 'fallback';
      }

      const toolDurationMs = Date.now() - toolStart;
      trace.push({
        step: stepIndex,
        toolCallId: tc.id,
        tool: toolName,
        arguments: parsedArgs,
        output: toolOutput,
        status,
        durationMs: toolDurationMs,
      });

      internalHistory.push({
        role: 'tool',
        tool_call_id: tc.id,
        content: toolOutput,
      });
    }
  }

  if (!finalAnswer) {
    finalAnswer =
      'I reached the maximum tool-calling steps without producing a final synthesis. Please refine your query or retry.';
  }

  const durationMs = Date.now() - startedAt;
  const timestamp = new Date().toISOString();

  const updatedSimpleHistory: SimpleHistoryMessage[] = [
    ...(usingClientHistory ? params.clientHistory! : simpleHistory),
    { role: 'user' as const, content: params.query },
    { role: 'assistant' as const, content: finalAnswer },
  ].slice(-MAX_CHAT_HISTORY_MESSAGES);

  if (!usingClientHistory) {
    chatHistory.push({ role: 'user', content: params.query });
    chatHistory.push(...internalHistory);
    if (chatHistory.length > MAX_CHAT_HISTORY_MESSAGES) {
      chatHistory = chatHistory.slice(-MAX_CHAT_HISTORY_MESSAGES);
    }
    simpleHistory = updatedSimpleHistory;
  }

  recordedTurns.push({
    id: crypto.randomUUID(),
    timestamp,
    query: params.query,
    answer: finalAnswer,
    model: activeModel,
    toolCallsUsed,
    durationMs,
    trace,
  });
  if (recordedTurns.length > 30) {
    recordedTurns = recordedTurns.slice(-30);
  }

  return {
    model: activeModel,
    query: params.query,
    answer: finalAnswer,
    toolCallsUsed,
    maxToolCalls: MAX_TOOL_CALLS_PER_QUERY,
    durationMs,
    trace,
    historyLength: usingClientHistory ? updatedSimpleHistory.length : chatHistory.length,
    chat_history: updatedSimpleHistory,
    timestamp,
  };
}
