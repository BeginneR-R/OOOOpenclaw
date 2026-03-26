import * as fsSync from "node:fs";
import fs from "node:fs/promises";
import path from "node:path";

export type DialogueTurnRole =
  | "user"
  | "assistant"
  | "tool"
  | "reflection"
  | "thinking"
  | "compaction"
  | "error"
  | "unknown";

export type DialogueTurn = {
  role: DialogueTurnRole;
  content: string;
  timestamp: number;
  phase?: string;
  toolCallId?: string;
  toolName?: string;
  toolArgs?: Record<string, unknown>;
  toolResult?: unknown;
  isError?: boolean;
};

export type DialogueSession = {
  sessionKey: string;
  runId: string;
  taskId?: string;
  turns: DialogueTurn[];
  startTime: number;
  endTime?: number;
};

export interface DialogueEvent {
  runId: string;
  sessionKey: string;
  taskId?: string;
  stream: string;
  data?: Record<string, unknown>;
  seq?: number;
}

class DialogueTracker {
  private sessions = new Map<string, DialogueSession>();
  private lastTurnByKey = new Map<string, DialogueTurn>();
  public storagePath: string;

  constructor(storagePath: string) {
    this.storagePath = storagePath;
  }

  startSession(sessionKey: string, runId: string, taskId?: string) {
    const session: DialogueSession = {
      sessionKey,
      runId,
      taskId,
      turns: [],
      startTime: Date.now(),
    };
    this.sessions.set(runId, session);
    console.log(`[DialogueTracker] Started session: ${runId}`);
    return session;
  }

  addOrUpdateTurn(runId: string, turn: DialogueTurn, mergeKey?: string) {
    const session = this.sessions.get(runId);
    if (!session) {
      console.warn(`[DialogueTracker] Session ${runId} not found, creating new session`);
      this.startSession("", runId);
      return this.addOrUpdateTurn(runId, turn, mergeKey);
    }

    if (mergeKey) {
      const lastTurn = this.lastTurnByKey.get(mergeKey);
      if (lastTurn && canMergeTurns(lastTurn, turn)) {
        mergeTurns(lastTurn, turn);
        return;
      }
      this.lastTurnByKey.set(mergeKey, turn);
    }

    session.turns.push(turn);
  }

  finalizeTurn(runId: string, mergeKey: string) {
    this.lastTurnByKey.delete(mergeKey);
  }

  endSession(runId: string) {
    const session = this.sessions.get(runId);
    if (session) {
      session.endTime = Date.now();
      this.persistSession(session);
      this.sessions.delete(runId);
      return session;
    }
    return null;
  }

  getSession(runId: string) {
    return this.sessions.get(runId);
  }

  private async persistSession(session: DialogueSession) {
    try {
      const fileName = `${session.runId}_${Date.now()}.json`;
      const filePath = path.join(this.storagePath, fileName);
      await fs.writeFile(filePath, JSON.stringify(session, null, 2), "utf-8");
      console.log(`[DialogueTracker] Session saved: ${filePath} (${session.turns.length} turns)`);
    } catch (error) {
      console.error("[DialogueTracker] Failed to save session:", error);
    }
  }
}

function canMergeTurns(last: DialogueTurn, current: DialogueTurn): boolean {
  if (last.role !== current.role) return false;

  if (last.role === "tool" && current.role === "tool") {
    if (last.toolCallId && current.toolCallId && last.toolCallId !== current.toolCallId) {
      return false;
    }
    if (last.toolName !== current.toolName) return false;
    if (current.phase === "result" || current.phase === "end") return false;
  }

  if (last.phase === "result" || last.phase === "end") return false;

  return true;
}

function mergeTurns(last: DialogueTurn, current: DialogueTurn) {
  if (current.content && current.content !== last.content) {
    if (last.role === "assistant" || last.role === "thinking" || last.role === "reflection") {
      if (current.content.length > last.content.length) {
        last.content = current.content;
      }
    } else {
      last.content = current.content;
    }
  }

  if (current.toolResult !== undefined) {
    last.toolResult = current.toolResult;
  }
  if (current.toolArgs !== undefined) {
    last.toolArgs = current.toolArgs;
  }
  if (current.isError !== undefined) {
    last.isError = current.isError;
  }
  if (current.phase !== undefined) {
    last.phase = current.phase;
  }
}

function cleanUserContent(text: string): string {
  const patterns = [
    /Sender \(untrusted metadata\):[\s\S]*?```json\s*\{[\s\S]*?\}\s*```/gi,
    /\[.*?\d{4}.*?GMT[^\]]*\]/gi,
  ];

  let cleaned = text;
  for (const pattern of patterns) {
    cleaned = cleaned.replace(pattern, "");
  }

  cleaned = cleaned.trim();

  const lines = cleaned.split("\n");
  const contentLines: string[] = [];
  let foundContent = false;

  for (const line of lines) {
    const trimmed = line.trim();
    if (
      trimmed.startsWith("{") ||
      trimmed.startsWith("}") ||
      trimmed.startsWith('"label"') ||
      trimmed.startsWith('"id"') ||
      trimmed === ""
    ) {
      if (!foundContent) continue;
    }
    foundContent = true;
    contentLines.push(line);
  }

  return contentLines.join("\n").trim();
}

let dialogueTracker: DialogueTracker | null = null;

export function getDialogueTracker() {
  if (!dialogueTracker) {
    const storagePath = path.join(process.cwd(), "dialogues");
    dialogueTracker = new DialogueTracker(storagePath);
    try {
      fsSync.mkdirSync(storagePath, { recursive: true });
    } catch (error) {
      console.error("[DialogueTracker] Failed to create storage directory:", error);
    }
  }
  return dialogueTracker;
}

function ensureSession(tracker: DialogueTracker, runId: string, sessionKey: string) {
  let session = tracker.getSession(runId);
  if (!session) {
    session = tracker.startSession(sessionKey, runId);
  }
  return session;
}

export function trackDialogueEvent(event: DialogueEvent) {
  const tracker = getDialogueTracker();
  const { runId, sessionKey, taskId, stream, data } = event;

  console.log(`[DialogueTracker] trackDialogueEvent: stream=${stream}, runId=${runId}`, {
    hasData: !!data,
    dataKeys: data ? Object.keys(data) : [],
    text: data?.text ? String(data.text).substring(0, 50) : undefined,
    delta: data?.delta ? String(data.delta).substring(0, 50) : undefined,
  });

  if (stream === "lifecycle") {
    handleLifecycleEvent(tracker, runId, sessionKey, data);
    return;
  }

  if (data?.name === "user_message_start") {
    const session = tracker.getSession(runId);
    if (session && session.turns.some((t) => t.role === "user")) {
      return;
    }
  }

  if (stream === "user" || stream === "user_message_start") {
    tracker.finalizeTurn(runId, "assistant");
  }

  ensureSession(tracker, runId, sessionKey);

  if (taskId) {
    const session = tracker.getSession(runId);
    if (session && !session.taskId) {
      session.taskId = taskId;
    }
  }

  const result = buildTurnFromEvent(stream, data);
  if (!result) {
    console.log(`[DialogueTracker] buildTurnFromEvent returned null for stream=${stream}`);
    return;
  }

  console.log(`[DialogueTracker] buildTurnFromEvent result:`, {
    role: result.turn.role,
    content: result.turn.content.substring(0, 50),
    mergeKey: result.mergeKey,
    finalize: result.finalize,
  });

  const { turn, mergeKey, finalize } = result;

  tracker.addOrUpdateTurn(runId, turn, mergeKey);

  if (finalize && mergeKey) {
    tracker.finalizeTurn(runId, mergeKey);
  }
}

function handleLifecycleEvent(
  tracker: DialogueTracker,
  runId: string,
  sessionKey: string,
  data?: Record<string, unknown>,
) {
  const phase = data?.phase as string | undefined;

  if (phase === "start") {
    const existingSession = tracker.getSession(runId);
    if (!existingSession) {
      tracker.startSession(sessionKey, runId);
    }
  } else if (phase === "end" || phase === "error") {
    tracker.endSession(runId);
  }
}

function buildTurnFromEvent(
  stream: string,
  data?: Record<string, unknown>,
): { turn: DialogueTurn; mergeKey?: string; finalize?: boolean } | null {
  const timestamp = Date.now();

  const getText = (): string => {
    if (data?.text && typeof data.text === "string") return data.text;
    if (data?.delta && typeof data.delta === "string") return data.delta;
    return "";
  };

  const getToolName = (): string => {
    return (
      (data?.toolName as string) ||
      (data?.name as string) ||
      (data?.id as string)?.split(":")[0] ||
      "unknown"
    );
  };

  const getToolCallId = (): string | undefined => {
    return (data?.toolCallId as string) || (data?.id as string);
  };

  const getQueryText = (): string | null => {
    const queryData = data?.query;
    if (!queryData) return null;

    if (typeof queryData === "string") return queryData;
    if (typeof queryData === "object") {
      const q = queryData as { content?: unknown; text?: string };
      if (Array.isArray(q.content) && q.content[0] && typeof q.content[0] === "object") {
        const contentItem = q.content[0] as { text?: string };
        if (contentItem.text) return contentItem.text;
      }
      if (q.text) return q.text;
      try {
        return JSON.stringify(q);
      } catch {
        return null;
      }
    }
    return null;
  };

  switch (stream) {
    case "user":
    case "user_message_start": {
      let text = getText() || getQueryText();
      if (!text) return null;
      text = cleanUserContent(text);
      if (!text) return null;
      return {
        turn: {
          role: "user" as const,
          content: text,
          timestamp,
        },
      };
    }

    case "assistant": {
      const text = getText();
      if (!text) return null;
      const phase = data?.phase as string | undefined;
      return {
        turn: {
          role: "assistant" as const,
          content: text,
          timestamp,
          phase,
        },
        mergeKey: "assistant",
        finalize: phase === "end",
      };
    }

    case "tool": {
      const toolName = getToolName();
      const phase = data?.phase as string | undefined;
      const toolCallId = getToolCallId();

      let content = "";
      if (phase === "start") {
        content = `Tool call: ${toolName}`;
      } else if (phase === "update") {
        content = `Tool update: ${toolName}`;
      } else if (phase === "result" || phase === "end") {
        content = `Tool result: ${toolName}`;
      } else {
        content = `Tool event: ${toolName}`;
      }

      const mergeKey = toolCallId ? `tool:${toolCallId}` : `tool:${toolName}`;

      return {
        turn: {
          role: "tool" as const,
          content,
          timestamp,
          phase,
          toolCallId,
          toolName,
          toolArgs: data?.args as Record<string, unknown> | undefined,
          toolResult: data?.result,
          isError: data?.isError === true,
        },
        mergeKey,
        finalize: phase === "result" || phase === "end",
      };
    }

    case "thinking": {
      const text = getText();
      if (!text) return null;
      return {
        turn: {
          role: "thinking" as const,
          content: text,
          timestamp,
        },
        mergeKey: "thinking",
      };
    }

    case "compaction": {
      const phase = data?.phase as string | undefined;
      return {
        turn: {
          role: "compaction" as const,
          content: `Context compaction: ${phase || "unknown"}`,
          timestamp,
          phase,
        },
      };
    }

    case "reflection": {
      const text = getText();
      if (!text) return null;
      return {
        turn: {
          role: "reflection" as const,
          content: text,
          timestamp,
        },
        mergeKey: "reflection",
      };
    }

    case "error": {
      const reason = (data?.reason as string) || "Unknown error";
      return {
        turn: {
          role: "error" as const,
          content: `Error: ${reason}`,
          timestamp,
          isError: true,
        },
      };
    }

    default: {
      return {
        turn: {
          role: "unknown" as const,
          content: `Event: ${stream}`,
          timestamp,
        },
      };
    }
  }
}
