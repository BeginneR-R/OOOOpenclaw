import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

interface DialogueTurn {
  role: "user" | "assistant" | "tool" | "reflection";
  content: string;
  timestamp: number;
  result?: unknown; // 保存工具结果或其他结果
  toolCallId?: string;
  toolName?: string;
  toolArgs?: Record<string, unknown>;
  toolResult?: unknown;
  reflectionType?: string;
  metadata?: {
    model?: string;
    temperature?: number;
    maxTokens?: number;
    finishReason?: string;
    toolExecutionTime?: number;
    reflectionDuration?: number;
    [key: string]: unknown;
  };
}

interface DialogueSession {
  sessionKey: string;
  runId: string;
  taskId?: string;
  turns: DialogueTurn[];
  startTime: number;
  endTime?: number;
  metadata?: {
    taskDescription?: string;
    [key: string]: unknown;
  };
}

interface Skill {
  name: string;
  description: string;
  category: string;
  tools: string[];
  examples: string[];
  parameters?: {
    name: string;
    type: string;
    description: string;
    required: boolean;
  }[];
  metadata?: {
    complexity: "simple" | "medium" | "complex";
    frequency: "low" | "medium" | "high";
    dependencies?: string[];
  };
}

class SkillExtractor {
  private dialoguesPath: string;
  private outputPath: string;

  constructor(dialoguesPath: string, outputPath: string) {
    this.dialoguesPath = dialoguesPath;
    this.outputPath = outputPath;
  }

  async loadDialogues(): Promise<DialogueSession[]> {
    try {
      const files = await fs.readdir(this.dialoguesPath);
      const jsonFiles = files.filter((file) => file.endsWith(".json"));
      const dialogues: DialogueSession[] = [];

      for (const file of jsonFiles) {
        const filePath = path.join(this.dialoguesPath, file);
        const content = await fs.readFile(filePath, "utf-8");
        const dialogue = JSON.parse(content) as DialogueSession;
        dialogues.push(dialogue);
      }

      // 按 sessionKey 分组，合并同一会话的所有对话轮次
      const sessionMap = new Map<string, DialogueSession>();

      for (const dialogue of dialogues) {
        const existingSession = sessionMap.get(dialogue.sessionKey);
        if (existingSession) {
          // 合并对话轮次
          existingSession.turns.push(...dialogue.turns);
          // 更新结束时间
          if (
            dialogue.endTime &&
            (!existingSession.endTime || dialogue.endTime > existingSession.endTime)
          ) {
            existingSession.endTime = dialogue.endTime;
          }
          // 合并元数据
          if (dialogue.metadata) {
            existingSession.metadata = { ...existingSession.metadata, ...dialogue.metadata };
          }
        } else {
          sessionMap.set(dialogue.sessionKey, dialogue);
        }
      }

      const mergedDialogues = Array.from(sessionMap.values());
      console.log(
        `Loaded ${dialogues.length} dialogue files, merged into ${mergedDialogues.length} sessions`,
      );

      // 只返回最新的会话（根据结束时间）
      const latestSession = mergedDialogues.reduce((latest, current) => {
        if (!latest.endTime) return current;
        if (!current.endTime) return latest;
        return current.endTime > latest.endTime ? current : latest;
      }, mergedDialogues[0]);

      console.log(
        `Using latest session: ${latestSession.sessionKey} (endTime: ${latestSession.endTime})`,
      );

      return [latestSession];
    } catch (error) {
      console.error("Failed to load dialogues:", error);
      return [];
    }
  }

  extractSkills(dialogues: DialogueSession[]): Skill[] {
    const skills: Skill[] = [];
    const skillMap = new Map<string, Skill>();

    for (const dialogue of dialogues) {
      const skill = this.extractSkillFromDialogue(dialogue);
      if (skill) {
        const existingSkill = skillMap.get(skill.name);
        if (existingSkill) {
          this.mergeSkills(existingSkill, skill);
        } else {
          skillMap.set(skill.name, skill);
        }
      }
    }

    return Array.from(skillMap.values());
  }

  extractSkillFromDialogue(dialogue: DialogueSession): Skill | null {
    const userTurns = dialogue.turns.filter((turn) => turn.role === "user");
    const toolTurns = dialogue.turns.filter((turn) => turn.role === "tool");
    const assistantTurns = dialogue.turns.filter((turn) => turn.role === "assistant");

    // 如果没有工具调用，不提取技能
    if (toolTurns.length === 0) {
      return null;
    }

    // 优先使用用户输入分析意图，如果没有用户输入，使用助手回复
    const intentSource = userTurns.length > 0 ? userTurns : assistantTurns;
    const userIntent = this.analyzeUserIntent(intentSource);
    const toolsUsed = this.extractToolsUsed(toolTurns);
    const assistantResponse = this.analyzeAssistantResponse(assistantTurns);

    // 调试信息
    console.log(`Assistant response: ${assistantResponse.substring(0, 100)}...`);

    if (!userIntent || toolsUsed.length === 0) {
      return null;
    }

    const skillName = this.generateSkillName(userIntent, toolsUsed);
    const skillDescription = this.generateSkillDescription(
      userIntent,
      toolsUsed,
      assistantResponse,
    );
    const skillCategory = this.categorizeSkill(userIntent, toolsUsed);

    const skill: Skill = {
      name: skillName,
      description: skillDescription,
      category: skillCategory,
      tools: toolsUsed,
      examples: this.generateExamples(dialogue),
      parameters: this.extractParameters(toolTurns),
      metadata: {
        complexity: this.assessComplexity(dialogue),
        frequency: this.assessFrequency(userIntent),
      },
    };

    return skill;
  }

  analyzeUserIntent(userTurns: DialogueTurn[]): string | null {
    if (userTurns.length === 0) {
      return null;
    }

    const content = userTurns.map((turn) => turn.content).join(" ");

    const intentPatterns = [
      { pattern: /创建|新建|生成|写/i, intent: "create" },
      { pattern: /读取|查看|获取|打开/i, intent: "read" },
      { pattern: /修改|编辑|更新|更改/i, intent: "modify" },
      { pattern: /删除|移除|清理/i, intent: "delete" },
      { pattern: /搜索|查找|检索/i, intent: "search" },
      { pattern: /执行|运行|启动/i, intent: "execute" },
      { pattern: /分析|处理|解析/i, intent: "analyze" },
      { pattern: /复制|拷贝/i, intent: "copy" },
      { pattern: /移动|转移/i, intent: "move" },
    ];

    for (const { pattern, intent } of intentPatterns) {
      if (pattern.test(content)) {
        return intent;
      }
    }

    // 增强的默认意图处理：尝试从用户输入中提取关键词
    const keywords = content.toLowerCase();
    if (keywords.includes("创建") || keywords.includes("新建") || keywords.includes("生成")) {
      return "create";
    } else if (
      keywords.includes("读取") ||
      keywords.includes("查看") ||
      keywords.includes("打开")
    ) {
      return "read";
    } else if (
      keywords.includes("修改") ||
      keywords.includes("编辑") ||
      keywords.includes("更新")
    ) {
      return "modify";
    } else if (keywords.includes("删除") || keywords.includes("移除")) {
      return "delete";
    } else if (keywords.includes("搜索") || keywords.includes("查找")) {
      return "search";
    } else if (keywords.includes("执行") || keywords.includes("运行")) {
      return "execute";
    } else if (keywords.includes("分析") || keywords.includes("处理")) {
      return "analyze";
    }

    // 如果仍然无法确定，返回 "general"
    return "general";
  }

  extractToolsUsed(toolTurns: DialogueTurn[]): string[] {
    const tools = new Set<string>();

    for (const turn of toolTurns) {
      if (turn.toolName) {
        tools.add(turn.toolName);
      } else if (turn.toolCallId) {
        const toolName = turn.toolCallId.split(":")[0];
        tools.add(toolName);
      }
    }

    return Array.from(tools);
  }

  analyzeAssistantResponse(assistantTurns: DialogueTurn[]): string {
    if (assistantTurns.length === 0) {
      return "";
    }

    // 只使用最后一个助手回复，因为它是完整的
    const lastTurn = assistantTurns[assistantTurns.length - 1];
    return lastTurn.content || "";
  }

  generateSkillName(intent: string, tools: string[]): string {
    const toolNames = tools.join("_");
    return `${intent}_${toolNames}`;
  }

  generateSkillDescription(intent: string, tools: string[], assistantResponse: string): string {
    const intentDescriptions: Record<string, string> = {
      create: "创建新的文件或内容",
      read: "读取文件或内容",
      modify: "修改现有文件或内容",
      delete: "删除文件或内容",
      search: "搜索信息",
      execute: "执行系统命令",
      analyze: "分析数据或内容",
      copy: "复制文件或内容",
      move: "移动文件或内容",
      general: "执行一般任务",
    };

    const intentDesc = intentDescriptions[intent] || intentDescriptions.general;
    const toolsDesc = tools.join("、");

    // 生成宏观的技能描述，不包含具体内容
    return `${intentDesc}，使用工具：${toolsDesc}`;
  }

  categorizeSkill(intent: string, tools: string[]): string {
    const toolCategories: Record<string, string> = {
      write: "file_operations",
      read: "file_operations",
      exec: "system_operations",
      search: "information_retrieval",
      web: "network_operations",
      run: "system_operations",
    };

    const intentCategories: Record<string, string> = {
      create: "content_creation",
      read: "information_retrieval",
      modify: "content_modification",
      delete: "content_management",
      search: "information_retrieval",
      execute: "system_operations",
      analyze: "data_processing",
      copy: "file_operations",
      move: "file_operations",
      general: "general",
    };

    for (const tool of tools) {
      if (toolCategories[tool]) {
        return toolCategories[tool];
      }
    }

    return intentCategories[intent] || "general";
  }

  generateExamples(dialogue: DialogueSession): string[] {
    const userTurns = dialogue.turns.filter((turn) => turn.role === "user");
    return userTurns.map((turn) => turn.content);
  }

  extractParameters(toolTurns: DialogueTurn[]): Skill["parameters"] {
    const parameters: Skill["parameters"] = [];
    const paramSet = new Set<string>();

    for (const turn of toolTurns) {
      // 从 toolArgs 中提取参数
      if (turn.toolArgs) {
        for (const [key, value] of Object.entries(turn.toolArgs)) {
          if (!paramSet.has(key)) {
            paramSet.add(key);
            parameters.push({
              name: key,
              type: typeof value,
              description: `参数 ${key}，类型为 ${typeof value}`,
              required: true,
            });
          }
        }
      }

      // 从 result 字段中提取参数（如果 toolArgs 不存在）
      if (
        !turn.toolArgs &&
        turn.result &&
        typeof turn.result === "object" &&
        turn.result !== null
      ) {
        for (const [key, value] of Object.entries(turn.result)) {
          if (!paramSet.has(key)) {
            paramSet.add(key);
            parameters.push({
              name: key,
              type: typeof value,
              description: `参数 ${key}，类型为 ${typeof value}`,
              required: true,
            });
          }
        }
      }
    }

    return parameters;
  }

  assessComplexity(dialogue: DialogueSession): "simple" | "medium" | "complex" {
    const toolCount = dialogue.turns.filter((turn) => turn.role === "tool").length;
    const reflectionCount = dialogue.turns.filter((turn) => turn.role === "reflection").length;
    const userTurnCount = dialogue.turns.filter((turn) => turn.role === "user").length;

    if (toolCount <= 2 && reflectionCount === 0 && userTurnCount === 1) {
      return "simple";
    } else if (toolCount <= 5 && reflectionCount <= 2 && userTurnCount <= 3) {
      return "medium";
    } else {
      return "complex";
    }
  }

  assessFrequency(intent: string): "low" | "medium" | "high" {
    const highFrequencyIntents = ["read", "write", "search"];
    const mediumFrequencyIntents = ["create", "modify", "execute"];

    if (highFrequencyIntents.includes(intent)) {
      return "high";
    } else if (mediumFrequencyIntents.includes(intent)) {
      return "medium";
    } else {
      return "low";
    }
  }

  mergeSkills(existingSkill: Skill, newSkill: Skill): void {
    for (const example of newSkill.examples) {
      if (!existingSkill.examples.includes(example)) {
        existingSkill.examples.push(example);
      }
    }

    if (newSkill.parameters) {
      if (!existingSkill.parameters) {
        existingSkill.parameters = [];
      }

      for (const param of newSkill.parameters) {
        const existingParam = existingSkill.parameters.find((p) => p.name === param.name);
        if (!existingParam) {
          existingSkill.parameters.push(param);
        }
      }
    }
  }

  async generateSkillMarkdown(skills: Skill[]): Promise<void> {
    console.log(`generateSkillMarkdown called with ${skills.length} skills`);
    if (skills.length === 0) {
      console.log("No skills to generate");
      return;
    }

    console.log("Grouping skills by category...");
    const categories = this.groupSkillsByCategory(skills);
    console.log(`Categories: ${Object.keys(categories).join(", ")}`);

    for (const [category, categorySkills] of Object.entries(categories)) {
      console.log(`  ${category}: ${categorySkills.length} skills`);
      const markdown = this.generateCategoryMarkdown(category, categorySkills);
      const fileName = `${category}_skills.md`;
      const filePath = path.join(this.outputPath, fileName);

      await fs.writeFile(filePath, markdown, "utf-8");
      console.log(`Generated skill file: ${filePath}`);
    }

    const indexMarkdown = this.generateIndexMarkdown(categories);
    const indexFilePath = path.join(this.outputPath, "skills_index.md");
    await fs.writeFile(indexFilePath, indexMarkdown, "utf-8");
    console.log(`Generated skill index: ${indexFilePath}`);
  }

  groupSkillsByCategory(skills: Skill[]): Record<string, Skill[]> {
    const categories: Record<string, Skill[]> = {};

    for (const skill of skills) {
      if (!categories[skill.category]) {
        categories[skill.category] = [];
      }
      categories[skill.category].push(skill);
    }

    return categories;
  }

  generateCategoryMarkdown(category: string, skills: Skill[]): string {
    const lines: string[] = [];

    lines.push(`# ${category} Skills\n`);
    lines.push(`> 自动生成的技能文档\n`);
    lines.push(`> 生成时间: ${new Date().toISOString()}\n`);

    for (const skill of skills) {
      lines.push(this.generateSingleSkillMarkdown(skill));
    }

    return lines.join("\n");
  }

  generateSingleSkillMarkdown(skill: Skill): string {
    const lines: string[] = [];

    lines.push(`## ${skill.name}\n`);
    lines.push(`**描述**: ${skill.description || "无描述"}\n`);
    lines.push(`**类别**: ${skill.category || "未分类"}\n`);
    lines.push(`**复杂度**: ${skill.metadata?.complexity || "未知"}\n`);
    lines.push(`**使用频率**: ${skill.metadata?.frequency || "未知"}\n`);
    lines.push(`**工具**: ${skill.tools?.join(", ") || "无"}\n`);

    if (skill.parameters && skill.parameters.length > 0) {
      lines.push(`### 参数\n`);
      lines.push(`| 名称 | 类型 | 描述 | 必需 |\n`);
      lines.push(`|------|------|------|------|\n`);

      for (const param of skill.parameters) {
        lines.push(
          `| ${param.name} | ${param.type} | ${param.description} | ${param.required ? "是" : "否"} |\n`,
        );
      }
      lines.push("");
    }

    if (skill.examples && skill.examples.length > 0) {
      lines.push(`### 示例\n`);

      for (const example of skill.examples) {
        lines.push(`- ${example}\n`);
      }
      lines.push("");
    }

    lines.push("---\n");

    return lines.join("\n");
  }

  generateIndexMarkdown(categories: Record<string, Skill[]>): string {
    const lines: string[] = [];

    lines.push(`# Skills Index\n`);
    lines.push(`> 自动生成的技能索引\n`);
    lines.push(`> 生成时间: ${new Date().toISOString()}\n`);

    for (const [category, skills] of Object.entries(categories)) {
      lines.push(`## ${category}\n`);

      for (const skill of skills) {
        lines.push(`- [${skill.name}](#${category}_skills#${skill.name.toLowerCase()})\n`);
      }
      lines.push("");
    }

    return lines.join("\n");
  }

  async extractAndGenerateSkills(): Promise<void> {
    console.log("Loading dialogues...");
    const dialogues = await this.loadDialogues();
    console.log(`Loaded ${dialogues.length} dialogues`);

    console.log("Extracting skills...");
    const skills = this.extractSkills(dialogues);
    console.log(`Extracted ${skills.length} skills`);

    // 打印提取的技能信息
    for (const skill of skills) {
      console.log(`  - ${skill.name} (${skill.category}): ${skill.tools.join(", ")}`);
    }

    console.log("Generating skill markdown files...");
    console.log(`Skills count: ${skills.length}`);
    try {
      await this.generateSkillMarkdown(skills);
      console.log("Skill generation completed");
    } catch (error) {
      console.error("Error generating skills:", error);
    }
  }
}

async function main() {
  const dialoguesPath = "C:\\Users\\PC\\.openclaw\\workspace\\dialogues";
  const outputPath = path.join(__dirname, "..", "skills");

  console.log(`Output path: ${outputPath}`);

  try {
    await fs.mkdir(outputPath, { recursive: true });
    console.log(`Created/verified output directory: ${outputPath}`);
  } catch (error) {
    console.error("Failed to create output directory:", error);
    process.exit(1);
  }

  const extractor = new SkillExtractor(dialoguesPath, outputPath);
  await extractor.extractAndGenerateSkills();
}

main().catch((error) => {
  console.error("Error:", error);
  process.exit(1);
});
