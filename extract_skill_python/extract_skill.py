#!/usr/bin/env python3
"""
从OpenClaw轨迹文件中自动抽取封装Skill
使用Kimi大模型进行语义分析，生成泛化性强的Skill
"""

import os
import sys
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any
from collections import defaultdict
from openai import OpenAI

# ==================== 配置 ====================

DIALOGUES_DIR = Path("C:/Users/PC/.openclaw/workspace/dialogues")

# Kimi API配置 - 使用OpenAI兼容接口
KIMI_API_KEY = ""
KIMI_BASE_URL = "https://api.moonshot.cn/v1"
KIMI_MODEL = "kimi-k2.5"

# 任务分组时间间隔(分钟)
TASK_TIME_GAP_MINUTES = 5


# ==================== 工具函数 ====================

def timestamp_to_date(ts_ms: int) -> str:
    """时间戳转日期字符串"""
    dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d")


def load_dialogue_files(start_date: str, end_date: str) -> List[Path]:
    """按日期范围加载轨迹文件"""
    files = []
    for f in DIALOGUES_DIR.glob("*.json"):
        # 从文件名提取时间戳 (格式: uuid_timestamp.json)
        try:
            ts = int(f.stem.split("_")[-1])
            file_date = timestamp_to_date(ts)
            if start_date <= file_date <= end_date:
                files.append(f)
        except (ValueError, IndexError):
            continue
    return sorted(files, key=lambda x: int(x.stem.split("_")[-1]))


def load_dialogue(filepath: Path) -> Dict[str, Any]:
    """加载单个轨迹文件"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def call_kimi(messages: List[Dict[str, str]], temperature: float = 0.3) -> str:
    """调用Kimi大模型"""
    try:
        from openai import OpenAI
    except ImportError:
        print("错误: 请先安装openai库: pip install openai")
        sys.exit(1)

    if not KIMI_API_KEY:
        print("错误: 请设置KIMI_API_KEY环境变量")
        sys.exit(1)

    client = OpenAI(api_key=KIMI_API_KEY, base_url=KIMI_BASE_URL)
    response = client.chat.completions.create(
        model=KIMI_MODEL,
        messages=messages,
        temperature=1,
    )
    return response.choices[0].message.content


# ==================== 核心功能 ====================

def group_by_time_continuity(dialogues: List[Dict]) -> List[List[Dict]]:
    """
    按时间连贯性分组对话
    几分钟内的连续对话归为一个任务
    返回: [[dialogue1, dialogue2, ...], [dialogue3, ...], ...]
    """
    if not dialogues:
        return []

    # 按startTime排序
    sorted_dialogues = sorted(dialogues, key=lambda d: d.get("startTime", 0))

    # 按时间间隔分组
    task_groups = []
    current_group = [sorted_dialogues[0]]

    for i in range(1, len(sorted_dialogues)):
        current = sorted_dialogues[i]
        prev = sorted_dialogues[i - 1]

        # 计算时间间隔(分钟)
        time_gap = (current.get("startTime", 0) - prev.get("startTime", 0)) / 1000 / 60

        if time_gap <= TASK_TIME_GAP_MINUTES:
            # 时间间隔短，归为同一任务
            current_group.append(current)
        else:
            # 时间间隔长，开始新任务
            task_groups.append(current_group)
            current_group = [current]

    task_groups.append(current_group)
    return task_groups


def filter_reflection_and_correction(turns: List[Dict]) -> List[Dict]:
    """
    过滤掉反思、错误尝试、人工纠正过程
    保留正确的执行路径
    """
    if not turns:
        return []

    # 使用大模型识别并过滤
    turns_json = json.dumps(turns, ensure_ascii=False, indent=2)

    prompt = f"""分析以下对话轮次，识别并过滤掉以下内容:

对话轮次:
{turns_json}

需要过滤的内容类型:
1. 反思过程 - agent自我反思、重新思考的轮次
2. 错误尝试 - 执行失败、报错的轮次
3. 人工纠正 - 用户指出错误、要求重做的轮次

要求:
1. 保留正确的执行路径
2. 保留用户的核心需求和最终成功的操作
3. 返回过滤后的轮次列表的JSON数组
4. 只返回JSON，不要其他内容

返回格式: [{{"role": "...", "content": "...", ...}}, ...]"""

    response = call_kimi([
        {"role": "system", "content": "你是一个对话过滤专家，擅长识别并移除反思、错误和纠正过程，保留正确的执行路径。"},
        {"role": "user", "content": prompt}
    ])

    try:
        # 提取JSON部分
        json_str = response
        if "```json" in response:
            json_str = response.split("```json")[1].split("```")[0]
        elif "```" in response:
            json_str = response.split("```")[1].split("```")[0]

        filtered_turns = json.loads(json_str.strip())
        return filtered_turns

    except Exception as e:
        print(f"  过滤失败，使用原始轮次: {e}")
        return turns


def generate_task_name(dialogues: List[Dict]) -> str:
    """
    使用大模型生成任务名称
    保留to B业务词汇
    """
    # 提取第一个对话的第一条用户消息
    first_query = ""
    for d in dialogues:
        for turn in d.get("turns", []):
            if turn.get("role") == "user":
                first_query = turn.get("content", "")[:300]
                break
        if first_query:
            break

    prompt = f"""分析以下用户请求，生成一个简洁的任务类型名称。

用户请求:
{first_query}

要求:
1. 名称使用小写字母和连字符，如: sales-analysis, report-generation
2. 保留to B业务场景的专业术语(如: 销售分析、报表、数据等)
3. 不要过于泛化，要体现具体业务场景
4. 只返回名称，不要其他内容

示例:
- "分析销售数据生成报告" -> "sales-report-generation"
- "处理PDF文件提取内容" -> "pdf-content-extraction"
- "分析客户数据生成洞察" -> "customer-data-insight"

任务名称:"""

    response = call_kimi([
        {"role": "system", "content": "你是一个任务命名专家，擅长为to B业务场景生成准确的任务名称。"},
        {"role": "user", "content": prompt}
    ])

    return response.strip()


def extract_skill_from_task(task_name: str, dialogues: List[Dict]) -> Dict[str, Any]:
    """
    从同一任务的多个对话中提取Skill
    """
    # 过滤每个对话的轮次
    filtered_dialogues = []
    for d in dialogues:
        filtered_turns = filter_reflection_and_correction(d.get("turns", []))
        filtered_dialogues.append({
            "runId": d.get("runId"),
            "turns": filtered_turns
        })

    # 合并所有对话内容
    content_sample = json.dumps(filtered_dialogues[:3], ensure_ascii=False, indent=2)[:10000]

    # 分析任务模式并生成Skill
    skill_prompt = f"""基于以下任务执行轨迹，生成一个Skill定义。

任务名称: {task_name}
执行轨迹(已过滤反思和纠正过程):
{content_sample}

请生成Skill的YAML frontmatter和核心指令，格式如下:

```yaml
---
name: {task_name}
description: |
  [详细描述这个Skill的功能和触发条件。
  要保留to B业务场景的专业术语。
  具体说明何时使用这个Skill，例如:
  "Use when user needs to analyze sales data and generate reports"]
---
```

# [Skill中文名称]

## 功能概述
[一句话描述，保留业务术语]

## 执行流程
1. [步骤1 - 具体操作]
2. [步骤2 - 具体操作]
...

## 关键要点
- [保留业务场景的要点1]
- [保留业务场景的要点2]
...

要求:
1. description要详细描述功能和触发条件
2. 保留to B业务场景的专业术语，不要过度泛化
3. 指令要具体，便于AI执行
4. 不要包含特定文件路径等硬编码内容"""

    skill_content = call_kimi([
        {"role": "system", "content": "你是一个Skill设计专家，参考D:\\OpenClaw\\skills\\skill-creator\\SKILL.md的指南创建高质量Skill。"},
        {"role": "user", "content": skill_prompt}
    ])

    return {
        "task_name": task_name,
        "skill_content": skill_content,
        "source_count": len(dialogues),
    }


def save_skill(skill: Dict[str, Any], output_dir: Path):
    """保存Skill到文件"""
    task_name = skill["task_name"]
    skill_dir = output_dir / task_name
    skill_dir.mkdir(parents=True, exist_ok=True)

    # 保存SKILL.md
    skill_md = skill_dir / "SKILL.md"
    with open(skill_md, "w", encoding="utf-8") as f:
        f.write(skill["skill_content"])

    print(f"  ✓ Skill已保存: {skill_dir}")
    return skill_dir


# ==================== 主流程 ====================

def main():
    parser = argparse.ArgumentParser(description="从OpenClaw轨迹文件自动抽取Skill")
    today = datetime.now().strftime("%Y-%m-%d")
    parser.add_argument("--start-date", default=today,
                        help="开始日期 (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=today,
                        help="结束日期 (YYYY-MM-DD)")
    args = parser.parse_args()

    # 输出目录: DIALOGUES_DIR的上一层/generated_skills/起止日期
    output_dir = DIALOGUES_DIR.parent / "generated_skills" / f"{args.start_date}_{args.end_date}"

    print(f"=" * 60)
    print(f"OpenClaw Skill 自动抽取工具")
    print(f"=" * 60)
    print(f"日期范围: {args.start_date} ~ {args.end_date}")
    print(f"轨迹目录: {DIALOGUES_DIR}")
    print(f"输出目录: {output_dir}")
    print(f"=" * 60)

    # 1. 加载轨迹文件
    print("\n[1/4] 加载轨迹文件...")
    files = load_dialogue_files(args.start_date, args.end_date)
    print(f"  找到 {len(files)} 个轨迹文件")

    if not files:
        print("  没有符合条件的轨迹文件，退出")
        return

    # 2. 加载对话内容
    print("\n[2/4] 加载对话内容...")
    dialogues = [load_dialogue(f) for f in files]
    print(f"  成功加载 {len(dialogues)} 个对话")

    # 3. 按时间连贯性分组任务
    print("\n[3/4] 按时间连贯性分组任务...")
    task_groups = group_by_time_continuity(dialogues)
    print(f"  识别到 {len(task_groups)} 个任务:")
    for i, group in enumerate(task_groups, 1):
        print(f"    - 任务{i}: {len(group)} 个对话")

    # 4. 生成Skill
    print("\n[4/4] 生成Skill...")
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, group_dialogues in enumerate(task_groups, 1):
        print(f"\n  处理任务{i}...")
        task_name = generate_task_name(group_dialogues)
        print(f"    任务名称: {task_name}")
        skill = extract_skill_from_task(task_name, group_dialogues)
        save_skill(skill, output_dir)

    print(f"\n" + "=" * 60)
    print(f"✓ 完成! 生成的Skill保存在: {output_dir.absolute()}")
    print(f"=" * 60)


if __name__ == "__main__":
    main()
