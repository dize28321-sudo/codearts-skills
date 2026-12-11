#!/usr/bin/env python3
"""需求澄清分析器。

分析用户请求文本，识别模糊点与缺失信息，生成结构化澄清问题。
纯标准库实现，无外部依赖。

用法:
    python clarify.py --request "帮我做一个待办事项应用"
    python clarify.py --request "..." --max-questions 3
    python clarify.py --request "..." --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from typing import Optional


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Option:
    label: str
    description: str = ""


@dataclass
class ClarifyQuestion:
    id: str
    question: str
    header: str
    reason: str
    options: list[dict] = field(default_factory=list)
    priority: str = "medium"          # high / medium / low
    multiple: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AnalysisResult:
    need_clarify: bool
    questions: list[ClarifyQuestion]
    detected: dict[str, str]          # 已从请求中检测到的明确信息
    summary: str                      # 分析摘要

    def to_json(self) -> str:
        return json.dumps({
            "need_clarify": self.need_clarify,
            "detected": self.detected,
            "summary": self.summary,
            "questions": [q.to_dict() for q in self.questions],
        }, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 关键词词典
# ---------------------------------------------------------------------------

TECH_STACK_KEYWORDS = {
    "react": "React",
    "vue": "Vue",
    "angular": "Angular",
    "svelte": "Svelte",
    "next": "Next.js",
    "nuxt": "Nuxt",
    "python": "Python",
    "django": "Django",
    "flask": "Flask",
    "fastapi": "FastAPI",
    "node": "Node.js",
    "express": "Express",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "java": "Java",
    "spring": "Spring",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    ".net": ".NET",
    "php": "PHP",
    "laravel": "Laravel",
    "ruby": "Ruby",
    "rails": "Rails",
    "typescript": "TypeScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "js": "JavaScript",
    "html": "HTML",
    "css": "CSS",
    "tailwind": "Tailwind CSS",
    "scss": "SCSS",
    "qt": "Qt",
    "tkinter": "Tkinter",
    "pyqt": "PyQt",
    "wpf": "WPF",
    "winforms": "WinForms",
    "arkts": "ArkTS",
    "arkui": "ArkUI",
    "harmonyos": "HarmonyOS",
    "flutter": "Flutter",
    "react native": "React Native",
    "electron": "Electron",
    "tauri": "Tauri",
}

ENV_KEYWORDS = {
    "web": "Web 浏览器",
    "浏览器": "Web 浏览器",
    "browser": "Web 浏览器",
    "网页": "Web 浏览器",
    "前端": "Web 浏览器",
    "桌面": "桌面应用",
    "desktop": "桌面应用",
    "cli": "命令行工具",
    "命令行": "命令行工具",
    "终端": "命令行工具",
    "服务端": "服务端",
    "server": "服务端",
    "后端": "服务端",
    "api": "服务端 API",
    "移动": "移动端",
    "mobile": "移动端",
    "app": "移动端",
    "android": "Android",
    "ios": "iOS",
    "小程序": "小程序",
    "mini program": "小程序",
    "鸿蒙": "HarmonyOS",
}

SCOPE_DONE_KEYWORDS = {"实现", "完成", "包含", "包括", "涉及", "需要", "要求"}
SCOPE_SKIP_KEYWORDS = {"不含", "不包括", "不需要", "暂不", "先不", "跳过", "忽略"}

NONFUNCTIONAL_KEYWORDS = {
    "性能": "performance",
    "高并发": "performance",
    "低延迟": "performance",
    "安全": "security",
    "加密": "security",
    "鉴权": "security",
    "认证": "security",
    "兼容": "compatibility",
    "跨平台": "compatibility",
    "响应式": "responsive",
    "自适应": "responsive",
    "可访问": "accessibility",
    "a11y": "accessibility",
    "国际化": "i18n",
    "i18n": "i18n",
    "多语言": "i18n",
}

TEST_KEYWORDS = {"测试", "test", "pytest", "jest", "unittest", "单测", "单元测试", "覆盖率"}

DB_KEYWORDS = {
    "mysql": "MySQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "sqlite": "SQLite",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "elasticsearch": "Elasticsearch",
    "数据库": "数据库(未指定类型)",
}

# 请求中暗示"需要澄清"的模糊信号词
AMBIGUITY_SIGNALS = {
    "一个": "使用了泛指词'一个'，具体形态未定",
    "类似": "提到了'类似'，但参照对象可能不明确",
    "大概": "使用了'大概'，需求不精确",
    "差不多": "使用了'差不多'，需求不精确",
    "随便": "使用了'随便'，需确认默认偏好",
    "简单": "自称'简单'可能低估复杂度，需确认范围",
    "一下": "语气随意('一下')，需确认期望完成度",
}


# ---------------------------------------------------------------------------
# 检测函数
# ---------------------------------------------------------------------------

def _find_keywords(text: str, mapping: dict[str, str]) -> list[str]:
    """在 text 中查找 mapping 的键，返回去重后的值列表。"""
    lower = text.lower()
    found: list[str] = []
    for kw, label in mapping.items():
        if kw.lower() in lower and label not in found:
            found.append(label)
    return found


def detect_tech_stack(text: str) -> Optional[str]:
    hits = _find_keywords(text, TECH_STACK_KEYWORDS)
    return ", ".join(hits) if hits else None


def detect_env(text: str) -> Optional[str]:
    hits = _find_keywords(text, ENV_KEYWORDS)
    return ", ".join(hits) if hits else None


def detect_nonfunctional(text: str) -> list[str]:
    return _find_keywords(text, NONFUNCTIONAL_KEYWORDS)


def detect_test_mention(text: str) -> bool:
    lower = text.lower()
    return any(kw.lower() in lower for kw in TEST_KEYWORDS)


def detect_db(text: str) -> Optional[str]:
    hits = _find_keywords(text, DB_KEYWORDS)
    return ", ".join(hits) if hits else None


def detect_scope_signals(text: str) -> tuple[bool, bool]:
    """返回 (是否明确做了什么, 是否明确不做什么)。"""
    has_done = any(kw in text for kw in SCOPE_DONE_KEYWORDS)
    has_skip = any(kw in text for kw in SCOPE_SKIP_KEYWORDS)
    return has_done, has_skip


def detect_ambiguity(text: str) -> list[str]:
    signals: list[str] = []
    for kw, reason in AMBIGUITY_SIGNALS.items():
        if kw in text:
            signals.append(reason)
    return signals


# ---------------------------------------------------------------------------
# 问题生成
# ---------------------------------------------------------------------------

def q_tech_stack() -> ClarifyQuestion:
    return ClarifyQuestion(
        id="tech_stack",
        question="这个功能希望基于哪个技术栈实现？",
        header="技术栈",
        reason="请求中未指定框架/语言，不同技术栈的实现方式差异较大，确认后可避免返工。",
        options=[
            {"label": "Python", "description": "脚本/服务端，生态丰富，适合快速实现"},
            {"label": "React + TypeScript", "description": "前端组件化，类型安全"},
            {"label": "Vue 3 + TypeScript", "description": "前端组件化，模板语法直观"},
            {"label": "Node.js + TypeScript", "description": "服务端/CLI 工具"},
            {"label": "纯 HTML/JS/CSS", "description": "无构建依赖，轻量"},
        ],
        priority="high",
    )


def q_target_env() -> ClarifyQuestion:
    return ClarifyQuestion(
        id="target_env",
        question="目标运行环境是什么？",
        header="运行环境",
        reason="运行环境决定打包方式、可用 API 与依赖选择。",
        options=[
            {"label": "Web 浏览器", "description": "前端页面，通过浏览器访问"},
            {"label": "命令行工具 (CLI)", "description": "终端执行，无 GUI"},
            {"label": "桌面应用", "description": "独立窗口程序"},
            {"label": "服务端 / API", "description": "提供 HTTP 接口"},
            {"label": "移动端 App", "description": "手机应用"},
        ],
        priority="high",
    )


def q_scope() -> ClarifyQuestion:
    return ClarifyQuestion(
        id="scope",
        question="本次实现的范围边界是？",
        header="实现范围",
        reason="请求未明确范围，可能导致过度实现或遗漏关键部分。",
        options=[
            {"label": "仅核心功能 (推荐)", "description": "先实现最小可用版本，后续迭代"},
            {"label": "核心功能 + 基础设施", "description": "含错误处理、日志、配置等"},
            {"label": "完整功能", "description": "包含所有边界情况与完善处理"},
            {"label": "含单元测试", "description": "同时生成测试用例"},
        ],
        priority="high",
    )


def q_nonfunctional(existing: list[str]) -> ClarifyQuestion:
    return ClarifyQuestion(
        id="nonfunctional",
        question="有哪些非功能性需求需要满足？",
        header="非功能性需求",
        reason="未提及性能/安全/兼容等要求，需确认是否需要纳入本次实现。",
        options=[
            {"label": "无特殊要求 (推荐)", "description": "优先保证功能正确"},
            {"label": "性能优化", "description": "关注延迟、吞吐量"},
            {"label": "安全性", "description": "输入校验、鉴权、加密"},
            {"label": "跨平台/兼容性", "description": "多环境运行"},
            {"label": "响应式/自适应", "description": "适配不同屏幕"},
        ],
        priority="medium",
        multiple=True,
    )


def q_data_format() -> ClarifyQuestion:
    return ClarifyQuestion(
        id="data_format",
        question="输入/输出数据格式有要求吗？",
        header="数据格式",
        reason="请求未说明数据来源与产出格式，影响接口设计。",
        options=[
            {"label": "标准 JSON", "description": "通用、易调试"},
            {"label": "CSV / 表格", "description": "数据分析场景常用"},
            {"label": "自定义结构", "description": "我会补充说明"},
            {"label": "由你决定 (推荐)", "description": "按最佳实践选择"},
        ],
        priority="medium",
    )


def q_test() -> ClarifyQuestion:
    return ClarifyQuestion(
        id="test",
        question="是否需要同时生成单元测试？",
        header="测试",
        reason="请求未提及测试，确认是否在本次交付中包含。",
        options=[
            {"label": "需要，覆盖主要分支", "description": "生成 pytest/jest 等测试用例"},
            {"label": "暂不需要 (推荐)", "description": "先交付功能，测试后续补"},
            {"label": "需要，仅冒烟测试", "description": "只验证主流程可跑通"},
        ],
        priority="low",
    )


def q_db() -> ClarifyQuestion:
    return ClarifyQuestion(
        id="database",
        question="数据持久化方案？",
        header="数据存储",
        reason="涉及数据存储但未指定方案。",
        options=[
            {"label": "SQLite (推荐)", "description": "零配置，适合中小规模"},
            {"label": "PostgreSQL", "description": "功能完善，生产级"},
            {"label": "MySQL", "description": "广泛使用，生态成熟"},
            {"label": "纯文件存储 (JSON/CSV)", "description": "无需数据库"},
            {"label": "内存即可", "description": "不需要持久化"},
        ],
        priority="medium",
    )


def q_ui_style() -> ClarifyQuestion:
    return ClarifyQuestion(
        id="ui_style",
        question="界面/交互风格偏好？",
        header="UI 风格",
        reason="前端类需求未说明视觉风格，影响组件库与样式方案选择。",
        options=[
            {"label": "简洁实用 (推荐)", "description": "最小化装饰，重功能"},
            {"label": "现代精致", "description": "动效、阴影、圆角，视觉突出"},
            {"label": "企业级 / 后台风格", "description": "信息密度高，表格表单为主"},
            {"label": "由你设计", "description": "按最佳实践自行决定"},
        ],
        priority="low",
    )


# ---------------------------------------------------------------------------
# 主分析逻辑
# ---------------------------------------------------------------------------

def analyze(request: str, max_questions: int = 5) -> AnalysisResult:
    """分析请求，返回澄清问题候选集。"""
    detected: dict[str, str] = {}
    questions: list[ClarifyQuestion] = []
    notes: list[str] = []

    if not request or not request.strip():
        return AnalysisResult(
            need_clarify=False,
            questions=[],
            detected={},
            summary="请求为空，无法分析。",
        )

    text = request.strip()

    # 1. 技术栈
    stack = detect_tech_stack(text)
    if stack:
        detected["tech_stack"] = stack
        notes.append(f"已指定技术栈: {stack}")
    else:
        questions.append(q_tech_stack())

    # 2. 运行环境
    env = detect_env(text)
    if env:
        detected["target_env"] = env
        notes.append(f"已指定环境: {env}")
    else:
        questions.append(q_target_env())

    # 3. 范围边界
    has_done, has_skip = detect_scope_signals(text)
    if has_done and has_skip:
        detected["scope"] = "已明确范围"
        notes.append("请求中已包含做/不做的明确信号")
    else:
        questions.append(q_scope())

    # 4. 非功能性需求
    nf = detect_nonfunctional(text)
    if nf:
        detected["nonfunctional"] = ", ".join(nf)
        notes.append(f"已提及非功能性需求: {', '.join(nf)}")
    else:
        questions.append(q_nonfunctional(nf))

    # 5. 数据格式（若未提及输入输出）
    if not re.search(r"输入|输出|格式|返回|响应|参数|入参|出参", text):
        questions.append(q_data_format())
    else:
        detected["data_format"] = "已在请求中提及"

    # 6. 测试
    if detect_test_mention(text):
        detected["test"] = "已提及测试"
    else:
        questions.append(q_test())

    # 7. 数据库（若涉及数据但未指定）
    if re.search(r"存储|保存|持久|数据|记录|入库|查询", text) and not detect_db(text):
        questions.append(q_db())
    db = detect_db(text)
    if db:
        detected["database"] = db

    # 8. UI 风格（前端类需求）
    if env and any(k in env for k in ("Web", "前端", "移动", "HarmonyOS")):
        if not re.search(r"风格|样式|UI|界面|主题|暗色|亮色|配色", text):
            questions.append(q_ui_style())

    # 9. 模糊信号
    ambiguity = detect_ambiguity(text)
    if ambiguity:
        notes.append("模糊信号: " + "; ".join(ambiguity))

    # 按优先级排序，截断到 max_questions
    priority_order = {"high": 0, "medium": 1, "low": 2}
    questions.sort(key=lambda q: priority_order.get(q.priority, 9))
    truncated = questions[:max_questions]

    need_clarify = len(truncated) > 0

    summary_parts = []
    if detected:
        summary_parts.append("已明确: " + "; ".join(f"{k}={v}" for k, v in detected.items()))
    if notes:
        summary_parts.append("分析: " + "; ".join(notes))
    if not need_clarify:
        summary_parts.append("请求信息充分，无需澄清。")
    else:
        summary_parts.append(f"生成 {len(truncated)} 个澄清问题。")
    summary = " | ".join(summary_parts)

    return AnalysisResult(
        need_clarify=need_clarify,
        questions=truncated,
        detected=detected,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="需求澄清分析器：分析用户请求并生成澄清问题。"
    )
    parser.add_argument("--request", "-r", required=True, help="用户原始请求文本")
    parser.add_argument("--max-questions", "-n", type=int, default=5,
                        help="最多生成的问题数量 (默认 5)")
    parser.add_argument("--json", action="store_true", help="仅输出 JSON，不输出人类可读摘要")
    args = parser.parse_args()

    result = analyze(args.request, args.max_questions)

    if args.json:
        print(result.to_json())
    else:
        print(f"是否需要澄清: {'是' if result.need_clarify else '否'}")
        print(f"摘要: {result.summary}")
        print()
        if result.detected:
            print("已检测到的明确信息:")
            for k, v in result.detected.items():
                print(f"  - {k}: {v}")
            print()
        if result.questions:
            print("澄清问题:")
            for i, q in enumerate(result.questions, 1):
                print(f"  {i}. [{q.priority}] {q.header}: {q.question}")
                print(f"     原因: {q.reason}")
                for opt in q.options:
                    print(f"       - {opt['label']}: {opt.get('description', '')}")
                print()
        print("--- JSON ---")
        print(result.to_json())

    return 0


if __name__ == "__main__":
    sys.exit(main())