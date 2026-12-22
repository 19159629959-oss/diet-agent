# Diet-Agent — 多 Agent 对话式饮食推荐与全链路评估系统

[![Java](https://img.shields.io/badge/Java-21-ED8B00?style=flat-square&logo=openjdk&logoColor=white)](https://openjdk.org/)
[![Spring Boot](https://img.shields.io/badge/Spring%20Boot-3.3.13-6DB33F?style=flat-square&logo=springboot&logoColor=white)](https://spring.io/projects/spring-boot)
[![AgentScope](https://img.shields.io/badge/AgentScope-1.0.11-6366F1?style=flat-square)](https://github.com/modelscope/agentscope)
[![MySQL](https://img.shields.io/badge/MySQL-8.4-4479A1?style=flat-square&logo=mysql&logoColor=white)](https://www.mysql.com/)
 

**Diet-Agent** 是一个基于 **Spring Boot 3.3 + AgentScope + MySQL 8** 构建的对话式饮食推荐与健康管理智能体系统。系统采用 **「编排中枢 + 专职 Worker」** 分层多 Agent 架构，完整实现 **意图识别 → 槽位澄清 → 健康风险拦截 → 标签检索重排 → LLM 推荐生成** 链路，并内置 **全链路 Trace 可观测**、**三层 Fallback 降级兜底** 与 **三方加权离线评估闭环**。

---

## 🧭 系统架构总览

```mermaid
flowchart TD
    User["👤 用户多轮对话"] --> Orch["🧭 Orchestrator 编排中枢<br/>会话状态跃迁 · 路由管控 · 降级调度"]

    Orch --> Intent["🎯 IntentAgent<br/>6 类意图识别 + 7 维槽位抽取 (词典强约束)"]
    Intent --> Clarify["💬 ClarifyAgent<br/>缺失槽位精准澄清"]
    Intent --> Risk["🛡️ RiskGuard<br/>健康禁忌与高风险饮食校验"]
    Risk --> Retrieve["🔍 双数据源检索重排<br/>公共餐食库 + 个人自定义菜单"]
    Retrieve --> Gen["✨ Recommend / Plan Agent<br/>LLM 结构化推荐理由与饮食计划生成"]

    Orch -.-> Fallback["🛟 三层 Fallback 兜底<br/>状态矫正 · 低置信降级 · 规则模板接管"]
    Orch --> Trace[("📼 全链路 Trace 落库<br/>输入/输出/耗时/降级标记")]
    Trace --> Eval["📊 离线批量评估闭环<br/>后端规则 + LLM Judge + 用户反馈加权打分"]
```

---

## ✨ 核心工程特性

- **分层多 Agent 协作架构**：将意图理解、槽位澄清、推荐生成、计划编排与质量评估解耦为独立 Worker Agent；LLM 仅负责结构化推理输出，会话流转与状态跃迁由编排中枢统一管控。
- **三层兜底与全链路 Fallback**：意图识别叠加「意图状态矫正 → 低置信降级 → 关键词规则 Fallback」；当全链路任意 LLM 出现超时或输出异常时，由后端规则与模板无缝接管，保障业务不中断。
- **全链路 Trace 可观测**：关键业务节点采集完整输入输出与耗时指标并落库，前端研发侧支持逐条 Trace 排查回放与标注。
- **可量化离线评估闭环**：批量解析历史 Trace，结合 **后端规则 + LLM Judge + 用户反馈** 输出百分制评分报告，低分样本回流反哺 Prompt 与规则迭代。
- **完整双侧产品能力**：用户侧支持双数据源对话推荐与个人餐食库管理；研发侧支持 Trace 排查、标注与批量评估。

---

## 📊 离线回放实测指标

基于 Kimi K2.6 生成 **500 条随机多轮对话** 进行全链路回放评测（评测脚本见 `scripts/intent_accuracy.py`、`scripts/core_metrics.py`）：

| 评测指标 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **意图识别准确率** | **76.96%** | 覆盖 6 类意图与 7 维槽位复杂多轮场景 |
| **健康风险召回率** | **80%** | 有效识别过敏、控糖等健康风险场景 |
| **健康风险误报率** | **0%** | 零误拦截，保障正常推荐体验 |
| **Fallback 恢复率** | **100% (135 / 135)** | 所有异常降级样本全部恢复有效响应 |
| **全链路 P95 延迟** | **8.64s** | 含多轮 LLM 推理与检索完整耗时 |

---

## 📁 项目结构

```text
diet-agent/
├── src/main/java/com/diet/
│   ├── agent/          # AgentScope Agent Builder / Factory / Loader
│   ├── controller/     # chat / meal / session / feedback / trace / evaluation / slot
│   ├── service/
│   │   ├── orchestrator/  # 编排中枢与状态流转
│   │   ├── intent/        # 意图识别与槽位抽取
│   │   ├── clarify/       # 槽位澄清
│   │   ├── risk/          # 健康风险校验
│   │   ├── recommend/     # 标签检索重排与推荐生成
│   │   ├── plan/          # 饮食计划生成
│   │   ├── trace/         # 全链路 Trace 采集与回放
│   │   └── evaluation/    # 离线评估与三方加权打分
│   └── mapper/         # MyBatis 持久层
├── src/main/resources/
│   ├── db/diet_db.sql  # MySQL 8 数据库初始化脚本
│   ├── diet/prompts/   # 意图/澄清/推荐/计划/评估 Prompt 模板
│   └── static/         # 内置前端页面（对话推荐 / 餐食库 / Trace / 评估）
└── scripts/            # intent_accuracy.py / core_metrics.py 离线评测脚本
```

---

## 🚀 快速启动

### 1. 环境准备
- JDK 21+、Maven 3.9+、MySQL 8.x
- 阿里云百炼 / 通义千问 `DASHSCOPE_API_KEY`

### 2. 初始化数据库并启动
```bash
# 1. 导入初始化 SQL
mysql -u root -p -e "CREATE DATABASE IF NOT EXISTS diet_db DEFAULT CHARSET utf8mb4;"
mysql -u root -p diet_db < src/main/resources/db/diet_db.sql

# 2. 配置环境变量并运行
export DB_PASSWORD=your_mysql_password
export DASHSCOPE_API_KEY=your_dashscope_api_key
mvn spring-boot:run
```

启动后访问 `http://localhost:8081` 即可体验对话推荐、餐食管理、Trace 排查与离线评估。
