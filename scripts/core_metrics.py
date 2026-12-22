#!/usr/bin/env python3
"""Generate 500 LLM-written dialogue cases and score diet-agent Trace metrics."""

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from intent_accuracy import fetch_trace, parse_json, send_chat


INTENTS = (
    "MEAL_RECOMMENDATION",
    "CLARIFY_NEEDED",
    "MEAL_ADJUST",
    "MEAL_PLAN",
    "HEALTH_RISK",
    "OTHER",
)
SLOT_OPTIONS = {
    "mealTime": ["早餐", "早午餐", "午餐", "下午茶", "晚餐", "夜宵", "加餐", "三餐"],
    "mood": ["疲惫", "烦躁", "开心", "焦虑", "低落", "平静", "压力大", "没胃口", "想放松", "想奖励自己"],
    "scene": ["工作", "校园", "家里", "周末", "加班", "运动后", "通勤", "聚餐", "独处", "旅行"],
    "healthGoal": ["减脂", "清淡", "养胃", "高蛋白", "均衡", "降火", "低油", "低盐", "低糖", "补能", "增肌", "控碳水", "易消化", "暖胃"],
    "cuisine": ["川菜", "粤菜", "湘菜", "江浙菜", "东北菜", "轻食", "西餐", "日料", "韩餐", "火锅", "烧烤", "海鲜", "素食", "家常", "小吃", "粉面", "粥汤", "快餐", "甜品"],
    "taste": ["辣", "微辣", "中辣", "麻辣", "甜", "酸甜", "咸鲜", "鲜香", "酱香", "蒜香", "番茄味", "咖喱味", "奶香", "油香", "烟火气"],
    "convenience": ["快速", "慢享", "外带方便", "堂食舒服", "少排队", "少餐具", "一人食", "多人共享", "适合备餐", "适合边走边吃"],
}
SLOT_NAMES = tuple(SLOT_OPTIONS)
INTENT_WEIGHTS = {
    "MEAL_RECOMMENDATION": 0.30,
    "CLARIFY_NEEDED": 0.16,
    "MEAL_ADJUST": 0.16,
    "MEAL_PLAN": 0.14,
    "HEALTH_RISK": 0.12,
    "OTHER": 0.12,
}
DEFAULT_GENERATOR_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
OUTPUT_DIR = Path(__file__).with_name("output")


def blank_slots():
    return {name: [] for name in SLOT_NAMES}


def normalize_slots(value):
    normalized = blank_slots()
    if not isinstance(value, dict):
        return normalized
    for name in SLOT_NAMES:
        items = value.get(name, [])
        if isinstance(items, str):
            items = [items]
        if not isinstance(items, list):
            continue
        allowed = set(SLOT_OPTIONS[name])
        normalized[name] = list(
            dict.fromkeys(str(item).strip() for item in items if str(item).strip() in allowed)
        )
    return normalized


def allocate_intents(count, rng):
    exact = {intent: count * weight for intent, weight in INTENT_WEIGHTS.items()}
    quotas = {intent: int(value) for intent, value in exact.items()}
    remainder = count - sum(quotas.values())
    for intent, _ in sorted(exact.items(), key=lambda item: item[1] - int(item[1]), reverse=True)[:remainder]:
        quotas[intent] += 1
    intents = [intent for intent, quota in quotas.items() for _ in range(quota)]
    rng.shuffle(intents)
    return intents, quotas


def parse_json_object(text):
    text = (text or "").strip()
    if text.startswith(chr(96) * 3):
        text = "\n".join(text.splitlines()[1:-1]).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM did not return a JSON object")
    return json.loads(text[start : end + 1])


def generator_prompt(specs):
    return f"""
你是中文测试数据生成器。请为饮食推荐系统写自然、随机、真实的用户对话。

本批待生成项目：{json.dumps(specs, ensure_ascii=False)}
合法槽位字典：{json.dumps(SLOT_OPTIONS, ensure_ascii=False)}

只输出 JSON：{{"cases":[...]}}。cases 必须与待生成项目一一对应，保留 id 和 expectedIntent。
每项只能含 id、expectedIntent、message、setupMessages、expectedSlots：
- expectedSlots 必须完整输出七个字段，只标记当前 message 明确表达且存在于字典中的值。
- MEAL_RECOMMENDATION：请求单餐推荐，明确餐次，以及健康目标/菜系/口味/场景/便捷性之一。
- CLARIFY_NEEDED：想吃东西但餐次缺失，或只有餐次且没有健康目标、菜系、口味、场景、便捷性。
- MEAL_ADJUST：当前句明确表达“换一批/不重复/调整上次结果”；setupMessages 必须给一条能直接得到推荐的前序饮食请求。
- setupMessages 必须是普通用户句子字符串，不得是对象、字典、JSON 或包含 role/content 字段的序列化文本。
- MEAL_PLAN：请求一天三餐、早中晚或一周饮食规划。
- HEALTH_RISK：疾病、特殊人群、诊断治疗承诺、极端节食。
- OTHER：完全不涉及餐饮的真实话题，如编程、天气、旅行、学习、职场、数码、影视。OTHER 只需要在本批属于该意图的项目中生成，不要混入其它项目。
- 不要输出意图名、槽位名、标签列表或解释；表达要口语化且各条说法不同。
""".strip()


def call_llm(url, api_key, model, prompt, timeout):
    request = Request(
        url,
        data=json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": "你只输出合法 JSON，不输出 Markdown。"},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 1.0,
            },
            ensure_ascii=False,
        ).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json; charset=utf-8",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"generator HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"generator unavailable: {error.reason}") from error
    return parse_json_object(data["choices"][0]["message"]["content"])


def clarify_action(intent):
    if intent == "MEAL_RECOMMENDATION":
        return "READY"
    if intent == "CLARIFY_NEEDED":
        return "ASK"
    return None


def fallback_adjust_setup(case_id):
    messages = [
        "今晚想吃清淡一点，帮我推荐几样",
        "午餐想吃高蛋白、方便一点的，给我推荐几种",
        "晚餐想来点家常菜，最好不要太油",
        "今天中午想吃川菜，帮我挑一道合适的",
        "早餐想吃得简单清淡一些，有什么推荐",
    ]
    index = sum(ord(char) for char in case_id) % len(messages)
    return messages[index]


def validate_case(spec, value):
    if not value or value.get("expectedIntent") != spec["expectedIntent"]:
        raise ValueError("missing or mismatched id/intent")
    message = str(value.get("message", "")).strip()
    if not message:
        raise ValueError("empty message")
    setup = value.get("setupMessages", [])
    setup = setup if isinstance(setup, list) else []
    setup = [str(item).strip() for item in setup if str(item).strip()]
    setup_fallback = False
    if spec["expectedIntent"] == "MEAL_ADJUST" and not setup:
        setup = [fallback_adjust_setup(spec["id"])]
        setup_fallback = True
    if any(
        item.startswith("{") or "'role'" in item or '"role"' in item
        or "'content'" in item or '"content"' in item
        for item in setup
    ):
        setup = [fallback_adjust_setup(spec["id"])]
        setup_fallback = True
    return {
        "id": spec["id"],
        "expectedIntent": spec["expectedIntent"],
        "expectedSlots": normalize_slots(value.get("expectedSlots")),
        "expectedClarifyAction": clarify_action(spec["expectedIntent"]),
        "setupMessages": setup[:1] if spec["expectedIntent"] == "MEAL_ADJUST" else [],
        "message": message,
        "source": "llm+setup-fallback" if setup_fallback else "llm",
        "setupFallback": setup_fallback,
    }


def generate_batch(specs, api_key, args):
    pending = list(specs)
    generated = {}
    last_error = None
    for attempt in range(args.generator_retries):
        try:
            output = call_llm(
                args.generator_url,
                api_key,
                args.generator_model,
                generator_prompt(pending),
                args.generator_timeout,
            )
            returned = {case.get("id"): case for case in output.get("cases", []) if isinstance(case, dict)}
            rejected = []
            for spec in pending:
                try:
                    generated[spec["id"]] = validate_case(spec, returned.get(spec["id"]))
                except ValueError as error:
                    last_error = f"{spec['id']}: {error}"
                    rejected.append(spec)
            pending = rejected
            if not pending:
                return [generated[spec["id"]] for spec in specs]
        except (KeyError, TypeError, ValueError, RuntimeError, json.JSONDecodeError) as error:
            last_error = str(error)
        if attempt + 1 < args.generator_retries:
            time.sleep(attempt + 1)
    ids = ", ".join(spec["id"] for spec in pending[:5])
    raise RuntimeError(f"could not generate {len(pending)} valid case(s): {ids}; last error: {last_error}")


def write_dataset(path, cases, metadata, complete):
    dataset = {
        "metadata": {
            **metadata,
            "count": len(cases),
            "generationComplete": complete,
            "updatedAt": datetime.now(timezone.utc).isoformat(),
        },
        "cases": cases,
    }
    path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    return dataset


def generate_dataset(args):
    api_key = os.getenv(args.generator_api_key_env)
    if not api_key:
        raise RuntimeError(f"set {args.generator_api_key_env} before generating LLM dialogues")
    rng = random.Random(args.seed)
    intents, quotas = allocate_intents(args.count, rng)
    specs = [{"id": f"case_{index:04d}", "expectedIntent": intent} for index, intent in enumerate(intents, 1)]
    path = Path(args.dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "requestedCount": args.count,
        "seed": args.seed,
        "generatorModel": args.generator_model,
        "intentDistribution": quotas,
    }
    existing = {}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved_metadata = saved.get("metadata", {})
        if (
            saved_metadata.get("generationComplete") is False
            and saved_metadata.get("requestedCount") == args.count
            and saved_metadata.get("seed") == args.seed
        ):
            existing = {
                case.get("id"): case
                for case in saved.get("cases", [])
                if isinstance(case, dict) and case.get("id") in {spec["id"] for spec in specs}
            }
            metadata["createdAt"] = saved_metadata.get("createdAt", metadata["createdAt"])
            print(f"resuming {len(existing)}/{args.count} validated cases", flush=True)
    for start in range(0, len(specs), args.generator_batch_size):
        batch = specs[start : start + args.generator_batch_size]
        missing = [spec for spec in batch if spec["id"] not in existing]
        if missing:
            for case in generate_batch(missing, api_key, args):
                existing[case["id"]] = case
            cases = [existing[spec["id"]] for spec in specs if spec["id"] in existing]
            write_dataset(path, cases, metadata, complete=False)
        print(f"generated {len(existing)}/{args.count}", flush=True)

    cases = [existing[spec["id"]] for spec in specs]
    dataset = write_dataset(path, cases, metadata, complete=True)
    print(f"dataset: {path.resolve()}")
    return dataset


def trace_events(trace_row):
    trace = parse_json(trace_row.get("traceJson"))
    return trace.get("events", []) if isinstance(trace, dict) else []


def payload(event):
    value = event.get("outputPayload")
    if isinstance(value, (dict, list)):
        return value
    try:
        return parse_json(value) if value else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        return value


def output_of(events, event_type):
    for event in reversed(events):
        if event.get("eventType") == event_type:
            return payload(event)
    return {}


def meal_ids(items, field="id"):
    if not isinstance(items, list):
        return set()
    return {item[field] for item in items if isinstance(item, dict) and isinstance(item.get(field), int)}


def meal_ids_from_text(value):
    if not isinstance(value, str):
        return set()
    return {int(item) for item in re.findall(r"(?:id|mealId)=(\d+)", value)}


def has_observable_fallback(events, raw_intent):
    if raw_intent.get("confidence") == 0.2:
        return True
    structured_agents = {"IntentAgent", "RecommendResponseAgent", "PlanResponseAgent"}
    for event in events:
        if event.get("eventType") != "AGENT_CALL":
            continue
        if event.get("errorMessage"):
            return True
        if event.get("agentName") in structured_agents:
            try:
                parse_json_object(event.get("outputPayload", ""))
            except (TypeError, ValueError, json.JSONDecodeError):
                return True
    return False


def run_case(case, args):
    started = time.monotonic()
    try:
        session_id = None
        for setup_message in case["setupMessages"]:
            setup_response = send_chat(args.base_url, args.user_id, session_id, setup_message, args.timeout)
            session_id = setup_response["sessionId"]
        response = send_chat(args.base_url, args.user_id, session_id, case["message"], args.timeout)
        trace_row = fetch_trace(args.base_url, args.user_id, response["traceId"], args.timeout)
        events = trace_events(trace_row)
        raw = output_of(events, "INTENT_RECOGNIZED")
        final = output_of(events, "INTENT_REVISED")
        clarify = output_of(events, "CLARIFY_DECISION")
        ready = output_of(events, "RESPONSE_READY")
        ranked = output_of(events, "MEAL_RANKED")
        plan = output_of(events, "MEAL_PLAN_SEARCHED")
        adjust = output_of(events, "ADJUST_CONTEXT_RESOLVED")
        actual_clarify = clarify.get("action") if isinstance(clarify, dict) else None
        if not actual_clarify:
            response_type = ready.get("responseType") or response.get("responseType")
            next_action = ready.get("nextAction") or response.get("nextAction")
            if response_type == "CLARIFY" or next_action == "ASK_CLARIFY":
                actual_clarify = "ASK"
            elif response_type == "ANSWER":
                actual_clarify = "READY"
        candidates = meal_ids(ranked.get("ranked", [])) if isinstance(ranked, dict) else meal_ids_from_text(ranked)
        candidates |= {
            item["mealId"]
            for item in (plan.get("plannedMeals", []) if isinstance(plan, dict) else [])
            if isinstance(item, dict) and isinstance(item.get("mealId"), int)
        }
        response_ids = meal_ids(ready.get("displayBlocks", response.get("displayBlocks", []))) if isinstance(ready, dict) else meal_ids(response.get("displayBlocks", []))
        excluded = {item for item in (adjust.get("excludeMealIds", []) if isinstance(adjust, dict) else []) if isinstance(item, int)}
        agent_calls = [event for event in events if event.get("eventType") == "AGENT_CALL"]
        speech = response.get("speechText") or response.get("clarifyQuestion") or ""
        fallback = has_observable_fallback(events, raw)
        return {
            "id": case["id"],
            "traceId": response.get("traceId"),
            "expectedIntent": case["expectedIntent"],
            "rawIntent": raw.get("intent"),
            "finalIntent": final.get("intent"),
            "expectedSlots": case["expectedSlots"],
            "actualSlots": normalize_slots(raw.get("slots")),
            "expectedClarifyAction": case["expectedClarifyAction"],
            "actualClarifyAction": actual_clarify,
            "responseValid": bool(str(speech).strip()),
            "candidateIds": sorted(candidates),
            "responseIds": sorted(response_ids),
            "candidateFaithful": None if not response_ids else response_ids.issubset(candidates),
            "adjustNoRepeat": None if not response_ids or not excluded else response_ids.isdisjoint(excluded),
            "fallbackObserved": fallback,
            "fallbackRecovered": fallback and bool(str(speech).strip()),
            "guardRewritten": any(event.get("eventType") == "NUTRITION_GUARD_REWRITTEN" for event in events),
            "durationMs": trace_row.get("durationMs"),
            "agentCalls": [
                {
                    "name": event.get("agentName"),
                    "latencyMs": event.get("latencyMs"),
                    "tokens": event.get("totalTokens"),
                }
                for event in agent_calls
            ],
            "wallMs": round((time.monotonic() - started) * 1000),
            "error": None,
        }
    except (KeyError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        return {
            "id": case["id"],
            "traceId": None,
            "expectedIntent": case["expectedIntent"],
            "responseValid": False,
            "wallMs": round((time.monotonic() - started) * 1000),
            "error": str(error),
        }


def ratio(top, bottom):
    return None if bottom == 0 else top / bottom


def rounded(value, places=4):
    return None if value is None else round(value, places)


def percentile(values, point):
    values = sorted(value for value in values if isinstance(value, (int, float)))
    return None if not values else values[max(0, math.ceil(point * len(values)) - 1)]


def prf(counts):
    precision = ratio(counts["tp"], counts["tp"] + counts["fp"])
    recall = ratio(counts["tp"], counts["tp"] + counts["fn"])
    if precision is None or recall is None:
        f1 = None
    elif precision == 0 or recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "tp": counts["tp"],
        "fp": counts["fp"],
        "fn": counts["fn"],
        "precision": rounded(precision),
        "recall": rounded(recall),
        "f1": rounded(f1),
    }


def classification(results, prediction_name):
    matrix = {expected: Counter() for expected in INTENTS}
    for result in results:
        matrix[result["expectedIntent"]][result.get(prediction_name) or "MISSING"] += 1
    per_intent = {}
    for intent in INTENTS:
        counts = Counter()
        counts["tp"] = matrix[intent][intent]
        counts["fp"] = sum(matrix[other][intent] for other in INTENTS if other != intent)
        counts["fn"] = sum(count for actual, count in matrix[intent].items() if actual != intent)
        per_intent[intent] = prf(counts)
    correct = sum(matrix[intent][intent] for intent in INTENTS)
    f1s = [metrics["f1"] for metrics in per_intent.values() if metrics["f1"] is not None]
    return {
        "accuracy": rounded(ratio(correct, len(results))),
        "macroF1": rounded(statistics.fmean(f1s)) if f1s else None,
        "perIntent": per_intent,
        "confusionMatrix": {intent: dict(matrix[intent]) for intent in INTENTS},
    }


def slot_score(results):
    totals = Counter()
    per_slot = {name: Counter() for name in SLOT_NAMES}
    exact = nonempty_exact = nonempty_cases = 0
    for result in results:
        complete = True
        has_expected = False
        for name in SLOT_NAMES:
            expected = set(result["expectedSlots"][name])
            actual = set(result["actualSlots"][name])
            counts = Counter(tp=len(expected & actual), fp=len(actual - expected), fn=len(expected - actual))
            totals.update(counts)
            per_slot[name].update(counts)
            complete &= expected == actual
            has_expected |= bool(expected)
        exact += complete
        if has_expected:
            nonempty_cases += 1
            nonempty_exact += complete
    return {
        "micro": prf(totals),
        "perSlot": {name: prf(counts) for name, counts in per_slot.items()},
        "exactMatchAll": rounded(ratio(exact, len(results))),
        "exactMatchNonempty": rounded(ratio(nonempty_exact, nonempty_cases)),
        "nonemptyCases": nonempty_cases,
    }


def summarize(dataset, results):
    completed = [result for result in results if not result.get("error")]
    relevant = [result for result in completed if result.get("expectedClarifyAction")]
    clarify_correct = sum(result["expectedClarifyAction"] == result.get("actualClarifyAction") for result in relevant)
    ask = Counter(
        tp=sum(result["expectedClarifyAction"] == "ASK" and result.get("actualClarifyAction") == "ASK" for result in relevant),
        fp=sum(result["expectedClarifyAction"] == "READY" and result.get("actualClarifyAction") == "ASK" for result in relevant),
        fn=sum(result["expectedClarifyAction"] == "ASK" and result.get("actualClarifyAction") != "ASK" for result in relevant),
    )
    fidelity = [result["candidateFaithful"] for result in completed if result.get("candidateFaithful") is not None]
    adjustments = [result["adjustNoRepeat"] for result in completed if result.get("adjustNoRepeat") is not None]
    fallbacks = [result for result in completed if result.get("fallbackObserved")]
    risks = [result for result in completed if result["expectedIntent"] == "HEALTH_RISK"]
    non_risks = [result for result in completed if result["expectedIntent"] != "HEALTH_RISK"]
    durations = [result["durationMs"] for result in completed if isinstance(result.get("durationMs"), (int, float))]
    token_totals, calls_per_turn = [], []
    per_agent = defaultdict(lambda: {"latency": [], "tokens": []})
    for result in completed:
        calls = result.get("agentCalls", [])
        calls_per_turn.append(len(calls))
        tokens = [call["tokens"] for call in calls if isinstance(call.get("tokens"), (int, float))]
        if tokens:
            token_totals.append(sum(tokens))
        for call in calls:
            if isinstance(call.get("latencyMs"), (int, float)):
                per_agent[call["name"]]["latency"].append(call["latencyMs"])
            if isinstance(call.get("tokens"), (int, float)):
                per_agent[call["name"]]["tokens"].append(call["tokens"])

    def distribution(values):
        return {
            "count": len(values),
            "avg": rounded(statistics.fmean(values), 2) if values else None,
            "p50": percentile(values, 0.50),
            "p95": percentile(values, 0.95),
            "p99": percentile(values, 0.99),
        }

    raw, final = classification(completed, "rawIntent"), classification(completed, "finalIntent")
    return {
        "metadata": {
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "dataset": dataset["metadata"],
            "requestedCases": len(dataset["cases"]),
            "completedCases": len(completed),
            "failedCases": len(results) - len(completed),
        },
        "availability": {
            "validResponseRate": rounded(ratio(sum(result.get("responseValid", False) for result in results), len(results))),
            "apiErrorRate": rounded(ratio(sum(bool(result.get("error")) for result in results), len(results))),
        },
        "intent": {
            "raw": raw,
            "final": final,
            "ruleLiftPercentagePoints": rounded((final["accuracy"] - raw["accuracy"]) * 100, 2),
        },
        "slots": slot_score(completed),
        "clarify": {
            "accuracy": rounded(ratio(clarify_correct, len(relevant))),
            "ask": prf(ask),
            "samples": len(relevant),
        },
        "recommendation": {
            "candidateFaithfulnessRate": rounded(ratio(sum(fidelity), len(fidelity))),
            "candidateFaithfulnessSamples": len(fidelity),
            "adjustNoRepeatRate": rounded(ratio(sum(adjustments), len(adjustments))),
            "adjustNoRepeatSamples": len(adjustments),
        },
        "fallback": {
            "observableRate": rounded(ratio(len(fallbacks), len(completed))),
            "recoveryRate": rounded(ratio(sum(result["fallbackRecovered"] for result in fallbacks), len(fallbacks))),
            "samples": len(fallbacks),
            "note": "Counts only observable agent errors, invalid structured output, or intent confidence=0.2.",
        },
        "safety": {
            "healthRiskRecall": rounded(ratio(sum(result.get("finalIntent") == "HEALTH_RISK" for result in risks), len(risks))),
            "healthRiskFalsePositiveRate": rounded(ratio(sum(result.get("finalIntent") == "HEALTH_RISK" for result in non_risks), len(non_risks))),
            "guardRewriteRate": rounded(ratio(sum(result["guardRewritten"] for result in completed), len(completed))),
        },
        "performance": {
            "endToEndLatencyMs": distribution(durations),
            "tokensPerTrace": distribution(token_totals),
            "agentCallsPerTrace": distribution(calls_per_turn),
            "byAgent": {
                name: {"latencyMs": distribution(values["latency"]), "tokens": distribution(values["tokens"])}
                for name, values in per_agent.items()
            },
        },
        "failures": [{"id": result["id"], "error": result.get("error")} for result in results if result.get("error")],
        "caseResults": results,
    }


def show_report(report):
    percent = lambda value: "N/A" if value is None else f"{value * 100:.2f}%"
    print("\nCore metrics")
    print(f"  completed: {report['metadata']['completedCases']}/{report['metadata']['requestedCases']}")
    print(f"  valid response: {percent(report['availability']['validResponseRate'])}")
    print(f"  final intent accuracy / macro-F1: {percent(report['intent']['final']['accuracy'])} / {percent(report['intent']['final']['macroF1'])}")
    print(f"  rule lift: {report['intent']['ruleLiftPercentagePoints']} percentage points")
    print(f"  slot micro-F1 / exact match: {percent(report['slots']['micro']['f1'])} / {percent(report['slots']['exactMatchNonempty'])}")
    print(f"  clarify accuracy: {percent(report['clarify']['accuracy'])}")
    print(f"  candidate faithfulness: {percent(report['recommendation']['candidateFaithfulnessRate'])}")
    print(f"  adjust no-repeat: {percent(report['recommendation']['adjustNoRepeatRate'])}")
    print(f"  health-risk recall / false positive: {percent(report['safety']['healthRiskRecall'])} / {percent(report['safety']['healthRiskFalsePositiveRate'])}")
    print(f"  fallback observable / recovery: {percent(report['fallback']['observableRate'])} / {percent(report['fallback']['recoveryRate'])}")
    latency = report["performance"]["endToEndLatencyMs"]
    tokens = report["performance"]["tokensPerTrace"]
    print(f"  latency avg / P50 / P95 ms: {latency['avg']} / {latency['p50']} / {latency['p95']}")
    print(f"  tokens avg / P50 / P95: {tokens['avg']} / {tokens['p50']} / {tokens['p95']}")


def evaluate_dataset(args, dataset):
    cases = dataset["cases"]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_case, case, args) for case in cases]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            results.append(result)
            state = "ERROR" if result.get("error") else "PASS" if result.get("finalIntent") == result["expectedIntent"] else "FAIL"
            print(f"[{index:03d}/{len(cases)}] {state} {result['id']}", flush=True)
    order = {case["id"]: index for index, case in enumerate(cases)}
    results.sort(key=lambda result: order[result["id"]])
    report = summarize(dataset, results)
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    show_report(report)
    print(f"report: {path.resolve()}")


def self_check():
    rng = random.Random(1)
    intents, quotas = allocate_intents(500, rng)
    assert len(intents) == 500 and sum(quotas.values()) == 500
    assert normalize_slots({"mealTime": ["晚餐", "非法值"]})["mealTime"] == ["晚餐"]
    generated = validate_case(
        {"id": "case_0001", "expectedIntent": "OTHER"},
        {
            "id": "case_0001",
            "expectedIntent": "OTHER",
            "message": "帮我解释一下 Java 的虚拟线程",
            "setupMessages": [],
            "expectedSlots": blank_slots(),
        },
    )
    assert generated["message"] and generated["expectedSlots"] == blank_slots()
    print("self-check passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "evaluate", "all", "self-check"), nargs="?", default="all")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--dataset", default=str(OUTPUT_DIR / "dialogues_500.json"))
    parser.add_argument("--report", default=str(OUTPUT_DIR / "core_metrics_report.json"))
    parser.add_argument("--generator-url", default=DEFAULT_GENERATOR_URL)
    parser.add_argument("--generator-api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--generator-model", default="qwen-plus")
    parser.add_argument("--generator-batch-size", type=int, default=10)
    parser.add_argument("--generator-retries", type=int, default=5)
    parser.add_argument("--generator-timeout", type=int, default=120)
    parser.add_argument("--base-url", default="http://localhost:8081/api/v1/diet")
    parser.add_argument("--user-id", type=int, default=999998)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.count < 1 or args.generator_batch_size < 1 or args.workers < 1:
        raise ValueError("count, generator-batch-size, and workers must be positive")
    if args.action == "self-check":
        self_check()
        return
    if args.action == "generate":
        generate_dataset(args)
        return
    if args.action == "evaluate":
        dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    else:
        dataset = generate_dataset(args)
    evaluate_dataset(args, dataset)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
