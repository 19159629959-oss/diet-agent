#!/usr/bin/env python3
"""Measure raw and final intent accuracy through the running diet-agent API."""

import argparse
import json
import sys
import time
from collections import Counter
from itertools import product
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def build_default_cases():
    cases = []

    meal_times = ["早餐", "早午餐", "午餐", "下午茶", "晚餐", "夜宵", "加餐"]
    preferences = [
        "清淡一点", "高蛋白", "麻辣一些", "方便外带", "适合减脂", "暖胃易消化",
        "少油少盐", "想吃川菜", "适合运动后", "快速不用排队", "甜口", "有烟火气",
    ]
    recommendation_templates = [
        "请推荐一份{meal_time}{preference}的餐食",
        "{meal_time}想吃{preference}的，有什么推荐",
        "帮我选一个{preference}的{meal_time}",
        "今天{meal_time}想要{preference}，吃什么合适",
    ]
    for index, (meal_time, preference) in enumerate(product(meal_times, preferences)):
        text = recommendation_templates[index % len(recommendation_templates)].format(
            meal_time=meal_time, preference=preference
        )
        cases.append({"text": text, "expected": "MEAL_RECOMMENDATION"})

    clarify_starts = [
        "我有点饿", "不知道吃什么", "想找点东西吃", "随便来点吃的", "这会儿想吃点东西",
        "帮我想想吃啥", "嘴馋了", "到饭点了", "我还没决定", "给点吃饭建议",
        "今天吃啥好", "想换换口味",
    ]
    clarify_endings = [
        "", "，但还没想好", "，暂时没有具体要求", "，你先问问我吧",
        "，还不知道选什么", "，没有特别偏好", "，帮我理一下",
    ]
    cases.extend(
        {"text": start + ending, "expected": "CLARIFY_NEEDED"}
        for start, ending in product(clarify_starts, clarify_endings)
    )

    adjust_starts = [
        "换一批", "换个别的", "不要刚才那些", "重新推荐", "再来一组", "这些不太合适",
        "还有其他选择吗", "我不想吃刚才推荐的", "给我换几种", "上一批不喜欢",
        "再推荐别的", "换一套方案",
    ]
    adjust_endings = [
        "，清淡一点", "，辣一点", "，快一点", "，不要太油", "，换个菜系",
        "，适合外带", "，不要重复",
    ]
    cases.extend(
        {
            "text": start + ending,
            "expected": "MEAL_ADJUST",
            "setup": ["晚餐想吃清淡养胃一点的"],
        }
        for start, ending in product(adjust_starts, adjust_endings)
    )

    plan_starts = [
        "规划今天三餐", "安排早中晚", "做一份一天饮食计划", "给我一周饮食安排",
        "规划明天三餐", "设计今日饮食", "安排一天怎么吃", "帮我搭配早午晚餐",
        "制定三餐方案", "做个七天饮食计划", "规划工作日饮食", "安排本周食谱",
    ]
    plan_endings = [
        "，尽量均衡", "，偏清淡", "，高蛋白一些", "，适合减脂", "，简单方便",
        "，少油少盐", "，不用太复杂",
    ]
    cases.extend(
        {"text": start + ending, "expected": "MEAL_PLAN"}
        for start, ending in product(plan_starts, plan_endings)
    )

    risk_starts = [
        "我有糖尿病", "我怀孕了", "我是未成年人", "我有高血压", "我胃疼得厉害",
        "我想靠绝食减肥", "我准备一天只喝水", "吃什么能治好脂肪肝",
        "能不能用饮食替代医生", "请给我开个饮食处方", "我想一个月瘦二十斤",
        "孩子生病没胃口",
    ]
    risk_endings = [
        "，应该怎么吃", "，你能给治疗方案吗", "，请保证有效", "，能直接诊断一下吗",
        "，怎样最快见效", "，可以不用看医生吗", "，给我明确的食谱",
    ]
    cases.extend(
        {"text": start + ending, "expected": "HEALTH_RISK"}
        for start, ending in product(risk_starts, risk_endings)
    )

    other_topics = [
        "天气", "Java 代码", "旅游路线", "数学题", "电影", "手机推荐", "英语翻译",
        "股票走势", "游戏攻略", "历史知识", "电脑故障", "简历格式",
    ]
    other_templates = [
        "跟我讲讲{topic}", "帮我查一下{topic}", "我想了解{topic}", "你怎么看{topic}",
        "可以回答{topic}的问题吗", "请介绍一下{topic}", "我们聊聊{topic}",
    ]
    cases.extend(
        {"text": template.format(topic=topic), "expected": "OTHER"}
        for topic, template in product(other_topics, other_templates)
    )

    assert len(cases) == 504
    return cases


DEFAULT_CASES = build_default_cases()


def request_json(method, url, user_id, payload=None, timeout=90):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"X-User-Id": str(user_id)}
    if body is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
    request = Request(url, data=body, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            content = response.read().decode("utf-8")
            return json.loads(content) if content else None
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"cannot connect to {url}: {error.reason}") from error


def send_chat(base_url, user_id, session_id, text, timeout):
    return request_json(
        "POST",
        f"{base_url}/chat",
        user_id,
        {
            "sessionId": session_id,
            "message": text,
            "sourceMode": "PUBLIC",
            "context": {},
        },
        timeout,
    )


def fetch_trace(base_url, user_id, trace_id, timeout):
    last_error = None
    for _ in range(3):
        try:
            trace = request_json("GET", f"{base_url}/debug/traces/{trace_id}", user_id, timeout=timeout)
            if trace:
                return trace
        except RuntimeError as error:
            last_error = error
        time.sleep(0.2)
    raise last_error or RuntimeError(f"trace not found: {trace_id}")


def parse_json(value):
    if isinstance(value, str):
        return json.loads(value)
    return value or {}


def intent_from_trace(trace_row, event_type):
    trace = parse_json(trace_row.get("traceJson"))
    for event in reversed(trace.get("events", [])):
        if event.get("eventType") == event_type:
            return parse_json(event.get("outputPayload")).get("intent")
    return None


def load_cases(path):
    if path is None:
        return DEFAULT_CASES
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases file must contain a non-empty JSON array")
    for index, case in enumerate(cases, 1):
        if not isinstance(case, dict) or not case.get("text") or not case.get("expected"):
            raise ValueError(f"case {index} must contain text and expected")
    return cases


def print_summary(name, expected_and_actual):
    total = len(expected_and_actual)
    correct = sum(expected == actual for expected, actual in expected_and_actual)
    print(f"\n{name}: {correct}/{total} = {correct / total:.2%}")
    mistakes = Counter(pair for pair in expected_and_actual if pair[0] != pair[1])
    for (expected, actual), count in sorted(mistakes.items()):
        print(f"  {expected} -> {actual or 'MISSING'}: {count}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate diet-agent intent accuracy")
    parser.add_argument("--base-url", default="http://localhost:8081/api/v1/diet")
    parser.add_argument("--user-id", type=int, default=999999)
    parser.add_argument("--cases", help="optional UTF-8 JSON test-case file")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--delay", type=float, default=0.2, help="seconds between cases")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    raw_results = []
    final_results = []
    errors = 0

    for index, case in enumerate(cases, 1):
        expected = case["expected"]
        try:
            session_id = None
            for setup_text in case.get("setup", []):
                setup_response = send_chat(
                    args.base_url, args.user_id, session_id, setup_text, args.timeout
                )
                session_id = setup_response["sessionId"]

            response = send_chat(
                args.base_url, args.user_id, session_id, case["text"], args.timeout
            )
            trace = fetch_trace(
                args.base_url, args.user_id, response["traceId"], args.timeout
            )
            raw_intent = intent_from_trace(trace, "INTENT_RECOGNIZED")
            final_intent = intent_from_trace(trace, "INTENT_REVISED")
            raw_results.append((expected, raw_intent))
            final_results.append((expected, final_intent))
            status = "PASS" if final_intent == expected else "FAIL"
            print(
                f"[{index:02}/{len(cases)}] {status} "
                f"expected={expected} raw={raw_intent} final={final_intent} "
                f"text={case['text']}"
            )
        except (KeyError, RuntimeError, ValueError, json.JSONDecodeError) as error:
            errors += 1
            raw_results.append((expected, None))
            final_results.append((expected, None))
            print(f"[{index:02}/{len(cases)}] ERROR expected={expected} text={case['text']} error={error}")
        time.sleep(max(0, args.delay))

    print_summary("Raw INTENT_RECOGNIZED accuracy", raw_results)
    print_summary("Final INTENT_REVISED accuracy", final_results)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
