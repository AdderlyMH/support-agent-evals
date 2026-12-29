"""Benchmark candidate models: speed, tool calling and structured output.

Quick check of one prompt:  uv run python scripts/bench_models.py --smoke [MODEL]
Full run:                   uv run python scripts/bench_models.py
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from support_agent_evals.bench_scoring import (
    STRUCTURED_CASES,
    TOOL_CASES,
    TOOLS,
    Ticket,
    ToolCall,
    score_structured,
    score_tool_calls,
    tokens_per_second,
)

ROOT = Path(__file__).resolve().parents[1]
OLLAMA_URL = "http://localhost:11434"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"
OLLAMA_MODELS = ["qwen3.5:4b", "qwen3.5:9b", "gemma4:12b"]
GEMINI_MODEL = "gemini-3.5-flash-lite"

TIMEOUT_S = 420.0
GEMINI_PAUSE_S = 4.0
SPEED_RUNS = 2
SPEED_OUTPUT_TOKENS = 64
MAX_OUTPUT_TOKENS = 256
CONTEXT_TOKENS = 4096

SUPPORT_SYSTEM = (
    "You are a customer support assistant for an online store. "
    "Use a tool only when the customer's request needs it. Otherwise reply in one sentence."
)
TICKET_SYSTEM = (
    "Turn the customer message into a support ticket. Reply with JSON only. "
    "order_id is null if no order is mentioned. item_count is the number of items mentioned, "
    "or 0. urgent is true only if the customer says it is urgent. category is refund, delivery, "
    "product or account."
)

_TOPICS = [
    ("Returns", "unused items", 30, "the original packaging and the order number"),
    ("Damaged goods", "items that arrive broken", 14, "a photo of the item and of the box"),
    ("Late delivery", "parcels that miss the promised date", 10, "the tracking number"),
    ("Wrong item", "items that differ from the order", 21, "a photo of the label"),
    ("Gift cards", "unused gift cards", 60, "the card number and the purchase receipt"),
    ("Exchanges", "clothing in another size", 45, "the size wanted and the order number"),
    ("Warranty", "electrical products that stop working", 365, "the serial number"),
    ("Cancellations", "orders that have not left the warehouse", 1, "the order number"),
    ("Price changes", "items that become cheaper after purchase", 7, "a link to the new price"),
    ("Large items", "furniture and appliances", 20, "a preferred collection date"),
]


def speed_prompt(run: int) -> str:
    """About 1,500 tokens. The first line differs per run, so a prompt cache cannot help."""
    sections = [
        f"{i}. {name}. This section covers {what}. The customer must contact support within "
        f"{days} days of delivery and provide {proof}. A support agent checks the request against "
        f"the order record before anything is approved. If the request is approved, the customer "
        f"receives a confirmation by email and the payment returns to the original method within "
        f"{days % 9 + 2} working days. If the request arrives after {days} days, the agent "
        f"explains the limit, offers store credit only when a supervisor agrees, and records the "
        f"decision. The agent never promises a result before the check is complete, and never "
        f"shares details of an order with anyone except the customer who placed it."
        for i, (name, what, days, proof) in enumerate(_TOPICS, start=1)
    ]
    return (
        f"Document copy {run}.\n\nStore policy\n\n"
        + "\n\n".join(sections)
        + "\n\nExplain this policy to a new support agent in about 200 words."
    )


class Reply(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = []
    first_token_s: float | None = None
    total_s: float = 0.0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None
    server: dict[str, Any] = {}


class RateLimitedError(Exception):
    """The API answered 429. The caller must stop, not retry."""


class CallTimeoutError(Exception):
    """The call passed its total time limit."""


Client = Callable[..., Reply]


def _stream_lines(
    http: httpx.Client, url: str, body: dict[str, Any], headers: dict[str, str]
) -> Iterator[tuple[float, str]]:
    """Yield (seconds since start, line) and enforce one time limit for the whole call."""
    start = time.perf_counter()
    with http.stream("POST", url, json=body, headers=headers) as response:
        if response.status_code == 429:
            raise RateLimitedError
        if response.is_error:
            detail = response.read().decode(errors="replace")[:300]
            raise httpx.HTTPStatusError(
                f"HTTP {response.status_code}: {detail}",
                request=response.request,
                response=response,
            )
        for line in response.iter_lines():
            elapsed = time.perf_counter() - start
            if elapsed > TIMEOUT_S:
                raise CallTimeoutError(f"call passed {TIMEOUT_S:.0f} s")
            if line.strip():
                yield elapsed, line


def ollama_client(http: httpx.Client, model: str) -> Client:
    def call(
        prompt: str,
        *,
        system: str | None = None,
        tools: bool = False,
        schema: dict[str, Any] | None = None,
        max_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> Reply:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "seed": 0,
                "presence_penalty": 0,
                "num_ctx": CONTEXT_TOKENS,
                "num_predict": max_tokens,
            },
        }
        if tools:
            body["tools"] = [{"type": "function", "function": tool} for tool in TOOLS]
        if schema:
            body["format"] = schema
        reply = Reply()
        for elapsed, line in _stream_lines(http, f"{OLLAMA_URL}/api/chat", body, {}):
            chunk = json.loads(line)
            if "error" in chunk:
                raise httpx.HTTPError(str(chunk["error"])[:300])
            message = chunk.get("message", {})
            if reply.first_token_s is None and (
                message.get("content") or message.get("tool_calls") or message.get("thinking")
            ):
                reply.first_token_s = elapsed
            reply.text += message.get("content") or ""
            for item in message.get("tool_calls") or []:
                function = item["function"]
                reply.tool_calls.append(
                    ToolCall(name=function["name"], arguments=function.get("arguments") or {})
                )
            reply.total_s = elapsed
            if chunk.get("done"):
                reply.prompt_tokens = chunk.get("prompt_eval_count")
                reply.output_tokens = chunk.get("eval_count")
                reply.stop_reason = chunk.get("done_reason")
                reply.server = {k: v for k, v in chunk.items() if k.endswith("_duration")}
        return reply

    return call


def gemini_client(http: httpx.Client, model: str, api_key: str) -> Client:
    def call(
        prompt: str,
        *,
        system: str | None = None,
        tools: bool = False,
        schema: dict[str, Any] | None = None,
        max_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> Reply:
        config: dict[str, Any] = {
            "temperature": 0,
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingLevel": "minimal"},
        }
        if schema:
            config |= {"responseMimeType": "application/json", "responseJsonSchema": schema}
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            body["tools"] = [{"functionDeclarations": TOOLS}]
        reply = Reply()
        url = f"{GEMINI_URL}/{model}:streamGenerateContent?alt=sse"
        for elapsed, line in _stream_lines(http, url, body, {"x-goog-api-key": api_key}):
            if not line.startswith("data:"):
                continue
            chunk = json.loads(line.removeprefix("data:"))
            candidate = (chunk.get("candidates") or [{}])[0]
            for part in candidate.get("content", {}).get("parts", []):
                if part.get("thought"):
                    continue
                if reply.first_token_s is None and (part.get("text") or "functionCall" in part):
                    reply.first_token_s = elapsed
                reply.text += part.get("text", "")
                if "functionCall" in part:
                    function = part["functionCall"]
                    reply.tool_calls.append(
                        ToolCall(name=function["name"], arguments=function.get("args") or {})
                    )
            reply.stop_reason = candidate.get("finishReason", reply.stop_reason)
            usage = chunk.get("usageMetadata", {})
            reply.prompt_tokens = usage.get("promptTokenCount", reply.prompt_tokens)
            reply.output_tokens = usage.get("candidatesTokenCount", reply.output_tokens)
            if "thoughtsTokenCount" in usage:
                reply.server["thoughts_tokens"] = usage["thoughtsTokenCount"]
            reply.total_s = elapsed
        return reply

    return call


def run_model(model: str, client: Client, pause_s: float = 0.0) -> dict[str, Any]:
    """Run every case once. A failed call is recorded; a 429 ends this model's run."""
    result: dict[str, Any] = {"model": model, "rate_limited": False, "calls": []}

    def attempt(kind: str, case_id: str, prompt: str, **options: Any) -> Reply | None:
        if result["calls"]:
            time.sleep(pause_s)
        record: dict[str, Any] = {"kind": kind, "case": case_id, "error": None, "score": None}
        result["calls"].append(record)
        print(f"  {model} {case_id}", flush=True)
        try:
            reply = client(prompt, **options)
        except RateLimitedError:
            record["error"] = "HTTP 429 rate limited"
            raise
        except (httpx.HTTPError, CallTimeoutError, ValueError, KeyError) as error:
            record["error"] = f"{type(error).__name__}: {error}"
            print(f"    failed: {record['error']}", flush=True)
            return None
        record["reply"] = reply.model_dump()
        return reply

    try:
        # Load the model first, so loading time does not count as time to first token.
        attempt("warmup", "warmup", "Reply with the word ready.", max_tokens=8)
        for run in range(1, SPEED_RUNS + 1):
            attempt("speed", f"speed-{run}", speed_prompt(run), max_tokens=SPEED_OUTPUT_TOKENS)
        for case in TOOL_CASES:
            reply = attempt("tool", case.id, case.prompt, system=SUPPORT_SYSTEM, tools=True)
            if reply:
                score = score_tool_calls(case, reply.tool_calls)
                result["calls"][-1]["score"] = score.model_dump()
        for item in STRUCTURED_CASES:
            reply = attempt(
                "structured",
                item.id,
                item.prompt,
                system=TICKET_SYSTEM,
                schema=Ticket.model_json_schema(),
            )
            if reply:
                result["calls"][-1]["score"] = score_structured(item, reply.text).model_dump()
    except RateLimitedError:
        result["rate_limited"] = True
        print(f"  {model}: 429 received, stopping this model", flush=True)
    return result


def summarise(result: dict[str, Any]) -> dict[str, Any]:
    """Counts are 'correct/attempted'. A call that failed counts as attempted and not correct.

    The call that received a 429 is not counted: it says nothing about the model.
    """
    calls = [c for c in result["calls"] if c["error"] != "HTTP 429 rate limited"]

    def count(kind: str, key: str) -> str:
        chosen = [c for c in calls if c["kind"] == kind]
        if key == "correct_arguments":
            expects_tool = {case.id for case in TOOL_CASES if case.expected_tool}
            chosen = [c for c in chosen if c["case"] in expects_tool]
        return f"{sum(bool(c['score'] and c['score'][key]) for c in chosen)}/{len(chosen)}"

    first: list[float] = []
    speed: list[float] = []
    prompt_tokens: list[int] = []
    for call in calls:
        reply = call.get("reply")
        if call["kind"] != "speed" or not reply or reply["first_token_s"] is None:
            continue
        first.append(reply["first_token_s"])
        prompt_tokens.append(reply["prompt_tokens"] or 0)
        rate = tokens_per_second(
            reply["output_tokens"] or 0, reply["first_token_s"], reply["total_s"]
        )
        if rate is not None:
            speed.append(rate)
    return {
        "model": result["model"],
        "prompt_tokens": max(prompt_tokens, default=None),
        "first_token_s": statistics.median(first) if first else None,
        "tokens_per_s": statistics.median(speed) if speed else None,
        "tool": count("tool", "correct_tool"),
        "arguments": count("tool", "correct_arguments"),
        "schema": count("structured", "schema_valid"),
        "values": count("structured", "values_correct"),
        "errors": sum(c["error"] is not None for c in calls),
        "rate_limited": result["rate_limited"],
    }


def _powershell(command: str) -> str:
    done = subprocess.run(  # noqa: S603
        ["powershell", "-NoProfile", "-Command", command],  # noqa: S607
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return ", ".join(line.strip() for line in done.stdout.splitlines() if line.strip())


def hardware() -> dict[str, str]:
    info = {"os": platform.platform(), "cpu": platform.processor(), "ram_gb": "unknown"}
    if platform.system() == "Windows":
        info["cpu"] = _powershell("(Get-CimInstance Win32_Processor).Name")
        info["ram_gb"] = _powershell(
            "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"
        )
        info["gpu"] = _powershell("(Get-CimInstance Win32_VideoController).Name")
    return info


def _number(value: float | None, digits: int) -> str:
    return "not measured" if value is None else f"{value:.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    machine = report["hardware"]
    lines = [
        "# Model benchmark",
        "",
        "Generated by `scripts/bench_models.py`. Do not edit by hand.",
        "",
        f"- Date: {report['date']}",
        f"- CPU: {machine['cpu']}",
        f"- RAM: {machine['ram_gb']} GB",
        f"- GPU: {machine.get('gpu', 'unknown')}",
        f"- OS: {machine['os']}",
        f"- Ollama: {report['ollama_version']}",
        f"- Raw results: `results/bench/{report['date']}.json`",
        "",
        "| Model | Runs on | First token (s) | Tokens/s | Correct tool | Correct arguments "
        "| Valid JSON | Correct JSON values | Failed calls |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        where = report["placement"].get(row["model"], "unknown")
        lines.append(
            f"| {row['model']} | {where} | {_number(row['first_token_s'], 2)} "
            f"| {_number(row['tokens_per_s'], 1)} | {row['tool']} | {row['arguments']} "
            f"| {row['schema']} | {row['values']} | {row['errors']} |"
        )
    lines += ["", *(f"- {note}" for note in report["notes"]), ""]
    lines += [
        "## How to read this",
        "",
        f"- Speed is the median of {SPEED_RUNS} runs, which is too few to show variation. "
        f"The prompt is about 1,500 tokens and output stops at {SPEED_OUTPUT_TOKENS} tokens.",
        "- First token time excludes loading the model. For Gemini it includes the network.",
        "- Tokens/s is measured by the client after the first token arrives. Gemini sends text in "
        "large pieces, so its figure is approximate.",
        "- Correct arguments covers only the 8 prompts that need a tool. The other 2 need none.",
        "- Valid JSON is measured with each provider's schema-constrained output switched on.",
        "- Temperature is 0. Thinking is off for Ollama models and `minimal` for Gemini.",
        "- Local models ran one at a time. Gemini ran at the same time as the local models.",
        "- With 10 tool prompts and 5 JSON prompts, a difference of one or two answers between "
        "models is not evidence that one is better.",
        "",
    ]
    return "\n".join(lines)


def ollama_placement(http: httpx.Client, model: str) -> str:
    for item in http.get(f"{OLLAMA_URL}/api/ps").json().get("models", []):
        if item["name"] == model:
            share = item.get("size_vram", 0) / max(item.get("size", 1), 1)
            return "local, CPU only" if share == 0 else f"local, {share:.0%} on GPU"
    return "local"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        nargs="?",
        const=OLLAMA_MODELS[0],
        choices=[*OLLAMA_MODELS, GEMINI_MODEL],
        help="send one prompt to one model and stop (default: the smallest model)",
    )
    args = parser.parse_args()
    api_key = os.environ.get("GEMINI_API_KEY", "")
    notes: list[str] = []
    placement: dict[str, str] = {}
    results: list[dict[str, Any]] = []

    with (
        httpx.Client(timeout=httpx.Timeout(TIMEOUT_S, connect=10)) as http,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        if args.smoke:
            if args.smoke == GEMINI_MODEL and not api_key:
                parser.error("GEMINI_API_KEY is not set")
            smoke_client = (
                gemini_client(http, GEMINI_MODEL, api_key)
                if args.smoke == GEMINI_MODEL
                else ollama_client(http, args.smoke)
            )
            case = TOOL_CASES[0]
            reply = smoke_client(case.prompt, system=SUPPORT_SYSTEM, tools=True)
            print(reply.model_dump_json(indent=2))
            print(score_tool_calls(case, reply.tool_calls))
            return

        version = http.get(f"{OLLAMA_URL}/api/version").json()["version"]
        # Gemini mostly waits for the network, so it can run next to the local models.
        # Local models run one at a time, because they would slow each other down.
        gemini_run = None
        if api_key:
            client = gemini_client(http, GEMINI_MODEL, api_key)
            gemini_run = pool.submit(run_model, GEMINI_MODEL, client, GEMINI_PAUSE_S)
        for model in OLLAMA_MODELS:
            results.append(run_model(model, ollama_client(http, model)))
            placement[model] = ollama_placement(http, model)
            # Free the memory before the next model loads.
            http.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0})
        if gemini_run:
            placement[GEMINI_MODEL] = "Google API"
            results.append(gemini_run.result())
            limited = results[-1]["rate_limited"]
            notes.append(
                "Gemini returned a 429, so its run stopped early and its counts are partial."
                if limited
                else "Gemini returned no 429 during this run."
            )
        else:
            notes.append("Gemini was skipped because GEMINI_API_KEY is not set.")

    report = {
        "date": datetime.now(UTC).astimezone().date().isoformat(),
        "hardware": hardware(),
        "ollama_version": version,
        "placement": placement,
        "summary": [summarise(result) for result in results],
        "notes": notes,
        "results": results,
    }
    raw = ROOT / "results" / "bench" / f"{report['date']}.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    table = ROOT / "docs" / "model-benchmark.md"
    table.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    print(f"wrote {raw} and {table}")


if __name__ == "__main__":
    main()
