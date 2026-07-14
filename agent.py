from __future__ import annotations

import json
import copy
import inspect
import re
import uuid

from openai import OpenAI
from pydantic import BaseModel
from typing_extensions import Literal
from typing import Union, Callable, List, Optional, Dict, Any

from llm_providers import (
    get_client,
    resolve_model,
    supports_parallel_tools,
    is_live_key,
    PROVIDERS,
)

# When a provider rate-limits / quotas out, try these next
_PROVIDER_FALLBACKS = {
    "groq": ("openrouter", "openai"),
    "openrouter": ("groq", "openai"),
    "openai": ("openrouter", "groq"),
    "gemini": ("openrouter", "groq"),
}


def _is_quota_or_rate_error(err: Exception) -> bool:
    text = str(err).lower()
    return any(
        s in text
        for s in (
            "rate_limit",
            "rate limit",
            "429",
            "insufficient_quota",
            "resource_exhausted",
            "tokens per day",
            "quota",
        )
    )


def _apply_provider_failover(agent: "Agent") -> bool:
    """Mutate agent onto a live fallback provider. Returns True if switched."""
    chain = _PROVIDER_FALLBACKS.get((agent.provider or "").lower(), ("openrouter", "groq"))
    for nxt in chain:
        if not is_live_key(nxt):
            continue
        if nxt == (agent.provider or "").lower():
            continue
        old = agent.provider
        agent.provider = nxt
        # Use that provider's default model (role-specific models may be invalid elsewhere)
        agent.model = PROVIDERS[nxt].default_model if nxt in PROVIDERS else agent.model
        print(
            f"\033[93m[LLM]\033[0m failover {old!r} → {nxt!r} "
            f"(model={agent.model!r}) for agent={agent.name!r}"
        )
        return True
    return False


class _Fn:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _SyntheticToolCall:
    """Minimal tool-call object compatible with handle_tool_calls."""

    def __init__(self, name: str, arguments: str, call_id: Optional[str] = None):
        self.id = call_id or f"call_{uuid.uuid4().hex[:24]}"
        self.type = "function"
        self.function = _Fn(name, arguments)


# Groq/Llama sometimes emits malformed tool markup as text.
# Keep patterns loose: optional []/=/> noise around the JSON blob.
_TEXT_TOOL_PATTERNS = [
    # <function=name ... {json} ... </function>  (most general)
    re.compile(
        r"<function\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)\b[^<{]*(\{.*?\})\s*>?\s*</function>",
        re.DOTALL,
    ),
    # <function=name>{"a":1}</function>
    re.compile(
        r"<function\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*>\s*(\{.*?\})?\s*</function>",
        re.DOTALL,
    ),
    # no-arg: <function=name></function> / <function=name/>
    re.compile(
        r"<function\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\[\])?\s*(?:/>|></function>|</function>)",
        re.DOTALL,
    ),
    # bare: name + json without braces wrapper fully closed
    re.compile(
        r"<function\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+\"([^\"]+)\"\s*:\s*\"([^\"]*)\"",
        re.DOTALL,
    ),
    re.compile(
        r"call\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:with\s*)?(\{.*?\})",
        re.DOTALL | re.IGNORECASE,
    ),
]

# Common mistaken tool names → real tools (Groq hallucinates names)
_TOOL_ALIASES = {
    "save_section": "save_paper_section",
    "write_section": "save_paper_section",
    "save_summary": "save_research_summary",
    "save_brief": "save_research_summary",
    "save_claims": "save_contribution_claims",
    "set_topic": "set_research_topic",
    "export": "export_paper",
    "handoff_orchestrator": "return_to_orchestrator",
    "transfer_to_orchestrator": "return_to_orchestrator",
}


def _normalize_tool_name(name: str, allowed: Dict[str, Any]) -> Optional[str]:
    if name in allowed:
        return name
    alias = _TOOL_ALIASES.get(name)
    if alias and alias in allowed:
        return alias
    # soft match: if model used wrong arg names for save_paper_section
    return None


def _coerce_tool_args(name: str, parsed: Any) -> dict:
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        return {}
    # Map alternate arg keys for section saves
    if name == "save_paper_section":
        if "section_title" not in parsed and "section" in parsed:
            parsed["section_title"] = parsed.pop("section")
        if "content" not in parsed and "text" in parsed:
            parsed["content"] = parsed.pop("text")
        if "content" not in parsed and "body" in parsed:
            parsed["content"] = parsed.pop("body")
    return parsed


def extract_text_tool_calls(content: str, allowed: Dict[str, Any]) -> List[_SyntheticToolCall]:
    """Parse tool calls some models (esp. Groq/Llama) emit as plain text."""
    if not content:
        return []
    found: List[_SyntheticToolCall] = []

    def _add(name: str, parsed: Any) -> None:
        n = _normalize_tool_name(name, allowed)
        if not n:
            return
        parsed = _coerce_tool_args(n, parsed if isinstance(parsed, dict) else {})
        found.append(_SyntheticToolCall(n, json.dumps(parsed)))

    for pattern in _TEXT_TOOL_PATTERNS:
        for match in pattern.finditer(content):
            raw_name = match.group(1)
            # special 3-group pattern: key/value without braces
            if match.lastindex == 3 and match.re.groups == 3:
                key, val = match.group(2), match.group(3)
                _add(raw_name, {key: val})
                continue
            raw_args = match.group(2) if match.lastindex and match.lastindex >= 2 else None
            args_text = (raw_args or "{}").strip() or "{}"
            if not args_text.startswith("{"):
                # e.g. "topic": "...."  → wrap
                if ":" in args_text:
                    args_text = "{" + args_text + "}"
                else:
                    args_text = "{}"
            try:
                parsed = json.loads(args_text)
            except json.JSONDecodeError:
                # "topic": "foo" without braces already handled; try quote fix
                try:
                    parsed = json.loads("{" + args_text.strip().strip(",") + "}")
                except Exception:
                    parsed = {}
            _add(raw_name, parsed)

    # Last-chance: pull `"topic": "..."` style payloads next to known tool names
    if not found:
        for name in list(allowed.keys()):
            m = re.search(
                rf"<function\s*=\s*{re.escape(name)}\b(.*?)(?:</function>|/?>)",
                content,
                re.DOTALL | re.IGNORECASE,
            )
            if not m:
                continue
            blob = m.group(1)
            jm = re.search(r"\{.*\}", blob, re.DOTALL)
            if jm:
                try:
                    _add(name, json.loads(jm.group(0)))
                    continue
                except json.JSONDecodeError:
                    pass
            # "arg": "value" pairs
            pairs = re.findall(r'"([a-zA-Z_][a-zA-Z0-9_]*)"\s*:\s*"([^"]*)"', blob)
            if pairs:
                _add(name, dict(pairs))
            elif name.startswith("dispatch_") or name.startswith("return_"):
                _add(name, {})

    uniq: List[_SyntheticToolCall] = []
    seen = set()
    for tc in found:
        key = (tc.function.name, tc.function.arguments)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(tc)
    return uniq


def strip_text_tool_markup(content: str) -> str:
    if not content:
        return content or ""
    cleaned = content
    for pattern in _TEXT_TOOL_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _failed_generation_from_error(err: Exception) -> str:
    """Pull Groq 'failed_generation' text out of an API error if present."""
    candidates = []

    body = getattr(err, "body", None)
    if isinstance(body, dict):
        fg = (body.get("error") or {}).get("failed_generation")
        if fg:
            return str(fg)
    if isinstance(body, str):
        candidates.append(body)

    resp = getattr(err, "response", None)
    if resp is not None:
        try:
            data = resp.json()
            fg = (data.get("error") or {}).get("failed_generation")
            if fg:
                return str(fg)
        except Exception:
            pass

    text = str(err)
    candidates.append(text)

    for c in candidates:
        m = re.search(r"Error code:\s*\d+\s*-\s*(\{.*\})\s*$", c, re.DOTALL)
        if m:
            try:
                import ast

                data = ast.literal_eval(m.group(1))
                fg = (data.get("error") or {}).get("failed_generation")
                if fg:
                    return str(fg)
            except Exception:
                pass
        m = re.search(
            r"['\"]failed_generation['\"]\s*:\s*['\"](.+?)['\"]\s*[,\}]",
            c,
            re.DOTALL,
        )
        if m:
            return (
                m.group(1)
                .replace("\\n", "\n")
                .replace("\\'", "'")
                .replace('\\"', '"')
            )
        # Grab raw function markup anywhere in the error
        if "<function=" in c:
            start = c.find("<function=")
            end = c.rfind("</function>")
            if end != -1:
                return c[start : end + len("</function>")]
            return c[start:]
    return ""


def pretty_print_messages(messages) -> None:
    for message in messages:
        if message["role"] != "assistant":
            continue

        # print agent name in blue
        print(f"\033[94m{message['sender']}\033[0m:", end=" ")

        # print response, if any
        if message["content"]:
            print(message["content"])

        # print tool calls in purple, if any
        tool_calls = message.get("tool_calls") or []
        if len(tool_calls) > 1:
            print()
        for tool_call in tool_calls:
            f = tool_call["function"]
            name, args = f["name"], f["arguments"]
            arg_str = json.dumps(json.loads(args)).replace(":", "=")
            print(f"\033[95m{name}\033[0m({arg_str[1:-1]})")

def function_to_json(func) -> dict:
    """
    Sample Input:
    def add_two_numbers(a: int, b: int) -> int:
        # Adds two numbers together
        return a + b
    
    Sample Output:
    {
        'type': 'function',
        'function': {
            'name': 'add_two_numbers',
            'description': 'Adds two numbers together',
            'parameters': {
                'type': 'object',
                'properties': {
                    'a': {'type': 'integer'},
                    'b': {'type': 'integer'}
                },
                'required': ['a', 'b']
            }
        }
    }
    """
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null",
    }

    try:
        signature = inspect.signature(func)
    except ValueError as e:
        raise ValueError(
            f"Failed to get signature for function {func.__name__}: {str(e)}"
        )

    parameters = {}
    for param in signature.parameters.values():
        try:
            param_type = type_map.get(param.annotation, "string")
        except KeyError as e:
            raise KeyError(
                f"Unknown type annotation {param.annotation} for parameter {param.name}: {str(e)}"
            )
        parameters[param.name] = {"type": param_type}

    required = [
        param.name
        for param in signature.parameters.values()
        if param.default == inspect._empty
    ]

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": func.__doc__ or "",
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": required,
            },
        },
    }

AgentFunction = Callable[[], Union[str, "Agent", dict]]

class Agent(BaseModel):
    # Just a simple class. Doesn't contain any methods out of the box
    name: str = "Agent"
    model: str = "gpt-4o"
    # LLM provider key from llm_providers.PROVIDERS (openai, groq, deepseek, ...)
    provider: str = "openai"
    # Role in an orchestrator/specialist multi-agent system: "orchestrator" | "specialist"
    role: str = "specialist"
    instructions: Union[str, Callable[[], str]] = "You are a helpful agent."
    functions: List[AgentFunction] = []
    tool_choice: str = None
    parallel_tool_calls: bool = True

class Response(BaseModel):
    # Response is used to encapsulate the entire conversation output
    messages: List = []
    agent: Optional[Agent] = None
    
class Function(BaseModel):
    arguments: str
    name: str

class ChatCompletionMessageToolCall(BaseModel):
    id: str # The ID of the tool call
    function: Function # The function that the model called
    type: Literal["function"] # The type of the tool. Currently, only `function` is supported

class Result(BaseModel):
    # Result is used to encapsulate the return value of a single function/tool call
    value: str = "" # The result value as a string.
    agent: Optional[Agent] = None # The agent instance, if applicable.


class Swarm:
    # Implements the core logic of orchestrating a single/multi-agent system.
    # Supports orchestrator + specialist agents, each with its own LLM provider.
    def __init__(
        self,
        client=None,
        default_provider: str = "openai",
    ):
        self.default_provider = default_provider
        # Back-compat: single shared client if passed explicitly
        self.client = client
        self._clients: Dict[str, OpenAI] = {}
        if client is not None:
            self._clients[default_provider] = client

    def client_for(self, agent: Agent) -> OpenAI:
        provider = (agent.provider or self.default_provider).lower()
        if self.client is not None and provider == self.default_provider:
            return self.client
        if provider not in self._clients:
            self._clients[provider] = get_client(provider)
        return self._clients[provider]

    def _sanitize_messages(self, history: List) -> List:
        """Normalize history for OpenAI / Groq / Gemini tool protocols.

        Groq rejects unknown keys like tool_name / sender on messages.
        """
        clean_history = []
        for msg in history:
            if not isinstance(msg, dict):
                clean_history.append(msg)
                continue

            role = msg.get("role") or "user"
            content = msg.get("content")
            if content is None:
                content = ""

            if role == "tool":
                clean_history.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id") or "",
                        "content": content if isinstance(content, str) else str(content),
                    }
                )
                continue

            if role == "assistant":
                out = {
                    "role": "assistant",
                    "content": content if isinstance(content, str) else (str(content) if content else ""),
                }
                if msg.get("tool_calls"):
                    slim_calls = []
                    for tc in msg["tool_calls"]:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") or {}
                        slim_calls.append(
                            {
                                "id": tc.get("id"),
                                "type": tc.get("type") or "function",
                                "function": {
                                    "name": fn.get("name"),
                                    "arguments": fn.get("arguments") or "{}",
                                },
                            }
                        )
                    if slim_calls:
                        out["tool_calls"] = slim_calls
                clean_history.append(out)
                continue

            # user / system / anything else
            clean_history.append(
                {
                    "role": role if role in {"user", "system"} else "user",
                    "content": content if isinstance(content, str) else str(content),
                }
            )
        return clean_history

    def get_chat_completion(
        self,
        agent: Agent,
        history: List,
        model_override: str
    ):
        instructions = agent.instructions
        if callable(instructions):
            instructions = instructions()

        clean_history = self._sanitize_messages(history)
        messages = [{"role": "system", "content": instructions}] + clean_history
        tools = [function_to_json(f) for f in agent.functions]
        provider = agent.provider or self.default_provider
        model = resolve_model(provider, model_override or agent.model)

        create_params = {
            "model": model,
            "messages": messages,
        }

        if tools:
            create_params["tools"] = tools
            # Groq rejects tool_choice=null; only send when explicitly set
            if agent.tool_choice in {"none", "auto", "required"} or isinstance(
                agent.tool_choice, dict
            ):
                create_params["tool_choice"] = agent.tool_choice
            # Groq (and some others) are flaky with parallel tool calls
            allow_parallel = agent.parallel_tool_calls and supports_parallel_tools(provider)
            create_params["parallel_tool_calls"] = allow_parallel

        client = self.client_for(agent)
        print(
            f"[LLM] agent={agent.name!r} role={agent.role!r} "
            f"provider={provider!r} model={model!r}"
        )
        return client.chat.completions.create(**create_params)
            
    def handle_function_result(self, result) -> Result:
        match result:
            case Result() as result:
                return result
            case Agent() as agent:
                return Result(
                    value=json.dumps({"assistant": agent.name}),
                    agent=agent
                )
            case _:
                try:
                    return Result(value=str(result))
                except Exception as e:
                    raise TypeError(e)

    def handle_tool_calls(
        self,
        tool_calls: List[ChatCompletionMessageToolCall],
        functions: List[AgentFunction]
    ) -> Response:
        function_map = {f.__name__: f for f in functions}
        partial_response = Response(messages=[], agent=None)
        for tool_call in tool_calls:
            name = tool_call.function.name
            # handle missing tool case, skip to next tool
            if name not in function_map:
                partial_response.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "tool_name": name,
                        "content": f"Error: Tool {name} not found.",
                    }
                )
                continue
            raw_args = tool_call.function.arguments
            if raw_args is None or (isinstance(raw_args, str) and not raw_args.strip()):
                args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}
            if args is None or not isinstance(args, dict):
                args = {}
            # Drop unexpected kwargs (models often invent extra fields)
            try:
                sig = inspect.signature(function_map[name])
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                if not accepts_var_kw:
                    allowed = {
                        p.name
                        for p in sig.parameters.values()
                        if p.kind
                        in (
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            inspect.Parameter.KEYWORD_ONLY,
                        )
                    }
                    args = {k: v for k, v in args.items() if k in allowed}
            except (TypeError, ValueError):
                pass
            raw_result = function_map[name](**args)
            print(f'Called function {name} with args: {args} and obtained result: {raw_result}')
            print('#############################################')
            result: Result = self.handle_function_result(raw_result)
            partial_response.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "tool_name": name,
                    "content": result.value,
                }
            )
            if result.agent:
                partial_response.agent = result.agent

        return partial_response
    
    def run(
        self,
        agent: Agent,
        messages: List,
        model_override: str = None,
        max_turns: int = float("inf"),
        execute_tools: bool = True,
    ) -> Response:
        active_agent = agent
        history = copy.deepcopy(messages)
        init_len = len(messages)

        while len(history) - init_len < max_turns and active_agent:
            try:
                completion = self.get_chat_completion(
                    agent=active_agent,
                    history=history,
                    model_override=model_override
                )
                message = completion.choices[0].message
                dumped = json.loads(message.model_dump_json())
                tool_calls = list(message.tool_calls or [])
            except Exception as e:
                # Groq tool_use_failed often still includes usable failed_generation text
                failed_gen = _failed_generation_from_error(e)
                fn_map = {f.__name__: f for f in active_agent.functions}
                synthetic = extract_text_tool_calls(failed_gen, fn_map) if failed_gen else []
                if execute_tools and synthetic:
                    print(
                        f"\033[93m[LLM]\033[0m recovered {len(synthetic)} tool call(s) "
                        f"from failed_generation ({active_agent.provider})"
                    )
                    dumped = {
                        "role": "assistant",
                        "content": strip_text_tool_markup(failed_gen),
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in synthetic
                        ],
                    }
                    tool_calls = synthetic
                elif _is_quota_or_rate_error(e) and _apply_provider_failover(active_agent):
                    # Retry same turn on OpenRouter / other live provider
                    continue
                else:
                    err = (
                        f"LLM call failed for agent={active_agent.name!r} "
                        f"provider={active_agent.provider!r} model={active_agent.model!r}: {e}"
                    )
                    print(f"\033[91m[ERROR]\033[0m {err}")
                    history.append(
                        {
                            "role": "assistant",
                            "content": (
                                f"I hit an API error while running as {active_agent.name} "
                                f"({active_agent.provider}/{active_agent.model}): {e}\n"
                                "Check your .env keys (OpenRouter / Groq / OpenAI / Gemini)."
                            ),
                            "sender": active_agent.name,
                        }
                    )
                    break

            dumped["sender"] = active_agent.name
            print(f"Active agent: {active_agent.name} ({active_agent.provider})")

            # Fallback: models that print <function=name>{...}</function> instead of tool_calls
            if execute_tools and not tool_calls and dumped.get("content"):
                fn_map = {f.__name__: f for f in active_agent.functions}
                synthetic = extract_text_tool_calls(dumped["content"], fn_map)
                if synthetic:
                    print(
                        f"[LLM] parsed {len(synthetic)} text tool call(s) "
                        f"from {active_agent.name}"
                    )
                    tool_calls = synthetic
                    dumped["content"] = strip_text_tool_markup(dumped.get("content") or "")
                    dumped["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in synthetic
                    ]

            history.append(dumped)

            if not tool_calls or not execute_tools:
                break

            partial_response = self.handle_tool_calls(
                tool_calls, active_agent.functions
            )
            history.extend(partial_response.messages)

            if partial_response.agent:
                active_agent = partial_response.agent
        return Response(
            messages=history[init_len:],
            agent=active_agent,
        )
