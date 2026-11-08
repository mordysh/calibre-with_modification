#!/usr/bin/env python
# License: GPLv3 Copyright: 2026, Kovid Goyal <kovid at kovidgoyal.net>

import json
import os
import re
import shutil
import subprocess
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from calibre.ai.agy.config import ConfigWidget
else:
    ConfigWidget = object

from calibre.ai import ChatMessage, ChatMessageType, ChatResponse, StructuredOutputResult
from calibre.ai.agy import AgyAI
from calibre.ai.prefs import pref_for_provider
from calibre.ai.structured import (
    OnText,
    develop_structured_output,
    messages_for_structured_output,
    strict_json_schema,
    structured_output_from_chat,
    structured_output_with_error_handler,
)
from calibre.ai.utils import chat_with_error_handler, develop_text_chat
from calibre.utils.localization import _

module_version = 1

BUILTIN_MODELS: tuple[tuple[str, str], ...] = (
    ('', _('Default (use agy default model)')),
    ('gemini-4-argon-medium', 'Gemini 4 Argon (Medium)'),
    ('gemini-4-argon-high', 'Gemini 4 Argon (High)'),
    ('gemini-4-argon-low', 'Gemini 4 Argon (Low)'),
    ('gemini-3.8-flash-medium', 'Gemini 3.8 Flash (Medium)'),
    ('gemini-3.8-flash-high', 'Gemini 3.8 Flash (High)'),
    ('gemini-3.8-flash-low', 'Gemini 3.8 Flash (Low)'),
    ('claude-sonnet-5-5-medium', 'Claude Sonnet 5.5 (Medium)'),
    ('claude-sonnet-5-5-high', 'Claude Sonnet 5.5 (High)'),
    ('claude-sonnet-5-5-low', 'Claude Sonnet 5.5 (Low)'),
    ('claude-opus-5-5-medium', 'Claude Opus 5.5 (Medium)'),
    ('claude-opus-5-5-high', 'Claude Opus 5.5 (High)'),
    ('claude-opus-5-5-low', 'Claude Opus 5.5 (Low)'),
    ('gpt-oss-120b-medium', 'GPT-OSS 120B (Medium)'),
)


def pref(key: str, defval: Any = None) -> Any:  # ruff: ignore[any-type]
    return pref_for_provider(AgyAI.name, key, defval)


def resolve_command(cmd: str | None = None) -> str:
    candidate = (cmd if cmd is not None else pref('command')) or ''
    candidate = candidate.strip()
    if candidate:
        expanded = os.path.expanduser(candidate)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        if found := shutil.which(expanded):
            return found
        return expanded
    if found := shutil.which('agy'):
        return found
    if os.path.isfile(AgyAI.DEFAULT_COMMAND) and os.access(AgyAI.DEFAULT_COMMAND, os.X_OK):
        return AgyAI.DEFAULT_COMMAND
    return 'agy'


def is_ready_for_use() -> bool:
    cmd = resolve_command()
    return bool((os.path.isfile(cmd) and os.access(cmd, os.X_OK)) or shutil.which(cmd))


@lru_cache(4)
def get_available_models(cmd: str | None = None) -> dict[str, str]:
    ans = {k: v for k, v in BUILTIN_MODELS}
    exe = resolve_command(cmd)
    try:
        proc = subprocess.run(
            [exe, 'models'],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            ansi_re = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
            for raw_line in proc.stdout.splitlines():
                line = ansi_re.sub('', raw_line).split('\r')[-1].strip()
                if not line or 'Fetching available models' in line:
                    continue
                parts = line.split(None, 1)
                if len(parts) == 2 and '-' in parts[0]:
                    ans[parts[0].strip()] = parts[1].strip()
    except Exception:
        pass
    return ans


def config_widget() -> ConfigWidget:
    from calibre.ai.agy.config import ConfigWidget

    return ConfigWidget()


def save_settings(config_widget: ConfigWidget) -> None:
    config_widget.save_settings()
    get_available_models.cache_clear()


def human_readable_model_name(model_id: str) -> str:
    if not model_id:
        return 'agy (default)'
    return dict(BUILTIN_MODELS).get(model_id, model_id)


def configured_model_name(for_image: bool = False) -> str:
    if for_image:
        return ''
    return pref('text_model') or 'agy'


def build_prompt_and_conversation(messages: Iterable[ChatMessage]) -> tuple[str, str]:
    msgs = tuple(messages)
    conversation_id = ''
    for i, m in enumerate(reversed(msgs)):
        if m.response_id:
            conversation_id = m.response_id
            idx = len(msgs) - 1 - i
            msgs = msgs[idx + 1 :]
            break

    if conversation_id and msgs:
        # Continuing an existing agy conversation: only send the new user prompt(s)
        parts = [m.query.strip() for m in msgs if m.query and m.query.strip()]
        return '\n\n'.join(parts), conversation_id

    system_parts: list[str] = []
    dialogue_parts: list[str] = []
    for m in msgs:
        text = (m.query or '').strip()
        if not text:
            continue
        if m.type in (ChatMessageType.system, ChatMessageType.developer):
            system_parts.append(text)
        elif m.type is ChatMessageType.assistant:
            dialogue_parts.append(f'Assistant:\n{text}')
        else:
            dialogue_parts.append(text if len(msgs) <= 2 and not any(x.type is ChatMessageType.assistant for x in msgs) else f'User:\n{text}')

    blocks: list[str] = []
    if system_parts:
        blocks.append('[Context & Metadata Info]\n' + '\n\n'.join(system_parts))
    if dialogue_parts:
        blocks.append('\n\n'.join(dialogue_parts))
    return '\n\n'.join(blocks).strip(), ''


def build_command(
    prompt: str,
    use_model: str = '',
    conversation_id: str = '',
    json_schema: dict[str, Any] | None = None,
) -> tuple[list[str], str]:
    exe = resolve_command()
    model = (use_model if use_model and use_model != 'agy' else (pref('text_model') or '')).strip()
    effort = (pref('effort') or 'auto').strip()
    timeout = int(pref('timeout', 120) or 120)

    cmd = [
        exe,
        '--disable-slash-commands',
        '--output-format',
        'stream-json',
        '--print-timeout',
        f'{timeout}s',
    ]
    if model:
        cmd.extend(['--model', model])
    if effort and effort != 'auto':
        cmd.extend(['--effort', effort])
    if conversation_id:
        cmd.extend(['--conversation', conversation_id])
    if json_schema is not None:
        cmd.extend(['--json-schema', json.dumps(json_schema, ensure_ascii=False)])
    cmd.extend(['-p', prompt])
    return cmd, model or 'agy'


def stream_agy_responses(
    cmd: list[str],
    model_label: str,
) -> Iterator[ChatResponse]:
    env = os.environ.copy()
    # Ensure ~/.local/bin and standard homebrew paths are on PATH
    extra_paths = ['/Users/admin/.local/bin', '/opt/homebrew/bin', '/usr/local/bin']
    current_path = env.get('PATH', '')
    env['PATH'] = os.pathsep.join(extra_paths + ([current_path] if current_path else []))

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        errors='replace',
        env=env,
    )
    conversation_id = ''
    emitted_text = False
    seen_metadata = False
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                event_obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(event_obj, dict):
                continue

            event_type = event_obj.get('event')
            if event_type == 'init':
                conversation_id = event_obj.get('conversation_id') or conversation_id
            elif event_type == 'step_update':
                su = event_obj.get('step_update') or {}
                conversation_id = su.get('conversation_id') or conversation_id
                if su.get('step_type') == 'agent_response':
                    text_delta = su.get('text_delta') or ''
                    thinking_delta = su.get('thinking_delta') or su.get('thinking') or ''
                    if text_delta or thinking_delta:
                        if text_delta:
                            emitted_text = True
                        yield ChatResponse(
                            content=text_delta,
                            reasoning=thinking_delta,
                            type=ChatMessageType.assistant,
                            id=conversation_id,
                            model=model_label,
                            plugin_name=AgyAI.name,
                        )
            elif event_type == 'result':
                res = event_obj.get('result') or {}
                conversation_id = res.get('conversation_id') or conversation_id
                status = res.get('status') or ''
                response_text = res.get('response') or ''
                if status and status != 'SUCCESS':
                    err_msg = res.get('error') or response_text or f'agy exited with status: {status}'
                    yield ChatResponse(
                        exception=RuntimeError(err_msg),
                        error_details=line,
                        plugin_name=AgyAI.name,
                    )
                    return
                if response_text and not emitted_text:
                    emitted_text = True
                    yield ChatResponse(
                        content=response_text,
                        type=ChatMessageType.assistant,
                        id=conversation_id,
                        model=model_label,
                        plugin_name=AgyAI.name,
                    )
                seen_metadata = True
                yield ChatResponse(
                    id=conversation_id,
                    type=ChatMessageType.assistant,
                    has_metadata=True,
                    provider=AgyAI.name,
                    model=model_label,
                    plugin_name=AgyAI.name,
                )

        ret = proc.wait(timeout=5)
        if ret != 0 and not emitted_text:
            stderr_text = proc.stderr.read() if proc.stderr else ''
            raise RuntimeError(stderr_text.strip() or f'agy exited with code {ret}')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    if not seen_metadata:
        yield ChatResponse(
            id=conversation_id,
            type=ChatMessageType.assistant,
            has_metadata=True,
            provider=AgyAI.name,
            model=model_label,
            plugin_name=AgyAI.name,
        )


def text_chat_implementation(messages: Iterable[ChatMessage], use_model: str = '') -> Iterator[ChatResponse]:
    prompt, conversation_id = build_prompt_and_conversation(messages)
    if not prompt:
        raise ValueError(_('Prompt is empty'))
    cmd, model_label = build_command(prompt, use_model=use_model, conversation_id=conversation_id)
    yield from stream_agy_responses(cmd, model_label)


def text_chat(messages: Iterable[ChatMessage], use_model: str = '') -> Iterator[ChatResponse]:
    yield from chat_with_error_handler(text_chat_implementation(messages, use_model))


def generate_structured_output_implementation(
    prompt: str, schema: type, instructions: str = '', use_model: str = '', on_text: OnText | None = None
) -> StructuredOutputResult:
    messages = messages_for_structured_output(prompt, instructions)
    full_prompt, _ = build_prompt_and_conversation(messages)
    json_schema = strict_json_schema(schema)
    cmd, model_label = build_command(full_prompt, use_model=use_model, json_schema=json_schema)
    return structured_output_from_chat(stream_agy_responses(cmd, model_label), schema, AgyAI.name, on_text)


def generate_structured_output(
    prompt: str, schema: type, instructions: str = '', use_model: str = '', on_text: OnText | None = None
) -> StructuredOutputResult:
    return structured_output_with_error_handler(
        lambda: generate_structured_output_implementation(prompt, schema, instructions, use_model, on_text)
    )


def develop(use_model: str = '', msg: str = '') -> None:
    # calibre-debug -c 'from calibre.ai.agy.backend import develop; develop()'
    m = (ChatMessage(msg),) if msg else ()
    develop_text_chat(text_chat, use_model, messages=m)


def develop_structured(use_model: str = '', prompt: str = '') -> None:
    # calibre-debug -c 'from calibre.ai.agy.backend import develop_structured; develop_structured()'
    develop_structured_output(generate_structured_output, prompt, use_model=use_model)


if __name__ == '__main__':
    develop()
