"""Experimental native-process-only B repair; never edits installed files.

Not a generic ignore-leading-stop option. Suppress one EXACT assistant header,
only at byte/character offset zero; retain the original stop filter afterward.
"""
import hashlib
import json
from pathlib import Path


HEADER = '<|im_start|>assistant\n'
SERVER_SHA256 = '69cd276237de973ff731a8d8bdf13215dee0d3f507b4e0ba4b6fb7fa4b3ace94'
CONFIG_SHA256 = '398714a4548c9d293ccdeab079b965707157289efc8d471938846cefbe665e94'
TOKENIZER_CONFIG_SHA256 = '37d34493d7a3e2ab0a49ab0c09c52f26b7fe8fb2471f274a5733f85c2ecc2d88'
STOPS = ('<|im_end|>', '<|im_start|>')


class LeadingAssistantGuard:
    def __init__(self, original):
        self.original = original
        self.prefix = ''
        self.decided = False
        self.header_suppressed = False
        self.decision = 'pending'

    def __getattr__(self, name):
        return getattr(self.original, name)

    def feed(self, chunk):
        if self.decided:
            self.original.feed(chunk)
            return
        self.prefix += chunk
        if HEADER.startswith(self.prefix):
            if self.prefix != HEADER:
                return
        elif not self.prefix.startswith(HEADER):
            self.decided = True
            self.decision = ('different_role_header' if self.prefix.startswith('<|im_start|>')
                             else 'ordinary_or_partial_mismatch')
            self.original.feed(self.prefix)
            self.prefix = ''
            return
        self.decided = True
        self.header_suppressed = True
        self.decision = 'exact_assistant_header_suppressed'
        remainder = self.prefix[len(HEADER):]
        self.prefix = ''
        self.original.feed(remainder)

    def finish(self):
        if self.prefix:
            self.original.feed(self.prefix)
            self.prefix = ''
        self.decided = True
        self.original.finish()
        print(json.dumps({'native_guard_decision': self.decision,
                          'header_suppressed': self.header_suppressed,
                          'strict_stop_triggered': self.original.stopped()}), flush=True)


def eligible(body, chat, sequences, ignore):
    allowed = {'model', 'messages', 'stream', 'max_tokens', 'temperature', 'top_p'}
    return (chat is True and set(body) <= allowed and ignore is False
            and tuple(sequences) == STOPS)


def verify_checkpoint(server_path, model_dir):
    files = [(Path(server_path), SERVER_SHA256),
             (Path(model_dir)/'config.json', CONFIG_SHA256),
             (Path(model_dir)/'tokenizer_config.json', TOKENIZER_CONFIG_SHA256)]
    if not all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in files):
        raise ValueError('native/model fingerprint mismatch; repair not activated')


def single_user_prompt(messages, enable_thinking=False, reasoning_effort=None, tools=None,
                       tool_choice=None, audio_out=None, add_generation_prompt=True,
                       preserve_thinking=False):
    """Exact shipped B template for its bounded single-user/no-tools contract."""
    if (enable_thinking or reasoning_effort not in (None, 'none') or tools is not None
            or tool_choice is not None or audio_out is not None or add_generation_prompt is not True
            or not isinstance(messages, list) or len(messages) != 1
            or not isinstance(messages[0], dict) or messages[0].get('role') != 'user'
            or not isinstance(messages[0].get('content'), str)):
        return None
    return '<|im_start|>user\n'+messages[0]['content']+'<|im_end|>\n'+HEADER


def install(server, model_dir):
    verify_checkpoint(server.__file__, model_dir)
    original_policy = server.stop_policy
    original_filter = server.StopFilter
    original_renderer = server.render_chat_for_arch

    class GuardedStops(tuple):
        pass

    def policy(body, chat):
        sequences, ignore = original_policy(body, chat)
        print(json.dumps({'native_guard_policy_eligible': eligible(body, chat, sequences, ignore),
                          'chat': chat, 'request_keys': sorted(body)}), flush=True)
        if eligible(body, chat, sequences, ignore):
            return GuardedStops(sequences), ignore
        return sequences, ignore

    def make_filter(sequences, emit, ignore_leading=False, track_spans=False):
        original = original_filter(sequences, emit, ignore_leading, track_spans)
        if isinstance(sequences, GuardedStops) and not track_spans and not ignore_leading:
            return LeadingAssistantGuard(original)
        return original

    def render(*args, **kwargs):
        prompt = single_user_prompt(*args, **kwargs)
        if prompt is not None:
            print(json.dumps({'native_checkpoint_renderer': 'shipped-single-user-cue'}), flush=True)
            return prompt
        return original_renderer(*args, **kwargs)

    server.stop_policy = policy
    server.StopFilter = make_filter
    server.render_chat_for_arch = render
    print(json.dumps({'experimental_native_repair': 'shipped-single-user-cue-and-exact-assistant-once',
                      'checkpoint_guard_verified': True, 'installed_files_modified': False}), flush=True)
