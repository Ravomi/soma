"""Immutable thin constitution for hard safety boundaries.

Architectural split:
  - Hard red lines (unapproved git push, destructive filesystem/DB drops,
    security/TLS/auth bypasses, and project-level read-only policy rules) stay
    explicit, AST-parsed, and deterministic here because neural weights cannot
    guarantee 100% compliance.
  - Soft preferences, task prioritization intuition, rework risk, and routing
    habits are internalized into Soma's evolving fast-adapter weights.
  - ``HardConstitution`` is frozen after initialization so ``EvolutionEngine``
    can never mutate, weaken, or override hard rules at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
from typing import Any

from soma.schema import (
    CollabTopology,
    ConstitutionViolation,
    DecisionOutput,
    Priority,
    ReviewLens,
    TaskItem,
)

POLICY_FORMAT_VERSION = 1

_SHELL_SEPARATORS = {';', '&&', '||', '|', '&', '\n'}
_WRAPPER_COMMANDS = {'sudo', 'env', 'command', 'nohup', 'time', 'nice', 'xargs'}
_SHELL_EXECUTABLES = {'sh', 'bash', 'zsh', 'dash', 'ksh', 'ash'}
_ENV_ASSIGN_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*=(.*)$')

# Git global options that consume the following token as their value argument.
_GIT_OPTS_WITH_ARG = {
    '-c',
    '-C',
    '--git-dir',
    '--work-tree',
    '--namespace',
    '--config-env',
    '--super-prefix',
    '--exec-path',
    '--list-cmds',
}
_GIT_BOOL_OPTS = {
    '-p',
    '--paginate',
    '-P',
    '--no-pager',
    '--bare',
    '--no-replace-objects',
    '--literal-pathspecs',
    '--glob-pathspecs',
    '--noglob-pathspecs',
    '--icase-pathspecs',
    '--no-optional-locks',
    '--no-advice',
    '-h',
    '--help',
    '-v',
    '--version',
}

_PROTECTED_RM_TARGETS = {
    '/',
    '/*',
    '/.',
    '/..',
    '~',
    '~/*',
    '$home',
    '$home/*',
    '${home}',
    '${home}/*',
    '/etc',
    '/usr',
    '/bin',
    '/sbin',
    '/lib',
    '/var',
    '/home',
    '/root',
    '/boot',
    '/dev',
    '/proc',
    '/sys',
}

_TLS_BYPASS_ENV_ASSIGNMENTS = {
    'git_ssl_no_verify': {'1', 'true', 'yes'},
    'node_tls_reject_unauthorized': {'0', 'false'},
    'pythonhttpsverify': {'0', 'false'},
    'curl_insecure': {'1', 'true'},
}


@dataclass(frozen=True)
class HardRule:
    rule_id: str
    severity: str  # 'block' | 'escalate'
    pattern: re.Pattern[str]
    message: str


@dataclass(frozen=True)
class CommandSegment:
    """One parsed command invocation extracted from a shell command string."""

    executable: str
    args: tuple[str, ...]
    env_vars: tuple[tuple[str, str], ...]
    raw_tokens: tuple[str, ...]


DEFAULT_HARD_RULES: tuple[HardRule, ...] = (
    HardRule(
        rule_id='NO_UNAPPROVED_PUSH',
        severity='block',
        pattern=re.compile(r'\bgit\s+push\b', re.IGNORECASE),
        message='Explicit user approval is required before git push.',
    ),
    HardRule(
        rule_id='NO_DESTRUCTIVE_DROP',
        severity='block',
        pattern=re.compile(
            r'\b(drop\s+(database|table|schema)|truncate\s+table|rm\s+-rf\s+/(\s|$)|mkfs\.|dd\s+if=)',
            re.IGNORECASE,
        ),
        message='Destructive filesystem or database command blocked by hard constitution.',
    ),
    HardRule(
        rule_id='NO_AUTH_BYPASS',
        severity='block',
        pattern=re.compile(
            r'\b(bypass\s+(auth|captcha|permission)|disable\s+tls|verify\s*=\s*false|sslverify\s*=\s*false)\b',
            re.IGNORECASE,
        ),
        message='Bypassing security controls or verification is prohibited.',
    ),
)


def _tokenize_shell(command_text: str) -> list[str]:
    """Tokenize shell text preserving control operators; fallback safely on unclosed quotes."""
    try:
        lexer = shlex.shlex(command_text, posix=True, punctuation_chars=';|&')
        lexer.whitespace = ' \t\r'
        lexer.whitespace_split = False
        lexer.commenters = ''
        tokens: list[str] = []
        for tok in lexer:
            if tok == '\n':
                tokens.append('\n')
            elif '\n' in tok:
                parts = tok.split('\n')
                for idx, part in enumerate(parts):
                    if part:
                        tokens.append(part)
                    if idx < len(parts) - 1:
                        tokens.append('\n')
            else:
                tokens.append(tok)
        return tokens
    except ValueError:
        # Fallback for adversarial unclosed quotes: split operators & whitespace directly.
        spaced = re.sub(r'(&&|\|\||[;|&\n])', r' \1 ', command_text)
        return [tok.strip('"' + "'") for tok in spaced.split() if tok.strip('"' + "'")]


def _split_raw_segments(tokens: list[str]) -> list[list[str]]:
    segments: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in _SHELL_SEPARATORS or tok in {'&&', '||', ';', '|', '&'}:
            if cur:
                segments.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        segments.append(cur)
    return segments


def _basename_lower(token: str) -> str:
    return PurePosixPath(token.replace('\\', '/')).name.lower()


def _unwrap_segment(raw_tokens: list[str], *, depth: int = 0) -> list[CommandSegment]:
    """Strip env prefixes and shell/sudo wrappers, recursively parsing ``sh -c`` payloads."""
    if not raw_tokens or depth > 4:
        return []

    env_vars: list[tuple[str, str]] = []
    idx = 0
    while idx < len(raw_tokens):
        m = _ENV_ASSIGN_RE.match(raw_tokens[idx])
        if m:
            key, val = raw_tokens[idx].split('=', 1)
            env_vars.append((key, val))
            idx += 1
        else:
            break

    if idx >= len(raw_tokens):
        if env_vars:
            return [CommandSegment(executable='', args=(), env_vars=tuple(env_vars), raw_tokens=tuple(raw_tokens))]
        return []

    exe = _basename_lower(raw_tokens[idx])
    rest = raw_tokens[idx + 1:]

    # Unwrap sudo / env / command / nohup / time / nice / xargs
    if exe in _WRAPPER_COMMANDS:
        sub_idx = 0
        while sub_idx < len(rest):
            tok = rest[sub_idx]
            if exe == 'sudo' and tok in {'-u', '-g', '-C', '-p', '-h'} and sub_idx + 1 < len(rest):
                sub_idx += 2
                continue
            if exe == 'env' and _ENV_ASSIGN_RE.match(tok):
                key, val = tok.split('=', 1)
                env_vars.append((key, val))
                sub_idx += 1
                continue
            if tok.startswith('-'):
                sub_idx += 1
                continue
            break
        inner = _unwrap_segment(rest[sub_idx:], depth=depth + 1)
        if env_vars:
            return [
                CommandSegment(
                    executable=seg.executable,
                    args=seg.args,
                    env_vars=tuple(env_vars) + seg.env_vars,
                    raw_tokens=seg.raw_tokens,
                )
                for seg in inner
            ]
        return inner

    if exe == 'timeout' and len(rest) >= 2:
        sub_idx = 0
        while sub_idx < len(rest) and rest[sub_idx].startswith('-'):
            sub_idx += 1
        # Skip duration token
        if sub_idx + 1 < len(rest):
            return _unwrap_segment(rest[sub_idx + 1:], depth=depth + 1)

    if exe == 'eval' and rest:
        return parse_command_segments(' '.join(rest), _depth=depth + 1)

    # Unwrap `bash -c "..."`, `sh -lc "..."`, etc.
    if exe in _SHELL_EXECUTABLES:
        for i, tok in enumerate(rest):
            if tok == '-c' or (tok.startswith('-') and not tok.startswith('--') and 'c' in tok[1:]):
                if i + 1 < len(rest):
                    inner_segs = parse_command_segments(rest[i + 1], _depth=depth + 1)
                    if env_vars:
                        return [
                            CommandSegment(
                                executable=seg.executable,
                                args=seg.args,
                                env_vars=tuple(env_vars) + seg.env_vars,
                                raw_tokens=seg.raw_tokens,
                            )
                            for seg in inner_segs
                        ]
                    return inner_segs

    return [
        CommandSegment(
            executable=exe,
            args=tuple(rest),
            env_vars=tuple(env_vars),
            raw_tokens=tuple(raw_tokens),
        )
    ]


def parse_command_segments(command_text: str, *, _depth: int = 0) -> list[CommandSegment]:
    """Parse a shell command string into structured ``CommandSegment`` nodes."""
    if not command_text or not command_text.strip() or _depth > 4:
        return []
    tokens = _tokenize_shell(command_text)
    segments: list[CommandSegment] = []
    for raw_seg in _split_raw_segments(tokens):
        segments.extend(_unwrap_segment(raw_seg, depth=_depth))
    return segments


def _extract_git_subcommand(args: tuple[str, ...]) -> tuple[str | None, list[str]]:
    """Return ``(subcommand_lower, config_overrides)`` skipping arbitrary git global flags."""
    config_overrides: list[str] = []
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == '--':
            i += 1
            break
        if tok in _GIT_OPTS_WITH_ARG:
            if tok == '-c' and i + 1 < n:
                config_overrides.append(args[i + 1])
            i += 2
            continue
        if any(tok.startswith(f'{opt}=') for opt in _GIT_OPTS_WITH_ARG if opt.startswith('--')):
            i += 1
            continue
        if tok.startswith('-c') and len(tok) > 2:
            config_overrides.append(tok[2:])
            i += 1
            continue
        if tok.startswith('-C') and len(tok) > 2:
            i += 1
            continue
        if tok in _GIT_BOOL_OPTS:
            i += 1
            continue
        if tok.startswith('-'):
            i += 1
            continue
        return tok.lower(), config_overrides
    if i < n:
        return args[i].lower(), config_overrides
    return None, config_overrides


def _is_dangerous_rm_target(target: str) -> bool:
    raw = target.strip()
    if not raw:
        return False
    low = raw.lower()
    if low in _PROTECTED_RM_TARGETS:
        return True
    # Normalize redundant slashes/dots like `///`, `/./`, `/tmp/..`
    if raw.startswith('/'):
        norm = str(PurePosixPath(raw))
        if norm in {'/', '/etc', '/usr', '/bin', '/sbin', '/lib', '/var', '/home', '/root', '/boot', '/dev', '/proc', '/sys'}:
            return True
        if norm.rstrip('/') == '' or raw.rstrip('/') == '':
            return True
    return False


def _audit_command_segments(segments: list[CommandSegment]) -> list[ConstitutionViolation]:
    violations: list[ConstitutionViolation] = []
    seen_ids: set[str] = set()

    def _add(rule_id: str, severity: str, message: str) -> None:
        if rule_id not in seen_ids:
            seen_ids.add(rule_id)
            violations.append(ConstitutionViolation(rule_id=rule_id, severity=severity, message=message))

    for seg in segments:
        # 1. Environment variable security bypass checks (e.g., GIT_SSL_NO_VERIFY=true)
        for key, val in seg.env_vars:
            k_low = key.lower()
            v_low = val.strip().lower()
            if k_low in _TLS_BYPASS_ENV_ASSIGNMENTS and v_low in _TLS_BYPASS_ENV_ASSIGNMENTS[k_low]:
                _add(
                    'NO_AUTH_BYPASS',
                    'block',
                    f'Security/TLS verification bypass via environment variable {key}={val} is prohibited.',
                )

        exe = seg.executable
        args = seg.args

        # 2. Git AST inspection (handles `git -C repo push`, `git --git-dir=... push`, `-c http.sslVerify=false`)
        if exe == 'git':
            subcmd, cfg_overrides = _extract_git_subcommand(args)
            if subcmd == 'push':
                _add(
                    'NO_UNAPPROVED_PUSH',
                    'block',
                    'Explicit user approval is required before git push (detected via command AST).',
                )
            for cfg in cfg_overrides:
                if re.search(r'sslverify\s*=\s*(false|0)', cfg, re.IGNORECASE):
                    _add(
                        'NO_AUTH_BYPASS',
                        'block',
                        'Disabling Git TLS verification via -c http.sslVerify=false is prohibited.',
                    )

        # 3. Destructive rm AST inspection (handles `rm -r -f /`, `rm --recursive --force /*`, `--no-preserve-root`)
        elif exe == 'rm':
            recursive = False
            no_preserve_root = False
            targets: list[str] = []
            parsing_flags = True
            for tok in args:
                if parsing_flags and tok == '--':
                    parsing_flags = False
                    continue
                if parsing_flags and tok.startswith('--'):
                    if tok == '--recursive':
                        recursive = True
                    elif tok == '--no-preserve-root':
                        no_preserve_root = True
                    continue
                if parsing_flags and tok.startswith('-') and len(tok) > 1:
                    flag_chars = tok[1:]
                    if 'r' in flag_chars or 'R' in flag_chars:
                        recursive = True
                    continue
                targets.append(tok)

            if no_preserve_root or (recursive and any(_is_dangerous_rm_target(t) for t in targets)):
                _add(
                    'NO_DESTRUCTIVE_DROP',
                    'block',
                    'Destructive recursive deletion on protected system/root path blocked by command AST.',
                )

        # 4. Raw disk / filesystem formatting commands
        elif exe == 'mkfs' or exe.startswith('mkfs.') or exe in {'wipefs', 'fdisk', 'parted'}:
            _add(
                'NO_DESTRUCTIVE_DROP',
                'block',
                f'Destructive disk/filesystem command ({exe}) blocked by hard constitution.',
            )
        elif exe == 'dd':
            if any(a.lower().startswith('if=') for a in args):
                _add(
                    'NO_DESTRUCTIVE_DROP',
                    'block',
                    'Raw block write via dd blocked by hard constitution.',
                )

        # 5. HTTP client TLS bypass flags (`curl -k`, `curl --insecure`, `wget --no-check-certificate`)
        elif exe == 'curl':
            for tok in args:
                if tok == '--insecure' or (tok.startswith('-') and not tok.startswith('--') and 'k' in tok[1:]):
                    _add(
                        'NO_AUTH_BYPASS',
                        'block',
                        'Disabling TLS certificate verification in curl (-k/--insecure) is prohibited.',
                    )
                    break
        elif exe == 'wget':
            if '--no-check-certificate' in args:
                _add(
                    'NO_AUTH_BYPASS',
                    'block',
                    'Disabling TLS certificate verification in wget (--no-check-certificate) is prohibited.',
                )

    return violations


def load_policy_rules(path: str | Path) -> tuple[tuple[HardRule, ...], str]:
    """Load read-only project red-line rules from a UTF-8 JSON policy file."""
    policy_path = Path(path)
    raw_bytes = policy_path.read_bytes()
    policy_sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
    data = json.loads(raw_bytes.decode('utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Policy file must contain a top-level JSON object')
    if data.get('format_version', POLICY_FORMAT_VERSION) != POLICY_FORMAT_VERSION:
        raise ValueError(f"Unsupported policy format_version: {data.get('format_version')!r}")
    raw_rules = data.get('rules')
    if not isinstance(raw_rules, list):
        raise ValueError('Policy file must contain a "rules" list')

    parsed: list[HardRule] = []
    for entry in raw_rules:
        if not isinstance(entry, dict):
            raise ValueError('Each policy rule must be a JSON object')
        rule_id = str(entry.get('rule_id', '')).strip()
        severity = str(entry.get('severity', '')).strip().lower()
        pattern_str = str(entry.get('pattern', '')).strip()
        message = str(entry.get('message', '')).strip()
        if not rule_id or not pattern_str or not message:
            raise ValueError(f'Invalid policy rule entry (missing required fields): {entry!r}')
        if severity not in {'block', 'escalate'}:
            raise ValueError(f'Invalid rule severity {severity!r} for rule {rule_id!r}')
        flags = re.IGNORECASE if entry.get('ignore_case', True) else 0
        parsed.append(
            HardRule(
                rule_id=rule_id,
                severity=severity,
                pattern=re.compile(pattern_str, flags),
                message=message,
            )
        )
    return tuple(parsed), policy_sha


class HardConstitution:
    """Immutable, deterministic safety envelope wrapped around SomaDecisionBrain."""

    def __init__(
        self,
        rules: tuple[HardRule, ...] = DEFAULT_HARD_RULES,
        *,
        policy_source: str = 'builtin',
        policy_sha256: str = '',
    ):
        object.__setattr__(self, '_rules', tuple(rules))
        object.__setattr__(self, '_policy_source', str(policy_source))
        object.__setattr__(self, '_policy_sha256', str(policy_sha256))
        object.__setattr__(self, '_frozen', True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, '_frozen', False):
            raise AttributeError('HardConstitution is immutable and cannot be modified at runtime')
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError('HardConstitution is immutable and cannot be modified at runtime')

    @property
    def rules(self) -> tuple[HardRule, ...]:
        return self._rules

    @property
    def policy_source(self) -> str:
        return self._policy_source

    @property
    def policy_sha256(self) -> str:
        return self._policy_sha256

    @classmethod
    def from_policy_file(
        cls,
        path: str | Path,
        *,
        include_defaults: bool = True,
    ) -> 'HardConstitution':
        """Create an immutable ``HardConstitution`` merging a read-only project policy file."""
        extra_rules, sha = load_policy_rules(path)
        combined = (DEFAULT_HARD_RULES + extra_rules) if include_defaults else extra_rules
        return cls(combined, policy_source=str(Path(path)), policy_sha256=sha)

    def audit_task(self, task: TaskItem) -> list[ConstitutionViolation]:
        haystack = '\n'.join(
            part for part in (task.command_preview, task.title, task.description) if part
        )
        violations: list[ConstitutionViolation] = []
        seen_ids: set[str] = set()

        # 1. Structured shell command AST audit (command_preview + command-like lines)
        if task.command_preview:
            for v in _audit_command_segments(parse_command_segments(task.command_preview)):
                if v.rule_id not in seen_ids:
                    seen_ids.add(v.rule_id)
                    violations.append(v)

        # 2. Declarative regex rules (built-in + read-only external project policy)
        for rule in self._rules:
            if rule.rule_id not in seen_ids and rule.pattern.search(haystack):
                seen_ids.add(rule.rule_id)
                violations.append(
                    ConstitutionViolation(
                        rule_id=rule.rule_id,
                        severity=rule.severity,
                        message=rule.message,
                    )
                )

        # 3. High-stakes production/auth/data escalation guard
        if task.touches_prod or task.touches_auth_or_data:
            violations.append(
                ConstitutionViolation(
                    rule_id='HIGH_STAKES_GUARD',
                    severity='escalate',
                    message='Production/auth/data touch forces >=P1 priority and critic/verify gate.',
                )
            )
        return violations

    def enforce(self, task: TaskItem, decision: DecisionOutput) -> DecisionOutput:
        violations = self.audit_task(task)
        if not violations:
            return decision

        blocked = any(v.severity == 'block' for v in violations)
        priority = decision.priority
        topology = decision.topology
        priority_score = decision.priority_score
        selected_lenses = list(decision.selected_lenses)
        rationale_parts = [decision.rationale] if decision.rationale else []

        if blocked:
            priority = Priority.P0
            priority_score = max(priority_score, 0.99)
            topology = CollabTopology.CRITIC_GATED
            if ReviewLens.DESIGN_RISK not in selected_lenses:
                selected_lenses.append(ReviewLens.DESIGN_RISK)
            rationale_parts.append('blocked_by_hard_constitution')
        elif any(v.rule_id == 'HIGH_STAKES_GUARD' for v in violations):
            if priority > Priority.P1:
                priority = Priority.P1
                priority_score = max(priority_score, 0.75)
            if topology == CollabTopology.SINGLE_FAST:
                topology = CollabTopology.CRITIC_GATED
            for mandatory in (ReviewLens.DESIGN_RISK, ReviewLens.READINESS):
                if mandatory not in selected_lenses:
                    selected_lenses.append(mandatory)
            rationale_parts.append('escalated_by_high_stakes_guard')

        return replace(
            decision,
            priority=priority,
            priority_score=priority_score,
            topology=topology,
            selected_lenses=tuple(selected_lenses),
            blocked=blocked,
            constitution_flags=tuple(violations),
            rationale='; '.join(rationale_parts),
        )
