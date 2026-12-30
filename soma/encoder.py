"""Lightweight, deterministic local task feature encoder (zero external API calls).

Layout of the default 64-dim vector:
  - Dims [0:24]: Explicit interpretable project/task/history signals so weight
    evolution shifts can be audited in human-readable terms.
  - Dims [24:64]: Signed feature-hashing projection of title, description, tags,
    and touched file paths for open-vocabulary generalization.
"""
from __future__ import annotations

import hashlib
import math
import re

import torch

from soma.schema import TaskItem

_TOKEN_RE = re.compile(r'[a-zA-Z0-9_]+|[\u4e00-\u9fff]')

EXPLICIT_FEATURE_NAMES: tuple[str, ...] = (
    'kw_bugfix',
    'kw_feature',
    'kw_refactor',
    'kw_research',
    'kw_ops',
    'kw_docs',
    'kw_urgent_p0',
    'kw_low_priority',
    'kw_security',
    'kw_perf',
    'kw_ui',
    'kw_test',
    'scope_log_files',
    'touches_prod',
    'touches_auth_or_data',
    'missing_tests',
    'user_urgency',
    'dt_log_hours',
    'recent_rework_rate',
    'recent_interrupt_rate',
    'has_multi_file',
    'desc_length_norm',
    'tag_density',
    'bias_one',
)

_KEYWORD_GROUPS: tuple[tuple[str, ...], ...] = (
    ('bug', 'fix', 'crash', 'error', 'fail', 'broken', 'regression', 'panic', '漏', '错', '修', '崩', '挂'),
    ('feat', 'add', 'implement', 'build', 'create', 'support', '新增', '实现', '功能', '开发'),
    ('refactor', 'clean', 'cleanup', 'rename', 'simplify', 'archive', '重构', '清理', '整理'),
    ('research', 'paper', 'benchmark', 'ablation', 'hypothesis', 'theory', '研究', '论文', '实验', '基准'),
    ('deploy', 'ci', 'docker', 'ssh', 'kernel', 'driver', 'infra', 'ops', '部署', '运维', '内核'),
    ('doc', 'readme', 'comment', 'guide', 'changelog', '文档', '说明', '注释'),
    ('p0', 'urgent', 'blocker', 'hotfix', 'outage', 'critical', 'asap', '紧急', '阻塞', '立刻', '马上'),
    ('p3', 'typo', 'nit', 'later', 'backlog', 'optional', 'minor', '顺手', '后续', '微调'),
    ('auth', 'token', 'secret', 'security', 'permission', 'vuln', '安全', '权限', '密钥'),
    ('latency', 'perf', 'memory', 'speed', 'optimize', 'wcet', '性能', '延迟', '内存', '加速'),
    ('ui', 'css', 'layout', 'frontend', 'render', 'button', '界面', '布局', '前端', '样式'),
    ('test', 'unittest', 'pytest', 'verify', 'ci', '测试', '验证', '单测'),
)


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class TaskFeatureEncoder:
    """Fast CPU-native task encoder mapping ``TaskItem`` -> ``torch.Tensor(dim,)``."""

    def __init__(self, feature_dim: int = 64):
        if feature_dim < len(EXPLICIT_FEATURE_NAMES) + 8:
            raise ValueError(
                f'feature_dim must be >= {len(EXPLICIT_FEATURE_NAMES) + 8}, got {feature_dim}'
            )
        self.feature_dim = feature_dim
        self.explicit_dim = len(EXPLICIT_FEATURE_NAMES)
        self.hash_dim = feature_dim - self.explicit_dim

    def encode(self, task: TaskItem) -> torch.Tensor:
        vec = torch.zeros(self.feature_dim, dtype=torch.float32)
        full_text = ' '.join(
            [task.title, task.description, ' '.join(task.tags), ' '.join(task.files)]
        ).lower()
        tokens = _tokenize(full_text)
        token_set = set(tokens)

        for idx, keywords in enumerate(_KEYWORD_GROUPS):
            hits = sum(1 for kw in keywords if kw in token_set or kw in full_text)
            vec[idx] = min(1.0, hits / 2.0)

        n_files = max(task.estimated_files, len(task.files), 1)
        vec[12] = min(1.0, math.log1p(n_files) / math.log1p(20.0))
        vec[13] = 1.0 if task.touches_prod else 0.0
        vec[14] = 1.0 if task.touches_auth_or_data else 0.0
        vec[15] = 0.0 if task.has_tests else 1.0
        vec[16] = max(-1.0, min(1.0, float(task.user_urgency)))
        vec[17] = min(1.0, math.log1p(max(0.0, float(task.dt_hours))) / math.log1p(72.0))
        vec[18] = max(0.0, min(1.0, float(task.recent_rework_rate)))
        vec[19] = max(0.0, min(1.0, float(task.recent_interrupt_rate)))
        vec[20] = 1.0 if n_files >= 3 else 0.0
        vec[21] = min(1.0, len(task.description) / 400.0)
        vec[22] = min(1.0, len(task.tags) / 5.0)
        vec[23] = 1.0

        # Deterministic signed hashing into [explicit_dim : feature_dim].
        hash_slice = torch.zeros(self.hash_dim, dtype=torch.float32)
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode('utf-8'), digest_size=8).digest()
            raw = int.from_bytes(digest, 'little')
            bucket = raw % self.hash_dim
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            hash_slice[bucket] += sign
        norm = hash_slice.norm()
        if norm > 0:
            hash_slice = hash_slice / norm
        vec[self.explicit_dim:] = hash_slice
        return vec

    def encode_batch(self, tasks: list[TaskItem]) -> torch.Tensor:
        if not tasks:
            return torch.zeros(0, self.feature_dim, dtype=torch.float32)
        return torch.stack([self.encode(t) for t in tasks], dim=0)
