"""Export a vocabulary-free SomaCore model to a standalone, zero-malloc C99 header.

Targeting embedded MCU deployment with ESP32-S3 N16R8 (16 MiB Flash,
8 MiB PSRAM, 512 KiB internal SRAM) as the minimum hardware baseline.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch

from model.model_soma_core import SomaCore, SomaCoreConfig

# Minimum hardware baseline: ESP32-S3 N16R8
ESP32_S3_FLASH_BYTES = 16 * 1024 * 1024
ESP32_S3_PSRAM_BYTES = 8 * 1024 * 1024
ESP32_S3_SRAM_BYTES = 512 * 1024

SIGMOID_LUT_SIZE = 256
SIGMOID_LUT_MIN = -8.0
SIGMOID_LUT_MAX = 8.0


def _build_sigmoid_lut() -> list[float]:
    step = (SIGMOID_LUT_MAX - SIGMOID_LUT_MIN) / (SIGMOID_LUT_SIZE - 1)
    return [
        1.0 / (1.0 + math.exp(-(SIGMOID_LUT_MIN + i * step)))
        for i in range(SIGMOID_LUT_SIZE)
    ]


def _format_float(value: float) -> str:
    """Format a Python float as a valid C99 float literal."""
    text = f'{float(value):.9g}'
    if '.' not in text and 'e' not in text and 'E' not in text:
        text += '.0'
    return f'{text}f'


def _format_float_array(values: list[float], indent: int = 4, cols: int = 8) -> str:
    pad = ' ' * indent
    lines = []
    for start in range(0, len(values), cols):
        chunk = ', '.join(_format_float(v) for v in values[start:start + cols])
        lines.append(f'{pad}{chunk}')
    return ',\n'.join(lines)


def _quantize_rows_int8(tensor: torch.Tensor) -> tuple[list[int], list[float]]:
    """Per-output-channel symmetric INT8 quantization for 2D linear weights."""
    mat = tensor.detach().cpu().to(torch.float32).contiguous()
    if mat.ndim != 2:
        raise ValueError(f'Expected 2D weight matrix, got shape {tuple(mat.shape)}')
    max_abs = mat.abs().amax(dim=1)
    scales = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.round(mat / scales.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    return q.view(-1).tolist(), scales.tolist()


def _format_int8_array(values: list[int], indent: int = 4, cols: int = 16) -> str:
    pad = ' ' * indent
    lines = []
    for start in range(0, len(values), cols):
        chunk = ', '.join(str(int(v)) for v in values[start:start + cols])
        lines.append(f'{pad}{chunk}')
    return ',\n'.join(lines)


def _tensor_to_list(tensor: torch.Tensor) -> list[float]:
    return tensor.detach().cpu().to(torch.float32).contiguous().view(-1).tolist()


def _rms_norm_eps(norm: torch.nn.RMSNorm) -> float:
    if norm.eps is not None:
        return float(norm.eps)
    return float(torch.finfo(torch.float32).eps)


def _compute_static_decay(decay_logit: torch.Tensor, *, hard_sigmoid: bool) -> list[float]:
    """Precompute exact static decay factors matching PyTorch forward()."""
    with torch.no_grad():
        logits = decay_logit.detach().cpu().to(torch.float32)
        if hard_sigmoid:
            decay = (0.2 * logits + 0.5).clamp(0.0, 1.0)
        else:
            decay = torch.sigmoid(logits)
    return decay.contiguous().view(-1).tolist()


def estimate_budget(model: SomaCore, *, sigmoid_lut: bool = False) -> dict[str, Any]:
    """Compute exact exported FP32/INT8 Flash and SRAM footprints for ESP32-S3 N16R8."""
    cfg = model.config
    w = cfg.width
    num_layers = cfg.num_hidden_layers
    n_mats = 4 if cfg.dynamic_decay else 3
    params = sum(p.numel() for p in model.parameters())

    # 1D FP32 arrays always exported:
    # SOMA_LAYER_NORM_WEIGHT[L][W], SOMA_LAYER_NORM_EPS[L],
    # SOMA_DECAY_LOGIT[L][W] (or SOMA_STATIC_DECAY[L][W]),
    # SOMA_RESIDUAL_SCALE[L], SOMA_FINAL_NORM_WEIGHT[W].
    vec_bytes = (num_layers * (2 * w + 2) + w) * 4
    fp32_weight_bytes = num_layers * n_mats * (w * w * 4) + vec_bytes
    # INT8 2D matrices keep per-output-row FP32 scale factors; 1D vectors remain FP32.
    int8_weight_bytes = num_layers * n_mats * (w * w + w * 4) + vec_bytes
    # Sigmoid LUT is only emitted for dynamic_decay=True (static decay is precomputed).
    lut_bytes = SIGMOID_LUT_SIZE * 4 if (sigmoid_lut and cfg.dynamic_decay) else 0
    fp32_flash_bytes = fp32_weight_bytes + lut_bytes
    int8_flash_bytes = int8_weight_bytes + lut_bytes

    # Compressed persistent state: float voltage[L][W] + uint8_t spikes[L][W],
    # rounded up to 4-byte struct alignment to match C sizeof(SomaCoreState).
    state_ram_bytes = ((num_layers * w * 5) + 3) // 4 * 4
    fp32_state_bytes = model.state_bytes(element_bytes=4)
    fp16_state_bytes = model.state_bytes(element_bytes=2)
    # Stack scratch buffers in soma_core_step:
    # float: x_buf, normed, current, rec (+ decay_buf if dynamic_decay)
    # uint8_t: next_spikes
    scratch_fp32_vectors = 5 if cfg.dynamic_decay else 4
    scratch_ram_bytes = scratch_fp32_vectors * w * 4 + w
    total_ram_bytes = state_ram_bytes + scratch_ram_bytes

    return {
        'width': w,
        'num_hidden_layers': num_layers,
        'dynamic_decay': cfg.dynamic_decay,
        'hard_sigmoid': cfg.hard_sigmoid,
        'voltage_clamp': cfg.voltage_clamp,
        'params': params,
        'fp32_weight_bytes': fp32_weight_bytes,
        'int8_weight_bytes': int8_weight_bytes,
        'lut_bytes': lut_bytes,
        'fp32_flash_bytes': fp32_flash_bytes,
        'int8_flash_bytes': int8_flash_bytes,
        'state_ram_bytes': state_ram_bytes,
        'fp32_state_bytes': fp32_state_bytes,
        'fp16_state_bytes': fp16_state_bytes,
        'scratch_ram_bytes': scratch_ram_bytes,
        'total_ram_bytes': total_ram_bytes,
        'fits_esp32_s3_fp32_flash': fp32_flash_bytes <= ESP32_S3_FLASH_BYTES,
        'fits_esp32_s3_int8_flash': int8_flash_bytes <= ESP32_S3_FLASH_BYTES,
        'fits_esp32_s3_sram': total_ram_bytes <= ESP32_S3_SRAM_BYTES,
    }


def format_budget_summary(budget: dict[str, Any]) -> str:
    """Return a concise human-readable budget summary."""
    lines = [
        'ESP32-S3 N16R8 Static Budget Estimate:',
        (
            f"  Model: width={budget['width']}, layers={budget['num_hidden_layers']}, "
            f"dynamic_decay={budget['dynamic_decay']}, hard_sigmoid={budget['hard_sigmoid']}, "
            f"voltage_clamp={budget['voltage_clamp']}"
        ),
        f"  Params: {budget['params']:,}",
        (
            f"  Flash static arrays (FP32): {budget['fp32_weight_bytes']:,} B "
            f"({budget['fp32_weight_bytes'] / 1024:.2f} KiB) "
            f"[fits 16 MiB: {budget['fits_esp32_s3_fp32_flash']}]"
        ),
        (
            f"  Flash static arrays (INT8 + FP32 scales/vectors): {budget['int8_weight_bytes']:,} B "
            f"({budget['int8_weight_bytes'] / 1024:.2f} KiB) "
            f"[fits 16 MiB: {budget['fits_esp32_s3_int8_flash']}]"
        ),
    ]
    if budget['lut_bytes'] > 0:
        lines.append(
            f"  Sigmoid LUT Flash: {budget['lut_bytes']:,} B "
            f"({budget['lut_bytes'] / 1024:.2f} KiB)"
        )
    lines.extend([
        (
            f"  State RAM (FP32 voltage + uint8 spikes): {budget['state_ram_bytes']:,} B "
            f"({budget['state_ram_bytes'] / 1024:.2f} KiB) "
            f"[vs uncompressed FP32: {budget['fp32_state_bytes']:,} B]"
        ),
        (
            f"  State RAM (FP16 target baseline): {budget['fp16_state_bytes']:,} B "
            f"({budget['fp16_state_bytes'] / 1024:.2f} KiB)"
        ),
        (
            f"  Step scratch RAM (stack): {budget['scratch_ram_bytes']:,} B "
            f"({budget['scratch_ram_bytes'] / 1024:.2f} KiB)"
        ),
        (
            f"  Total SRAM (state + scratch): {budget['total_ram_bytes']:,} B "
            f"({budget['total_ram_bytes'] / 1024:.2f} KiB) "
            f"[fits 512 KiB SRAM: {budget['fits_esp32_s3_sram']}]"
        ),
    ])
    return '\n'.join(lines)


def export_soma_core_to_c(
    model: SomaCore,
    output_path: str | Path | None = None,
    *,
    header_guard: str = 'SOMA_CORE_MODEL_H',
    quantize_int8: bool = False,
    sigmoid_lut: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Generate a standalone, zero-malloc C99 header for a SomaCore model.

    When ``quantize_int8=True``, 2D linear matrices are stored as per-row
    symmetric ``int8_t`` arrays with FP32 row scales; small 1D vectors remain
    FP32. When ``dynamic_decay=False``, exact static decay values are
    precomputed into ``SOMA_STATIC_DECAY`` at export time (omitting
    ``SOMA_DECAY_LOGIT`` and any sigmoid LUT). When ``sigmoid_lut=True`` and
    ``dynamic_decay=True``, emits a 256-entry FP32 sigmoid LUT over
    ``[-8.0, 8.0]`` with linear interpolation to avoid ``expf()`` calls.

    Returns:
        (header_source, budget_dict)
    """
    if not isinstance(model, SomaCore):
        raise TypeError('model must be a SomaCore instance')

    cfg = model.config
    if cfg.hard_sigmoid and sigmoid_lut:
        raise ValueError('Cannot enable both hard_sigmoid and sigmoid_lut')

    w = cfg.width
    num_layers = cfg.num_hidden_layers
    dynamic_decay = 1 if cfg.dynamic_decay else 0
    hard_sigmoid = 1 if cfg.hard_sigmoid else 0
    use_sigmoid_lut = 1 if (sigmoid_lut and cfg.dynamic_decay) else 0
    voltage_clamp_val = 0.0 if cfg.voltage_clamp is None else float(cfg.voltage_clamp)
    has_clamp = 1 if cfg.voltage_clamp is not None else 0
    use_int8 = 1 if quantize_int8 else 0

    budget = estimate_budget(model, sigmoid_lut=bool(use_sigmoid_lut))
    summary_lines = [f' * {line}' for line in format_budget_summary(budget).splitlines()]
    if quantize_int8:
        summary_lines.append(
            f" * Exported matrix format: per-row symmetric INT8 "
            f"({budget['int8_weight_bytes']:,} B exact incl. FP32 scales & 1D vectors)"
        )
    if use_sigmoid_lut:
        summary_lines.append(
            f' * Sigmoid activation: {SIGMOID_LUT_SIZE}-entry FP32 LUT '
            f'[{SIGMOID_LUT_MIN:.1f}, {SIGMOID_LUT_MAX:.1f}] ({SIGMOID_LUT_SIZE * 4:,} B Flash, no exp calls)'
        )
    elif not cfg.dynamic_decay:
        summary_lines.append(
            ' * Static decay: precomputed exact SOMA_STATIC_DECAY (zero expf calls, zero LUT)'
        )

    layer_norm_w = [_tensor_to_list(layer.norm.weight) for layer in model.layers]
    layer_norm_eps = [_rms_norm_eps(layer.norm) for layer in model.layers]
    residual_scales = [float(layer.residual_scale) for layer in model.layers]
    final_norm_w = _tensor_to_list(model.norm.weight)
    final_norm_eps = _rms_norm_eps(model.norm)

    def _emit_2d_array(name: str, rows: list[list[float]], cols_per_line: int = 8) -> str:
        body = ',\n'.join(
            f'    {{\n{_format_float_array(row, indent=8, cols=cols_per_line)}\n    }}'
            for row in rows
        )
        return f'static const float {name}[SOMA_LAYERS][{len(rows[0])}] = {{\n{body}\n}};\n'

    def _emit_2d_int8(name: str, rows: list[list[int]], cols_per_line: int = 16) -> str:
        body = ',\n'.join(
            f'    {{\n{_format_int8_array(row, indent=8, cols=cols_per_line)}\n    }}'
            for row in rows
        )
        return f'static const int8_t {name}[SOMA_LAYERS][{len(rows[0])}] = {{\n{body}\n}};\n'

    sections: list[str] = [
        f'/* Auto-generated standalone zero-malloc C99 header for SomaCore.',
        ' * Generated by export_soma_c.py.',
        ' *',
        *summary_lines,
        ' */',
        f'#ifndef {header_guard}',
        f'#define {header_guard}',
        '',
        '#include <math.h>',
        '#include <stddef.h>',
        '#include <stdint.h>',
        '',
        f'#define SOMA_WIDTH {w}',
        f'#define SOMA_LAYERS {num_layers}',
        f'#define SOMA_DYNAMIC_DECAY {dynamic_decay}',
        f'#define SOMA_HARD_SIGMOID {hard_sigmoid}',
        f'#define SOMA_SIGMOID_LUT {use_sigmoid_lut}',
        f'#define SOMA_HAS_VOLTAGE_CLAMP {has_clamp}',
        f'#define SOMA_VOLTAGE_CLAMP {_format_float(voltage_clamp_val)}',
        f'#define SOMA_FINAL_NORM_EPS {_format_float(final_norm_eps)}',
        f'#define SOMA_INT8_WEIGHTS {use_int8}',
        '',
        'typedef struct {',
        '    float voltage[SOMA_LAYERS][SOMA_WIDTH];',
        '    uint8_t spikes[SOMA_LAYERS][SOMA_WIDTH];',
        '} SomaCoreState;',
        '',
        _emit_2d_array('SOMA_LAYER_NORM_WEIGHT', layer_norm_w),
        f'static const float SOMA_LAYER_NORM_EPS[SOMA_LAYERS] = {{\n{_format_float_array(layer_norm_eps)}\n}};\n',
    ]

    if quantize_int8:
        cur_q, cur_s = zip(*(_quantize_rows_int8(layer.current.weight) for layer in model.layers))
        rec_q, rec_s = zip(*(_quantize_rows_int8(layer.recurrent.weight) for layer in model.layers))
        out_q, out_s = zip(*(_quantize_rows_int8(layer.readout.weight) for layer in model.layers))
        sections.extend([
            _emit_2d_int8('SOMA_CURRENT_WEIGHT_Q', list(cur_q)),
            _emit_2d_array('SOMA_CURRENT_SCALE', list(cur_s)),
            _emit_2d_int8('SOMA_RECURRENT_WEIGHT_Q', list(rec_q)),
            _emit_2d_array('SOMA_RECURRENT_SCALE', list(rec_s)),
            _emit_2d_int8('SOMA_READOUT_WEIGHT_Q', list(out_q)),
            _emit_2d_array('SOMA_READOUT_SCALE', list(out_s)),
        ])
    else:
        current_w = [_tensor_to_list(layer.current.weight) for layer in model.layers]
        recurrent_w = [_tensor_to_list(layer.recurrent.weight) for layer in model.layers]
        readout_w = [_tensor_to_list(layer.readout.weight) for layer in model.layers]
        sections.extend([
            _emit_2d_array('SOMA_CURRENT_WEIGHT', current_w),
            _emit_2d_array('SOMA_RECURRENT_WEIGHT', recurrent_w),
            _emit_2d_array('SOMA_READOUT_WEIGHT', readout_w),
        ])

    if cfg.dynamic_decay:
        decay_logit = [_tensor_to_list(layer.decay_logit) for layer in model.layers]
        sections.append(_emit_2d_array('SOMA_DECAY_LOGIT', decay_logit))
        if quantize_int8:
            dp_q, dp_s = zip(*(_quantize_rows_int8(layer.decay_proj.weight) for layer in model.layers))
            sections.extend([
                _emit_2d_int8('SOMA_DECAY_PROJ_WEIGHT_Q', list(dp_q)),
                _emit_2d_array('SOMA_DECAY_PROJ_SCALE', list(dp_s)),
            ])
        else:
            decay_proj_w = [_tensor_to_list(layer.decay_proj.weight) for layer in model.layers]
            sections.append(_emit_2d_array('SOMA_DECAY_PROJ_WEIGHT', decay_proj_w))
    else:
        static_decay = [
            _compute_static_decay(layer.decay_logit, hard_sigmoid=cfg.hard_sigmoid)
            for layer in model.layers
        ]
        sections.append(_emit_2d_array('SOMA_STATIC_DECAY', static_decay))

    sections.extend([
        f'static const float SOMA_RESIDUAL_SCALE[SOMA_LAYERS] = {{\n{_format_float_array(residual_scales)}\n}};\n',
        f'static const float SOMA_FINAL_NORM_WEIGHT[SOMA_WIDTH] = {{\n{_format_float_array(final_norm_w)}\n}};\n',
    ])

    if use_sigmoid_lut:
        lut_values = _build_sigmoid_lut()
        lut_scale = (SIGMOID_LUT_SIZE - 1) / (SIGMOID_LUT_MAX - SIGMOID_LUT_MIN)
        sections.extend([
            f'#define SOMA_SIGMOID_LUT_SIZE {SIGMOID_LUT_SIZE}',
            f'#define SOMA_SIGMOID_LUT_MIN {_format_float(SIGMOID_LUT_MIN)}',
            f'#define SOMA_SIGMOID_LUT_MAX {_format_float(SIGMOID_LUT_MAX)}',
            f'#define SOMA_SIGMOID_LUT_SCALE {_format_float(lut_scale)}',
            f'static const float SOMA_SIGMOID_LUT_TABLE[SOMA_SIGMOID_LUT_SIZE] = {{\n{_format_float_array(lut_values)}\n}};\n',
            'static inline float soma_activate_gate(float z) {',
            '    if (z <= SOMA_SIGMOID_LUT_MIN) return SOMA_SIGMOID_LUT_TABLE[0];',
            '    if (z >= SOMA_SIGMOID_LUT_MAX) return SOMA_SIGMOID_LUT_TABLE[SOMA_SIGMOID_LUT_SIZE - 1];',
            '    const float pos = (z - SOMA_SIGMOID_LUT_MIN) * SOMA_SIGMOID_LUT_SCALE;',
            '    const int idx = (int)pos;',
            '    if (idx >= SOMA_SIGMOID_LUT_SIZE - 1) return SOMA_SIGMOID_LUT_TABLE[SOMA_SIGMOID_LUT_SIZE - 1];',
            '    const float frac = pos - (float)idx;',
            '    return SOMA_SIGMOID_LUT_TABLE[idx] + frac * (SOMA_SIGMOID_LUT_TABLE[idx + 1] - SOMA_SIGMOID_LUT_TABLE[idx]);',
            '}',
        ])
    elif cfg.dynamic_decay and cfg.hard_sigmoid:
        sections.extend([
            'static inline float soma_activate_gate(float z) {',
            '    float v = 0.2f * z + 0.5f;',
            '    if (v < 0.0f) return 0.0f;',
            '    if (v > 1.0f) return 1.0f;',
            '    return v;',
            '}',
        ])
    elif cfg.dynamic_decay:
        sections.extend([
            'static inline float soma_activate_gate(float z) {',
            '    return 1.0f / (1.0f + expf(-z));',
            '}',
        ])

    sections.extend([
        '',
        'static inline float soma_clamp_voltage(float v) {',
        '#if SOMA_HAS_VOLTAGE_CLAMP',
        '    if (v < -SOMA_VOLTAGE_CLAMP) return -SOMA_VOLTAGE_CLAMP;',
        '    if (v > SOMA_VOLTAGE_CLAMP) return SOMA_VOLTAGE_CLAMP;',
        '#endif',
        '    return v;',
        '}',
        '',
        'static inline void soma_rms_norm(',
        '    const float* x,',
        '    const float* weight,',
        '    float eps,',
        '    float* out',
        ') {',
        '    float sum_sq = 0.0f;',
        '    for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '        sum_sq += x[i] * x[i];',
        '    }',
        '    const float inv_rms = 1.0f / sqrtf(sum_sq / (float)SOMA_WIDTH + eps);',
        '    for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '        out[i] = x[i] * inv_rms * weight[i];',
        '    }',
        '}',
        '',
        '#if SOMA_INT8_WEIGHTS',
        'static inline void soma_matvec_int8(',
        '    const int8_t* weight_q,',
        '    const float* scale,',
        '    const float* x,',
        '    float* out',
        ') {',
        '    for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '        float acc = 0.0f;',
        '        const int8_t* row = weight_q + (size_t)i * (size_t)SOMA_WIDTH;',
        '        for (int j = 0; j < SOMA_WIDTH; ++j) {',
        '            acc += (float)row[j] * x[j];',
        '        }',
        '        out[i] = acc * scale[i];',
        '    }',
        '}',
        'static inline void soma_matvec_int8_sparse(',
        '    const int8_t* weight_q,',
        '    const float* scale,',
        '    const uint8_t* spikes,',
        '    float* out',
        ') {',
        '    for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '        int32_t acc = 0;',
        '        const int8_t* row = weight_q + (size_t)i * (size_t)SOMA_WIDTH;',
        '        for (int j = 0; j < SOMA_WIDTH; ++j) {',
        '            if (spikes[j] != 0u) acc += (int32_t)row[j];',
        '        }',
        '        out[i] = (float)acc * scale[i];',
        '    }',
        '}',
        '#else',
        'static inline void soma_matvec(',
        '    const float* weight,',
        '    const float* x,',
        '    float* out',
        ') {',
        '    for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '        float acc = 0.0f;',
        '        const float* row = weight + (size_t)i * (size_t)SOMA_WIDTH;',
        '        for (int j = 0; j < SOMA_WIDTH; ++j) {',
        '            acc += row[j] * x[j];',
        '        }',
        '        out[i] = acc;',
        '    }',
        '}',
        '',
        'static inline void soma_matvec_sparse(',
        '    const float* weight,',
        '    const uint8_t* spikes,',
        '    float* out',
        ') {',
        '    for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '        float acc = 0.0f;',
        '        const float* row = weight + (size_t)i * (size_t)SOMA_WIDTH;',
        '        for (int j = 0; j < SOMA_WIDTH; ++j) {',
        '            if (spikes[j] != 0u) acc += row[j];',
        '        }',
        '        out[i] = acc;',
        '    }',
        '}',
        '#endif',
        '',
        'static inline void soma_core_reset(SomaCoreState* s) {',
        '    for (int l = 0; l < SOMA_LAYERS; ++l) {',
        '        for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '            s->voltage[l][i] = 0.0f;',
        '            s->spikes[l][i] = 0u;',
        '        }',
        '    }',
        '}',
        '',
        'static inline void soma_core_step(',
        '    SomaCoreState* s,',
        '    const float* x_in,',
        '    float* y_out',
        ') {',
        '    float x_buf[SOMA_WIDTH];',
        '    float normed[SOMA_WIDTH];',
        '    float current[SOMA_WIDTH];',
        '    float rec[SOMA_WIDTH];',
        '    uint8_t next_spikes[SOMA_WIDTH];',
    ])
    if cfg.dynamic_decay:
        sections.append('    float decay_buf[SOMA_WIDTH];')
    sections.extend([
        '',
        '    for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '        x_buf[i] = x_in[i];',
        '    }',
        '',
        '    for (int l = 0; l < SOMA_LAYERS; ++l) {',
        '        soma_rms_norm(',
        '            x_buf,',
        '            SOMA_LAYER_NORM_WEIGHT[l],',
        '            SOMA_LAYER_NORM_EPS[l],',
        '            normed',
        '        );',
        '#if SOMA_INT8_WEIGHTS',
        '        soma_matvec_int8(SOMA_CURRENT_WEIGHT_Q[l], SOMA_CURRENT_SCALE[l], normed, current);',
        '#else',
        '        soma_matvec(SOMA_CURRENT_WEIGHT[l], normed, current);',
        '#endif',
        '',
    ])
    if cfg.dynamic_decay:
        sections.extend([
            '#if SOMA_INT8_WEIGHTS',
            '        soma_matvec_int8(SOMA_DECAY_PROJ_WEIGHT_Q[l], SOMA_DECAY_PROJ_SCALE[l], normed, decay_buf);',
            '#else',
            '        soma_matvec(SOMA_DECAY_PROJ_WEIGHT[l], normed, decay_buf);',
            '#endif',
            '        for (int i = 0; i < SOMA_WIDTH; ++i) {',
            '            decay_buf[i] = soma_activate_gate(decay_buf[i] + SOMA_DECAY_LOGIT[l][i]);',
            '        }',
            '',
        ])
    sections.extend([
        '        /* Sparse binary spike skip for recurrent(spikes) */',
        '#if SOMA_INT8_WEIGHTS',
        '        soma_matvec_int8_sparse(SOMA_RECURRENT_WEIGHT_Q[l], SOMA_RECURRENT_SCALE[l], s->spikes[l], rec);',
        '#else',
        '        soma_matvec_sparse(SOMA_RECURRENT_WEIGHT[l], s->spikes[l], rec);',
        '#endif',
        '',
        '        for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '            const float decay = decay_buf[i];' if cfg.dynamic_decay else '            const float decay = SOMA_STATIC_DECAY[l][i];',
        '            float v = decay * s->voltage[l][i] + current[i] + rec[i];',
        '            v = soma_clamp_voltage(v);',
        '            const float drive = v - 1.0f;',
        '            const uint8_t fired = (drive >= 0.0f) ? 1u : 0u;',
        '            v = soma_clamp_voltage(v - (float)fired);',
        '            s->voltage[l][i] = v;',
        '            next_spikes[i] = fired;',
        '        }',
        '',
        '        for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '            s->spikes[l][i] = next_spikes[i];',
        '        }',
        '',
        '        /* Sparse binary spike skip for readout(next_spikes) */',
        '#if SOMA_INT8_WEIGHTS',
        '        soma_matvec_int8_sparse(SOMA_READOUT_WEIGHT_Q[l], SOMA_READOUT_SCALE[l], next_spikes, rec);',
        '#else',
        '        soma_matvec_sparse(SOMA_READOUT_WEIGHT[l], next_spikes, rec);',
        '#endif',
        '        const float rscale = SOMA_RESIDUAL_SCALE[l];',
        '        for (int i = 0; i < SOMA_WIDTH; ++i) {',
        '            x_buf[i] += rscale * rec[i];',
        '        }',
        '    }',
        '',
        '    soma_rms_norm(x_buf, SOMA_FINAL_NORM_WEIGHT, SOMA_FINAL_NORM_EPS, y_out);',
        '}',
        '',
        f'#endif /* {header_guard} */',
        '',
    ])

    source = '\n'.join(sections)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(source, encoding='utf-8')

    return source, budget


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Export a SomaCore model to a standalone zero-malloc C99 header.'
    )
    parser.add_argument('--output', type=Path, required=True, help='Output .h file path')
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--static-decay', action='store_true', help='Disable dynamic decay')
    parser.add_argument('--hard-sigmoid', action='store_true', help='Use piecewise-linear hard sigmoid')
    parser.add_argument(
        '--sigmoid-lut',
        action='store_true',
        help='Use 256-entry FP32 LUT with linear interpolation for sigmoid (zero expf())',
    )
    parser.add_argument('--int8-weights', action='store_true', help='Quantize 2D weights to per-row symmetric int8_t')
    parser.add_argument(
        '--voltage-clamp',
        type=float,
        default=4.0,
        help='Voltage clamp bound (<=0 disables clamp)',
    )
    parser.add_argument('--checkpoint', type=Path, default=None, help='Optional state_dict .pt path')
    parser.add_argument('--seed', type=int, default=0, help='Seed when exporting an uncheckpointed model')
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    torch.manual_seed(args.seed)
    cfg = SomaCoreConfig(
        width=args.width,
        num_hidden_layers=args.layers,
        dynamic_decay=not args.static_decay,
        hard_sigmoid=args.hard_sigmoid,
        voltage_clamp=None if args.voltage_clamp <= 0 else args.voltage_clamp,
    )
    model = SomaCore(cfg).eval()
    if args.checkpoint is not None:
        state_dict = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
    _, budget = export_soma_core_to_c(
        model,
        args.output,
        quantize_int8=args.int8_weights,
        sigmoid_lut=args.sigmoid_lut,
    )
    print(f'Wrote {args.output}')
    print(format_budget_summary(budget))


if __name__ == '__main__':
    main()
