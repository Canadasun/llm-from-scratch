import json

from config import PRESETS
from training.cloud.c1_projection import project


def test_gpu_350m_preset_targets_thirty_billion_tokens():
    cfg = PRESETS["gpu_350m"]()
    assert (cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd) == (2048, 24, 16, 1024)
    assert cfg.batch_size * cfg.grad_accum_steps * cfg.block_size == 524288
    assert abs(cfg.batch_size * cfg.grad_accum_steps * cfg.block_size * cfg.max_iters - 30e9) < 1e6
    assert cfg.lr_schedule == "cosine" and cfg.sampling_mode == "uniform_windows_v1" and cfg.dropout == 0.0


def test_projection_skips_warmup_rows_and_scales_cost(tmp_path):
    log = tmp_path / "train_log.jsonl"
    rows = [{"step": 0, "val_loss": 9.9}, {"step": 10, "tokens_per_second": 1.0},
            {"step": 20, "tokens_per_second": 100000.0}, {"step": 30, "tokens_per_second": 120000.0},
            {"step": 40, "tokens_per_second": 110000.0}]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = project(log, warm_skip=10, overhead=1.0)
    assert out["median_tokens_per_second"] == 110000 and out["samples"] == 3
    hours = out["total_tokens"] / 110000 / 3600
    assert abs(out["projected_gpu_hours"] - hours) < 0.1
    assert out["projected_cost_usd"]["3.00/h"] == round(hours * 3)
