# `jp-guard` & `ActiveRows`: Scope and Limitations

[← Back to README](../README.md)

- **Disabled by Default:** Both `JP_GUARD` and target `GGML_VK_ACTIVE_ROWS_FILE` are **OFF by default** in `docker/compose.yaml` and `docker/start.sh`.
- **Narrow Technical Scope:** `jp-guard` is strictly an **opt-in cross-lingual token-leakage mitigation** for **single-user (`-np 1`) Japanese** Qwen4-35B-A3B inference (preventing stray simplified-Chinese characters, non-Japanese script glitches, and English word splices inside Japanese prose). It is **not** a content-moderation, censorship, or general multilingual serving mechanism.
- **OSS Multilingual Hardening (`patches/0004` & `0005`):** Compared to the internal v30 measurement build, the published OSS patch adds two mandatory safeguards:
  1. Both `suppress_cjk_foreign` (`common/jp-guard.cpp`) and target `ActiveRows` activation (`tools/server/server-context.cpp` `want_active`) are gated on `user_lang_jp`, so non-Japanese prompts bypass suppression and active-row masking automatically.
  2. `common_jp_guard_detect_foreign_optout()` recognizes explicit Japanese/English requests for Chinese, Korean, Russian/Cyrillic, Arabic, Thai, Hindi, Hebrew, Vietnamese, and Greek output.
- **Target `ActiveRows` vs `DraftShort` Coupling:** Target `GGML_VK_ACTIVE_ROWS_FILE` toggles per-request via `jp-guard` (`user_lang_jp`) and requires `JP_GUARD=1` and `-np 1`. By contrast, **`GGML_VK_ACTIVE_ROWS_DRAFT_FILE` (`DraftShort`)** operates independently even when `JP_GUARD=0` and is mathematically target-lossless because every draft token is verified against the full target distribution.
- **Per-Request Opt-Out & Edge Cases:** Any API client can disable `jp-guard` on a single request by passing `"jp_guard": false` or `"logit_bias": {}`. Edge cases (rare loanwords or non-Japanese proper names inside Japanese sentences) may still be down-weighted when `jp-guard` is enabled.
