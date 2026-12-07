# YASAKANI Qwen4-35B-A3B on AMD Radeon AI PRO R9700 (RDNA 4)

This branch is a fork of [YASAKANI](https://github.com/yasakani-dev/yasakani) 0.7.1 (Apache License 2.0) that runs the
Qwen4-35B-A3B engine on an AMD Radeon AI PRO R9700 (RDNA 4, gfx1201, 32 GB) with HIP/ROCm.

- Upstream 0.7.1 builds the Qwen4 engine for HIP (`-DYSKN_HIP=ON -DYSKN_WITH_QWEN4=ON`) with the RDNA 4 WMMA path of
  [#58](https://github.com/yasakani-dev/yasakani/pull/58). This branch adds the RDNA 4 tuning of
  [#72](https://github.com/yasakani-dev/yasakani/pull/72): FP8 WMMA prefill, a 2-bit screened LM head with exact
  rescoring, 16-row verify windows with prompt copies, gfx12 DPP shuffles and fused decode kernels. The changes were made
  by an automated change, build and score loop, which kept a change only when the quality checks below passed.
- Several ideas come from the TensorFold R9700 patches (Apache-2.0,
  [jayleaton/qwen4-35b-a3b-tensorfold](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold)); they are credited in the code.
- `yasakani serve` answers the Anthropic Messages API (`POST /v1/messages`) next to the OpenAI-compatible API (upstream).

Tested on one machine only: Radeon AI PRO R9700 32 GB, Ubuntu 26.04, Linux 7.0, ROCm 7 (see "Build").
NVIDIA users should use the upstream release; the CUDA build of these kernels has not been re-tested.

## Speed (R9700, measured by the scoring script of the tuning loop)

| tok/s | upstream 0.7.1 | this branch |
|---|---:|---:|
| prefill 8K / 32K tokens | 4,319 / 4,215 | 8,803 / 8,564 |
| prefill 64K / 128K tokens | 4,139 / 4,009 | 8,299 / 7,873 |
| decode with the DFlash2 drafter, general text | 186.7 | 228.1 |
| decode, no drafter | 130.9 | 156.6 |
| decode after an 8K / 128K-token context | 122.2 / 113.1 | 148.7 / 140.5 |
| decode, writing code (drafter on) | - | 298.2 |
| decode, editing a 140-line file (drafter + prompt copies) | - | 547.2 |

The upstream column has the drafter forced on (`YASAKANI_DRAFT=on`); with the default `--draft auto` upstream 0.7.1 turns
it off after the first turn on the R9700. `tools/hip/r9700_env.sh` sets `YASAKANI_DRAFT=on`.

## Quality checks every kept change passed

- Next-token probabilities, teacher-forced along five fixed texts (English, Japanese, Python, a Japanese chat, an 8K-token
  text), stay within a mean KL of 0.03 of the reference build, and the top-1 token agrees where the choice is clear.
  This branch: KL 0.017 (decode) / 0.025 (prefill) on the short texts, 0.022 / 0.017 on the long one; upstream 0.7.1
  reads 0.017 / 0.026 and 0.011 / 0.013. The prefill path uses FP8, which is where the long-text numbers moved.
- Greedy decode equals token-by-token prefill; prefill logits are bit-identical across runs.
- 30 Japanese questions: foreign words mixed into Japanese sentences may not exceed 12 (this branch: 10, upstream 0.7.1: 11).
  Qwen4 itself sometimes puts an English word into a Japanese sentence; this branch does not fix that.

## Build

Needs Linux, a ROCm 7 SDK with gfx1201 support, CMake, Ninja and Python 3.10 or newer. We built with the pip ROCm SDK:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install --pre --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/ "rocm[libraries,devel]"
pip install numpy tokenizers jinja2 tiktoken
ROCM=$(rocm-sdk path --root)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DYSKN_HIP=ON -DYSKN_WITH_QWEN4=ON \
      -DROCM_ROOT=$ROCM -DYSKN_HIP_ARCHITECTURES=gfx1201 -DCMAKE_CXX_COMPILER=$ROCM/lib/llvm/bin/clang++
cmake --build build -j --target yskn_qwen4      # -> build/bin/libyskn_qwen4.so
```

A system ROCm 7 install (`/opt/rocm`) should work the same way with `-DROCM_ROOT=/opt/rocm`, but we have not tried it.
On our machine the HIP runtime of the pip SDK crashed at start (in `hsa_init`), so we run with the ROCm 7 HIP runtime
libraries of another ROCm application put first on `LD_LIBRARY_PATH`; a system ROCm 7 install should serve the same way.

A prebuilt `libyskn_qwen4.so` for gfx1201 is attached to the GitHub release of this branch.

## Model

The model is the upstream one: [yasakani-dev/Qwen4-35B-A3B-YASAKANI](https://huggingface.co/yasakani-dev/Qwen4-35B-A3B-YASAKANI).
Download into one folder: `config.json`, `generation_config.json`, `preprocessor_config.json`, `processor_config.json`,
`tokenizer_config.json`, `tiktoken.model`, `qwen4-35b-a3b-max-quality-32gb.yskn`, `qwen4.ple8`, `q4_dflash2_q8.yskn`
(the drafter) and, for images, `qwen4_vision_q8.yskn`.

Memory: about 25 GiB of VRAM, and 19 GiB of pinned host RAM for the PLE table (32 GB of RAM or more).

## Run

```bash
. tools/hip/r9700_env.sh . ~/models/qwen4-yskn
python -m yasakani chat                                         # chat in the terminal
YASAKANI_API_KEY=choose-a-key python -m yasakani serve --host 0.0.0.0 --port 8080
```

Claude Code can use the server: `ANTHROPIC_BASE_URL=http://<host>:8080` with the key as `ANTHROPIC_API_KEY`.
The server answers one request at a time (`--parallel` is not supported for Qwen4 yet); others wait in line.

## Known limits

- Tested only on the R9700. Other RDNA 4 cards (gfx1201) may work; RDNA 3 and older will not run these kernels.
- One request at a time.

## License

Apache License 2.0, like upstream (see `LICENSE`). The files this branch changes are listed by
`git diff v0.7.1 r9700-qwen4-071 --stat`; the RDNA 4 paths are marked with `YSKN_HIP_RDNA4`.
