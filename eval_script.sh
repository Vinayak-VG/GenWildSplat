# Change this to your CUDA install.
export CUDA_HOME=/opt/common/cuda/cuda-12.4.1
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
# Use the conda GCC for gsplat's JIT build when it is installed (see README).
if [ -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" ]; then
  export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
  export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
fi

# All paths are relative to the repo root. Run this script from there.
DATA_DIR="examples/Oidor_Chapel"
OUTPUT_PATH="eval_outputs/Oidor_Chapel"
CKPT_PATH="checkpoint/model.safetensors"
SYNCFIX_CKPT="SyncFix/checkpoint"

# For rendering a video (SyncFix refinement on by default, reference-based).
# Add --no_refine to skip refinement, or --no_ref for reference-free refinement.
python3 -W ignore src/eval_nvs_video.py \
  --data_dir "$DATA_DIR" \
  --output_path "$OUTPUT_PATH" \
  --ckpt_path "$CKPT_PATH" \
  --syncfix_ckpt "$SYNCFIX_CKPT"

# For rendering target views (SyncFix refinement on by default).
# Add --no_refine to skip refinement.
python3 -W ignore src/eval_nvs_tgt.py \
  --data_dir "$DATA_DIR" \
  --output_path "$OUTPUT_PATH" \
  --ckpt_path "$CKPT_PATH" \
  --syncfix_ckpt "$SYNCFIX_CKPT"
