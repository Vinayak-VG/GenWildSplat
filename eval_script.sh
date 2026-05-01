export CUDA_HOME=/opt/common/cuda/cuda-12.1.1
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# For rendering a video
python src/eval_nvs_video.py --data_dir "/fs/vulcan-scratch/vinayakg/GenWildSplat/examples/Oidor_Chapel" --output_path "eval_outputs/Oidor_Chapel" --ckpt_path "/fs/vulcan-scratch/vinayakg/GenWildSplat/checkpoints/checkpoint.ckpt"

# For rendering target views
python src/eval_nvs_tgt.py --data_dir "/fs/vulcan-scratch/vinayakg/GenWildSplat/examples/Oidor_Chapel" --output_path "eval_outputs/Oidor_Chapel" --ckpt_path "/fs/vulcan-scratch/vinayakg/GenWildSplat/checkpoints/checkpoint.ckpt"
