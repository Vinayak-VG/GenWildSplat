# Change this to your CUDA install.
export CUDA_HOME=/opt/common/cuda/cuda-12.1.1
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

python src/main.py +experiment=dl3dv checkpointing.every_n_train_steps=2500 trainer.val_check_interval=500 dataset.dl3dv.use_final_model=true model.encoder.segmentation_mode=None model.encoder.occlusion_start_step=10000 train.occlusion_start_step=10000 trainer.max_steps=50000 trainer.num_nodes=1 train.use_occlusions_masks=true dataset.dl3dv.view_sampler.min_gap_multiplier=5 dataset.dl3dv.view_sampler.max_gap_multiplier=20 model.encoder.use_occlusions_masks=true model.encoder.use_depth_cam_from_distill=true model.encoder.sh_transform_arch=huge_mlp model.encoder.data_appearance=true model.encoder.train_latent_model=true model.encoder.voxel_size=0.005 hydra.run.dir=outputs/genwildsplat/ dataset.dl3dv.roots=[DL3DV-10K/DL3DV-10K-DiffRendAll] 
