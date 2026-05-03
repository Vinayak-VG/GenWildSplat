python inference.py \
  --input_image /fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_tgt/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Old_Synagogue_in_Tarnów/006/pred \
  --ref_image /fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Old_Synagogue_in_Tarnów/x \
  --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
  --output_dir output \
  --n_per_pass 3 \
  --ref_size 5

# python inference_video.py \
#   --input_image /fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/National_Diet_Building_/interpolate \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir output_ref6/National_Diet_Building/ \
#   --n_per_pass 5 \
#   --ref_image  /fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/National_Diet_Building/images \
#   --ref_size   6 \
#   --video 

# python inference_video.py \
#   --input_image /fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/National_Theatre_of_Costa_Rica_right/interpolate \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir output_ref6/National_Theatre_of_Costa_Rica_right/ \
#   --n_per_pass 5 \
#   --ref_image  /fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/National_Theatre_of_Costa_Rica_right/images \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Oidor_Chapel_(Alcalá_de_Henares)/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Oidor_Chapel_(Alcalá_de_Henares)/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Oidor_Chapel_(Alcalá_de_Henares)/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Old_Hunstanton_Lighthouse/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Old_Hunstanton_Lighthouse/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Old_Hunstanton_Lighthouse/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Old_Synagogue_in_Tarnów/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Old_Synagogue_in_Tarnów/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Old_Synagogue_in_Tarnów/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Olisov_Palace/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Olisov_Palace/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Olisov_Palace/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Opera_Theater_(Chelyabinsk)/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Opera_Theater_(Chelyabinsk)/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Opera_Theater_(Chelyabinsk)/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Osgoode_Hall/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Osgoode_Hall/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Osgoode_Hall/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Our_Lady_of_Sorrows_church_in_Rybnik_above_ground/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Our_Lady_of_Sorrows_church_in_Rybnik_above_ground/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Our_Lady_of_Sorrows_church_in_Rybnik_above_ground/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Palace_of_the_Banca_Commerciale_Italiana_(Milan)/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Palace_of_the_Banca_Commerciale_Italiana_(Milan)/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Palace_of_the_Banca_Commerciale_Italiana_(Milan)/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Palacio_de_la_Casa_de_la_Comunidad_de_Teruel/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Palacio_de_la_Casa_de_la_Comunidad_de_Teruel/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Palacio_de_la_Casa_de_la_Comunidad_de_Teruel/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Palacio_de_Viana_(Córdoba)/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Palacio_de_Viana_(Córdoba)/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Palacio_de_Viana_(Córdoba)/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Palacio_Ducal_Lerma/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Palacio_Ducal_Lerma/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Palacio_Ducal_Lerma/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/outputs/inference_best_videos/DL3DV-allscene-Orig-HugeMLP-Start-1sceneweights-1GPU/Palacio_Episcopal_de_Málaga/interpolate" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "output_ref6/Palacio_Episcopal_de_Málaga/" \
#   --n_per_pass 5 \
#   --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/test_final/phototourism/phototourism/Palacio_Episcopal_de_Málaga/images" \
#   --ref_size   6 \
#   --video

# python inference_video.py \
#   --input_image "/fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/test_data" \
#   --model_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/checkpoint \
#   --output_dir "/fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/output/test_output_noref_paper" \
#   --n_per_pass 1 \
  # --ref_image  "/fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/image156.png" \
  # --ref_size   1 \

# python deflicker.py \
#   --input_dir /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/output_noref/Old_Synagogue_in_Tarnów \
#   --output_dir /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/output_noref/Old_Synagogue_in_Tarnów_deflickered \

python deflicker.py \
  --input_dir  /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/output_ref6/Old_Synagogue_in_Tarnów \
  --output_dir /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/output_ref6/Old_Synagogue_in_Tarnów_deflickered \
  --video_path /fs/vulcan-scratch/vinayakg/AnySplat/SyncFix/output_ref6/Old_Synagogue_in_Tarnów_deflickered/output.mp4 \
  --alpha 0.95 \
  --fps 10