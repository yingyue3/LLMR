#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --account=aip-mtaylor3
#SBATCH --mem=9G
#SBATCH --cpus-per-task=1
#SBATCH --mail-user=yingyue3@ualberta.ca
#SBATCH --mail-type=ALL
#SBATCH --job-name=button-press-v3_gpt-4_1

module load StdEnv/2023
module load python/3.10
module load mujoco/3.0.1

source /home/yingyue/scratch/metavenv/bin/activate

wandb offline

python ./run_metaworld/sac.py --env_id button-press-v3  \
        --train_num 8 --eval_num 5 --eval_freq 16_000 --max_episode_steps 500 \
        --train_max_steps 1_000_000 --seed 12345 --exp_name one-interaction- \
        --reward_path ./reward_code/button-press-v3/specific.py \
        --model_name gpt-4









