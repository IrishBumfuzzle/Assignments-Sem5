#!/bin/bash
#SBATCH --job-name=a3-p1
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode066,gnode077
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home2/ojas.k/ANLP_a3/logs/p1-%x-%j.log
set -euo pipefail
source /home2/ojas.k/ANLP_a3/scripts/part1/cluster/env.sh
echo "[p1] args: $*"
time python -m src.part1.train --skip-existing "$@"
