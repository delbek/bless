#!/bin/bash
#SBATCH -J shortest
#SBATCH --account=proj13
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=kolyoz-cuda
#SBATCH --exclude=kolyoz19
#SBATCH -C H200
#SBATCH --gres=gpu:1
#SBATCH --time=0-00:10:00
#SBATCH --output=res/shortest-%j.out
#SBATCH --error=res/shortest-%j.err
#SBATCH --export=NONE

hostname

module purge
unset SLURM_EXPORT_ENV

source /etc/profile.d/modules.sh
module use /arf/sw/modulefiles

module load comp/cmake/3.31.1
module load comp/gcc/12.3.0
module load lib/cuda/13.0
module load lib/openmpi/4.1.6

repo_directory="/arf/home/delbek/shortest/"

export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-16}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
NJOBS=${SLURM_CPUS_PER_TASK:-16}

mkdir -p ${repo_directory}build
cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -B build
cd ${repo_directory}build
make
cd ..

./build/shortest
#mpirun --mca btl ^openib -np 20 ./build/shortest -d /arf/scratch/delbek/ -g com-LiveJournal -j 1 -w 65536 -k Closeness
#srun valgrind --tool=memcheck --leak-check=no --show-leak-kinds=none --track-origins=no --read-var-info=yes --num-callers=50 --error-limit=no ./build/shortest -d /arf/scratch/delbek/414/ -g citation_network -j 1 -w 65536 -k WCC
#srun ncu --config-file off --export /arf/home/delbek/profiler_reports/profile%i.ncu-rep --force-overwrite --section ComputeWorkloadAnalysis --section InstructionStats --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Chart --section MemoryWorkloadAnalysis_Tables --section Occupancy --section PmSampling --section PmSampling_WarpStates --section SchedulerStats --section SourceCounters --section SpeedOfLight --section SpeedOfLight_HierarchicalDoubleRooflineChart --section SpeedOfLight_HierarchicalHalfRooflineChart --section SpeedOfLight_HierarchicalSingleRooflineChart --section SpeedOfLight_HierarchicalTensorRooflineChart --section SpeedOfLight_RooflineChart --section WarpStateStats --section WorkloadDistribution --import-source yes --source-folder /arf/home/delbek/shortest/ /arf/home/delbek/shortest/build/shortest
#srun compute-sanitizer --tool memcheck --launch-timeout 10000000 ./build/shortest -d /arf/scratch/delbek/414/ -g citation_network -j 1 -w 65536 -k WCC
