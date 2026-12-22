#!/bin/sh
#$ -V
#$ -N experiments
#$ -cwd
#$ -l h_rss=128G
#$ -l h_rt=48:00:00

cp ../build/bin/experiments .
ALGORITHM="standard" LOGFILE="../../results_${ALGORITHM}.csv" EPS="1e-6"
while IFS=, read -r COREFILE TIMEFILE STOCHFILE NOTE EXPECTED SUBLB
do
        ./experiments $ALGORITHM $EPS $LOGFILE $COREFILE $STOCHFILE $TIMEFILE $NOTE $SUBLB
done < tests.csv
