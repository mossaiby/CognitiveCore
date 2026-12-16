# Excess oracle (sensing) calls per passed Tier-2 solvable episode, M5A 184-instance evaluation.
# Data: ExcessOracles.csv, written by paper/scripts/export_results.py from results/m5a_scaled_eval.json
# Run from this folder:  gnuplot ExcessOracles.plt   /   gnuplot -e "fmt='pdf'" ExcessOracles.plt
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 4.87in,2.2in", fmt)
set output "ExcessOracles." . fmt
set encoding utf8
set minussign

#set grid
#set logscale y

set ylabel "mean excess oracle calls"
set yr [0:4.5]
set xr [-0.6:3.6]
set datafile separator ","
set datafile columnheaders
set style data histograms
set style histogram clustered gap 1.5
set style fill solid 1.0 border -1
set boxwidth 0.9
set xtics nomirror scale 0 noenhanced
set ytics nomirror
set key left top

plot "ExcessOracles.csv" using 2:xtic(1) title "FD-K0 (LAMA-first)" lc rgb "#1f4e9e",\
     ""                  using 3        title "FD-K0 (GBFS-FF)"    lc rgb "#8a8a8a",\
     ""                  using 4        title "MinFeat_L6, 5k nodes" noenhanced lc rgb "#c0282d"
