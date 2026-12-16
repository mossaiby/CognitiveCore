# Tier-2 solvable success rate of three relational network variants (Rollout+Fallback, 5k nodes).
# Data: OodTransfer.csv, written by paper/scripts/export_results.py from results/m3a_audit.json
# and results/m3b_lockin_macros.json. Error bars: one standard deviation over seeds.
# Run from this folder:  gnuplot OodTransfer.plt   /   gnuplot -e "fmt='pdf'" OodTransfer.plt
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 4.87in,2.2in", fmt)
set output "OodTransfer." . fmt
set encoding utf8
set minussign

#set grid

set ylabel "Tier-2 solvable instances solved [%]"
set yr [0:119]
set xr [-0.6:2.6]
set ytics 0,20,100 nomirror
set datafile separator ","
set datafile columnheaders
set style data histograms
set style histogram errorbars gap 1.5 lw 1
set style fill solid 1.0 border -1
set boxwidth 0.9
set bars front
set xtics nomirror scale 0 noenhanced
set key left top maxrows 1 width 1

plot "OodTransfer.csv" using 2:3:xtic(1) title "TEST d=3" lc rgb "#8a8a8a",\
     ""                using 4:5        title "TEST d=4" lc rgb "#1f4e9e",\
     ""                using 6:7        title "ALIEN"    lc rgb "#c0282d"
