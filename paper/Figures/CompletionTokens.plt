# Completion tokens of every LLM call on TEST d=3 (qwen4:35b-a3b, menu protocol), sorted per run.
# Data: Completion-*.csv, written by paper/scripts/export_results.py from the per-call logs in
# results/m4_llm_showdown.json, results/m5c_markovian_35b.json and results/m5c_maxtok28k_35b.json.
# Run from this folder:  gnuplot CompletionTokens.plt   /   gnuplot -e "fmt='pdf'" CompletionTokens.plt
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 4.87in,2.4in", fmt)
set output "CompletionTokens." . fmt
set encoding utf8
set minussign

#set grid
#set logscale y

set xlabel "fraction of calls"
set ylabel "completion tokens per call"
set xr [0:1]
set yr [0:34000]
set ytics 0,5000,30000 nomirror
set format y "%.0f"
set xtics nomirror
set datafile separator ","
set datafile columnheaders
set key at graph 0.97, graph 0.30 right bottom

set arrow from 0,32768 to 1,32768 nohead lw 1 dt (4,4) lc rgb "#8a8a8a"
set label "context window (32,768 tokens)" at 0.98,31400 right font ",8"

plot "Completion-chat16k.csv"  using 1:2 title "chat, cap 16,384"      w steps lw 2 dt 1 lc "black",\
     "Completion-markov16k.csv" using 1:2 title "Markovian, cap 16,384" w steps lw 2 dt 1 lc "blue",\
     "Completion-chat28k.csv"  using 1:2 title "chat, cap 28,000"      w steps lw 2 dt 1            lc "red"
