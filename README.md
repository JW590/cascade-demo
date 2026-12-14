# CASCADE simulator explorer

[Open the demo](https://jw590.github.io/cascade-demo/) to follow one GPT-OSS-120B
decode step through 36 layers with BF16 weights, batch 1 and 50,000 past tokens.

- [4×4 · TP4 / PP4](https://jw590.github.io/cascade-demo/?array=4x4) shows the
  16-chiplet layout and its four pipeline stages.
- [6×6 · TP9 / PP4](https://jw590.github.io/cascade-demo/?array=6x6&step=1)
  uses nine 2×2 rings. In **Operators**, select stage 4, layer 36, then
  **Forward logits to output port** to see the transfer from C18 to C12.
  Open **Simulation** to inspect its schedule.
- [Results](https://jw590.github.io/cascade-demo/?step=3) compares batch sizes
  and context lengths, shows per-layer timing, and includes the three-model
  platform comparisons, ablation study and workload curves.

Timings are simulator estimates. **Full simulation trace** downloads the
selected run. To use the explorer offline, download the repository and open
`index.html` with all files in the same directory.
