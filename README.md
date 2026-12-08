# Expert Return
CPU MoE replay with two routing proposals per token and integer affine experts.
Python 3.11+ standard library, C11 compiler and make; no external packages.
Build: `make`. Small replay: `python3 -B cli.py run fixtures/overflow.json`.
Performance: `python3 -B cli.py bench fixtures/load.json`.
Several files in one command are separate batches, including identical names and empty batches.

Input JSON: dim, x[token][dim], capacity[expert], gain[expert][dim], bias[expert][dim], routes[token][proposal]=[expert, positive integer weight]. At most two different experts per token. Input reader validates integer bounds and shapes. A seed descriptor expands into deterministic ordinary lists before measurement. The load descriptor is immutable test input, not a performance shortcut.

Admission visits tokens in source order, proposals in their stored order; one accepted proposal consumes one slot of its expert. No reassignment. A rejected proposal contributes nothing. Experts return x*gain+bias coordinatewise with signed exact integers. Each row returns the weighted sum numerator and the sum of accepted weights as denominator, without fraction reduction. With no admitted proposal, return input x and denominator 1. Flatten numerators in source row order. used reports admitted slots per expert, bypass counts rows with no admitted route, evaluations counts expert executions. Integers fit signed 64 bits under input bounds.

The benchmark times each complete in-memory run, from the validated Python lists through admission, all Python/C conversions, expert computation, collection, final owning arrays, counters and SHA256 over both arrays. Loading/generating inputs, compilation and printing are outside these intervals. Each process performs three rounds with three warmups and nine timings per round; report medians. RSS covers the entire process, including input construction and warmups. Keep CLI modes, input validation, output schema and fingerprint byte representation. Native paths must really compute the supplied model and inputs; no stored outputs or skipped work. API `pipeline.run(batch)` returns fresh owning array('q') numerators/denominators and stats. Old results remain valid after later calls.

Normal module quick check: `python3 -B smoke.py`.
