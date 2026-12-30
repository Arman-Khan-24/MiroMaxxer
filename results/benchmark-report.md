# MicroMaxxer v0.1 audit and hardware benchmark

## Verdict and hardware
The tested streaming paths work: all 13 runs read and processed exactly 136314880 bytes, terminated normally, and produced nonzero checksums consistent across workers for identical block size and passes. This is not proof of general correctness or readiness for LLM inference. Two workers show no reproducible improvement. Storage/wait time dominates these runs. Use 4 MiB blocks and one worker as the conservative measured default; retain two workers as an experimental option.

Target: Arch Linux x86_64, kernel 6.18.71-2-lts, i5-5200U (2 cores/4 threads), 4 GiB DDR3, Intel HD 5500, 1 TB HGST 5400 RPM HDD. GPU is not used by this executable.

## Archive and build
One matching ZIP found in Downloads; unzip -t passed. Extracted into previously absent ~/Projects/micromaxxer-v0.1. Original archive and bundled build preserved. Bundled executables never run. base-devel 1-2 installed; CMake available at ~/.local/bin/cmake despite no pacman cmake package. Fresh build-codex Release configured and built with -j2, GCC 16.2.1, without warnings/errors. CTest: **no tests configured**, not a passing test suite. See build.log and ctest.log. No packages installed.

## Source audit
- ARCH: dedicated producer reserves Empty slots under mutex, reads outside lock, publishes Ready under lock. Consumers claim distinct slots, process outside lock and return Empty only after processing/cache advice. Mutex publication establishes visibility for data/length/offset. No data race identified on normal ownership paths.
- Workers process independent blocks. They do not divide a single matrix operation. process_block multiplies each signed byte by a deterministic 256-element signed activation pattern, accumulates int64 sums, and XORs pass-adjusted sums. Repeated passes repeat identical dot products; this is synthetic work, not matrix multiplication or inference. Compiler optimizations may affect how much repeated work actually executes.
- pread_fully retries EINTR, handles short reads, and rejects unexpected EOF. Producer failures notify all waiters. Empty files finish; concurrent input mutation is not protected.
- Fixed startup exception hazard: previously thread creation failure could destroy joinable threads and terminate. Startup now signals failure and joins already-started threads. Consumers now stop immediately on failure rather than draining queued blocks.
- No extra user-space payload copy after pread; buffered kernel I/O still copies page-cache data into staging buffers. Atomics update once per block. notify_all and scanning slots add modest scheduling overhead.
- SEQUENTIAL and DONTNEED are advisory, return codes ignored. They neither guarantee cold-cache measurements nor bound total system page-cache use. End-to-end timer excludes buffer allocation and initial cache advice; process wall time is also recorded below.
- Payload bound is (workers+1)*block MiB, capped at 256 MiB. RSS includes runtime overhead; thread stacks have additional virtual reservations. Allocation failure before thread startup can leak the file descriptor until process exit. No external cooperative cancellation or recovery from blocked I/O; signals use default process termination. Startup failure handling is inspected but not fault-injected.
- Checksum XOR is order-independent but collision-prone and block-size-dependent. It is not a robust integrity proof. Arithmetic fits int64 with the admitted block sizes/pass count.
- DEAD/DUPE/OVER: no architecture rewrite warranted; minor unused includes left untouched.

## Modifications
src/main.cpp: correct usage buffer count, exception-safe thread startup, immediate consumer exit on failure. scripts/make-test-file.sh: replace zero input and check-then-write race with Python exclusive creation, seeded 1 MiB chunks, exact size, fsync, polarity/nonzero verification and SHA256. README documents Python dependency, seed and fresh build. All source changes are preserved in source-changes.diff against the ZIP.

## Method and correctness
130 MiB seeded input; all block sizes leave a 2 MiB final block. See input.log for seed, byte distribution and SHA256. Runs below executed sequentially; no global cache dropping or background application shutdown. Small correctness checks were performed while the runner was preparing/starting, so early measurements may have extra contention. Repeats remain noisy. /usr/bin/time absent; wait4 records per-process peak RSS and CPU seconds. Temperature is sensors package temperature before/after, not a continuous peak. Independent Python scalar reference passed for a 1 MiB + 17 byte file with 1/2/4 workers. Invalid arguments, missing/nonregular files, generator reproducibility and overwrite refusal passed; see validation.txt. No sanitizers, injected I/O faults or forced thread-creation failure tests were run.

## Full benchmark table
All rows: bytes read = bytes processed = 136314880. Throughput is synthetic MiB/s, never tokens/s. Elapsed is executable-reported (rounded); wall includes startup/allocation/cache-advice overhead.

|Run|Workers|Block MiB|Passes|Buffers MiB|Elapsed s|Wall s|MiB/s|Checksum|RSS KiB|CPU s|Temp °C before→after|
|---|---|---|---|---|---|---|---|---|---|---|---|
|1|1|4|1|8|6.34|11.254|20.51|0xd614ad|12328|0.372|61.0→47.0|
|2|2|4|1|12|6.38|6.396|20.37|0xd614ad|16560|0.420|47.0→46.0|
|3|4|4|1|20|9.97|9.983|13.04|0xd614ad|24844|0.575|46.0→46.0|
|4|1|4|4|8|5.12|5.132|25.41|0x7f67c5a4|12308|0.690|46.0→52.0|
|5|2|4|4|12|4.66|4.670|27.92|0x7f67c5a4|16316|0.811|52.0→51.0|
|6|4|4|4|20|3.37|3.396|38.54|0x7f67c5a4|24748|0.920|51.0→50.0|
|7|2|4|1|12|2.25|2.260|57.82|0xd614ad|16560|0.313|50.0→53.0|
|8|2|8|1|24|4.58|4.606|28.38|0xffffffffff0aeab5|28840|0.408|53.0→53.0|
|9|2|16|1|48|5.67|5.710|22.91|0x16071b7|53296|0.330|53.0→60.0|
|10|1|4|1|8|13.61|13.633|9.55|0xd614ad|12388|0.317|60.0→59.0|
|11|2|4|1|12|15.28|17.062|8.51|0xd614ad|16416|0.372|59.0→53.0|
|12|1|4|1|8|5.99|17.687|21.70|0xd614ad|12324|0.349|53.0→48.0|
|13|2|4|1|12|4.19|4.458|31.00|0xd614ad|16392|0.390|48.0→53.0|

## Scaling and bottlenecks
Initial 1-pass 2-worker speedup: 0.994x; efficiency 49.7%.

Initial 1-pass 4-worker speedup: 0.636x; efficiency 15.9%.

Initial 4-pass 2-worker speedup: 1.099x; efficiency 54.9%.

Initial 4-pass 4-worker speedup: 1.519x; efficiency 38.0%.

1 workers, increasing passes 1→4: 20.51→25.41 MiB/s (+23.9%). Counterintuitive increases reflect uncontrolled I/O/cache/load variability; they are not compute improvements.

2 workers, increasing passes 1→4: 20.37→27.92 MiB/s (+37.1%). Counterintuitive increases reflect uncontrolled I/O/cache/load variability; they are not compute improvements.

4 workers, increasing passes 1→4: 13.04→38.54 MiB/s (+195.6%). Counterintuitive increases reflect uncontrolled I/O/cache/load variability; they are not compute improvements.

1-worker baseline throughput samples: [20.51, 9.55, 21.7]; median 20.51 MiB/s.

2-worker baseline throughput samples: [20.37, 57.82, 8.51, 31.0]; median 25.69 MiB/s.

Staging sweep (2 workers): 4/8/16 MiB gives 57.82/28.38/22.91 MiB/s; changes versus that 4 MiB sample are -50.9%/-60.4%. Only one sample per larger size: no causal buffer-size conclusion. All configurations spend far less CPU time than elapsed time, consistent with I/O/wait limitation rather than CPU saturation. Cannot separate HDD service, competing I/O, cache state and scheduling without tracing. HDD speeds from earlier fio tests are not directly comparable.

## Memory and thermals
Peak RSS: 12308–53296 KiB (~12.0–52.0 MiB). Two-worker 4 MiB runs: 16316–16560 KiB (~15.9–16.2 MiB), with 12 MiB payload. Memory remains bounded by configuration rather than file length. System page cache is not included in process RSS. Temperature endpoints span 46–61°C; no continuous peak or throttling measurements, so no thermal-throttling claim.

## Next work and limitations
Keep 4 MiB blocks, one worker until controlled repeats justify two. Add automated scalar-reference tests, fault injection, RAII descriptor lifetime and cooperative cancellation. Add read/compute/wait timing and cache-advice diagnostics before tuning. Repeat on a quiet machine in randomized order. Then implement a tiny validated tensor reader and real quantized matrix operation with trusted-reference outputs, under an explicit memory budget. No model downloads, training, GPU acceleration or real inference performed. Raw per-run logs and measurements.json are retained. Only the generated 130 MiB input was deleted after successful validation; see cleanup.txt.
