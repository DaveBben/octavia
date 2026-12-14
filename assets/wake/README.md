# octavia.onnx

The openWakeWord 0.4.0 model `WakeDetector` loads, run at a threshold of 0.5.
Retrained 2026-12-13 so it hears the name mid-sentence and last, not only first; the owner accepted it on 2026-12-14 (#3, §7 risks).

How it was made:

* Piper `libritts_r` voice, 704 training speakers, "Octavia" first, middle and last in carrier sentences.
* Our own training loop on openWakeWord's dnn head, negatives weighted ×1000, 20k steps, seed 0.
* Spike scratch, not kept in the repo: `/private/tmp/spikes/octavia-wake-retrain2/`, run `c_L128_w1000_s0`.

Results at 0.5, against the provisional model it replaced (#12):

| | This model | Old model |
|---|---|---|
| Held-out synthetic recall, name first / middle / last | 87 / 82 / 89 of 100 | 83 / 15 / 42 |
| False hits in 3.19 h of public-domain TV | 4 | 0 |

Real voices at 15 ft and household TV are proven only in the week of use.
