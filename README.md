# Feedback-Guided DNN-Based Controller Fusion for Robust Fixed-Parameter Active Noise Control

This repository is the official inference release for
*Feedback-Guided DNN-Based Controller Fusion for Robust Fixed-Parameter Active
Noise Control*.

Fixed-parameter ANC controllers avoid the instability and convergence issues of
online adaptation, but can lose effectiveness when noise characteristics or
acoustic paths change. The proposed feedback-guided controller fusion framework
combines a causal **Feedforward WaveNet** branch with a feedback-guided
mixture-of-experts branch. A **Gating Network** uses the reference signal,
controller output, and previous error signal to fuse multiple pre-trained
**Filter Experts** according to the current acoustic condition.

The system is fully causal and supports sample-by-sample streaming inference.
Its mixed 2,048-tap FIR controller is built progressively across sampling
points, avoiding a large block-boundary computational peak. This repository
includes the released final-model archive, an offline inference/evaluation
script, result figures, and the minimal streaming deployment implementation.

Evaluation audio and generated inference output are excluded. See
[DATASET.md](DATASET.md) for the data layout and [ckpt/README.md](ckpt/README.md)
for the released checkpoint layout.

> **Dataset availability.** The reported results use the official CCF competition
> dataset. It is not redistributed with this repository. Please wait for the
> official public dataset release, and obtain and use the data only under the
> competition organizer's published terms and rules. Official competition
> resources and announcements are available at
> [CCF2026ANC/CCF_DEEPANC_2026](https://github.com/CCF2026ANC/CCF_DEEPANC_2026).

## Repository layout

```text
ckpt/           Released complete-model archive
model/          Minimal architecture needed to load the complete checkpoint
inference_config.yaml  Inference-only model and evaluation configuration
infer.py        Offline full-model evaluation, PSD figures, and metric CSV export
streaming/      Released causal deployment model and public entry point
assets/figures/ Published frequency-domain result figures
```

## Setup

Use Python 3.10+:

```bash
python -m pip install -r requirements.txt
```

After the official release, place the obtained dataset at
`data/CCF_dataset/`, as described in `DATASET.md`. Run all commands from the
repository root.

## Offline inference

Run the released complete model over the deterministic seen/unseen acoustic-path
segments:

```bash
python infer.py \
  --dataset-dir data/CCF_dataset \
  --output-dir exp/infer_full_model
```

This produces one PSD figure per segment in `spectra/`, detailed segment
metrics in `segment_metrics.csv`, and Seen/Unseen/all averages in
`average_metrics.csv`.

`infer.py` directly loads `ckpt/full_model_final.tar`. The inference-only
`model/` package and `inference_config.yaml` supply the architecture required
to import that complete checkpoint; both are used only for inference.

## Frequency-domain results

The released checkpoints and the results reported below use the **`path9,10`**
split: acoustic paths 9 and 10 are held out for evaluation. The 20 PSD figures
in this primary result set cover the eight seen paths and the two held-out
paths. Each figure compares the primary noise with the ANC residuals; the
panels separately compare the baseline with the Feedforward WaveNet branch, or
the WaveNet branch with the feedback-guided Filter Experts mixture.

The labels “unseen path 1” and “unseen path 2” inside the `path9,10` figures
refer to the first and second held-out evaluation paths (i.e., paths 9 and 10,
respectively).

<details open>
<summary><strong>Seen paths: Baseline and Feedforward-only</strong></summary>

<img src="assets/figures/path9,10/combined_seen_paths_baseline_feedforward_path_1_freq.png" width="49%" alt="Seen path 1: baseline and Feedforward-only">
<img src="assets/figures/path9,10/combined_seen_paths_baseline_feedforward_path_2_freq.png" width="49%" alt="Seen path 2: baseline and Feedforward-only">
<img src="assets/figures/path9,10/combined_seen_paths_baseline_feedforward_path_3_freq.png" width="49%" alt="Seen path 3: baseline and Feedforward-only">
<img src="assets/figures/path9,10/combined_seen_paths_baseline_feedforward_path_4_freq.png" width="49%" alt="Seen path 4: baseline and Feedforward-only">
<img src="assets/figures/path9,10/combined_seen_paths_baseline_feedforward_path_5_freq.png" width="49%" alt="Seen path 5: baseline and Feedforward-only">
<img src="assets/figures/path9,10/combined_seen_paths_baseline_feedforward_path_6_freq.png" width="49%" alt="Seen path 6: baseline and Feedforward-only">
<img src="assets/figures/path9,10/combined_seen_paths_baseline_feedforward_path_7_freq.png" width="49%" alt="Seen path 7: baseline and Feedforward-only">
<img src="assets/figures/path9,10/combined_seen_paths_baseline_feedforward_path_8_freq.png" width="49%" alt="Seen path 8: baseline and Feedforward-only">

</details>

<details open>
<summary><strong>Seen paths: WaveNet and Filter Experts mixture</strong></summary>

<img src="assets/figures/path9,10/combined_seen_paths_wavenet_moe_path_1_freq.png" width="49%" alt="Seen path 1: WaveNet and Filter Experts mixture">
<img src="assets/figures/path9,10/combined_seen_paths_wavenet_moe_path_2_freq.png" width="49%" alt="Seen path 2: WaveNet and Filter Experts mixture">
<img src="assets/figures/path9,10/combined_seen_paths_wavenet_moe_path_3_freq.png" width="49%" alt="Seen path 3: WaveNet and Filter Experts mixture">
<img src="assets/figures/path9,10/combined_seen_paths_wavenet_moe_path_4_freq.png" width="49%" alt="Seen path 4: WaveNet and Filter Experts mixture">
<img src="assets/figures/path9,10/combined_seen_paths_wavenet_moe_path_5_freq.png" width="49%" alt="Seen path 5: WaveNet and Filter Experts mixture">
<img src="assets/figures/path9,10/combined_seen_paths_wavenet_moe_path_6_freq.png" width="49%" alt="Seen path 6: WaveNet and Filter Experts mixture">
<img src="assets/figures/path9,10/combined_seen_paths_wavenet_moe_path_7_freq.png" width="49%" alt="Seen path 7: WaveNet and Filter Experts mixture">
<img src="assets/figures/path9,10/combined_seen_paths_wavenet_moe_path_8_freq.png" width="49%" alt="Seen path 8: WaveNet and Filter Experts mixture">

</details>

<details open>
<summary><strong>Unseen paths: Baseline and Feedforward-only</strong></summary>

<img src="assets/figures/path9,10/combined_unseen_paths_baseline_feedforward_path_1_freq.png" width="49%" alt="Unseen path 9: baseline and Feedforward-only">
<img src="assets/figures/path9,10/combined_unseen_paths_baseline_feedforward_path_2_freq.png" width="49%" alt="Unseen path 10: baseline and Feedforward-only">

</details>

<details open>
<summary><strong>Unseen paths: WaveNet and Filter Experts mixture</strong></summary>

<img src="assets/figures/path9,10/combined_unseen_paths_wavenet_moe_path_1_freq.png" width="49%" alt="Unseen path 9: WaveNet and Filter Experts mixture">
<img src="assets/figures/path9,10/combined_unseen_paths_wavenet_moe_path_2_freq.png" width="49%" alt="Unseen path 10: WaveNet and Filter Experts mixture">

</details>

### Additional data-split results

For completeness, the following eight figures show results from two additional
held-out path splits: **`path3,6`** and **`path1,10`**. These are supplementary
evaluation results only; the released checkpoints and the model-related files
in this repository correspond to the primary **`path9,10`** split above.

<details open>
<summary><strong>Held-out paths 3 and 6</strong></summary>

<img src="assets/figures/path3,6/combined_unseen_paths_baseline_feedforward_path_1_freq.png" width="49%" alt="Held-out path 3: baseline and Feedforward-only">
<img src="assets/figures/path3,6/combined_unseen_paths_baseline_feedforward_path_2_freq.png" width="49%" alt="Held-out path 6: baseline and Feedforward-only">
<img src="assets/figures/path3,6/combined_unseen_paths_wavenet_moe_path_1_freq.png" width="49%" alt="Held-out path 3: WaveNet and Filter Experts mixture">
<img src="assets/figures/path3,6/combined_unseen_paths_wavenet_moe_path_2_freq.png" width="49%" alt="Held-out path 6: WaveNet and Filter Experts mixture">

</details>

<details open>
<summary><strong>Held-out paths 1 and 10</strong></summary>

<img src="assets/figures/path1,10/combined_unseen_paths_baseline_feedforward_path_1_freq.png" width="49%" alt="Held-out path 1: baseline and Feedforward-only">
<img src="assets/figures/path1,10/combined_unseen_paths_baseline_feedforward_path_2_freq.png" width="49%" alt="Held-out path 10: baseline and Feedforward-only">
<img src="assets/figures/path1,10/combined_unseen_paths_wavenet_moe_path_1_freq.png" width="49%" alt="Held-out path 1: WaveNet and Filter Experts mixture">
<img src="assets/figures/path1,10/combined_unseen_paths_wavenet_moe_path_2_freq.png" width="49%" alt="Held-out path 10: WaveNet and Filter Experts mixture">

</details>

## Streaming deployment

`streaming/model/full_model_streaming.pth` is the already-exported,
inference-only streaming weight file. The public entry point is
`streaming.infer:create_model`:

```python
from streaming.infer import create_model

model = create_model(device="cpu")
model.reset()
controller_output = model.process_sample(reference, previous_error)
```

It is strictly causal and processes one sample at a time. The mixed 2,048-tap
FIR kernel is built one coefficient per sample, avoiding a block-boundary peak
in computation.

The streaming checkpoint is intentionally a separate deployment export. It is
used through `streaming.infer:create_model`, whereas `infer.py` uses the
complete checkpoint in `ckpt/` for offline evaluation.

## License

This project is released under the [MIT License](LICENSE).

## Rebuttal

### Additional baseline comparison

Table 1 with one additional row for the DNN baseline retrained with our
frequency-aware ANC loss. All values are in dB. The score is `S = NR − RB`.

<table>
<thead>
<tr><th rowspan="2">Method</th><th colspan="4">Seen paths</th><th colspan="4">Unseen paths</th></tr>
<tr><th>NR ↑</th><th>RB ↓</th><th>NMSE ↓</th><th>S ↑</th><th>NR ↑</th><th>RB ↓</th><th>NMSE ↓</th><th>S ↑</th></tr>
</thead>
<tbody>
<tr><td>Baseline</td><td align="right">6.47</td><td align="right">14.45</td><td align="right">-11.46</td><td align="right">-7.98</td><td align="right">3.76</td><td align="right">11.44</td><td align="right">-7.69</td><td align="right">-7.68</td></tr>
<tr><td><strong>Baseline (frequency-aware loss)</strong></td><td align="right">13.22</td><td align="right">1.70</td><td align="right">-14.26</td><td align="right">11.51</td><td align="right">6.79</td><td align="right"><strong>1.78</strong></td><td align="right">-8.66</td><td align="right">5.01</td></tr>
<tr><td>WaveNet</td><td align="right">14.06</td><td align="right"><strong>1.39</strong></td><td align="right">-13.31</td><td align="right">12.67</td><td align="right">7.16</td><td align="right"><strong>1.78</strong></td><td align="right">-8.45</td><td align="right">5.38</td></tr>
<tr><td>MoE branch</td><td align="right"><strong>28.03</strong></td><td align="right">2.06</td><td align="right"><strong>-14.84</strong></td><td align="right"><strong>25.97</strong></td><td align="right">9.39</td><td align="right">10.76</td><td align="right">-5.72</td><td align="right">-1.37</td></tr>
<tr><td>Feedforward-only</td><td align="right">12.41</td><td align="right">3.84</td><td align="right">-10.67</td><td align="right">8.58</td><td align="right">8.93</td><td align="right">3.10</td><td align="right">-8.27</td><td align="right">5.82</td></tr>
<tr><td>Proposed model</td><td align="right">19.53</td><td align="right">2.10</td><td align="right">-14.54</td><td align="right">17.44</td><td align="right"><strong>14.57</strong></td><td align="right">6.47</td><td align="right"><strong>-10.76</strong></td><td align="right"><strong>8.10</strong></td></tr>
</tbody>
</table>

### Closed-loop step disturbance analysis

We used the first 5 s of the Table 1 clips for held-out paths 9 and 10 at
48 kHz. The reference recording (`NOISE/车载.wav`) starts at 20 s and 25 s,
respectively. Each clip uses its corresponding primary disturbance and
measured secondary path. With the reference fixed, we added a one-second
step at the simulated error microphone at the start of a gating frame.
The step amplitude was twice the pre-step disturbance RMS.

Blue and red show the residual levels without and with the step, relative to
the pre-step disturbance RMS. After step removal, the 20 ms RMS difference
between paired residuals fell below 5% of its peak and stayed there.
Recovery took 292 ms on path 9 and 406 ms on path 10.

**Full 5 s** (20 ms RMS for display).

![Five-second step disturbance responses for held-out paths 9 and 10](assets/figures/rebuttal/closed_loop_step_response.png)

**2.5–3.5 s zoom** (12 ms RMS for display).

![Zoomed residual levels around step removal for held-out paths 9 and 10](assets/figures/rebuttal/closed_loop_step_response_zoom.png)
