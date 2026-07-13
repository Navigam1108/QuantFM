# H100 setup and next-work report

## Current state

The local RTX 4050 implementation slice is working and CUDA-verified. The attempted Lightning SSH connection reached `ssh.lightning.ai` but was rejected with `Permission denied (publickey)` before a remote shell was created. A fresh instance must provide an SSH command that accepts the configured Lightning key or identify a different key.

No H100 work is blocked by compute alone. The next code milestones are point-in-time provider/universe ingestion, a full event-driven execution ledger, optional GBDT/TabFM parity tests, and persisted experiment tracking. The H100 should be used first to validate TabFM GPU behaviour and measure its realistic context/latency profile—not to run an unbounded model sweep.

## Before connecting

1. Obtain a new Lightning SSH command and verify it with a read-only command:

   ```powershell
   ssh -i $HOME\.ssh\lightning_rsa <new-ssh-user>@ssh.lightning.ai "hostname; nvidia-smi -L; python3 --version"
   ```

2. Package the code only—never `.venv`, raw data, credentials, runs, or model weights:

   ```powershell
   .\scripts\package_for_h100.ps1
   ```

   This writes `artifacts/quantlab-h100-source.zip` and prints its SHA-256.

3. Transfer, extract, and bootstrap. Replace `REMOTE` with the fresh SSH destination.

   ```powershell
   $REMOTE = "<new-ssh-user>@ssh.lightning.ai"
   scp .\artifacts\quantlab-h100-source.zip "${REMOTE}:~/quantlab-h100-source.zip"
   ssh $REMOTE "mkdir -p ~/quantlab && unzip -q ~/quantlab-h100-source.zip -d ~/quantlab && cd ~/quantlab && bash scripts/bootstrap_h100.sh"
   ```

   If `unzip` is unavailable, use `python3 -m zipfile -e ~/quantlab-h100-source.zip ~/quantlab` instead. If Python 3.12 is not named `python3.12`, set `PYTHON_BIN` on the remote command.

`bootstrap_h100.sh` creates a remote virtual environment, installs the pinned CUDA PyTorch build plus base/dev/GBDT/TabFM extras, runs the H100 preflight, tests, lint, and saves a GPU inventory plus `pip freeze` under `artifacts/`.

## First three-hour H100 run

Keep the first session short and evidence-oriented:

1. **0–15 min — verify environment.** Run the bootstrap and inspect `artifacts/h100-gpu.txt`. Stop if the preflight does not identify H100 memory and CUDA.
2. **15–30 min — validate TabFM import and GPU path.** Confirm `tabfm` imports in the remote venv, then run a tiny synthetic TabFM smoke test. Capture stdout/stderr and peak GPU memory/latency in a run artifact. Do not use the final locked period or real provider data for this check.
3. **30–60 min — run the existing CPU baseline demo and its daily vectorised backtest** as a remote parity check. It verifies archive, package, CLI, Parquet, and artifact round-trip.
4. **60–150 min — real-data preparation or one frozen pilot.** Only after a versioned local/remote data snapshot and manifest exist, run one predeclared small-context TabFM fold alongside ridge/random-forest/GBDT baselines. Preserve OOS prediction ledgers, resolved config, context cap, checkpoint revision, latency, and GPU peak memory.
5. **Last 30 min — package results back to local storage.** Do not wait for the three-hour disconnect.

The TabFM smoke command should use one H100 first. The released model is zero-shot/context inference, so scale across independent folds only after a one-GPU profile is captured; do not assume DDP improves TabFM.

## Save and retrieve artifacts

On the remote machine, save only reproducibility artifacts and generated results:

```bash
cd ~/quantlab
tar -czf ~/quantlab-results-$(date -u +%Y%m%dT%H%M%SZ).tar.gz artifacts runs
sha256sum ~/quantlab-results-*.tar.gz > ~/quantlab-results-sha256.txt
```

Copy them back before the session expires:

```powershell
New-Item -ItemType Directory -Force .\artifacts\h100 | Out-Null
scp "${REMOTE}:~/quantlab-results-*.tar.gz" .\artifacts\h100\
scp "${REMOTE}:~/quantlab-results-sha256.txt" .\artifacts\h100\
```

Required result files are: resolved config/run manifest, `oos_predictions.parquet`, metric JSON, signal/target-weight/daily-backtest ledgers where produced, TabFM context/latency/GPU measurements, `h100-pip-freeze.txt`, `h100-gpu.txt`, and stdout/stderr logs. Do not copy the virtual environment or Hugging Face model cache; they are reproducible cache, not research evidence.

## Size budget

| Item | Current or expected size | Keep/copy? |
| --- | ---: | --- |
| Source archive | Current code/docs, excluding caches/data: roughly 0.2–0.4 MiB | Yes |
| Local CUDA `.venv` | Measured locally: ~3.33 GiB before TabFM/GBDT extras | No |
| Remote environment with PyTorch + TabFM/GBDT | Plan for 4–8 GiB; measure with `du -sh .venv` | No |
| TabFM/Hugging Face cache | Model-version dependent; measure with `du -sh ~/.cache/huggingface` | No, record revision only |
| Run manifests, metrics, logs | Usually below 10 MiB per run | Yes |
| OOS prediction ledger | Usually tens of MiB for a pilot; can reach 0.3–1 GiB for tens of millions of panel rows | Yes |
| 80-feature daily panel | Roughly 3–10 GiB compressed for ~20m rows; provider/data-type dependent | Keep in durable data storage, not an ephemeral H100 disk |

The packaging script prints exact source-archive size and SHA-256. Before a session ends, use `du -sh artifacts runs .venv ~/.cache/huggingface` remotely and add the values to the run manifest.

## H100 escalation gate

Use the local RTX 4050 until a small TabFM run requires more than the configured context/batch cap or becomes unreasonably slow. Use H100 when one of these is true: the context cap materially changes the treatment under comparison, multiple predeclared folds need parallel execution, or measured TabFM latency/memory must be reported at H100 scale. A larger GPU does not permit unlocked experimentation on the final test period.

