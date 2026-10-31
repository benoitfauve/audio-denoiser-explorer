# RE-USE on a Linux GPU server

RE-USE needs an NVIDIA GPU: its Mamba layers use the `mamba-ssm` CUDA kernels. Tested on an RTX A5000 (driver 580) with the versions below.

## Env

```bash
conda create -y -p $DIR/env -c conda-forge python=3.10 pip librosa pysoundfile numpy scipy pyyaml
P=$DIR/env/bin/python
$P -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
$P -m pip install packaging ninja einops huggingface_hub resampy transformers==4.44.2
$P -m pip install --no-build-isolation causal-conv1d==1.4.0 mamba-ssm==2.2.2
```

`transformers` must stay below 4.47: `mamba-ssm` 2.2.2 imports a class removed later.

## Run

```bash
$P src/denoise_reuse.py static/audio/{name}_noisy.wav               # {name}_noisy_reuse.wav, native rate
$P src/denoise_reuse.py static/audio/{name}_noisy.wav --bwe 48000   # {name}_noisy_reusebwe.wav, bandwidth extension
```

The model code and weights are downloaded from Hugging Face on the first run. Set `HF_HOME` to keep the cache in a known place. About 80 s per minute-long file at 48 kHz, 20 s at 8 kHz.

Copy the outputs back to `static/audio/`, then run `python src/score.py static/audio/ --only-missing`.
