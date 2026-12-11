# PixelGen

This Project has been made by :

- Fadi AL MIKDAD
- Lorenz TRABBIA

PixelGen generates 64 × 64 pixel-art landscapes for nine biomes. The Streamlit studio compares conditional VAE, GAN, pixel diffusion and latent diffusion under the same request.

## Quick start

Clone this repository and open its root directory. Use Python 3.12 or 3.13.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Select a model, biome and seed, or compare all four models on the same request. For diffusion models, choose the sampler, step count and guidance. The official palette is enabled initially and can be toggled. Latency includes the palette remap when enabled. The app loads the included checkpoints and supports CPU and CUDA. No training or API key is required.

## Reproduce the benchmark

```bash
python eval.py
```

This command runs the six quantitative configurations using the included test subset, split manifest and checkpoints. Results, generated images and galleries are written to `runs/reproduced/`. To use another output directory, run `python eval.py --submission --output runs/another_run`. The first KID calculation may download Inception weights. DDPM 1,000 is compute-intensive. The recorded benchmark used an NVIDIA L4. Local timing and numerical results can vary with hardware.

## Check the submission

```bash
python -m unittest discover -s tests -v
```

This quick check validates the checkpoint hashes, test split, recorded requests, metrics, example images and diagnostic notebook. Run the benchmark above to regenerate the quantitative results.

## Submission evidence

| Location | Contents |
|---|---|
| [report/PixelGen_Report.pdf](report/PixelGen_Report.pdf) | Four-page report with architecture, results, costs and five visual failure cases |
| [results/test/](results/test/) | Raw and palette scores, frozen reference-classifier diagnostics, classes, seeds, checkpoint hashes and two galleries |
| [results/human/](results/human/) | Anonymized per-evaluator and aggregate counts from the five official blind evaluations |
| [results/diagnostics/](results/diagnostics/) | VAE checks, diffusion diagnostics, historical 64 vs 256 comparison and submission-check results |
| [notebooks/PixelGen_Diagnostics.ipynb](notebooks/PixelGen_Diagnostics.ipynb) | Executed Colab notebook with earlier diagnostics and the matched 64 vs 256 comparison. Rerunning its historical cells requires the original Colab Drive workspace. |
| [results/fidelity/](results/fidelity/) | Validation comparison of the palette and five conditioning setups |
| `checkpoints/` | Exact five final checkpoints, training histories and loss curves |
| [notebooks/PixelGen_Colab.ipynb](notebooks/PixelGen_Colab.ipynb) | Colab workflow for the original Drive workspace |

The two test galleries contain the first scheduled seed per biome for each configuration. [Sample index](results/test/samples.csv) lists the 108 individual 64 × 64 PNGs reproduced losslessly from these galleries, with their classes, seeds and output modes. The complete raw and palette image banks from the recorded benchmark are in the [original evaluation folder](https://drive.google.com/drive/folders/1bJg5eKtIiBg-9OoEcaJj1AGOCXxAtY6_?usp=sharing). The reproduction command generates all 900 images per configuration locally. The Drive folder may require project access.

## Experimental setup

All final generators use native 64 × 64 images, biome-only conditioning, a shared 16,000/2,000/2,000 train/validation/test split and a 40-epoch budget. The official palette is applied after generation. Each test row uses the same held-out requests, at 100 images per biome. Raw generations and palette remaps are scored separately. The human study uses generated palette outputs plus unmodified held-out reference images.

The bundled data archive includes the exact split manifest and the 2,000 test images. The original Colab training workflow uses the full native data archive from the Drive workspace. Dataset provenance and license are in [assets/NOTICE.txt](assets/NOTICE.txt).

## Demo video

[Watch the demo](https://drive.google.com/file/d/1Th06QDhQoitgZ5fokp3dAJ_nYjAz78kL/view?usp=sharing)
