"""Gradio wrapper for the customized See-through pipeline (Drift Tavern fork).

Exposes the previously hardcoded K=2 depth-clustering constant (see
common/utils/torchcv.py::cluster_inpaint_part) as a UI parameter for hair,
instead of always splitting hair into exactly front/back.

NOTE: this app has not been exercised end-to-end in CI/CD for this fork --
the pipeline requires a CUDA GPU and multi-GB model downloads on first run,
neither of which is available in the environment that authored this file.
Verify a full run on the deployed Space before relying on it.
"""
import os
import os.path as osp
import sys
import tempfile
import traceback

import gradio as gr
import numpy as np
from PIL import Image

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "common"))

from utils.inference_utils import apply_layerdiff, apply_marigold, further_extr
from utils.torch_utils import seed_everything

REPO_ID_LAYERDIFF = os.environ.get("REPO_ID_LAYERDIFF", "layerdifforg/seethroughv0.0.2_layerdiff3d")
REPO_ID_DEPTH = os.environ.get("REPO_ID_DEPTH", "24yearsold/seethroughv0.0.1_marigold")
SAVE_DIR = os.environ.get("SEETHROUGH_SAVE_DIR", "workspace/layerdiff_output")


def layers_from_psd(psd_path):
    from psd_tools import PSDImage

    psd = PSDImage.open(psd_path)
    previews = []
    for layer in psd:
        try:
            img = layer.numpy()
        except Exception:
            continue
        if img is None:
            continue
        arr = np.clip(img * 255, 0, 255).astype(np.uint8)
        mode = "RGBA" if arr.shape[-1] == 4 else "RGB"
        previews.append((Image.fromarray(arr, mode=mode), layer.name))
    return previews


def run_pipeline(image, hair_k, resolution, resolution_depth, inference_steps,
                  seed, tblr_split, group_offload, progress=gr.Progress()):
    if image is None:
        raise gr.Error("Wgraj obraz postaci przed uruchomieniem.")

    seed = int(seed)
    hair_k = int(hair_k)
    resolution = int(resolution)
    resolution_depth = int(resolution_depth)
    inference_steps = int(inference_steps)

    with tempfile.TemporaryDirectory() as tmpdir:
        srcp = osp.join(tmpdir, "input.png")
        image.convert("RGBA").save(srcp)

        try:
            seed_everything(seed)

            progress(0.05, desc="LayerDiff: generowanie warstw...")
            apply_layerdiff(
                srcp, REPO_ID_LAYERDIFF, save_dir=SAVE_DIR, seed=seed,
                resolution=resolution, disable_progressbar=True,
                num_inference_steps=inference_steps, group_offload=group_offload,
            )

            progress(0.55, desc="Marigold: estymacja glebi...")
            apply_marigold(
                srcp, REPO_ID_DEPTH, save_dir=SAVE_DIR, seed=seed,
                disable_progressbar=True, resolution=resolution_depth,
                group_offload=group_offload,
            )

            progress(0.85, desc="Post-processing: podzial na warstwy + inpainting...")
            srcname = osp.splitext(osp.basename(srcp))[0]
            saved = osp.join(SAVE_DIR, srcname)
            further_extr(saved, rotate=False, save_to_psd=True,
                         tblr_split=tblr_split, hair_k=hair_k)

            psd_path = osp.join(SAVE_DIR, srcname + ".psd")
            if not osp.exists(psd_path):
                raise gr.Error("Pipeline zakonczyl sie, ale nie znaleziono pliku PSD wyjsciowego.")

            progress(0.98, desc="Wczytywanie podgladu warstw...")
            previews = layers_from_psd(psd_path)

            out_path = osp.join(tempfile.gettempdir(), f"{srcname}_{seed}.psd")
            with open(psd_path, "rb") as f_in, open(out_path, "wb") as f_out:
                f_out.write(f_in.read())

            return out_path, previews
        except gr.Error:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f"Blad pipeline'u: {exc}")


with gr.Blocks(title="See-through (custom) - Drift Tavern layer separation") as demo:
    gr.Markdown(
        "# See-through (fork custom) - segmentacja warstw + inpainting\n"
        "Fork narzedzia See-through (SIGGRAPH 2026, Apache-2.0) sparametryzowany pod "
        "potrzeby Drift Tavern: konfigurowalna liczba warstw glebi wlosow (K), "
        "zamiast sztywnego podzialu na 2 (przod/tyl)."
    )
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="pil", label="Ilustracja postaci (RGBA/RGB)")
            hair_k = gr.Slider(
                1, 6, value=2, step=1, label="K - liczba warstw glebi wlosow",
                info=("2 = domyslny podzial przod/tyl. Wyzsze wartosci probuja rozdzielic "
                      "wiecej pukli, kosztem czasu inferencji i mozliwych artefaktow na "
                      "gladkich wlosach bez wyraznej glebi (patrz brief, Krok 3)."),
            )
            tblr_split = gr.Checkbox(
                value=True,
                label="Dziel na podczesci (dlonie/oczy/uszy lewo-prawo, wlosy wg K)",
            )
            with gr.Accordion("Opcje zaawansowane", open=False):
                resolution = gr.Slider(768, 1536, value=1280, step=64, label="Rozdzielczosc LayerDiff")
                resolution_depth = gr.Slider(384, 1024, value=768, step=64, label="Rozdzielczosc Marigold (depth)")
                inference_steps = gr.Slider(10, 50, value=30, step=1, label="Kroki inferencji LayerDiff")
                seed = gr.Number(value=42, precision=0, label="Seed")
                group_offload = gr.Checkbox(
                    value=False,
                    label="Group offload (nizsze zuzycie VRAM, wolniejsze) - wlacz na GPU <16GB",
                )
            run_btn = gr.Button("Uruchom segmentacje", variant="primary")
        with gr.Column():
            psd_out = gr.File(label="Wynikowy PSD (warstwy + glebia)")
            gallery = gr.Gallery(label="Podglad wygenerowanych warstw", columns=4, height=500)

    run_btn.click(
        fn=run_pipeline,
        inputs=[image_in, hair_k, resolution, resolution_depth, inference_steps,
                seed, tblr_split, group_offload],
        outputs=[psd_out, gallery],
    )

if __name__ == "__main__":
    demo.queue(max_size=10).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
