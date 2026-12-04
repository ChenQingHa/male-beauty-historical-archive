"""Optional: rebuild the recorded features from locally acquired original images."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from data import DATA, digest, protocol, read_csv


def encode(model, processor, paths, encoder):
    # BIG DECISION: use the pretrained visual representations as fixed inputs to the heads.
    model.requires_grad_(False).eval()
    batches = []
    with torch.inference_mode():
        for start in range(0,len(paths),8):
            images = []
            for path in paths[start:start+8]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            pixels = processor(images=images,return_tensors="pt")["pixel_values"]
            # SMALL STEP: [B,3,224,224] pixels become [B,512] for CLIP or [B,768] for ViT.
            if encoder == "clip":
                vectors = model.get_image_features(pixel_values=pixels)
            else:
                vectors = model.vit(pixel_values=pixels).last_hidden_state[:,0]
            batches.append(F.normalize(vectors,dim=1))
    return torch.cat(batches).numpy()


def rebuild(images_from, output):
    from transformers import CLIPModel, CLIPProcessor, ViTForImageClassification, ViTImageProcessor

    config = protocol()
    index = {row["image_id"]:row for row in read_csv(DATA/"artworks.csv")}
    torch.set_num_threads(4)
    with np.load(DATA/"image_features.npz",allow_pickle=False) as recorded:
        arrays = {f"{name}_ids": recorded[f"{name}_ids"] for name in ("pilot","expanded")}
    # Source files may be acquired privately. Check the original bytes before encoding.
    paths = {}
    for key,row in index.items():
        path = images_from / row["local_image_path"]
        if not path.is_file() or digest(path) != row["sha256"]:
            raise ValueError(f"Missing original image or SHA-256 mismatch: {key}")
        paths[key] = path
    for encoder, model_class, processor_class in [
        ("clip",CLIPModel,CLIPProcessor),("vit",ViTForImageClassification,ViTImageProcessor)
    ]:
        spec = config["encoders"][encoder]
        options = dict(revision=spec["revision"])
        processor = processor_class.from_pretrained(spec["model"],**options)
        model = model_class.from_pretrained(spec["model"],use_safetensors=True,**options)
        # CLIP was encoded separately per round. ViT was encoded once on the expanded round.
        for name in (("pilot","expanded") if encoder == "clip" else ("expanded",)):
            ids = arrays[f"{name}_ids"]
            arrays[f"{name}_{encoder}"] = encode(model,processor,[paths[key] for key in ids],encoder)
    positions = {key:i for i,key in enumerate(arrays["expanded_ids"])}
    arrays["pilot_vit"] = arrays["expanded_vit"][[positions[key] for key in arrays["pilot_ids"]]]
    np.savez_compressed(output,**arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images_from",type=Path,help="Directory containing the original dataset/ paths")
    parser.add_argument("--output",type=Path,default=Path("rebuilt_features.npz"))
    args = parser.parse_args()
    rebuild(args.images_from,args.output)
