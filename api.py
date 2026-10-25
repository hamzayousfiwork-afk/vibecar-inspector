from __future__ import annotations

import io
import os
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from pipeline import AnomalyRegion, VibeCarInspector

app = FastAPI(
    title="VibeCarInspector API",
    description="API REST pour la détection de dommages avant/après sur un véhicule",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement des modèles une seule fois au démarrage
print("[API] Chargement des modèles...")
from transformers import AutoImageProcessor, AutoModel
from ultralytics import YOLO

processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = AutoModel.from_pretrained("facebook/dinov2-base", attn_implementation="sdpa")
yolo = YOLO(os.path.join(os.path.expanduser("~"), ".cache", "vibecar", "yolov8n-seg.pt"))

inspector = VibeCarInspector(model=model, processor=processor)
print("[API] Modèles chargés avec succès")


def read_image(file: UploadFile) -> np.ndarray:
    data = file.file.read()
    file.file.seek(0)
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail=f"Impossible de décoder l'image {file.filename}")
    return img


@app.get("/")
def root():
    return {"message": "VibeCarInspector API", "docs": "/docs", "status": "ok"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/inspect/compare")
async def inspect_compare(
    before: UploadFile = File(..., description="Photo AVANT (référence)"),
    after: UploadFile = File(..., description="Photo APRÈS (à inspecter)"),
    similarity_threshold: float = Form(0.35),
    min_anomaly_area: int = Form(120),
    isolate_car: bool = Form(True),
):
    """
    Comparer 2 images : avant et après.
    Retourne les dommages détectés, nouveaux/pré-existants/réparés.
    """
    try:
        img_before = read_image(before)
        img_after = read_image(after)

        result = inspector.inspect(
            img_before,
            img_after,
            similarity_threshold=similarity_threshold,
            min_area_px=min_anomaly_area,
            yolo=yolo if isolate_car else None,
            isolate_car=isolate_car,
        )

        regions = []
        for r, s in zip(result.regions, result.states):
            regions.append(
                {
                    "bbox": {"x": r.x, "y": r.y, "w": r.w, "h": r.h},
                    "area_px": r.area,
                    "score": round(float(r.score), 4),
                    "status": s,
                }
            )

        return {
            "damage_detected": result.damage_detected,
            "summary": {
                "new_damages": len(result.new_damages),
                "existing_damages": len(result.existing_damages),
                "repaired_damages": len(result.repaired_damages),
                "total_regions": len(result.regions),
            },
            "alignment": {
                "method": result.alignment.method,
                "matches": result.alignment.matches,
                "inliers": result.alignment.inliers,
            },
            "car_detected": result.car_detected,
            "car_bbox": result.car_bbox,
            "regions": regions,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/inspect/multi")
async def inspect_multi(
    vehicle_id: str = Form(...),
    before_front: Optional[UploadFile] = File(None),
    before_back: Optional[UploadFile] = File(None),
    before_left: Optional[UploadFile] = File(None),
    before_right: Optional[UploadFile] = File(None),
    after_front: Optional[UploadFile] = File(None),
    after_back: Optional[UploadFile] = File(None),
    after_left: Optional[UploadFile] = File(None),
    after_right: Optional[UploadFile] = File(None),
    similarity_threshold: float = Form(0.35),
    min_anomaly_area: int = Form(120),
):
    """
    Comparer plusieurs faces avant/après.
    Envoie les photos par face pour un meilleur résultat.
    """
    try:
        faces = ["front", "back", "left", "right"]
        results = []
        global_damage = False

        for face in faces:
            bfile = locals().get(f"before_{face}")
            afile = locals().get(f"after_{face}")
            if bfile is None or afile is None:
                continue
            img_b = read_image(bfile)
            img_a = read_image(afile)
            res = inspector.inspect(img_b, img_a, similarity_threshold=similarity_threshold, min_area_px=min_anomaly_area, yolo=yolo, isolate_car=True)
            if res.damage_detected:
                global_damage = True
            results.append({
                "face": face,
                "damage_detected": res.damage_detected,
                "new_damages": len(res.new_damages),
                "regions": [{"bbox": {"x": r.x,"y":r.y,"w":r.w,"h":r.h}, "score": round(float(r.score),4), "status": s} for r,s in zip(res.regions,res.states)]
            })

        return {
            "vehicle_id": vehicle_id,
            "damage_detected": global_damage,
            "faces_checked": len(results),
            "details": results,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
