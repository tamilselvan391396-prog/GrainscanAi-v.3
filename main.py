from __future__ import annotations
import io, uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image, ImageStat
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

app = FastAPI(title="GrainScan AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://tamilselvan391396-prog.github.io",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Demo-only memory storage. Records reset when the service restarts.
RECORDS: dict[str, dict[str, Any]] = {}

GRAINS = {
    "Rice": ("Oryza sativa", "Cereal", "A staple cereal grain.", "Keep clean, dry, and protected from pests."),
    "Wheat": ("Triticum aestivum", "Cereal", "A widely grown cereal used for flour and food.", "Keep dry and protect from insects and moisture."),
    "Maize": ("Zea mays", "Cereal", "A cereal crop used for food, feed, and industry.", "Dry adequately and monitor for insects and mould."),
    "Barley": ("Hordeum vulgare", "Cereal", "A cereal used for food, feed, and malting.", "Store clean, dry grain in a cool, pest-controlled place."),
    "Oats": ("Avena sativa", "Cereal", "An edible cereal grain.", "Keep dry and protect from heat, moisture, and pests."),
    "Sorghum": ("Sorghum bicolor", "Cereal", "A drought-tolerant cereal grain.", "Dry thoroughly and use clean, sealed storage."),
    "Pearl Millet": ("Cenchrus americanus", "Millet", "A hardy millet grown in warm regions.", "Keep grain dry and inspect regularly for pests."),
    "Finger Millet": ("Eleusine coracana", "Millet", "A small-seeded millet also called ragi.", "Store clean, dry grain in moisture-resistant containers."),
    "Foxtail Millet": ("Setaria italica", "Millet", "A small-seeded cereal millet.", "Protect from moisture and insects."),
    "Chickpea": ("Cicer arietinum", "Pulse", "A pulse crop also known as gram or chana.", "Store well-dried seed in clean, dry containers."),
    "Green Gram": ("Vigna radiata", "Pulse", "A pulse also known as mung bean.", "Keep dry and monitor for storage pests."),
    "Black Gram": ("Vigna mungo", "Pulse", "A pulse also known as urad bean.", "Store clean, dry seed and inspect regularly."),
    "Lentils": ("Lens culinaris", "Pulse", "A pulse crop used widely in food.", "Keep dry, cool, and protected from pests."),
    "Pigeon Pea": ("Cajanus cajan", "Pulse", "A warm-season pulse also called toor or arhar.", "Dry properly and use clean, sealed storage."),
    "Kidney Beans": ("Phaseolus vulgaris", "Pulse", "A common edible bean.", "Store dry beans in clean, sealed containers."),
}

def storage_tips(grain: str, temp=None, humidity=None):
    tips = [
        "Use clean, food-safe, moisture-resistant containers or bags.",
        "Keep bags off the floor and away from walls.",
        "Inspect stored grain for insects, dampness, unusual odours, and visible mould.",
        "Keep the storage area clean and prevent water leaks and pest entry.",
        f"Follow local agricultural guidance for {grain} and its intended use.",
    ]
    if humidity is not None and humidity >= 65:
        tips.append("Ambient relative humidity is high; check for moisture ingress and measure grain moisture with a calibrated meter.")
    if temp is not None and temp >= 30:
        tips.append("The entered temperature is warm; reduce heat exposure where practical and inspect more frequently.")
    return tips

async def read_image(upload: UploadFile):
    if not upload.content_type or not upload.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload a valid image file.")
    raw = await upload.read()
    if not raw or len(raw) > 12 * 1024 * 1024:
        raise HTTPException(400, "Image must be non-empty and no larger than 12 MB.")
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image.thumbnail((700, 700))
        return image, upload.filename or "grain-sample"
    except Exception:
        raise HTTPException(400, "The uploaded file could not be read as an image.")

def inspect_image(image: Image.Image):
    # Simple image-statistics demo, NOT a trained AI classifier.
    stats = ImageStat.Stat(image.resize((80, 80)))
    brightness = sum(stats.mean) / 3
    channel_spread = max(stats.mean) - min(stats.mean)
    variation = sum(stats.stddev) / 3
    score = int(max(35, min(98, 88 - abs(brightness - 145) * .16
                           - max(0, variation - 55) * .22
                           - max(0, channel_spread - 45) * .10)))
    warnings = [
        "This is an image-level prototype score, not a certified grain grade.",
        "A photo cannot establish moisture content, toxin presence, food safety, or internal damage.",
        "Use representative sampling and calibrated instruments for important decisions.",
    ]
    if brightness < 65:
        warnings.append("The image is dark; retake it in even light.")
    elif brightness > 225:
        warnings.append("The image is very bright; reduce glare and retake it.")
    return {
        "visual_quality": score,
        "indicators": {
            "average_brightness": round(brightness, 1),
            "colour_channel_spread": round(channel_spread, 1),
            "image_texture_variation": round(variation, 1),
        },
        "warnings": warnings,
        "defect_classes": [
            {"name": "Visible colour variation", "status": "Image-level variation only; manual inspection required"},
            {"name": "Surface damage", "status": "Cannot be reliably classified by this prototype"},
            {"name": "Mould or contamination", "status": "Not detectable or ruled out by this score"},
        ],
        "moisture": {
            "status": "Moisture not measured",
            "note": "Use a calibrated grain moisture meter. RGB images cannot reliably measure internal moisture.",
        },
        "confidence_note": "Prototype image heuristic only. Do not use this result alone for buying, selling, food-safety, or storage decisions.",
    }

def save_record(grain, scan_type, payload):
    rid = uuid.uuid4().hex
    RECORDS[rid] = {
        "id": rid, "grain": grain, "scan_type": scan_type,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "payload": payload,
    }
    return rid

@app.get("/")
def root():
    return {"name": "GrainScan AI API", "status": "online", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/analyze")
async def analyze(
    image: UploadFile = File(...),
    grain: str = Form("Unspecified"),
    temperature: float | None = Form(None),
    humidity: float | None = Form(None),
    location: str = Form(""),
):
    picture, filename = await read_image(image)
    result = inspect_image(picture)
    result.update({
        "grain": grain,
        "filename": filename,
        "storage": {"recommendations": storage_tips(grain, temperature, humidity)},
        "environment": {
            "temperature_c": temperature,
            "relative_humidity_percent": humidity,
            "location": location,
        },
    })
    result["id"] = save_record(grain, "Single image", result)
    return result

@app.post("/api/lot")
async def lot(
    grain: str = Form("Unspecified"),
    top: UploadFile = File(...),
    middle: UploadFile = File(...),
    bottom: UploadFile = File(...),
    temperature: float | None = Form(None),
    humidity: float | None = Form(None),
):
    portions = []
    for label, upload in (("Top", top), ("Middle", middle), ("Bottom", bottom)):
        image, _ = await read_image(upload)
        review = inspect_image(image)
        portions.append({
            "portion": label,
            "visual_quality": review["visual_quality"],
            "warnings": review["warnings"][:1],
        })
    scores = [p["visual_quality"] for p in portions]
    spread = max(scores) - min(scores)
    result = {
        "grain": grain,
        "overall_visual_quality": round(sum(scores) / len(scores)),
        "variation_points": spread,
        "portions": portions,
        "interpretation": (
            "The three images show a noticeable difference in this prototype image score. Check more samples manually."
            if spread > 15 else
            "The three images have relatively similar prototype image scores. This does not prove the lot is uniform."
        ),
        "storage": {"recommendations": storage_tips(grain, temperature, humidity)},
        "shelf_life": {"note": "Shelf life cannot be predicted from these photos. It depends on moisture, temperature, pests, packaging, and storage conditions."},
        "limitations": "Image-level heuristic only; not a certified grading or safety test.",
    }
    result["id"] = save_record(grain, "Three-point comparison", result)
    return result

@app.get("/api/history")
def history():
    items = [
        {k: r[k] for k in ("id", "grain", "scan_type", "created_at")}
        for r in sorted(RECORDS.values(), key=lambda x: x["created_at"], reverse=True)
    ]
    return {"items": items}

@app.get("/api/knowledge/{grain}")
def knowledge(grain: str):
    name = next((g for g in GRAINS if g.lower() == grain.lower()), None)
    if not name:
        raise HTTPException(404, "Grain not found in the reference library.")
    scientific, group, notes, storage = GRAINS[name]
    return {"grain": name, "scientific_name": scientific, "group": group, "notes": notes, "storage": storage}

class InvestigationRequest(BaseModel):
    symptoms: list[str] = Field(default_factory=list)

@app.post("/api/investigate")
def investigate(body: InvestigationRequest):
    causes = {
        "dark spots": ("Possible staining, fungal growth, or natural colour variation", "Inspect multiple kernels under good light; unusual growth or odour needs expert assessment."),
        "broken kernels": ("Mechanical damage or handling stress", "Review handling and transport; broken kernels may be more vulnerable in storage."),
        "insect holes": ("Possible storage-insect activity", "Check a representative sample and ask local agricultural experts about safe pest management."),
        "visible mould-like growth": ("Possible fungal growth", "Do not taste or use suspect grain. Keep it separate and seek qualified food-safety guidance."),
        "musty odour": ("Possible moisture-related deterioration", "Keep the lot separate and investigate moisture and storage conditions with qualified help."),
        "discolouration": ("Possible weathering, staining, ageing, or other change", "Compare with a known-good sample and obtain expert inspection if unusual."),
    }
    matches = [{"cause": causes[s][0], "clues": causes[s][1]} for s in body.symptoms if s in causes]
    if not matches:
        matches = [{"cause": "No specific sign selected", "clues": "Select observed signs and inspect a representative sample."}]
    return {
        "possible_causes": matches,
        "safety_note": "This is general inspection guidance, not a diagnosis. Do not consume grain that appears mouldy, smells unusual, or may be contaminated; seek qualified food-safety or agricultural advice.",
    }

class StorageRequest(BaseModel):
    grain: str = "Unspecified"
    quality: float = Field(ge=0, le=100)
    environment: dict[str, float | None] = Field(default_factory=dict)

@app.post("/api/storage")
def storage(body: StorageRequest):
    temp = body.environment.get("temperature_c")
    humidity = body.environment.get("relative_humidity_percent")
    tips = storage_tips(body.grain, temp, humidity)
    if body.quality < 60:
        tips.insert(0, "The entered visual score is low; arrange a careful physical inspection before storing or using this grain.")
    return {
        "recommendations": tips,
        "shelf_life": "No shelf-life estimate is provided. Measure grain moisture and follow local crop-specific storage standards.",
    }

class ClimateRequest(BaseModel):
    grain: str = "Unspecified"
    temperature: float | None = None
    humidity: float | None = None

@app.post("/api/climate")
def climate(body: ClimateRequest):
    assessment = []
    if body.temperature is None:
        assessment.append("Temperature was not provided; record it with a thermometer.")
    elif body.temperature >= 30:
        assessment.append("The entered temperature is warm; monitor the store and grain more frequently.")
    elif body.temperature <= 10:
        assessment.append("The entered temperature is cool; continue routine checks for moisture and pests.")
    else:
        assessment.append("The entered temperature is within a moderate ambient range; continue routine monitoring.")
    if body.humidity is None:
        assessment.append("Relative humidity was not provided; record it with a hygrometer.")
    elif body.humidity >= 65:
        assessment.append("The entered relative humidity is high; watch for moisture ingress and ventilation issues.")
    else:
        assessment.append("The entered relative humidity is not high by this simple screening rule; still check actual grain moisture.")
    return {
        "assessment": assessment,
        "note": "Ambient humidity is not the same as grain moisture. Use a calibrated grain moisture meter and local crop-specific guidance.",
    }

@app.get("/api/report/{record_id}")
def report(record_id: str):
    record = RECORDS.get(record_id)
    if not record:
        raise HTTPException(404, "Report not found. Demo history may have reset after a service restart.")
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 55
    pdf.setTitle("GrainScan AI screening report")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(48, y, "GrainScan AI")
    y -= 28
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(48, y, "Visual screening report")
    y -= 24
    pdf.setFont("Helvetica", 9)
    p = record["payload"]
    lines = [
        f"Grain: {record['grain']}",
        f"Analysis: {record['scan_type']}",
        f"Created: {record['created_at']}",
        "",
        "IMPORTANT LIMITATION:",
        "This prototype uses simple image statistics, not a trained grain classifier.",
        "It cannot certify grade, detect toxins, establish food safety, or measure moisture.",
        "Use physical inspection and calibrated instruments for important decisions.",
        "",
        "Result summary:",
    ]
    for key in ("visual_quality", "overall_visual_quality", "variation_points", "interpretation", "confidence_note"):
        if key in p:
            lines.append(f"{key.replace('_', ' ').title()}: {p[key]}")
    lines.extend(["", "Educational decision support only."])
    for line in lines:
        if y < 60:
            pdf.showPage()
            y = height - 55
            pdf.setFont("Helvetica", 9)
        pdf.drawString(48, y, str(line)[:115])
        y -= 15
    pdf.save()
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="grainscan-{record_id[:8]}.pdf"'},
    )
