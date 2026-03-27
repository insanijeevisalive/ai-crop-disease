from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from webapp.predictor import predict_image
from webapp.treatment import get_treatment

app = FastAPI()

@app.get("/")
def home():
    return {"message": "AI Crop Disease Detector is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    disease, confidence = predict_image(file.file)
    treatment = get_treatment(disease)

    return JSONResponse({
        "disease": disease,
        "confidence": f"{confidence}%",
        "treatment": treatment
    })