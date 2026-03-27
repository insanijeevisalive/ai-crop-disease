from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from predictor import predict_image
from treatment import get_treatment

app = FastAPI()

# ✅ Mount static files (VERY IMPORTANT)
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    disease, confidence = predict_image(file.file)
    treatment = get_treatment(disease)

    return JSONResponse({
        "disease": disease,
        "confidence": f"{confidence}%",
        "treatment": treatment
    })