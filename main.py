from fastapi import FastAPI
from pydantic import BaseModel
from model import predict_no_show

# Configure FastAPI and set docs to /predict
app = FastAPI(
    title="Appointment No-Show Prediction API",
    docs_url="/predict",   # Swagger UI will now open at /predict
    redoc_url=None         # Disable ReDoc (optional)
)

# Define input schema
class AppointmentData(BaseModel):
    servicesDuration: int
    bookingLeadTime: int
    totalAppointment: int
    holiday: bool
    newCustomer: bool
    location: str
    lastBehavior: str
    gender: str
    serviceMode: str
    serviceType: str
    depositType: str

@app.get("/")
def home():
    return {"message": "Welcome to the Appointment No-Show Prediction API 🚀"}

@app.post("/predict_result")
def predict(data: AppointmentData):
    prediction = predict_no_show(data.dict())
    return prediction
