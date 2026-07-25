import pickle
import numpy as np

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


with open("relation_model.pkl", "rb") as f:
    model = pickle.load(f)


def predict_relation_type(features):
    features_array = np.array(features)
    predicted_class = model.predict(features_array)[0]
    return predicted_class



app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# HTML templates
templates = Jinja2Templates(directory="templates")



@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request,
        "privet.html"
    )



class Person(BaseModel):
    age: int
    ambition: float
    openness: float
    emotion: float
    extroversion: float


class PredictionRequest(BaseModel):
    person1: Person
    person2: Person



@app.post("/predict")
async def predict(data: PredictionRequest):
    print(data)
    features = [[
        data.person1.age,
        data.person1.ambition / 100,
        data.person1.openness / 100,
        data.person1.extroversion / 100,
        data.person1.emotion / 100,

        data.person2.age,
        data.person2.ambition / 100,
        data.person2.openness / 100,
        data.person2.extroversion / 100,
        data.person2.emotion / 100
    ]]

    result = predict_relation_type(features)

    if result >= 80:
        advice = [
            "Отличная совместимость.",
            "Продолжайте открыто общаться.",
            "Проводите больше времени вместе."
        ]
    elif result >= 60:
        advice = [
            "Хорошая совместимость.",
            "Работайте над взаимопониманием.",
            "Регулярно обсуждайте чувства."
        ]
    else:
        advice = [
            "Есть различия между вами.",
            "Учитесь слушать друг друга.",
            "Не бойтесь идти на компромисс."
        ]
    print(round(float(result), 1), flush=True)
    print(advice)
    return {
        "result": round(float(result), 1),
        "advice": advice
    }