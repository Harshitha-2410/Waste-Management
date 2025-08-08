from fastapi import FastAPI,UploadFile,File
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import numpy as np
from io import BytesIO

class_=["Non-Recyclable","Organic","Recyclable"]

def read_img(file)->Image.Image:
    return Image.open(BytesIO(file)).convert("RGB")

app=FastAPI()
ml=load_model("waste_management.h5")
@app.get("/")
def route():
    return {"message":"Welcome"}

@app.post("/prd")
def predict(file:UploadFile=File(...)):
    img=read_img(file.file.read())
    img=img.resize((224,224))
    img_dim=image.img_to_array(img)
    img_dim=np.expand_dims(img_dim,axis=0)/255.0
    pred=ml.predict(img_dim)
    res=np.argmax(pred)
    return {"Predicted type":class_[res]}