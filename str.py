import streamlit as st 
import requests
from PIL import Image
img_byt=None
st.title("🗑 Waste Management🚮♻")


r=st.radio("Predict with cam or pic",("Camera","Picture"))

if r=="Camera":
    cam=st.camera_input("Capture an image")
    if cam:
        img_byt=cam.getvalue()
        st.image(img_byt,caption="Imagee..!!")

    if img_byt:
        dic={"file":img_byt}
        res=requests.post("http://127.0.0.1:8000/prd",files=dic)
        response=res.json()
        st.write(response["Predicted type"])

else:
    u=st.file_uploader("Upload a Picture",("jpg","png","jpeg"))
    if u:
        img=u.getvalue()
        fil={"file":img}
        res=requests.post("http://127.0.0.1:8000/prd",files=fil)
        response=res.json()
        st.write(response["Predicted type"])