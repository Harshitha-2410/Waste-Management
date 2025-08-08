import streamlit as st
from tensorflow.keras.models import load_model
import cv2
import numpy as np
import tempfile
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase,WebRtcMode
from collections import Counter


ml=load_model("D:\\Training projects\\Waste Management\\waste_management.keras")
class_name=["Non-Recyclable","Organic","Recyclable"]
st.set_page_config(page_title="Waste Management",layout="wide")
st.title("Waste Management")

def draw_pred(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),0)
    _,thresh=cv2.threshold(blur,60,255,cv2.THRESH_BINARY)
    cont,_=cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in cont:
        area=cv2.contourArea(c)
        if area>1000:
            x,y,w,h=cv2.boundingRect(c)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),3)
    img=cv2.resize(frame,(224,224))
    img=img/225.0
    exp=np.expand_dims(img,axis=0)
    pred=ml.predict(exp)
    response=np.argmax(pred)
    label=class_name[response]
    st.write(f"[Prediction] {label} | Probabilities: {pred[0]}")
    cv2.putText(frame,f"{label}-{response}",(15,25),cv2.FONT_HERSHEY_SIMPLEX,2,(0,255,0),2)
    return frame,label



tab1,tab2,tab3=st.tabs(["Upload video","Web cam","Chatbot"])

with tab1:
    st.header("Upload Video")
    u=st.file_uploader("Upload the video",type=["mp4","mkv","avi"])
    prd=[]
    if u:
        vf=tempfile.NamedTemporaryFile(delete=False) 
        vf.write(u.read())
        cap=cv2.VideoCapture(vf.name)
        sf=st.empty()
        while cap.isOpened:
            ret,frame=cap.read()
            if not ret:
                break
            frame,label=draw_pred(frame)
            prd.append(label)
            frame=cv2.resize(frame,(640,320))
            sf.image(frame,channels="BGR")
        cap.release()
        if prd:
            fn=Counter(prd).most_common(1)[0][0]#decending order
            st.success(f"The predicted class is {fn}")

with tab2:
    st.header("Live video feed Prediction")
    if "cam" not in st.session_state:
        st.session_state.cam=[]
    class simple(VideoProcessorBase):
        def recv(self,frame):
            img=frame.to_ndarray(format="bgr24")
            img,labels=draw_pred(img)
            if labels:
                st.session_state.cam.append(labels)
            return img
    webrtc_streamer(
        key="live",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=simple,
        media_stream_constraints={"video":True,"audio":False},
        async_processing=True,
    )
    if st.button("Final Outcome"):
        if st.session_state.cam:
            # final=Counter(st.session_state.cam).most_common(1)[0][0]
            # st.success(f"The predicted class is {final}")
            if st.session_state.cam:
                st.markdown(f"**Latest Prediction:** {st.session_state.cam[-1]}")

