import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

st.title(" Mobile Price prediction")
@st.cache_data

def model():
    df = pd.read_csv("Mobile_data.csv")
    df["px_height"]=np.where(df["px_height"]==0,125,df["px_height"])
    df["sc_w"]=np.where(df["sc_w"]==0,2,df["sc_w"])
    x=df.drop(columns="Price")
    y=df["Price"]
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
    log=LogisticRegression()
    log=LogisticRegression()
    dt=DecisionTreeClassifier()
    rm = RandomForestClassifier()
    knn=KNeighborsClassifier(n_neighbors=7)
    log.fit(x_train,y_train)
    dt.fit(x_train,y_train)
    rm.fit(x_train,y_train)
    knn.fit(x_train,y_train)
    return log,dt,rm,knn

log,dt,rm,knn=model()
st.sidebar.header("📱 Mobile Specifications")

battery_power = st.sidebar.number_input("Battery Power (mAh)", min_value=500, max_value=3000, value=1000)
clock_speed = st.sidebar.number_input("Clock Speed (GHz)", min_value=0.5, max_value=3.0, value=1.5)
fc = st.sidebar.number_input("Front Camera (MP)", min_value=0, max_value=20, value=5)
int_memory = st.sidebar.number_input("Internal Memory (GB)", min_value=2, max_value=256, value=32)
m_dep = st.sidebar.number_input("Mobile Depth (cm)", min_value=0.1, max_value=1.0, value=0.6)
mobile_wt = st.sidebar.number_input("Mobile Weight (g)", min_value=80, max_value=250, value=150)
n_cores = st.sidebar.number_input("Number of Cores", min_value=1, max_value=8, value=4)
pc = st.sidebar.number_input("Primary Camera (MP)", min_value=0, max_value=64, value=12)
px_height = st.sidebar.number_input("Pixel Height", min_value=20, max_value=2000, value=720)
px_width = st.sidebar.number_input("Pixel Width", min_value=200, max_value=3000, value=1280)
ram = st.sidebar.number_input("RAM (MB)", min_value=256, max_value=8000, value=3000)
sc_h = st.sidebar.number_input("Screen Height (cm)", min_value=5, max_value=20, value=14)
sc_w = st.sidebar.number_input("Screen Width (cm)", min_value=2, max_value=10, value=6)
talk_time = st.sidebar.number_input("Talk Time (hrs)", min_value=2, max_value=25, value=10)

model_choice = st.sidebar.selectbox(
    "Choose Model",
    ("Logistic Regression", "Decision Tree", "Random Forest", "KNN")
)
input_data = np.array([[battery_power, clock_speed, fc, int_memory, m_dep,
                        mobile_wt, n_cores, pc, px_height, px_width,
                        ram, sc_h, sc_w, talk_time]])

if st.button("Predict Price"):
    if model_choice == "Logistic Regression":
        prediction = log.predict(input_data)
    elif model_choice == "Decision Tree":
        prediction = dt.predict(input_data)
    elif model_choice == "Random Forest":
        prediction = rm.predict(input_data)
    else:
        prediction = knn.predict(input_data)

    price_label = {
        0: "Low Cost 📉",
        1: "Medium Cost 💰",
        2: "High Cost 💎",
        3: "Very High Cost 🚀"
    }

    st.success(f"Predicted Mobile Price Range: *{price_label[int(prediction[0])]}*")  