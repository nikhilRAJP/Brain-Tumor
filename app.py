#========================import packages=========================================================
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import re
import pickle
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import VGG16,preprocess_input


MAIN_DIR = os.getcwd()
BATCH_SIZE = 32
IMG_SIZE = 150



#========================loading the save files==================================================
mymodel = load_model(os.path.join(MAIN_DIR, 'mymodel.h5'))
vgg_model  = load_model(os.path.join(MAIN_DIR, 'vgg_model.h5'))
encoder = pickle.load(open('encoder.pkl','rb'))


def tellclassbymymodel(image_path,model):
    image = load_img(image_path,target_size=(IMG_SIZE,IMG_SIZE))
    image = img_to_array(image)/255.0
    # plt.imshow(image/255.0)
    image = np.expand_dims(image, axis=0)
    prediction = model.predict(image)
    predindex = np.argmax(prediction[0])
    # predicted_class = encoder.inverse_transform[predindex]
    predicted_class = encoder.inverse_transform([predindex])[0]
    plt.title(predicted_class)
    plt.show()
    return predicted_class
    
def tellclassbyvgg(image_path,model):
    image = load_img(image_path,target_size=(IMG_SIZE,IMG_SIZE))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)
    prediction = model.predict(image)
    predindex = np.argmax(prediction[0])
    predicted_class = encoder.inverse_transform([predindex])[0]
    plt.title(predicted_class)
    plt.show()
    return predicted_class

#==================================creating app====================================
# App
st.title("Brain Tumor Classification")
st.write("=================================================")
st.write("Upload an image of a brain scan to classify the tumor type by mymodel")
# File uploader for image input
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    # Save the uploaded file to a temporary location
    with open("temp_image.jpg", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Display the image
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
    
    # Predict the class of the image
    
    
    # by mymodel
    st.write("Predicting class using mymodel...")
    predicted_class = tellclassbymymodel("temp_image.jpg", mymodel)
    st.write(f"Predicted Class: {predicted_class}")
    
    # by vgg16 model
    st.write("Predicting class using VGG16 model...")
    predicted_class = tellclassbyvgg("temp_image.jpg", vgg_model)
    st.write(f"Predicted Class: {predicted_class}")

