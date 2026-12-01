import streamlit as st
import torch
from torchvision import models
from torchvision.models import ResNet18_Weights
from PIL import Image, ImageOps
import pandas as pd

st.set_page_config(page_title='Image Classification', layout='wide')
st.title('AI-Based Image Classification Using ResNet18')
st.caption('BSD3513 - Lab Report 5 | CPU-based inference')
device = torch.device('cpu')

# Load and cache the pre-trained model.
@st.cache_resource
def load_model():
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights).to(device)
    model.eval()
    return model, weights

# Preprocess the image and calculate the top five probabilities.
def predict_image(image, model, weights):
    batch = weights.transforms()(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(batch)
        probabilities = torch.softmax(output[0], dim=0)
    scores, indices = torch.topk(probabilities, 5)
    return pd.DataFrame({'Class': [weights.meta['categories'][i.item()] for i in indices],
                         'Probability (%)': [p.item() * 100 for p in scores]})
uploaded_file = st.file_uploader(
    'Upload an image',
    type=['jpg', 'jpeg', 'png', 'avif', 'webp']
)
if uploaded_file is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert('RGB')
        with st.spinner('Classifying image...'):
            model, weights = load_model()
            results = predict_image(image, model, weights)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader('Uploaded Image')
            st.image(image, use_container_width=True)
        with col2:
            st.subheader('Classification Results')
            st.metric('Top Prediction', results.iloc[0]['Class'])
            st.metric('Prediction Probability', f"{results.iloc[0]['Probability (%)']:.2f}%")
            st.dataframe(results.round(2), hide_index=True)
        st.subheader('Top-5 Prediction Probabilities')
        st.bar_chart(results.set_index('Class')['Probability (%)'])
        st.caption('Probabilities are model confidence scores, not measured accuracy.')
    except Exception as e:
        st.error(f'Unable to classify image: {e}')
else:
    st.info('Please upload an image to begin classification.')

with st.expander('AI capability and process path'):
    st.write('Artificial Narrow Intelligence (ANI): this model performs image classification within its trained ImageNet categories.')
    st.write('Image upload → preprocessing → tensor conversion → CPU ResNet18 inference → softmax → top-5 predictions → visualisation.')
