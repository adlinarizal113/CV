import streamlit as st
import torch
from torchvision import models
from torchvision.models import ResNet18_Weights
from PIL import Image, ImageOps
import pandas as pd
import hashlib
import time

# Page configuration
st.set_page_config(
    page_title='Computer Vision: Image Classification',
    page_icon='💻',
    layout='centered'
)

# Dashboard styling
st.html("""
<style>
    .block-container {
        max-width: 1000px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid #e5e7eb;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stFileUploader"] {
        border: 1px solid #e5e7eb;
        padding: 15px;
        border-radius: 12px;
    }

    div[data-testid="stImage"] img {
        border-radius: 12px;
    }

    .stButton button {
        border-radius: 8px;
    }

    .stDownloadButton button {
        border-radius: 8px;
    }
</style>
""")

# Dashboard header
st.title('🔍 AI Image Classifier')

st.caption(
    'Powered by ResNet18 | BSD3513 - Lab Report 5'
)

st.divider()

device = torch.device('cpu')

# Colour palette
colors = [
    '#16A34A',  # Green
    '#3B82F6',  # Blue
    '#8B5CF6',  # Purple
    '#F59E0B',  # Orange
    '#EC4899'   # Pink
]

# Model information
col1, col2 = st.columns(2)

with col1:
    st.metric('Model', 'ResNet18')

with col2:
    st.metric('Processing Device', 'CPU')


# Load and cache the pre-trained model
@st.cache_resource
def load_model():

    weights = ResNet18_Weights.DEFAULT

    model = models.resnet18(
        weights=weights
    ).to(device)

    model.eval()

    return model, weights


# Preprocess image and calculate top five probabilities
def predict_image(image, model, weights):

    batch = weights.transforms()(
        image
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(batch)

        probabilities = torch.softmax(
            output[0],
            dim=0
        )

    scores, indices = torch.topk(
        probabilities,
        5
    )

    return pd.DataFrame({

        'Class': [
            weights.meta['categories'][i.item()]
            for i in indices
        ],

        'Probability (%)': [
            p.item() * 100
            for p in scores
        ]

    })


# Session state
if 'results' not in st.session_state:
    st.session_state.results = None

if 'image_id' not in st.session_state:
    st.session_state.image_id = None

if 'processing_time' not in st.session_state:
    st.session_state.processing_time = 0

if 'threshold' not in st.session_state:
    st.session_state.threshold = 70


# Image upload section
st.subheader('Upload an Image')

uploaded_file = st.file_uploader(
    'Choose an image for classification',
    type=['jpg', 'jpeg', 'png', 'avif', 'webp']
)

classify_button = st.button(
    '🔍 Classify Image',
    type='primary',
    use_container_width=True,
    disabled=uploaded_file is None
)

image = None

# Image processing
if uploaded_file is not None:

    try:

        image_id = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        # Reset results when a new image is uploaded
        if st.session_state.image_id != image_id:

            st.session_state.results = None
            st.session_state.processing_time = 0
            st.session_state.image_id = image_id

        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert('RGB')

        # Run classification
        if classify_button:

            with st.spinner('Classifying image...'):

                model, weights = load_model()

                start_time = time.perf_counter()

                results = predict_image(
                    image,
                    model,
                    weights
                )

                end_time = time.perf_counter()

                st.session_state.results = (
                    results.sort_values(
                        by='Probability (%)',
                        ascending=False
                    ).reset_index(drop=True)
                )

                st.session_state.processing_time = (
                    end_time - start_time
                )

    except Exception as e:

        st.session_state.results = None

        st.error(
            f'Unable to classify image: {e}'
        )

else:

    st.session_state.results = None
    st.session_state.image_id = None
    st.session_state.processing_time = 0

    st.info(
        'Please upload an image to begin classification.'
    )


# Uploaded image and prediction summary
if image is not None:

    st.divider()

    col1, col2 = st.columns([1, 1])

    with col1:

        st.subheader('Uploaded Image')

        st.image(
            image,
            use_container_width=True
        )

        with st.expander('Image Information'):

            st.write(
                f'**File name:** {uploaded_file.name}'
            )

            st.write(
                f'**Width:** {image.width} pixels'
            )

            st.write(
                f'**Height:** {image.height} pixels'
            )

            st.write(
                f'**File size:** '
                f'{uploaded_file.size / 1024:.2f} KB'
            )

            st.write(
                f'**Colour mode:** {image.mode}'
            )

    with col2:

        st.subheader('Classification Summary')

        if st.session_state.results is not None:

            results = st.session_state.results

            top_class = results.iloc[0]['Class']

            top_probability = float(
                results.iloc[0]['Probability (%)']
            )

            st.caption('Top Prediction')

            st.markdown(
                f'### {top_class.title()}'
            )

            st.caption('Model Confidence')

            st.html(
                f'<div style="font-size:38px;'
                f'font-weight:700;color:#16A34A;">'
                f'{top_probability:.2f}%'
                f'</div>'
            )

            # Confidence indicator
            if top_probability >= st.session_state.threshold:

                st.success(
                    'Meets confidence threshold'
                )

            else:

                st.warning(
                    'Below confidence threshold'
                )

            st.caption(
                f'Prediction processing time: '
                f'{st.session_state.processing_time:.3f} seconds'
            )

        else:

            st.info(
                'Click Classify Image to generate predictions.'
            )


st.divider()

# Navigation tabs
tab1, tab2, tab3 = st.tabs([

    '📊 Results',
    'ℹ️ Model Information',
    '🔄 Process Flow'

])

with tab1:

    if st.session_state.results is not None:

        results = st.session_state.results

        # Interactive chart settings
        col1, col2 = st.columns(2)

        with col1:

            chart_type = st.radio(
                'Chart Type',
                ['Horizontal', 'Vertical'],
                horizontal=True
            )

        with col2:

            top_k = st.radio(
                'Number of Predictions',
                [3, 5],
                index=1,
                format_func=lambda x: f'Top {x}',
                horizontal=True
            )

        display_results = (
            results.head(top_k).copy()
        )

        st.subheader(
            f'Top-{top_k} Prediction Probabilities'
        )

        # Horizontal probability bars
        if chart_type == 'Horizontal':

            for i, row in display_results.iterrows():

                label = row['Class'].title()

                probability = float(
                    row['Probability (%)']
                )

                color = colors[i]

                st.html(
                    f'<div style="margin-bottom:18px;">'

                    f'<div style="display:flex;'
                    f'justify-content:space-between;'
                    f'margin-bottom:7px;'
                    f'font-size:15px;'
                    f'font-weight:500;">'

                    f'<span>{label}</span>'

                    f'<span>{probability:.2f}%</span>'

                    f'</div>'

                    f'<div style="background:#eeeeee;'
                    f'height:14px;'
                    f'border-radius:10px;">'

                    f'<div style="background:{color};'
                    f'width:{probability}%;'
                    f'height:14px;'
                    f'border-radius:10px;"'
                    f' title="{label}: {probability:.2f}%">'

                    f'</div>'

                    f'</div>'

                    f'</div>'
                )

        # Interactive vertical bar chart
        else:

            chart_data = display_results.copy()

            chart_data['Class'] = (
                chart_data['Class'].str.title()
            )

            chart_data['Colour'] = colors[:top_k]

            st.bar_chart(
                chart_data,
                x='Class',
                y='Probability (%)',
                color='Colour',
                height=350
            )

        st.caption(
            'Probabilities represent model confidence '
            'scores, not measured classification accuracy.'
        )

        st.divider()

        # Confidence threshold
        st.subheader('Confidence Threshold')

        threshold = st.slider(
            'Minimum confidence (%)',
            min_value=0,
            max_value=100,
            step=5,
            key='threshold'
        )

        top_probability = float(
            results.iloc[0]['Probability (%)']
        )

        if top_probability >= threshold:

            st.success(
                f'The prediction confidence '
                f'({top_probability:.2f}%) meets '
                f'the selected threshold ({threshold}%).'
            )

        else:

            st.warning(
                f'The prediction confidence '
                f'({top_probability:.2f}%) is below '
                f'the selected threshold ({threshold}%).'
            )

        st.divider()

        # Prediction table
        with st.expander('View Detailed Prediction Results'):

            table_results = display_results.copy()

            table_results['Class'] = (
                table_results['Class'].str.title()
            )

            st.dataframe(
                table_results.round(2),
                hide_index=True,
                use_container_width=True
            )

        # Download CSV
        csv = display_results.round(2).to_csv(
            index=False
        )

        st.download_button(
            label='⬇ Download Prediction Results (CSV)',
            data=csv,
            file_name='prediction_results.csv',
            mime='text/csv',
            use_container_width=True
        )

    else:

        st.info(
            'Classification results will appear here '
            'after an image is processed.'
        )

with tab2:

    st.subheader('About ResNet18')

    st.write(
        'ResNet18 is a pre-trained deep learning model '
        'designed for image classification. It uses '
        'residual connections to learn visual features '
        'such as shapes, edges, colours and textures.'
    )

    model_info = pd.DataFrame({

        'Specification': [

            'Model Architecture',
            'Number of Layers',
            'Training Dataset',
            'Number of Classes',
            'Input Image Size',
            'Processing Device',
            'Probability Function',
            'AI Capability'

        ],

        'Description': [

            'ResNet18',
            '18',
            'ImageNet',
            '1,000',
            '224 × 224 pixels',
            'CPU',
            'Softmax',
            'Artificial Narrow Intelligence (ANI)'

        ]

    })

    st.dataframe(
        model_info,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    st.subheader('AI Capability')

    st.write(
        'Artificial Narrow Intelligence (ANI): '
        'This model performs image classification '
        'within its trained ImageNet categories.'
    )

    st.subheader('Model Limitations')

    st.markdown("""
- Limited to 1,000 trained ImageNet categories.
- Image quality and lighting may affect predictions.
- Unfamiliar objects may be classified incorrectly.
- High prediction confidence does not guarantee accuracy.
""")


# ==========================================
# TAB 3: PROCESS FLOW
# ==========================================

with tab3:

    st.subheader('Image Classification Process')

    st.caption(
        'How the AI model processes an uploaded image.'
    )

    steps = [

        (
            '1. Image Upload',
            'The user uploads an image.'
        ),

        (
            '2. Image Preprocessing',
            'The image is resized, cropped and normalised.'
        ),

        (
            '3. Tensor Conversion',
            'The image is converted into a numerical tensor.'
        ),

        (
            '4. ResNet18 CPU Inference',
            'The model processes the image using the CPU.'
        ),

        (
            '5. Softmax Probabilities',
            'Model outputs are converted into probabilities.'
        ),

        (
            '6. Top-5 Predictions',
            'The five highest probabilities are selected.'
        ),

        (
            '7. Results Visualisation',
            'Predictions are displayed using colourful bars.'
        )

    ]

    for i, (title, description) in enumerate(steps):

        st.html(
            f'<div style="'
            f'border:1px solid #cbd5e1;'
            f'border-left:5px solid #3B82F6;'
            f'border-radius:10px;'
            f'padding:16px;'
            f'text-align:center;">'

            f'<div style="font-size:16px;'
            f'font-weight:600;">'
            f'{title}</div>'

            f'<div style="font-size:13px;'
            f'margin-top:5px;">'
            f'{description}</div>'

            f'</div>'
        )

        if i < len(steps) - 1:

            st.html(
                '<div style="text-align:center;'
                'font-size:24px;color:#64748b;">'
                '↓'
                '</div>'
            )


# Footer
st.divider()

st.caption(
    'BSD3513 - Lab Report 5 | Computer Vision | '
    'Powered by Streamlit and PyTorch'
)
