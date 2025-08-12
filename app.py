import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights

@st.cache_resource
def load_model():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.eval()
    preprocess = weights.transforms()
    labels = weights.meta['categories']
    return model, preprocess, labels

st.title('Image Classifier (ResNet18)')
img_file = st.file_uploader('Envie uma imagem', type=['jpg','jpeg','png'])
model, preprocess, labels = load_model()

if img_file:
    img = Image.open(img_file).convert('RGB')
    st.image(img, caption='Imagem enviada', use_column_width=True)
    x = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        y = model(x).softmax(dim=1)
    prob, cls = torch.max(y, dim=1)
    st.write(f'Predição: **{labels[cls.item()]}** ({prob.item()*100:.2f}%)')
