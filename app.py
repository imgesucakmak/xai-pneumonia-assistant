import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
import numpy as np

st.set_page_config(page_title="XAI Pnömoni Asistanı", layout="wide")

@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load('models/resnet18_xray_model.pth', map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

st.sidebar.header("📋 Hastane Bilgi Sistemi (EHR)")
st.sidebar.text_input("Hasta ID", "P-10294")
st.sidebar.number_input("Yaş", min_value=1, max_value=15, value=5)
st.sidebar.selectbox("Cinsiyet", ["Kız", "Erkek"])
st.sidebar.text_area("Klinik Şikayetler", "3 gündür devam eden yüksek ateş, halsizlik ve inatçı öksürük.")
st.sidebar.markdown("---")
st.sidebar.info("📌 **Not:** Yukarıdaki veriler demo amaçlıdır. Model teşhisi yalnızca X-Ray görüntüsü üzerinden yapmaktadır.")

st.title("🫁 XAI Destekli Pnömoni Karar Destek Asistanı")

st.warning("⚠️ **Tıbbi Feragatname:** Bu sistem, görüntü işleme ve açıklanabilir yapay zeka (XAI) algoritmalarını test etmek amacıyla geliştirilmiş bir araştırma aracıdır. " \
"Kesin bir tıbbi teşhis koymaz. Nihai karar her zaman uzman bir hekime aittir.")

uploaded_file = st.file_uploader("Röntgen Görüntüsü Yükle (JPG/PNG)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        prob_pneumonia = probabilities[0][1].item()
        
        risk_score = prob_pneumonia * 100
        threshold = 30.0 
        predicted_class = 1 if risk_score >= threshold else 0

    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(predicted_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
    
    img_np = np.array(image.resize((224, 224))) / 255.0
    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    st.markdown("---")
    st.subheader("📊 Yapay Zeka Risk Analizi")
    
    if predicted_class == 1:
        st.error(f"**Yüksek Pnömoni Olasılığı Saptandı** (Hesaplanan Risk Skoru: %{risk_score:.1f})")
    else:
        st.success(f"**Düşük Pnömoni Riski / Normal Görünüm** (Hesaplanan Risk Skoru: %{risk_score:.1f})")
        
    st.progress(int(risk_score)) # Risk çubuğu çizimi
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Orijinal Yüklenen Röntgen", use_container_width=True)
    with col2:
        st.image(visualization, caption="Grad-CAM: Yapay Zekanın Odaklandığı Şüpheli Bölgeler", use_container_width=True)