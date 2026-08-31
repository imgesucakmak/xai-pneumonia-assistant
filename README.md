# 🫁 Explainable AI (XAI) for Pediatric Pneumonia Detection

## 📌 Project Overview
This project implements a Deep Learning-based Clinical Decision Support System to detect pneumonia from pediatric chest X-ray images. Beyond standard classification, it integrates **Explainable AI (XAI)** using **Grad-CAM** to provide visual causality for the model's predictions, addressing the "black-box" nature of medical AI.

## 🚀 Key Technical Highlights
- **Model Architecture:** ResNet-18 (Transfer Learning via PyTorch)
- **Explainability (XAI):** Integrated Grad-CAM heatmaps to visualize the exact pixel regions driving the model's diagnosis, ensuring clinical alignment.
- **Clinical Risk Management:** Lowered the decision threshold (to 30%) to prioritize recall and minimize False Negatives, adhering to medical safety standards.
- **Class Imbalance Handling:** Implemented **Focal Loss** to penalize the model for misclassifying hard-to-detect pneumonia cases, effectively mitigating the bias towards the dominant "Normal" class.
- **Deployment:** Developed an interactive local web application using **Streamlit**, designed to mimic an EHR (Electronic Health Record) dashboard.

## 🔍 Error Analysis & Clinical Vision
During the initial evaluation, the baseline model exhibited a tendency for *False Negatives*. 
**Grad-CAM Analysis:** The heatmaps revealed that the model correctly focused on the right lung regions but misinterpreted dense infiltrates. In pediatric patients (1-5 years old), the thymus gland and heart shadow are proportionally larger and more opaque. The baseline model initially confused pneumonia infiltrations with these normal pediatric organ shadows. 
**Strategic Solution:** This visual insight drove the transition from standard Cross-Entropy to **Focal Loss** and the extension of training epochs. This targeted engineering approach significantly improved the recall rate for complex clinical cases without sacrificing overall accuracy.

## 🛠️ Tech Stack
- **Deep Learning:** PyTorch, Torchvision
- **XAI:** pytorch-grad-cam
- **Web Framework:** Streamlit
- **Data Processing:** NumPy, Matplotlib, PIL

## 💻 How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/imgesucakmak/xai-pneumonia-assistant.git](https://github.com/imgesucakmak/xai-pneumonia-assistant.git)

2. Install dependencies:
   ```bash
   pip install -r requirements.txt

3. Run the Streamlit application:
   ```bash
   streamlit run app.py