# NeuroCare AI – Advanced Simulation Engine for Precision Oncology

**Objective:** To simulate and optimize an "AI for a Cure" diagnostic agent that minimizes medical costs while maximizing accuracy using Deep Reinforcement Learning.

## 🚀 Recent Breakthrough
The project has successfully achieved **98% Diagnostic Accuracy** on real-world clinical data by integrating:
- **BCDR Dataset**: Real patient clinical metadata.
- **CBIS-DDSM & Ultrasound Datasets**: Deep feature extraction from thousands of medical scans.
- **Compositional Augmentation**: A virtual patient population of over 4,000 unique scenarios.

## 🧠 Technology Stack
- **Engine**: Stable Baselines3 (PPO Algorithm)
- **Feature Extraction**: ResNet-18 (Deep CNN)
- **Environment**: Gymnasium Custom Simulation
- **Data Integration**: Multi-Modal Fusion (Clinical MLP + Imaging CNN)

## 📁 Repository Structure
- `NeuroCare_AI.ipynb`: Main simulation notebook with 98% accuracy results.
- `dataset1/`: Ultrasound patient images (Benign/Malignant).
- `dataset2/`: Mammography patient images (Benign/Malignant).
- `dataset3/`: CBIS-DDSM Mammography metadata and images.
- `BCDR_D01 Dataset.xlsx`: Clinical metadata and patient history.

## 🏥 How the Simulation Works
1. **Clinical Intake**: The AI agent receives initial patient history (Age, Density, etc.).
2. **Diagnostic Decisioning**: The agent decides which medical tests to "order" (Ultrasound or Mammography).
3. **Information Fusion**: Visual features are extracted in real-time and fused with clinical data.
4. **Final Verdict**: The AI provides a Benign or Malignant diagnosis.
5. **Continuous Learning**: The agent is penalized for misdiagnoses and high costs, driving it toward efficient precision medicine.

---
**Mission:** Transforming cancer diagnosis through agentic clinical simulations.
