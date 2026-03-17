import os
import pandas as pd
import numpy as np
import cv2
from glob import glob

class NeuroCareDataLoader:
    def __init__(self, base_path):
        self.base_path = base_path
        self.datasets = {
            'ultrasound': os.path.join(base_path, 'dataset1'),
            'multi_cancer': os.path.join(base_path, 'dataset2', 'Breast Cancer'),
            'mammography': os.path.join(base_path, 'dataset3'),
            'bcdr': os.path.join(base_path, 'BCDR_D01 Dataset.xlsx')
        }

    def load_ultrasound_data(self):
        """Loads Ultrasound images (dataset1)."""
        images = []
        labels = []
        for label in ['benign', 'malignant', 'normal']:
            path = os.path.join(self.datasets['ultrasound'], label, "*.png")
            for img_path in glob(path):
                # Avoid loading mask images as primary features
                if '_mask' in img_path:
                    continue
                images.append(img_path)
                labels.append(label)
        return pd.DataFrame({'image_path': images, 'label': labels, 'modality': 'ultrasound'})

    def load_multi_cancer_data(self):
        """Loads Breast Cancer images from the multi-cancer dataset (dataset2)."""
        images = []
        labels = []
        for label in ['breast_benign', 'breast_malignant']:
            # Normal folder was missing in list_dir, so we stick to benign/malignant
            path = os.path.join(self.datasets['multi_cancer'], label, "*.jpg")
            for img_path in glob(path):
                images.append(img_path)
                # Map breast_benign -> benign, breast_malignant -> malignant
                labels.append(label.split('_')[1])
        return pd.DataFrame({'image_path': images, 'label': labels, 'modality': 'multi_cancer'})

    def load_mammography_data(self):
        """Loads Mammography case descriptions and links them to images (dataset3)."""
        calc_df = pd.read_csv(os.path.join(self.datasets['mammography'], 'csv', 'calc_case_description_train_set.csv'))
        mass_df = pd.read_csv(os.path.join(self.datasets['mammography'], 'csv', 'mass_case_description_train_set.csv'))
        
        # Combine calcification and mass cases
        calc_df['lesion_type'] = 'calc'
        mass_df['lesion_type'] = 'mass'
        combined_df = pd.concat([calc_df, mass_df], ignore_index=True)
        
        # In a real scenario, we'd use dicom_info.csv to link 'image file path' to the JPEG files.
        # For simplicity in this simulation, we'll track the metadata.
        combined_df['modality'] = 'mammography'
        return combined_df

    def load_bcdr_tabular(self):
        """Loads BCDR clinical data and performs basic cleaning."""
        df = pd.read_excel(self.datasets['bcdr'])
        # Rename columns to be more Pythonic if needed
        # Mapping 'malign' column to 'label'
        if 'malign' in df.columns:
            df['label'] = df['malign'].map({0: 'benign', 1: 'malignant'})
        return df

    def preprocess_image(self, image_path, target_size=(224, 224)):
        """Standard preprocessing for CNN input."""
        if not os.path.exists(image_path):
            return None
        img = cv2.imread(image_path)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        img = img.astype(np.float32) / 255.0
        return img

if __name__ == "__main__":
    loader = NeuroCareDataLoader(r"c:\Users\Arron\Documents\Cancer Data")
    us_df = loader.load_ultrasound_data()
    mc_df = loader.load_multi_cancer_data()
    mam_df = loader.load_mammography_data()
    bcdr_df = loader.load_bcdr_tabular()
    
    print(f"Loaded {len(us_df)} ultrasound images.")
    print(f"Loaded {len(mc_df)} multi-cancer breast images.")
    print(f"Loaded {len(mam_df)} mammography case descriptions.")
    print(f"Loaded {len(bcdr_df)} BCDR clinical records.")
