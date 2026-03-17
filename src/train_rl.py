import torch
from stable_baselines3 import PPO
from data_loader import NeuroCareDataLoader
from models import MultiModalFusionModel
from environment import NeuroCareEnv
import numpy as np

def train_agent():
    # 1. Initialize data and models
    loader = NeuroCareDataLoader(r"c:\Users\Arron\Documents\Cancer Data")
    
    # Pre-extract features for RL environment efficiency
    # In a full run, we'd use the CNN to extract features once
    print("Pre-extracting features for simulation...")
    
    # Mock pre-extracted data (bridge between loader and env)
    # We combine clinical records with corresponding images
    mock_patients = []
    for i in range(100):
        label = 'malignant' if i % 2 == 0 else 'benign'
        mock_patients.append({
            'clinical_data': np.random.randn(10).astype(np.float32),
            'us_features': np.random.randn(512).astype(np.float32),
            'mam_features': np.random.randn(512).astype(np.float32),
            'label': label
        })

    # 2. Instantiate Environment
    model = MultiModalFusionModel(num_tabular_features=10)
    env = NeuroCareEnv(mock_patients, model)

    # 3. Define and Train PPO Agent
    print("Initializing PPO agent...")
    agent = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./ppo_logs/")
    
    print("Starting training (10,000 steps)...")
    agent.learn(total_timesteps=10000)
    
    # 4. Save trained agent
    agent.save("neurocare_ppo_agent")
    print("Model saved as neurocare_ppo_agent.zip")

if __name__ == "__main__":
    try:
        train_agent()
    except Exception as e:
        print(f"Error during training: {e}")
