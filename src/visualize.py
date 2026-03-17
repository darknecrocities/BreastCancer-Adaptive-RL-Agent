import torch
from stable_baselines3 import PPO
from environment import NeuroCareEnv
import numpy as np

def visualize_inference():
    # Load trained model
    model_path = "neurocare_ppo_agent.zip"
    try:
        agent = PPO.load(model_path)
    except:
        print("Model file not found. Run train_rl.py first.")
        return

    # Mock data for inference
    patient = {
        'clinical_data': np.random.randn(10).astype(np.float32),
        'us_features': np.random.randn(512).astype(np.float32),
        'mam_features': np.random.randn(512).astype(np.float32),
        'label': 'malignant'
    }
    
    env = NeuroCareEnv([patient], None)
    obs = env.reset()
    done = False
    
    print("--- Simulating Patient Journey ---")
    print(f"Initial State Mask: {obs[1034:]}")
    
    steps = 0
    while not done and steps < 10:
        action, _states = agent.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        
        action_map = {0: "Ultrasound", 1: "Mammography", 2: "Biopsy", 3: "Diagnose Benign", 4: "Diagnose Malignant"}
        print(f"Step {steps+1}: Agent chose {action_map[int(action)]} -> Reward: {reward}")
        steps += 1
    
    print("Final Verdict Reached." if done else "Max steps reached.")

if __name__ == "__main__":
    visualize_inference()
