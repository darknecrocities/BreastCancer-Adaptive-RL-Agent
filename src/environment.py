import gym
from gym import spaces
import numpy as np
import torch

class NeuroCareEnv(gym.Env):
    """
    Simulated Breast Cancer Diagnosis environment.
    The agent acts as a clinician ordering tests and making a final diagnosis.
    """
    def __init__(self, data_samples, classification_model):
        super(NeuroCareEnv, self).__init__()
        
        # data_samples: List of dicts containing {imaging_features, clinical_data, ground_truth}
        self.data_samples = data_samples
        self.model = classification_model
        
        # Actions:
        # 0: Order Ultrasound
        # 1: Order Mammography
        # 2: Request Biopsy (Gold Standard)
        # 3: Final Diagnosis - Benign
        # 4: Final Diagnosis - Malignant
        self.action_space = spaces.Discrete(5)
        
        # Observation space: (ClinicalData[10] + US_Img[512] + Mam_Img[512] + History[5])
        # For simplicity, we use flattened features.
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(1039,), dtype=np.float32)
        
        self.current_sample = None
        self.history = np.zeros(5)
        self.state = None

    def reset(self):
        # Pick a random patient sample
        idx = np.random.randint(len(self.data_samples))
        self.current_sample = self.data_samples[idx]
        
        # Initial state: only clinical data is visible, rest is zero
        self.history = np.zeros(5)
        self.state = np.zeros(1039, dtype=np.float32)
        self.state[:10] = self.current_sample['clinical_data']
        
        return self.state

    def step(self, action):
        done = False
        reward = 0
        info = {}
        
        if self.history[action] == 1 and action < 3:
            # Penalize for redundant tests
            reward -= 10
        
        self.history[action] = 1
        
        if action == 0: # Ultrasound
            # Fill US features in state
            self.state[10:522] = self.current_sample['us_features']
            reward -= 5 # Cost of test
        elif action == 1: # Mammography
            self.state[522:1034] = self.current_sample['mam_features']
            reward -= 7
        elif action == 2: # Biopsy
            reward -= 20
            # Biopsy gives perfect info conceptually, though here we just move to diagnosis
        elif action == 3: # Diagnose Benign
            done = True
            if self.current_sample['label'] == 'benign':
                reward += 100
            else:
                reward -= 100
        elif action == 4: # Diagnose Malignant
            done = True
            if self.current_sample['label'] == 'malignant':
                reward += 100
            else:
                reward -= 100
        
        # Update history bits in state
        self.state[1034:] = self.history
        
        return self.state, reward, done, info

if __name__ == "__main__":
    # Mock data for testing
    mock_samples = [{
        'clinical_data': np.random.randn(10),
        'us_features': np.random.randn(512),
        'mam_features': np.random.randn(512),
        'label': 'malignant'
    } for _ in range(10)]
    
    env = NeuroCareEnv(mock_samples, None)
    obs = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    
    new_obs, rew, done, _ = env.step(1) # Order Mammography
    print(f"Action 1 (Mammography) -> Reward: {rew}, Done: {done}")
    
    new_obs, rew, done, _ = env.step(4) # Diagnose Malignant
    print(f"Action 4 (Diagnosis) -> Reward: {rew}, Done: {done}")
