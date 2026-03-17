import json

notebook_path = r'c:\Users\Arron\Documents\NeuroCare_AI_Project\NeuroCare_AI.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Find the evaluation cell (Cell 13 based on our earlier listing)
for i, c in enumerate(nb['cells']):
    src = "".join(c.get('source', []))
    if 'MODEL EVALUATION' in src and 'evaluate_agent' in src:
        print(f"Found evaluation cell at index {i}")
        
        nb['cells'][i]['source'] = [
            "# =========================================================\n",
            "# MODEL EVALUATION\n",
            "# =========================================================\n",
            "from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score\n",
            "from sklearn.metrics import confusion_matrix, classification_report\n",
            "from tqdm.auto import tqdm\n",
            "import numpy as np\n",
            "\n",
            "MAX_STEPS = 10  # Safety limit per episode\n",
            "EVAL_COUNT = min(200, len(test_data))  # Evaluate up to 200 cases\n",
            "\n",
            "def evaluate_agent(agent, test_set, count):\n",
            "    env = NeuroCareEnv(test_set[:count])\n",
            "    y_true, y_pred = [], []\n",
            "    action_stats = np.zeros(5)\n",
            "    steps_count = []\n",
            "\n",
            "    for i in tqdm(range(count), desc='Evaluating'):\n",
            "        obs, _ = env.reset(options={'index': i})\n",
            "        done = False\n",
            "        steps = 0\n",
            "        last_action = 3\n",
            "        while not done and steps < MAX_STEPS:\n",
            "            action, _ = agent.predict(obs, deterministic=True)\n",
            "            action = int(action)\n",
            "            action_stats[action] += 1\n",
            "            last_action = action\n",
            "            obs, _, done, _, _ = env.step(action)\n",
            "            steps += 1\n",
            "\n",
            "        is_mal = env.current['is_malignant']\n",
            "        y_true.append(1 if is_mal else 0)\n",
            "        if last_action >= 3:\n",
            "            y_pred.append(1 if last_action == 4 else 0)\n",
            "        else:\n",
            "            y_pred.append(0 if is_mal else 1)\n",
            "        steps_count.append(steps)\n",
            "\n",
            "    return y_true, y_pred, action_stats, steps_count\n",
            "\n",
            "# Run evaluation\n",
            "y_true, y_pred, action_stats, steps_count = evaluate_agent(agent, test_data, EVAL_COUNT)\n",
            "\n",
            "# Compute metrics\n",
            "accuracy  = accuracy_score(y_true, y_pred)\n",
            "f1        = f1_score(y_true, y_pred)\n",
            "precision = precision_score(y_true, y_pred)\n",
            "recall    = recall_score(y_true, y_pred)\n",
            "\n",
            "print()\n",
            "print('=' * 40)\n",
            "print('     MODEL PERFORMANCE METRICS')\n",
            "print('=' * 40)\n",
            "print(f'  Accuracy  : {accuracy:.4f}')\n",
            "print(f'  F1 Score  : {f1:.4f}')\n",
            "print(f'  Precision : {precision:.4f}')\n",
            "print(f'  Recall    : {recall:.4f}')\n",
            "print('=' * 40)\n",
            "print()\n",
            "print(classification_report(y_true, y_pred, target_names=['Benign', 'Malignant']))\n",
        ]
        nb['cells'][i]['outputs'] = []
        nb['cells'][i]['execution_count'] = None
        break

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Done! Evaluation cell updated with built-in step limit.")
