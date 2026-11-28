# What Lies Beyond Class Labels? Unlocking Preference Signals for Reinforcement Learning-Based Classification

## 🚀 Overview
**ClaHF** is a human feedback-inspired reinforcement learning framework for text classification. It integrates preference modeling and reinforcement learning (RL) optimization into the conventional classification pipeline, leveraging preference signals automatically derived from existing class labels without requiring additional human preference annotations.

The overall framework consists of four stages:
- **Supervised Fine-Tuning**: Fine-tune a pre-trained model on labeled classification data to obtain an initial policy.
- **Preference Data Construction**: Automatically construct preference data from the original classification dataset.
- **Reward Model Training**: Train a reward model using the constructed preference data, incorporating both Top-1 and pairwise preference objectives.
- **RL Optimization**: Further optimize the policy model using the trained reward model through Proximal Policy Optimization (PPO).

The framework is designed to exploit preference information derived from conventional class labels, providing an additional optimization signal beyond standard supervised learning.

![image](./figure/fig2.png)

This repository provides an end-to-end implementation of ClaHF, including:
- Supervised Fine-Tuning
- Reward Model training with pairwise preferences
- PPO-based optimization for classification models
- Adaptive KL control and evaluation on multiple datasets
  
---

## 📂 Repository Structure
```bash
ClaHF/
│── 📁 Dataset/                     # Contains datasets used in the study
│   ├── 📂 CoLA/                    # The CoLA dataset
│   │   ├── 📜 train.jsonl          # Training dataset
│   │   ├── 📜 test.jsonl           # Testing dataset
│   │   ├── 📜 valid.jsonl          # valid dataset
│   │   └── ...
│   ├── 📂 MRPC/
│   ├── 📂 SST-5/              
│   └── ...               
│
│── 📁 Pre_Dataset/                 # Preference datasets
│   ├── 📂 CoLA/                    # The CoLA dataset
│   │   ├── 📜 train.jsonl          # Training dataset
│   │   ├── 📜 test.jsonl           # Testing dataset
│   │   ├── 📜 valid.jsonl          # valid dataset
│   │   └── ...
│   ├── 📂 MRPC/
│   ├── 📂 SST-5/              
│   └── ...                    
│
│── 📁 Code/            # Implementations of classification models
│   ├── 🤖 bert/                    # BERT model implementation
│   │   ├── 📜 clss_indices.json    # Label mapping file
│   │   ├── 📜 model.py             # Model definition
│   │   ├── 📜 RewardModel.py       # Reward model definition
│   │   ├── 📜 run.py               # SFT training
│   │   ├── 📜 run_RM.py            # Reward model training
│   │   ├── 📜 run_RL.py            # RL optimization
│   │   ├── 📜 test.py              # Script for model evaluation
│   │   └── ...
│   ├── 🤖 codebert/                # CodeBERT model implementation
│   ├── 🤖 t5/                      # T5 model implementation
│   ├── 🤖 codet5/                  # CodeT5 model implementation
│   ├── 🤖 codet5+/                 # CodeT5+ model implementation
│   ├── 🤖 opt/                     # OPT model implementation
│   ├── 🤖 codegen/                 # CodeGen model implementation
│   └── 🤖 qwen3/                   # QWen3 model implementation
│   
│── 📜 environment.yaml             # Environment configuration file
│── 📜 README.md                    
└── ...
```

---

## 💻 Experiments
### 📥 Install
```sh
conda env create -f environment.yaml
```

### 🚀 Training Pipeline
The training pipeline consists of three main stages: SFT, RM training, and PPO optimization.
#### Step 1: Supervised Fine-Tuning (SFT)
First, fine-tune the pre-trained model using the original labeled classification dataset.
```sh
python run.py \
    --num_labels=5 \
    --train_data_file=. \
    --eval_data_file=. \
    --output_dir=./saved_models \
    --runs_path=./runs \
    --model_type=qwen3 \
    --tokenizer_name=Qwen/Qwen3-0.6B \
    --model_name_or_path=Qwen/Qwen3-0.6B \
    --do_train \
    --epoch 10 \
    --block_size 400 \
    --train_batch_size 16 \
    --eval_batch_size 16 \
    --learning_rate 2e-5 \
    --max_grad_norm 1.0 \
    --gradient_accumulation_steps 1 \
    --adam_epsilon 1e-8 \
    --evaluate_during_training \
    --seed 123456
```

#### Step 2: Reward Model Training
Next, train the reward model using the automatically constructed preference dataset. The reward model incorporates both Top-1 and pairwise preference objectives.
```sh
python run_RM.py \
    --train_data_file=. \
    --eval_data_file=. \
    --output_dir=./saved_models \
    --runs_path=./runs \
    --model_type=qwen3 \
    --tokenizer_name=Qwen/Qwen3-0.6B \
    --model_name_or_path=Qwen/Qwen3-0.6B \
    --do_train \
    --epoch 10 \
    --block_size 400 \
    --train_batch_size 16 \
    --eval_batch_size 16 \
    --learning_rate 1e-5 \
    --max_grad_norm 1.0 \
    --gradient_accumulation_steps 1 \
    --adam_epsilon 1e-8 \
    --evaluate_during_training \
    --seed 123456
```

#### Step 3: PPO Optimization
Finally, initialize the policy model from the SFT checkpoint and optimize it using the trained reward model.

**Note**: The SFT and reward model checkpoint paths should point to the models generated in Steps 1 and 2, respectively. Please adjust the paths and other task-specific arguments according to your experimental configuration.
```sh
python run_RL.py \
    --num_labels=5 \
    --json_path=./SST-5.json \
    --train_data_file=. \
    --eval_data_file=. \
    --sft_path=checkpoints/sft \
    --reward_path=checkpoints/reward \
    --output_dir=./saved_models \
    --runs_path=./runs \
    --model_type=qwen3 \
    --tokenizer_name=Qwen/Qwen3-0.6B \
    --model_name_or_path=Qwen/Qwen3-0.6B \
    --do_train \
    --epoch 10 \
    --clip_range 0.2 \
    --vf_coef 0.25 \
    --block_size 400 \
    --train_batch_size 16 \
    --eval_batch_size 16 \
    --learning_rate 1e-6 \
    --max_grad_norm 1.0 \
    --gradient_accumulation_steps 1 \
    --adam_epsilon 1e-8 \
    --evaluate_during_training \
    --seed 123456
```

#### Example: Evaluation
After training, evaluate the model on the test set:

```sh
python test.py \
    --test_data_file=. \
    --output_dir=./saved_models \
    --results_path=./results \
    --model_type=qwen3 \
    --tokenizer_name=Qwen/Qwen3-0.6B \
    --model_name_or_path=Qwen/Qwen3-0.6B \
    --do_test \
    --block_size 400 \
    --eval_batch_size 8 \
    --seed 123456
```

The evaluation metrics include:
- Accuracy
- F1-score
- Expected Calibration Error (ECE)
- Matthews Correlation Coefficient (MCC)

---
### 🧪 Supported Tasks and Datasets
ClaHF is designed to be adaptable to different text classification tasks. We evaluate its effectiveness across several task types and datasets, including:

|  Task Type   | Dataset Examples  |
|  ----  | ----  |
| Sentiment Classification  | GLUE/SST-2, SST-5 |
| Linguistic Acceptability  | GLUE/CoLA |
| Semantic Similarity  | GLUE/MRPC |
| Topic Classification  | AG News |
| Emotion Recognition  | Emotion |
| Vulnerability Detection  | CodeXGLUE/Devign |
| Clone Detection  | CodeXGLUE/BigCloneBench |

Due to the large size of some datasets, not all original datasets are included in this repository. For datasets that are not provided, please refer to their official sources or the corresponding Hugging Face dataset repositories.

The repository also provides the constructed preference data used in our experiments.

## 📜 License
This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---
